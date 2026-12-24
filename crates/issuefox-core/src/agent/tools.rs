use std::path::{Path, PathBuf};

use ignore::WalkBuilder;
use serde_json::{Value, json};

use crate::git::{is_secret_path, redact_secrets, truncate_str};
use crate::llm::ToolSpec;
use crate::tracker::ExistingIssue;

pub struct RepoToolbox<'a> {
    repo_root: PathBuf,
    issues: &'a [ExistingIssue],
}

impl<'a> RepoToolbox<'a> {
    pub fn new(repo_root: &Path, issues: &'a [ExistingIssue]) -> Self {
        let canonical = repo_root
            .canonicalize()
            .unwrap_or_else(|_| repo_root.to_path_buf());
        Self {
            repo_root: canonical,
            issues,
        }
    }

    pub fn tool_specs() -> Vec<ToolSpec> {
        vec![
            ToolSpec {
                name: "read_file".into(),
                description: "Read a slice of lines from a repository file to verify implementation details before proposing an issue.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Path relative to the repository root" },
                        "start_line": { "type": "integer", "description": "1-based starting line (optional, default 1)" },
                        "end_line": { "type": "integer", "description": "1-based inclusive ending line (optional, default start_line + 120)" }
                    },
                    "required": ["path"]
                }),
            },
            ToolSpec {
                name: "search_code".into(),
                description: "Search repository files for a literal substring (case-insensitive) to verify callers, tests, or duplicates.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Text to search for" },
                        "path": { "type": "string", "description": "Optional subdirectory relative to repo root" }
                    },
                    "required": ["query"]
                }),
            },
            ToolSpec {
                name: "list_files".into(),
                description: "List non-ignored files under a repository path.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Relative directory path (optional, default '.')" },
                        "max_entries": { "type": "integer", "description": "Maximum files to return (default 80)" }
                    }
                }),
            },
            ToolSpec {
                name: "get_issue".into(),
                description: "Read the full body and metadata of an existing GitHub issue by issue number.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "number": { "type": "integer", "description": "GitHub issue number" }
                    },
                    "required": ["number"]
                }),
            },
        ]
    }

    pub fn execute(&self, name: &str, args: &Value) -> String {
        match name {
            "read_file" => self.read_file(args),
            "search_code" => self.search_code(args),
            "list_files" => self.list_files(args),
            "get_issue" => self.get_issue(args),
            other => format!("Unknown tool: {other}"),
        }
    }

    fn resolve_safe_path(&self, rel: &str) -> Result<PathBuf, String> {
        let trimmed = rel.trim().trim_start_matches("./");
        let candidate = self.repo_root.join(trimmed);
        let canonical = candidate
            .canonicalize()
            .map_err(|e| format!("Cannot access '{trimmed}': {e}"))?;

        if !canonical.starts_with(&self.repo_root) {
            return Err(format!(
                "Access denied: '{trimmed}' escapes repository root"
            ));
        }
        if is_secret_path(&canonical) {
            return Err(format!(
                "Access denied: '{trimmed}' is a protected secret file"
            ));
        }
        Ok(canonical)
    }

    fn read_file(&self, args: &Value) -> String {
        let Some(rel) = args.get("path").and_then(Value::as_str) else {
            return "Missing required parameter: path".into();
        };
        let path = match self.resolve_safe_path(rel) {
            Ok(p) => p,
            Err(e) => return e,
        };
        if !path.is_file() {
            return format!("'{rel}' is not a regular file");
        }

        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) => return format!("Failed to read '{rel}': {e}"),
        };
        if bytes.iter().take(1024).any(|&b| b == 0) {
            return format!("'{rel}' appears to be a binary file");
        }

        let start = args
            .get("start_line")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let end = args
            .get("end_line")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(start + 120)
            .min(start + 200);

        let text = redact_secrets(&String::from_utf8_lossy(&bytes));
        let lines: Vec<&str> = text.lines().collect();
        if start > lines.len() {
            return format!(
                "File '{rel}' has {} lines; start_line {start} is out of range",
                lines.len()
            );
        }

        let slice_end = end.min(lines.len());
        let mut out = format!(
            "File: {rel} (lines {start}-{slice_end} of {})\n",
            lines.len()
        );
        for (idx, line) in lines[start - 1..slice_end].iter().enumerate() {
            out.push_str(&format!("{:>4} | {line}\n", start + idx));
        }
        truncate_str(&out, 12_000)
    }

    fn search_code(&self, args: &Value) -> String {
        let Some(query) = args.get("query").and_then(Value::as_str) else {
            return "Missing required parameter: query".into();
        };
        let needle = query.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return "Query must not be empty".into();
        }

        let base = match args.get("path").and_then(Value::as_str) {
            Some(rel) if !rel.trim().is_empty() => match self.resolve_safe_path(rel) {
                Ok(p) => p,
                Err(e) => return e,
            },
            _ => self.repo_root.clone(),
        };

        let mut matches = Vec::new();
        for entry in WalkBuilder::new(&base).hidden(true).build().flatten() {
            if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                continue;
            }
            let p = entry.path();
            if is_secret_path(p) {
                continue;
            }
            let Ok(bytes) = std::fs::read(p) else {
                continue;
            };
            if bytes.len() > 512_000 || bytes.iter().take(512).any(|&b| b == 0) {
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let rel = p
                .strip_prefix(&self.repo_root)
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| p.to_string_lossy().into_owned());

            for (idx, line) in text.lines().enumerate() {
                if line.to_ascii_lowercase().contains(&needle) {
                    let clean = redact_secrets(line.trim());
                    matches.push(format!("{rel}:{}: {}", idx + 1, truncate_str(&clean, 160)));
                    if matches.len() >= 30 {
                        return matches.join("\n");
                    }
                }
            }
        }

        if matches.is_empty() {
            format!("No matches found for '{query}'")
        } else {
            matches.join("\n")
        }
    }

    fn list_files(&self, args: &Value) -> String {
        let base = match args.get("path").and_then(Value::as_str) {
            Some(rel) if !rel.trim().is_empty() && rel.trim() != "." => {
                match self.resolve_safe_path(rel) {
                    Ok(p) => p,
                    Err(e) => return e,
                }
            }
            _ => self.repo_root.clone(),
        };

        let limit = args
            .get("max_entries")
            .and_then(Value::as_u64)
            .unwrap_or(80)
            .min(200) as usize;

        let mut files = Vec::new();
        for entry in WalkBuilder::new(&base).hidden(true).build().flatten() {
            if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                continue;
            }
            let p = entry.path();
            if is_secret_path(p) {
                continue;
            }
            if let Ok(rel) = p.strip_prefix(&self.repo_root) {
                files.push(rel.to_string_lossy().replace('\\', "/"));
            }
            if files.len() >= limit {
                break;
            }
        }
        files.sort();
        if files.is_empty() {
            "No files found.".into()
        } else {
            files.join("\n")
        }
    }

    fn get_issue(&self, args: &Value) -> String {
        let Some(num) = args.get("number").and_then(Value::as_u64) else {
            return "Missing required parameter: number".into();
        };
        let Some(issue) = self.issues.iter().find(|i| i.number == num) else {
            return format!("Issue #{num} was not found in the fetched issue list.");
        };

        let reason = issue
            .state_reason
            .as_deref()
            .map(|r| format!(" ({r})"))
            .unwrap_or_default();
        let labels = if issue.labels.is_empty() {
            "none".to_string()
        } else {
            issue.labels.join(", ")
        };
        format!(
            "Issue #{}: {}\nState: {}{}\nLabels: {}\nBody:\n{}",
            issue.number,
            issue.title,
            issue.state,
            reason,
            labels,
            truncate_str(&issue.body, 4_000)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn blocks_path_traversal_and_secret_files() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join(".env"), "API_KEY=secret").unwrap();
        std::fs::write(dir.path().join("lib.rs"), "pub fn hello() {}\n").unwrap();

        let toolbox = RepoToolbox::new(dir.path(), &[]);
        let env_res = toolbox.execute("read_file", &json!({ "path": ".env" }));
        assert!(env_res.contains("Access denied"));

        let escape_res = toolbox.execute("read_file", &json!({ "path": "../etc/passwd" }));
        assert!(escape_res.contains("Access denied") || escape_res.contains("Cannot access"));

        let ok_res = toolbox.execute("read_file", &json!({ "path": "lib.rs" }));
        assert!(ok_res.contains("pub fn hello"));
    }
}
