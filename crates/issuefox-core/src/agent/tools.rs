use std::path::{Path, PathBuf};

use ignore::WalkBuilder;
use serde_json::{Value, json};

use crate::git::{is_secret_path, redact_secrets, truncate_str};
use crate::llm::ToolSpec;
use crate::tracker::ExistingIssue;

/// Maximum characters returned from a single `read_file` tool call to bound multi-turn token replay.
pub const READ_FILE_MAX_CHARS: usize = 8_000;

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
                description: "Read the full body and metadata of an existing tracker issue by issue number.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "number": { "type": "integer", "description": "Issue number" }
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

    fn parse_line_param(args: &Value, name: &str) -> Result<Option<usize>, String> {
        let Some(val) = args.get(name) else {
            return Ok(None);
        };
        if val.is_null() {
            return Ok(None);
        }
        if let Some(n) = val.as_u64() {
            return Ok(Some(usize::try_from(n).unwrap_or(usize::MAX)));
        }
        Err(format!(
            "Invalid line range: '{name}' must be a non-negative integer, got {val}"
        ))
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

        let start = match Self::parse_line_param(args, "start_line") {
            Ok(v) => v.unwrap_or(1).max(1),
            Err(e) => return e,
        };
        let requested_end = match Self::parse_line_param(args, "end_line") {
            Ok(v) => v,
            Err(e) => return e,
        };
        if let Some(end) = requested_end
            && end < start
        {
            return format!(
                "Invalid line range for '{rel}': end_line ({end}) must be >= start_line ({start})"
            );
        }
        let end = requested_end
            .unwrap_or_else(|| start.saturating_add(120))
            .min(start.saturating_add(200));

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
            out.push_str(&format!("{:>4} | {line}\n", start.saturating_add(idx)));
        }
        truncate_str(&out, READ_FILE_MAX_CHARS)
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
            .clamp(1, 200) as usize;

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

    fn sample_issue(number: u64) -> ExistingIssue {
        ExistingIssue {
            number,
            title: format!("Sample issue #{number}"),
            body: "Detailed issue description.".into(),
            state: "open".into(),
            state_reason: None,
            labels: vec!["bug".into(), "security".into()],
            html_url: format!("https://github.com/acme/demo/issues/{number}"),
            updated_at: "2026-01-01T00:00:00Z".into(),
            fingerprint: None,
        }
    }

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

        // Large files are capped at READ_FILE_MAX_CHARS to avoid quadratic multi-turn replay.
        let large_line = "x".repeat(200);
        let large_body: String = (0..100).map(|_| format!("{large_line}\n")).collect();
        std::fs::write(dir.path().join("large.rs"), large_body).unwrap();
        let truncated = toolbox.execute("read_file", &json!({ "path": "large.rs" }));
        assert!(truncated.contains("[truncated]"));
        assert!(truncated.len() <= READ_FILE_MAX_CHARS + 64);
    }

    #[test]
    fn read_file_handles_line_range_edge_cases_without_panicking() {
        let dir = tempdir().unwrap();
        let content: String = (1..=30).map(|i| format!("line {i}\n")).collect();
        std::fs::write(dir.path().join("sample.txt"), content).unwrap();

        let toolbox = RepoToolbox::new(dir.path(), &[]);

        // Inverted range returns a clean error instead of panicking
        let inverted = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": 20, "end_line": 5 }),
        );
        assert!(inverted.contains("Invalid line range"));

        // Zero start_line clamps to 1
        let zero_start = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": 0, "end_line": 2 }),
        );
        assert!(zero_start.contains("(lines 1-2 of 30)"));
        assert!(zero_start.contains("1 | line 1"));
        assert!(zero_start.contains("2 | line 2"));

        // Zero end_line is rejected cleanly (since effective start_line is >= 1)
        let zero_end = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": 1, "end_line": 0 }),
        );
        assert!(zero_end.contains("Invalid line range"));

        let both_zero = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": 0, "end_line": 0 }),
        );
        assert!(both_zero.contains("Invalid line range"));

        // Extreme u64::MAX values never overflow or panic
        let max_start = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": u64::MAX }),
        );
        assert!(max_start.contains("out of range"));

        let max_both = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": u64::MAX, "end_line": u64::MAX }),
        );
        assert!(max_both.contains("out of range"));

        let max_start_low_end = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": u64::MAX, "end_line": 10 }),
        );
        assert!(max_start_low_end.contains("Invalid line range"));

        let max_end = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": 25, "end_line": u64::MAX }),
        );
        assert!(max_end.contains("(lines 25-30 of 30)"));
        assert!(max_end.contains("25 | line 25"));
        assert!(max_end.contains("30 | line 30"));

        // Negative or non-integer line parameters return a clean error; explicit null uses defaults
        let neg_end = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": 1, "end_line": -5 }),
        );
        assert!(neg_end.contains("Invalid line range"));

        let neg_start = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": -1 }),
        );
        assert!(neg_start.contains("Invalid line range"));

        let null_bounds = toolbox.execute(
            "read_file",
            &json!({ "path": "sample.txt", "start_line": null, "end_line": null }),
        );
        assert!(null_bounds.contains("(lines 1-30 of 30)"));

        // Missing path parameter and directory target
        let missing = toolbox.execute("read_file", &json!({}));
        assert!(missing.contains("Missing required parameter: path"));

        std::fs::create_dir(dir.path().join("subdir")).unwrap();
        let not_file = toolbox.execute("read_file", &json!({ "path": "subdir" }));
        assert!(not_file.contains("is not a regular file"));
    }

    #[test]
    fn read_file_detects_binary_files_and_redacts_secrets() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("bin.dat"), b"ELF\x00\x01\x02binary").unwrap();
        std::fs::write(
            dir.path().join("config.txt"),
            "\
AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig12345
gh=ghp_1234567890abcdefghij123456
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn
",
        )
        .unwrap();

        let toolbox = RepoToolbox::new(dir.path(), &[]);

        let bin_res = toolbox.execute("read_file", &json!({ "path": "bin.dat" }));
        assert!(bin_res.contains("binary file"));

        let cfg_res = toolbox.execute("read_file", &json!({ "path": "config.txt" }));
        assert!(cfg_res.contains("AWS_SECRET_ACCESS_KEY=[REDACTED_SECRET]"));
        assert!(cfg_res.contains("Authorization: Bearer [REDACTED_BEARER_TOKEN]"));
        assert!(cfg_res.contains("[REDACTED_GITHUB_TOKEN]"));
        assert!(cfg_res.contains("[REDACTED_PRIVATE_KEY]"));
        assert!(!cfg_res.contains("wJalrXUtnFEMI"));
        assert!(!cfg_res.contains("eyJhbGciOiJIUzI1NiJ9"));
        assert!(!cfg_res.contains("ghp_1234567890"));
        assert!(!cfg_res.contains("MIIEowIBAAKCAQEA"));
    }

    #[test]
    fn search_code_finds_matches_skips_secrets_and_binaries_and_redacts_output() {
        let dir = tempdir().unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        std::fs::write(
            dir.path().join("src/auth.rs"),
            "pub fn check() {}\nconst AWS_SECRET_ACCESS_KEY: &str = \"wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\";\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("README.md"),
            "Check Auth flow in src/auth.rs\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join(".env"),
            "CHECK_SECRET=supersecretvalue123\n",
        )
        .unwrap();
        std::fs::write(dir.path().join("blob.bin"), b"check\x00secret").unwrap();

        let toolbox = RepoToolbox::new(dir.path(), &[]);

        // Case-insensitive match across repo, skipping .env and binary files
        let res = toolbox.execute("search_code", &json!({ "query": "CHECK" }));
        assert!(res.contains("src/auth.rs:1: pub fn check() {}"));
        assert!(res.contains("README.md:1: Check Auth flow"));
        assert!(!res.contains(".env"));
        assert!(!res.contains("blob.bin"));

        // Scoped search in subdirectory redacts matched secret values
        let secret_res = toolbox.execute(
            "search_code",
            &json!({ "query": "aws_secret_access_key", "path": "src" }),
        );
        assert!(secret_res.contains("src/auth.rs:2:"));
        assert!(secret_res.contains("[REDACTED_SECRET]"));
        assert!(!secret_res.contains("wJalrXUtnFEMI"));

        // Empty, missing, no-match, and path traversal cases
        assert!(
            toolbox
                .execute("search_code", &json!({ "query": "   " }))
                .contains("must not be empty")
        );
        assert!(
            toolbox
                .execute("search_code", &json!({}))
                .contains("Missing required parameter: query")
        );
        assert!(
            toolbox
                .execute("search_code", &json!({ "query": "definitely_not_present" }))
                .contains("No matches found")
        );
        let escape = toolbox.execute("search_code", &json!({ "query": "root", "path": "../etc" }));
        assert!(escape.contains("Access denied") || escape.contains("Cannot access"));
    }

    #[test]
    fn list_files_lists_sorted_non_secret_files_and_respects_limits() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src/nested")).unwrap();
        std::fs::write(dir.path().join("src/b.rs"), "").unwrap();
        std::fs::write(dir.path().join("src/a.rs"), "").unwrap();
        std::fs::write(dir.path().join("src/nested/c.rs"), "").unwrap();
        std::fs::write(dir.path().join(".env"), "API_KEY=secret").unwrap();
        std::fs::write(dir.path().join("server.pem"), "key").unwrap();

        let toolbox = RepoToolbox::new(dir.path(), &[]);

        let all = toolbox.execute("list_files", &json!({}));
        let lines: Vec<&str> = all.lines().collect();
        assert_eq!(lines, vec!["src/a.rs", "src/b.rs", "src/nested/c.rs"]);

        let sub = toolbox.execute("list_files", &json!({ "path": "src/nested" }));
        assert_eq!(sub, "src/nested/c.rs");

        let limited = toolbox.execute("list_files", &json!({ "max_entries": 2 }));
        assert_eq!(limited.lines().count(), 2);

        let zero_limit = toolbox.execute("list_files", &json!({ "max_entries": 0 }));
        assert_eq!(zero_limit.lines().count(), 1);

        let escape = toolbox.execute("list_files", &json!({ "path": "../" }));
        assert!(escape.contains("Access denied") || escape.contains("Cannot access"));

        std::fs::create_dir(dir.path().join("empty")).unwrap();
        let empty = toolbox.execute("list_files", &json!({ "path": "empty" }));
        assert_eq!(empty, "No files found.");
    }

    #[test]
    fn get_issue_formats_existing_issues_and_handles_missing_cases() {
        let dir = tempdir().unwrap();
        let mut closed_issue = sample_issue(42);
        closed_issue.state = "closed".into();
        closed_issue.state_reason = Some("not_planned".into());
        closed_issue.labels.clear();
        closed_issue.body = "x".repeat(5_000);

        let issues = vec![sample_issue(7), closed_issue];
        let toolbox = RepoToolbox::new(dir.path(), &issues);

        let open_res = toolbox.execute("get_issue", &json!({ "number": 7 }));
        assert!(open_res.contains("Issue #7: Sample issue #7"));
        assert!(open_res.contains("State: open\n"));
        assert!(open_res.contains("Labels: bug, security"));
        assert!(open_res.contains("Detailed issue description."));

        let closed_res = toolbox.execute("get_issue", &json!({ "number": 42 }));
        assert!(closed_res.contains("Issue #42: Sample issue #42"));
        assert!(closed_res.contains("State: closed (not_planned)"));
        assert!(closed_res.contains("Labels: none"));
        assert!(closed_res.contains("[truncated]"));

        let missing_num = toolbox.execute("get_issue", &json!({ "number": 999 }));
        assert!(missing_num.contains("Issue #999 was not found"));

        let missing_param = toolbox.execute("get_issue", &json!({}));
        assert!(missing_param.contains("Missing required parameter: number"));

        let unknown_tool = toolbox.execute("drop_table", &json!({}));
        assert_eq!(unknown_tool, "Unknown tool: drop_table");
    }
}
