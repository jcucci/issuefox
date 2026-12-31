use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use ignore::WalkBuilder;
use regex::Regex;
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

        let raw = String::from_utf8_lossy(&bytes);
        let pem_redacted = redact_pem_private_keys_preserving_lines(&raw, REDACTED_PRIVATE_KEY);
        let lines: Vec<&str> = pem_redacted.lines().collect();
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
            let clean = redact_secrets(line);
            out.push_str(&format!("{:>4} | {clean}\n", start.saturating_add(idx)));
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
            if !contains_ascii_case_insensitive(&text, &needle) {
                continue;
            }
            let rel = p
                .strip_prefix(&self.repo_root)
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| p.to_string_lossy().into_owned());

            if collect_file_matches(&rel, &text, &needle, &mut matches) {
                return matches.join("\n");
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

const REDACTED_PRIVATE_KEY: &str = "[REDACTED_PRIVATE_KEY]";

fn collect_file_matches(rel: &str, text: &str, needle: &str, matches: &mut Vec<String>) -> bool {
    // Strip multi-line PEM spans to empty for matching so queries like "key" or "private" never
    // match synthetic `[REDACTED_PRIVATE_KEY]` placeholder text on PEM body lines.
    let pem_stripped = redact_pem_private_keys_preserving_lines(text, "");
    let pem_redacted = redact_pem_private_keys_preserving_lines(text, REDACTED_PRIVATE_KEY);
    for (idx, (match_line, display_line)) in pem_stripped
        .split('\n')
        .zip(pem_redacted.lines())
        .enumerate()
    {
        let match_line = match_line.strip_suffix('\r').unwrap_or(match_line);
        if !contains_ascii_case_insensitive(match_line, needle) {
            continue;
        }
        let clean = redact_secrets(display_line.trim());
        if !contains_ascii_case_insensitive(&clean, needle) {
            continue;
        }
        matches.push(format!("{rel}:{}: {}", idx + 1, truncate_str(&clean, 160)));
        if matches.len() >= 30 {
            return true;
        }
    }
    false
}

fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() {
        return true;
    }
    if n.len() > h.len() {
        return false;
    }
    let first = n[0];
    let first_upper = first.to_ascii_uppercase();
    let last_start = h.len() - n.len();
    let mut i = 0;
    while i <= last_start {
        let b = h[i];
        if (b == first || b == first_upper)
            && h[i + 1..i + n.len()]
                .iter()
                .zip(&n[1..])
                .all(|(&hb, &nb)| hb.to_ascii_lowercase() == nb)
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Redacts multi-line PEM private key blocks while preserving exact physical line count and
/// line endings. Single-line inline/escaped PEM blocks are left for per-line `redact_secrets`.
fn redact_pem_private_keys_preserving_lines<'a>(input: &'a str, placeholder: &str) -> Cow<'a, str> {
    if !input.contains("-----BEGIN ") {
        return Cow::Borrowed(input);
    }

    static PEM_BEGIN_RE: OnceLock<Regex> = OnceLock::new();
    let begin_re =
        PEM_BEGIN_RE.get_or_init(|| Regex::new(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----").unwrap());

    let mut search_from = 0;
    let mut copied_up_to = 0;
    let mut out: Option<String> = None;

    while let Some(m) = begin_re.find_at(input, search_from) {
        let Some((block_end, allow_diff_prefix)) =
            find_multiline_pem_end(input, m.start(), m.end())
        else {
            search_from = m.end();
            continue;
        };

        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
        buf.push_str(&input[copied_up_to..m.start()]);
        push_line_preserving_pem_placeholder(
            buf,
            &input[m.start()..block_end],
            allow_diff_prefix,
            placeholder,
        );
        copied_up_to = block_end;
        search_from = block_end;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[copied_up_to..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(input),
    }
}

fn push_line_preserving_pem_placeholder(
    buf: &mut String,
    span: &str,
    allow_diff_prefix: bool,
    placeholder: &str,
) {
    let mut is_first = true;
    for segment in span.split_inclusive('\n') {
        let (content, line_ending) = split_line_ending(segment);
        if is_first {
            buf.push_str(placeholder);
            is_first = false;
        } else {
            let prefix_len = preserved_pem_line_prefix_len(content, allow_diff_prefix);
            buf.push_str(&content[..prefix_len]);
            if !content[prefix_len..]
                .trim_end_matches([' ', '\t'])
                .is_empty()
            {
                buf.push_str(placeholder);
            }
        }
        buf.push_str(line_ending);
    }
}

fn split_line_ending(segment: &str) -> (&str, &str) {
    if let Some(body) = segment.strip_suffix("\r\n") {
        (body, "\r\n")
    } else if let Some(body) = segment.strip_suffix('\n') {
        (body, "\n")
    } else {
        (segment, "")
    }
}

fn find_multiline_pem_end(
    input: &str,
    begin_start: usize,
    begin_end: usize,
) -> Option<(usize, bool)> {
    static PEM_END_RE: OnceLock<Regex> = OnceLock::new();
    let pem_end_re =
        PEM_END_RE.get_or_init(|| Regex::new(r"^-----END [A-Z0-9 ]*PRIVATE KEY-----").unwrap());

    let rest = &input[begin_end..];
    let (same_line_tail, next_line_rel) = match rest.find('\n') {
        Some(nl) => (
            rest[..nl].strip_suffix('\r').unwrap_or(&rest[..nl]),
            Some(nl + 1),
        ),
        None => (rest, None),
    };

    // Single-line inline or `\n`-escaped PEM blocks never cross physical lines; leave them to
    // per-line `redact_secrets`.
    if !same_line_tail.trim_matches([' ', '\t']).is_empty() {
        return None;
    }

    let line_start = input[..begin_start]
        .rfind('\n')
        .map(|idx| idx + 1)
        .unwrap_or(0);
    let line_prefix = &input[line_start..begin_start];
    let allow_diff_prefix = line_prefix.starts_with(['+', '-'])
        || (line_prefix.starts_with(' ') && is_in_unified_diff_hunk(input, line_start));

    let Some(next_rel) = next_line_rel else {
        return Some((begin_end, allow_diff_prefix));
    };

    let block_end = scan_multiline_pem_body(
        input,
        begin_end + next_rel,
        begin_end,
        allow_diff_prefix,
        pem_end_re,
    );
    Some((block_end, allow_diff_prefix))
}

fn scan_multiline_pem_body(
    input: &str,
    mut pos: usize,
    mut block_end: usize,
    allow_diff_prefix: bool,
    pem_end_re: &Regex,
) -> usize {
    let mut seen_body = false;

    while pos < input.len() {
        let (raw_line, line_content_end, next_pos) = split_next_line(input, pos);
        let body_start_in_raw = preserved_pem_line_prefix_len(raw_line, allow_diff_prefix);
        let trimmed_start = &raw_line[body_start_in_raw..];

        if let Some(end_match) = pem_end_re.find(trimmed_start) {
            return pos + body_start_in_raw + end_match.end();
        }

        let trimmed = trimmed_start.trim_end_matches([' ', '\t']);
        if trimmed.is_empty() {
            // Defer advancing block_end so trailing blank lines are never swallowed.
            pos = next_pos;
            continue;
        }
        if !seen_body && is_pem_metadata_header(trimmed) {
            block_end = line_content_end;
            pos = next_pos;
            continue;
        }
        if is_pem_base64_line(trimmed) {
            seen_body = true;
            block_end = line_content_end;
            pos = next_pos;
            continue;
        }
        break;
    }

    block_end
}

fn split_next_line(input: &str, pos: usize) -> (&str, usize, usize) {
    let rem = &input[pos..];
    match rem.find('\n') {
        Some(nl) => {
            let content_len = if nl > 0 && rem.as_bytes()[nl - 1] == b'\r' {
                nl - 1
            } else {
                nl
            };
            (&rem[..content_len], pos + content_len, pos + nl + 1)
        }
        None => (rem, input.len(), input.len()),
    }
}

fn preserved_pem_line_prefix_len(raw_line: &str, allow_diff_prefix: bool) -> usize {
    let after_diff = strip_optional_diff_prefix_len(raw_line, allow_diff_prefix);
    let rest = &raw_line[after_diff..];
    let leading_ws = rest.len() - rest.trim_start_matches([' ', '\t']).len();
    after_diff + leading_ws
}

fn strip_optional_diff_prefix_len(raw_line: &str, allow_diff_prefix: bool) -> usize {
    if !allow_diff_prefix {
        return 0;
    }
    let is_diff_minus = raw_line.starts_with('-')
        && (!raw_line.starts_with("-----END ") || raw_line.starts_with("------END "));
    usize::from(raw_line.starts_with(['+', ' ']) || is_diff_minus)
}

fn is_in_unified_diff_hunk(input: &str, line_start: usize) -> bool {
    if line_start == 0 {
        return false;
    }
    let before = input[..line_start].trim_end_matches('\n');
    for raw in before.rsplit('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if line.starts_with("@@ ") {
            return true;
        }
        if line.is_empty()
            || line.starts_with([' ', '+', '-'])
            || line.starts_with("\\ No newline at end of file")
        {
            continue;
        }
        return false;
    }
    false
}

fn is_pem_metadata_header(line: &str) -> bool {
    let Some((name, _value)) = line.split_once(':') else {
        return false;
    };
    const HEADERS: &[&str] = &[
        "Proc-Type",
        "DEK-Info",
        "Content-Domain",
        "Key-Info",
        "MIC-Info",
        "Originator-Certificate",
        "Originator-ID-Asymmetric",
        "Originator-ID-Symmetric",
        "Issuer-Certificate",
        "Recipient-ID-Asymmetric",
        "Recipient-ID-Symmetric",
    ];
    HEADERS.iter().any(|h| name.eq_ignore_ascii_case(h))
}

fn is_pem_base64_line(line: &str) -> bool {
    if line.is_empty() {
        return false;
    }
    let bytes = line.as_bytes();
    let mut pad = 0usize;
    while pad < 2 && pad < bytes.len() && bytes[bytes.len() - 1 - pad] == b'=' {
        pad += 1;
    }
    let core = &bytes[..bytes.len() - pad];
    !core.is_empty()
        && core
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
        && core.iter().any(|b| b.is_ascii_alphanumeric())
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

    fn write_pem_and_secrets_fixture(dir: &Path) {
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("src/fixtures.rs"),
            "\
pub fn before_key() {}
const RSA_KEY: &str = \"-----BEGIN RSA PRIVATE KEY-----
Proc-Type: 4,ENCRYPTED
DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF

MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7M
bPxRfiCYEXAMPLEKEYDATA1234567890abcdef==
-----END RSA PRIVATE KEY-----\";
pub fn between_keys() {}
const UNTERMINATED: &str = \"\\
-----BEGIN EC PRIVATE KEY-----
MHcCAQEEIPsecretBase64LineOne
\";
const ESCAPED: &str = \"-----BEGIN RSA PRIVATE KEY-----\\nEscapedPemBodyChunk12345==\\n-----END RSA PRIVATE KEY-----\";
const AWS_SECRET_ACCESS_KEY: &str = \"wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\";
const GH_TOKEN: &str = \"ghp_1234567890abcdefghij123456\";
const AUTH: &str = \"Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig12345\";
pub fn after_all_secrets() {}
",
        )
        .unwrap();
    }

    #[test]
    fn search_code_redacts_multiline_pem_and_tokens_before_matching_and_preserves_line_numbers() {
        let dir = tempdir().unwrap();
        write_pem_and_secrets_fixture(dir.path());
        let toolbox = RepoToolbox::new(dir.path(), &[]);

        // Multi-line PEM base64 body lines, metadata headers, and markers must neither match nor leak.
        for secret_query in [
            "MIIEowIBAAKCAQEA",
            "bPxRfiCYEXAMPLEKEYDATA",
            "Proc-Type",
            "DEK-Info",
            "BEGIN RSA PRIVATE KEY",
            "END RSA PRIVATE KEY",
            "MHcCAQEEIPsecretBase64LineOne",
            "EscapedPemBodyChunk12345",
            "wJalrXUtnFEMI",
            "ghp_1234567890",
            "eyJhbGciOiJIUzI1NiJ9",
        ] {
            let res = toolbox.execute("search_code", &json!({ "query": secret_query }));
            assert!(
                res.contains("No matches found"),
                "expected no match for secret query '{secret_query}', got: {res}"
            );
            assert!(!res.contains(secret_query) || res.starts_with("No matches found"));
        }

        // Non-secret code before, between, and after multi-line PEM blocks preserves exact 1-based line numbers.
        assert_eq!(
            toolbox.execute("search_code", &json!({ "query": "before_key" })),
            "src/fixtures.rs:1: pub fn before_key() {}"
        );
        assert_eq!(
            toolbox.execute("search_code", &json!({ "query": "between_keys" })),
            "src/fixtures.rs:9: pub fn between_keys() {}"
        );
        assert_eq!(
            toolbox.execute("search_code", &json!({ "query": "after_all_secrets" })),
            "src/fixtures.rs:18: pub fn after_all_secrets() {}"
        );

        // Matching non-secret identifier on a line with a secret still returns redacted output at exact line number.
        let aws_hit = toolbox.execute("search_code", &json!({ "query": "AWS_SECRET_ACCESS_KEY" }));
        assert_eq!(
            aws_hit,
            "src/fixtures.rs:15: const AWS_SECRET_ACCESS_KEY: &str = \"[REDACTED_SECRET]\";"
        );
        assert!(!aws_hit.contains("wJalrXUtnFEMI"));
    }

    #[test]
    fn search_code_avoids_matching_placeholder_words_on_redacted_pem_body_lines() {
        let dir = tempdir().unwrap();
        write_pem_and_secrets_fixture(dir.path());
        let toolbox = RepoToolbox::new(dir.path(), &[]);

        // Searching for a word present inside `[REDACTED_PRIVATE_KEY]` must not match redacted PEM body lines
        // (including base64 body line 7 containing `EXAMPLEKEYDATA`), while still matching real code lines.
        let key_hits = toolbox.execute("search_code", &json!({ "query": "key" }));
        assert!(key_hits.contains("src/fixtures.rs:1: pub fn before_key() {}"));
        assert!(
            key_hits.contains("src/fixtures.rs:2: const RSA_KEY: &str = \"[REDACTED_PRIVATE_KEY]")
        );
        assert!(key_hits.contains("src/fixtures.rs:9: pub fn between_keys() {}"));
        assert!(key_hits.contains("src/fixtures.rs:15: const AWS_SECRET_ACCESS_KEY:"));
        for pem_body_line in [3, 4, 6, 7, 8, 11, 12] {
            assert!(
                !key_hits.contains(&format!("src/fixtures.rs:{pem_body_line}:")),
                "query 'key' must not match PEM line {pem_body_line}, got:\n{key_hits}"
            );
        }

        // Matching non-secret suffix after an END footer still redacts the footer on that line.
        let end_suffix = toolbox.execute("search_code", &json!({ "query": "\";" }));
        assert!(end_suffix.contains("src/fixtures.rs:8: [REDACTED_PRIVATE_KEY]\";"));
        assert!(!end_suffix.contains("END RSA PRIVATE KEY"));
    }

    #[test]
    fn read_file_preserves_line_numbers_across_multiline_pem_blocks() {
        let dir = tempdir().unwrap();
        std::fs::write(
            dir.path().join("pem_lines.rs"),
            concat!(
                "pub fn line_one() {}\r\n",
                "const KEY_ONE: &str = \"-----BEGIN RSA PRIVATE KEY-----\r\n",
                "Proc-Type: 4,ENCRYPTED\r\n",
                "DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF\r\n",
                "\r\n",
                "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\r\n",
                "AQ==\r\n",
                "-----END RSA PRIVATE KEY-----\";\r\n",
                "pub fn line_nine() {}\r\n",
                "-----BEGIN EC PRIVATE KEY-----\r\n",
                "MHcCAQEEIPsecretBase64LineOne\r\n",
                "-----END EC PRIVATE KEY-----\r\n",
                "pub fn line_thirteen() {}\r\n",
            ),
        )
        .unwrap();

        let toolbox = RepoToolbox::new(dir.path(), &[]);

        let full = toolbox.execute("read_file", &json!({ "path": "pem_lines.rs" }));
        assert!(full.contains("File: pem_lines.rs (lines 1-13 of 13)"));
        assert!(full.contains("   1 | pub fn line_one() {}"));
        assert!(full.contains("   2 | const KEY_ONE: &str = \"[REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("   3 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("   4 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("   5 | \n"));
        assert!(full.contains("   6 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("   7 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("   8 | [REDACTED_PRIVATE_KEY]\";"));
        assert!(full.contains("   9 | pub fn line_nine() {}"));
        assert!(full.contains("  10 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("  11 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("  12 | [REDACTED_PRIVATE_KEY]"));
        assert!(full.contains("  13 | pub fn line_thirteen() {}"));
        for leaked in [
            "Proc-Type",
            "DEK-Info",
            "MIIEowIBAAKCAQEA",
            "MHcCAQEEIPsecretBase64LineOne",
            "BEGIN RSA PRIVATE KEY",
            "END EC PRIVATE KEY",
        ] {
            assert!(!full.contains(leaked), "unexpectedly leaked '{leaked}'");
        }

        // Slicing into the middle of a multi-line PEM block still redacts and keeps exact line numbers.
        let slice = toolbox.execute(
            "read_file",
            &json!({ "path": "pem_lines.rs", "start_line": 6, "end_line": 9 }),
        );
        assert!(slice.contains("File: pem_lines.rs (lines 6-9 of 13)"));
        assert!(slice.contains("   6 | [REDACTED_PRIVATE_KEY]"));
        assert!(slice.contains("   9 | pub fn line_nine() {}"));
        assert!(!slice.contains("MIIEowIBAAKCAQEA"));

        // Unterminated PEM block at EOF without trailing newline preserves total line count.
        std::fs::write(
            dir.path().join("eof_pem.txt"),
            "header = 1\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn",
        )
        .unwrap();
        let eof_res = toolbox.execute("read_file", &json!({ "path": "eof_pem.txt" }));
        assert!(eof_res.contains("File: eof_pem.txt (lines 1-3 of 3)"));
        assert!(eof_res.contains("   1 | header = 1"));
        assert!(eof_res.contains("   2 | [REDACTED_PRIVATE_KEY]"));
        assert!(eof_res.contains("   3 | [REDACTED_PRIVATE_KEY]"));
        assert!(!eof_res.contains("MIIEowIBAAKCAQEA"));
    }
}
