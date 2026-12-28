use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use anyhow::{Context, Result};
use globset::{Glob, GlobSet, GlobSetBuilder};
use ignore::WalkBuilder;
use regex::Regex;
use serde::Serialize;

#[derive(Debug, Clone)]
pub enum ScopeSelection {
    Auto,
    Range(String),
    Diff,
    Staged,
    Paths(Vec<String>),
    RepoChurn,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileSnapshot {
    pub path: String,
    pub content: String,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CodeScope {
    pub label: String,
    pub head_sha: String,
    pub commit_log: Vec<String>,
    pub changed_files: Vec<String>,
    pub diff_text: String,
    pub file_snapshots: Vec<FileSnapshot>,
    pub context_files: Vec<FileSnapshot>,
}

const TRUNCATION_SUFFIX: &str = "\n... [truncated]";

impl CodeScope {
    /// Trims an already-collected scope so its context docs, diff, and file snapshots
    /// fit within `max_context_chars`, matching `collect_scope`'s 20% docs / 80% code split.
    pub fn clamp_to_budget(&mut self, max_context_chars: usize) {
        let docs_budget = (max_context_chars / 5).min(24_000);
        let code_budget = max_context_chars.saturating_sub(docs_budget);

        clamp_snapshots(&mut self.context_files, docs_budget, 8_000, 500);

        let mut remaining_code = code_budget;
        if !self.diff_text.is_empty() {
            if self.diff_text.len() > remaining_code {
                self.diff_text = retruncate_str(&self.diff_text, remaining_code);
            }
            remaining_code = remaining_code.saturating_sub(self.diff_text.len());
        }
        clamp_snapshots(&mut self.file_snapshots, remaining_code, 12_000, 400);
    }
}

fn clamp_snapshots(
    snapshots: &mut Vec<FileSnapshot>,
    budget: usize,
    per_file_cap: usize,
    min_remaining: usize,
) {
    let mut remaining = budget;
    let mut kept = Vec::with_capacity(snapshots.len());
    for mut snap in std::mem::take(snapshots) {
        if remaining < min_remaining {
            break;
        }
        let limit = remaining.min(per_file_cap);
        if snap.content.len() > limit {
            snap.content = retruncate_str(&snap.content, limit);
            snap.truncated = true;
        }
        remaining = remaining.saturating_sub(snap.content.len());
        kept.push(snap);
    }
    *snapshots = kept;
}

fn retruncate_str(s: &str, max_bytes: usize) -> String {
    if let Some(base) = s.strip_suffix(TRUNCATION_SUFFIX) {
        let mut end = max_bytes.min(base.len());
        while end > 0 && !base.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}{TRUNCATION_SUFFIX}", &base[..end])
    } else {
        truncate_str(s, max_bytes)
    }
}

pub fn repo_root(cwd: &Path) -> Result<PathBuf> {
    let out = run_git(cwd, &["rev-parse", "--show-toplevel"])?;
    Ok(PathBuf::from(out.trim()))
}

pub fn head_sha(root: &Path) -> String {
    run_git(root, &["rev-parse", "--short", "HEAD"])
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "HEAD".to_string())
}

pub fn detect_github_repo(root: &Path) -> Option<String> {
    let url = run_git(root, &["remote", "get-url", "origin"]).ok()?;
    parse_github_remote(url.trim())
}

pub fn parse_github_remote(url: &str) -> Option<String> {
    let cleaned = url.trim().trim_end_matches('/').trim_end_matches(".git");

    let path_part = if let Some(rest) = cleaned.strip_prefix("git@github.com:") {
        rest
    } else if let Some(rest) = cleaned.strip_prefix("https://github.com/") {
        rest
    } else if let Some(rest) = cleaned.strip_prefix("http://github.com/") {
        rest
    } else if let Some(rest) = cleaned.strip_prefix("ssh://git@github.com/") {
        rest
    } else {
        let idx = cleaned.find("github.com/")?;
        &cleaned[idx + "github.com/".len()..]
    };

    let mut parts = path_part.split('/');
    let owner = parts.next()?.trim();
    let repo = parts.next()?.trim();
    if owner.is_empty() || repo.is_empty() || parts.next().is_some() {
        return None;
    }

    Some(format!("{owner}/{repo}"))
}

pub fn detect_gitlab_project(root: &Path, api_base_url: Option<&str>) -> Option<String> {
    let url = run_git(root, &["remote", "get-url", "origin"]).ok()?;
    let (expected_host, path_prefix) = api_base_url
        .and_then(extract_gitlab_url_base)
        .map(|(h, p)| (Some(h), p))
        .unwrap_or((None, None));
    parse_gitlab_remote_with_prefix(url.trim(), expected_host.as_deref(), path_prefix.as_deref())
}

fn extract_gitlab_url_base(url: &str) -> Option<(String, Option<String>)> {
    let trimmed = url.trim().trim_end_matches('/');
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))?;
    let (authority, path) = match after_scheme.split_once('/') {
        Some((auth, p)) => (auth, p),
        None => (after_scheme, ""),
    };
    let host_port = authority.rsplit('@').next()?;
    let host = host_port.split(':').next()?.trim();
    if host.is_empty() {
        return None;
    }

    let stripped = path
        .trim_matches('/')
        .strip_suffix("/api/v4")
        .or_else(|| {
            if path.trim_matches('/') == "api/v4" {
                Some("")
            } else {
                None
            }
        })
        .unwrap_or(path.trim_matches('/'))
        .trim_matches('/');

    let prefix = if stripped.is_empty() {
        None
    } else {
        Some(stripped.to_string())
    };
    Some((host.to_ascii_lowercase(), prefix))
}

pub fn parse_gitlab_remote(url: &str, expected_host: Option<&str>) -> Option<String> {
    parse_gitlab_remote_with_prefix(url, expected_host, None)
}

fn parse_gitlab_remote_with_prefix(
    url: &str,
    expected_host: Option<&str>,
    path_prefix: Option<&str>,
) -> Option<String> {
    let cleaned = url.trim().trim_end_matches('/').trim_end_matches(".git");
    let target_host = expected_host
        .map(str::trim)
        .filter(|h| !h.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "gitlab.com".to_string());

    let (host, path_part, is_http) = if let Some(rest) = cleaned.strip_prefix("ssh://") {
        let (authority, path) = rest.split_once('/')?;
        let host_port = authority.rsplit('@').next()?;
        let host = host_port.split(':').next()?;
        (host, path, false)
    } else if let Some(rest) = cleaned
        .strip_prefix("https://")
        .or_else(|| cleaned.strip_prefix("http://"))
    {
        let (authority, path) = rest.split_once('/')?;
        let host_port = authority.rsplit('@').next()?;
        let host = host_port.split(':').next()?;
        (host, path, true)
    } else if let Some((left, path)) = cleaned.split_once(':') {
        // SCP-like SSH syntax: git@gitlab.com:group/subgroup/project
        let host = left.rsplit('@').next()?;
        if host.contains('/') {
            return None;
        }
        (host, path, false)
    } else {
        return None;
    };

    if !host.eq_ignore_ascii_case(&target_host) {
        return None;
    }

    let mut path_trimmed = path_part.trim_start_matches('/');
    if is_http
        && let Some(prefix) = path_prefix
            .map(|p| p.trim_matches('/'))
            .filter(|p| !p.is_empty())
        && let Some(rest) = path_trimmed
            .strip_prefix(prefix)
            .and_then(|r| r.strip_prefix('/'))
    {
        path_trimmed = rest;
    }

    let segments: Vec<&str> = path_trimmed.split('/').map(str::trim).collect();
    if segments.len() < 2 || segments.iter().any(|s| s.is_empty()) {
        return None;
    }

    Some(segments.join("/"))
}

pub fn detect_default_base_ref(root: &Path) -> Option<String> {
    if let Ok(sym) = run_git(
        root,
        &["symbolic-ref", "--short", "refs/remotes/origin/HEAD"],
    ) {
        let trimmed = sym.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    for candidate in ["main", "master", "develop"] {
        if run_git(root, &["rev-parse", "--verify", "--quiet", candidate]).is_ok() {
            return Some(candidate.to_string());
        }
    }
    None
}

pub fn collect_scope(
    root: &Path,
    selection: ScopeSelection,
    ignore_patterns: &[String],
    context_file_names: &[String],
    max_context_chars: usize,
) -> Result<CodeScope> {
    let ignore_set = build_globset(ignore_patterns)?;
    let head = head_sha(root);

    let resolved = match selection {
        ScopeSelection::Auto => resolve_auto_scope(root),
        other => other,
    };

    // Reserve up to 20% of budget for repo context docs and 80% for code/diff
    let docs_budget = (max_context_chars / 5).min(24_000);
    let code_budget = max_context_chars.saturating_sub(docs_budget);

    let context_files = collect_context_files(root, context_file_names, docs_budget);

    match resolved {
        ScopeSelection::Range(range) => {
            collect_range_scope(root, &range, &head, &ignore_set, context_files, code_budget)
        }
        ScopeSelection::Diff => {
            collect_diff_scope(root, false, &head, &ignore_set, context_files, code_budget)
        }
        ScopeSelection::Staged => {
            collect_diff_scope(root, true, &head, &ignore_set, context_files, code_budget)
        }
        ScopeSelection::Paths(paths) => {
            collect_paths_scope(root, &paths, &head, &ignore_set, context_files, code_budget)
        }
        ScopeSelection::RepoChurn | ScopeSelection::Auto => {
            collect_repo_churn_scope(root, &head, &ignore_set, context_files, code_budget)
        }
    }
}

fn resolve_auto_scope(root: &Path) -> ScopeSelection {
    if let Ok(status) = run_git(root, &["status", "--porcelain"])
        && !status.trim().is_empty()
    {
        return ScopeSelection::Diff;
    }

    if let Some(base) = detect_default_base_ref(root)
        && let Ok(count) = run_git(root, &["rev-list", "--count", &format!("{base}..HEAD")])
        && count.trim().parse::<usize>().unwrap_or(0) > 0
    {
        return ScopeSelection::Range(format!("{base}..HEAD"));
    }

    ScopeSelection::RepoChurn
}

fn collect_range_scope(
    root: &Path,
    range: &str,
    head: &str,
    ignore_set: &GlobSet,
    context_files: Vec<FileSnapshot>,
    budget: usize,
) -> Result<CodeScope> {
    let commit_log = run_git(root, &["log", "--oneline", "-n", "50", range])
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(String::from)
        .collect::<Vec<_>>();

    let raw_files = run_git(root, &["diff", "--name-only", range])
        .with_context(|| format!("Failed to inspect git range '{range}'"))?;

    let changed_files = filter_paths(raw_files.lines(), ignore_set);
    let diff_raw = if changed_files.is_empty() {
        String::new()
    } else {
        let mut args = vec!["diff", "--unified=3", range, "--"];
        for f in &changed_files {
            args.push(f.as_str());
        }
        run_git(root, &args).unwrap_or_default()
    };

    let diff_text = truncate_str(&redact_secrets(&diff_raw), budget);

    Ok(CodeScope {
        label: format!("commit range `{range}`"),
        head_sha: head.to_string(),
        commit_log,
        changed_files,
        diff_text,
        file_snapshots: Vec::new(),
        context_files,
    })
}

fn collect_diff_scope(
    root: &Path,
    staged_only: bool,
    head: &str,
    ignore_set: &GlobSet,
    context_files: Vec<FileSnapshot>,
    budget: usize,
) -> Result<CodeScope> {
    let mut name_args = vec!["diff", "--name-only"];
    if staged_only {
        name_args.push("--cached");
    } else if run_git(root, &["rev-parse", "--verify", "--quiet", "HEAD"]).is_ok() {
        name_args.push("HEAD");
    }

    let raw_files = run_git(root, &name_args).unwrap_or_default();
    let mut changed_files = filter_paths(raw_files.lines(), ignore_set);

    // Include untracked non-ignored files for full working tree --diff
    let mut untracked_snapshots = Vec::new();
    if !staged_only
        && let Ok(untracked) = run_git(root, &["ls-files", "--others", "--exclude-standard"])
    {
        for rel in filter_paths(untracked.lines(), ignore_set) {
            if !changed_files.contains(&rel) {
                changed_files.push(rel.clone());
            }
            if let Some(snap) = read_safe_snapshot(root, &rel, 6_000) {
                untracked_snapshots.push(snap);
            }
        }
    }

    let diff_raw = if changed_files.is_empty() {
        String::new()
    } else {
        let mut args = vec!["diff", "--unified=3"];
        if staged_only {
            args.push("--cached");
        } else if run_git(root, &["rev-parse", "--verify", "--quiet", "HEAD"]).is_ok() {
            args.push("HEAD");
        }
        args.push("--");
        for f in &changed_files {
            args.push(f.as_str());
        }
        run_git(root, &args).unwrap_or_default()
    };

    let diff_text = truncate_str(&redact_secrets(&diff_raw), budget);

    Ok(CodeScope {
        label: if staged_only {
            "staged diff".to_string()
        } else {
            "working tree diff".to_string()
        },
        head_sha: head.to_string(),
        commit_log: Vec::new(),
        changed_files,
        diff_text,
        file_snapshots: untracked_snapshots,
        context_files,
    })
}

fn collect_paths_scope(
    root: &Path,
    paths: &[String],
    head: &str,
    ignore_set: &GlobSet,
    context_files: Vec<FileSnapshot>,
    budget: usize,
) -> Result<CodeScope> {
    let mut candidate_files = Vec::new();
    for p in paths {
        let full = root.join(p);
        if full.is_file() {
            if let Ok(rel) = full.strip_prefix(root) {
                let rel_s = rel.to_string_lossy().replace('\\', "/");
                if !is_excluded(&rel_s, ignore_set) {
                    candidate_files.push(rel_s);
                }
            }
        } else if full.is_dir() {
            for entry in WalkBuilder::new(&full).hidden(true).build().flatten() {
                if entry.file_type().map(|t| t.is_file()).unwrap_or(false)
                    && let Ok(rel) = entry.path().strip_prefix(root)
                {
                    let rel_s = rel.to_string_lossy().replace('\\', "/");
                    if !is_excluded(&rel_s, ignore_set) {
                        candidate_files.push(rel_s);
                    }
                }
            }
        }
    }
    candidate_files.sort();
    candidate_files.dedup();

    let snapshots = collect_snapshots_within_budget(root, &candidate_files, budget);

    Ok(CodeScope {
        label: format!("paths `{}`", paths.join(", ")),
        head_sha: head.to_string(),
        commit_log: Vec::new(),
        changed_files: candidate_files,
        diff_text: String::new(),
        file_snapshots: snapshots,
        context_files,
    })
}

fn collect_repo_churn_scope(
    root: &Path,
    head: &str,
    ignore_set: &GlobSet,
    context_files: Vec<FileSnapshot>,
    budget: usize,
) -> Result<CodeScope> {
    // Rank files by commit touch count in the last 100 commits
    let mut churn: HashMap<String, usize> = HashMap::new();
    if let Ok(log_out) = run_git(
        root,
        &["log", "-n", "100", "--name-only", "--pretty=format:"],
    ) {
        for line in log_out.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty()
                && !is_excluded(trimmed, ignore_set)
                && root.join(trimmed).is_file()
            {
                *churn.entry(trimmed.to_string()).or_insert(0) += 1;
            }
        }
    }

    let mut ranked: Vec<(String, usize)> = churn.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut selected_files: Vec<String> = ranked.into_iter().map(|(p, _)| p).collect();

    // Fall back to walking tracked/non-ignored files if git history is empty
    if selected_files.is_empty() {
        for entry in WalkBuilder::new(root).hidden(true).build().flatten() {
            if entry.file_type().map(|t| t.is_file()).unwrap_or(false)
                && let Ok(rel) = entry.path().strip_prefix(root)
            {
                let rel_s = rel.to_string_lossy().replace('\\', "/");
                if !is_excluded(&rel_s, ignore_set) {
                    selected_files.push(rel_s);
                }
            }
        }
        selected_files.sort();
    }

    selected_files.truncate(40);
    let snapshots = collect_snapshots_within_budget(root, &selected_files, budget);

    Ok(CodeScope {
        label: "repository churn sweep".to_string(),
        head_sha: head.to_string(),
        commit_log: Vec::new(),
        changed_files: selected_files,
        diff_text: String::new(),
        file_snapshots: snapshots,
        context_files,
    })
}

fn collect_context_files(root: &Path, names: &[String], budget: usize) -> Vec<FileSnapshot> {
    let mut out = Vec::new();
    let mut remaining = budget;
    for name in names {
        if remaining < 500 {
            break;
        }
        if let Some(snap) = read_safe_snapshot(root, name, remaining.min(8_000)) {
            remaining = remaining.saturating_sub(snap.content.len());
            out.push(snap);
        }
    }
    out
}

fn collect_snapshots_within_budget(
    root: &Path,
    files: &[String],
    budget: usize,
) -> Vec<FileSnapshot> {
    let mut snapshots = Vec::new();
    let mut remaining = budget;
    for rel in files {
        if remaining < 400 {
            break;
        }
        let per_file = remaining.min(12_000);
        if let Some(snap) = read_safe_snapshot(root, rel, per_file) {
            remaining = remaining.saturating_sub(snap.content.len());
            snapshots.push(snap);
        }
    }
    snapshots
}

pub fn read_safe_snapshot(root: &Path, rel_path: &str, max_chars: usize) -> Option<FileSnapshot> {
    let path = root.join(rel_path);
    if !path.is_file() || is_secret_path(&path) {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    // Skip binary files
    if bytes.iter().take(1024).any(|&b| b == 0) {
        return None;
    }
    let raw = String::from_utf8_lossy(&bytes);
    let redacted = redact_secrets(&raw);
    let truncated = redacted.len() > max_chars;
    let content = truncate_str(&redacted, max_chars);
    Some(FileSnapshot {
        path: rel_path.to_string(),
        content,
        truncated,
    })
}

pub fn is_secret_path(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    name == ".env"
        || name.starts_with(".env.")
        || name == ".netrc"
        || name == "id_rsa"
        || name == "id_ed25519"
        || name == "credentials.json"
        || name.contains("secret") && ext == "json"
        || matches!(ext.as_str(), "pem" | "key" | "p12" | "pfx" | "jks")
}

fn find_pem_marker(line: &str, begin: bool) -> Option<(usize, usize)> {
    let marker = if begin { "-----BEGIN " } else { "-----END " };
    let start = line.find(marker)?;
    let label_start = start + marker.len();
    let tail = &line[label_start..];
    let label_end = tail.find("PRIVATE KEY-----")?;
    let label = &tail[..label_end];
    if !label
        .chars()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == ' ')
    {
        return None;
    }
    Some((start, label_start + label_end + "PRIVATE KEY-----".len()))
}

fn split_line(line: &str) -> (&str, &str) {
    let body = line.strip_suffix('\n').unwrap_or(line);
    let content = body.strip_suffix('\r').unwrap_or(body);
    (content, &line[content.len()..])
}

fn is_pem_body_line(line: &str) -> bool {
    let body = line
        .strip_prefix('+')
        .or_else(|| line.strip_prefix('-'))
        .or_else(|| line.strip_prefix(' '))
        .unwrap_or(line);
    if body.is_empty() || body.starts_with("Proc-Type:") || body.starts_with("DEK-Info:") {
        return true;
    }
    body.len() >= 4
        && body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'='))
}

fn redact_pem_private_keys(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let lines: Vec<&str> = input.split_inclusive('\n').collect();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let (content, ending) = split_line(line);
        let Some((start, _end)) = find_pem_marker(content, true) else {
            out.push_str(line);
            i += 1;
            continue;
        };

        let mut j = i + 1;
        let mut footer: Option<(&str, &str)> = None;
        while j < lines.len() {
            let (body_content, body_ending) = split_line(lines[j]);
            if let Some((_footer_start, footer_end)) = find_pem_marker(body_content, false) {
                footer = Some((&body_content[footer_end..], body_ending));
                break;
            }
            if !is_pem_body_line(body_content) {
                break;
            }
            j += 1;
        }

        out.push_str(&content[..start]);
        out.push_str("[REDACTED_PRIVATE_KEY]");
        if let Some((suffix, footer_ending)) = footer {
            out.push_str(suffix);
            out.push_str(footer_ending);
            i = j + 1;
        } else {
            out.push_str(ending);
            i = j;
        }
    }
    out
}

pub fn redact_secrets(input: &str) -> String {
    static PATTERNS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        vec![
            (
                Regex::new(r"\bsk-(?:proj-|ant-[a-z0-9-]+-)?[A-Za-z0-9_-]{20,}\b").unwrap(),
                "[REDACTED_API_KEY]",
            ),
            (
                Regex::new(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b").unwrap(),
                "[REDACTED_GITHUB_TOKEN]",
            ),
            (
                Regex::new(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b").unwrap(),
                "[REDACTED_GITHUB_PAT]",
            ),
            (
                Regex::new(r"\bglpat-[A-Za-z0-9_-]{20,}\b").unwrap(),
                "[REDACTED_GITLAB_TOKEN]",
            ),
            (
                Regex::new(r"\blin_api_[A-Za-z0-9]{20,}\b").unwrap(),
                "[REDACTED_LINEAR_KEY]",
            ),
            (
                Regex::new(r"\bAKIA[0-9A-Z]{16}\b").unwrap(),
                "[REDACTED_AWS_KEY]",
            ),
            (
                Regex::new(r"\bAIza[0-9A-Za-z_-]{30,}\b").unwrap(),
                "[REDACTED_GOOGLE_KEY]",
            ),
            (
                Regex::new(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b").unwrap(),
                "[REDACTED_SLACK_TOKEN]",
            ),
        ]
    });

    static BEARER_RE: OnceLock<Regex> = OnceLock::new();
    let bearer_re = BEARER_RE.get_or_init(|| {
        Regex::new(
            r#"(?i)\b((?:authorization["']?[ \t]*[:=][ \t]*["']?)?bearer[ \t]+)([A-Za-z0-9._~+/-]{3,}[A-Za-z0-9_~+/-]=*)"#,
        )
        .unwrap()
    });

    static KV_SECRET_RE: OnceLock<Regex> = OnceLock::new();
    let kv_re = KV_SECRET_RE.get_or_init(|| {
        Regex::new(
            r#"\b([A-Za-z_][A-Za-z0-9_-]*)(?:([ \t]*:[ \t]*[A-Za-z0-9_&<>:\[\].?]+[ \t]*=[ \t]*)(?:"([^"\r\n]*)"|'([^'\r\n]*)')|(["']?[ \t]*(?::=|=|:)[ \t]*)(?:"([^"\r\n]*)"|'([^'\r\n]*)'|([^\s"'`&:=><#,;][^\s"'`&,;]*)([,;])?))"#,
        )
        .unwrap()
    });

    let mut out = Cow::Owned(redact_pem_private_keys(input));
    for (re, replacement) in patterns {
        if let Cow::Owned(updated) = re.replace_all(&out, *replacement) {
            out = Cow::Owned(updated);
        }
    }

    if let Cow::Owned(updated) = bearer_re.replace_all(&out, |caps: &regex::Captures<'_>| {
        let prefix = &caps[1];
        let token = &caps[2];
        let has_auth_header = prefix.to_ascii_lowercase().starts_with("authorization");
        if token.len() >= 6 && (has_auth_header || looks_like_bearer_token(token)) {
            format!("{prefix}[REDACTED_BEARER_TOKEN]")
        } else {
            caps[0].to_string()
        }
    }) {
        out = Cow::Owned(updated);
    }

    if let Cow::Owned(updated) = kv_re.replace_all(&out, |caps: &regex::Captures<'_>| {
        let key = &caps[1];
        if !is_secret_key(key) {
            return caps[0].to_string();
        }
        // Typed assignment branch: `key: Type = "value"` / `key: Type = 'value'`
        if let Some(sep) = caps.get(2) {
            if let Some(val) = caps.get(3) {
                if is_redactable_secret_value(key, val.as_str(), true, false) {
                    return format!("{key}{}\"[REDACTED_SECRET]\"", sep.as_str());
                }
            } else if let Some(val) = caps.get(4)
                && is_redactable_secret_value(key, val.as_str(), true, false)
            {
                return format!("{key}{}'[REDACTED_SECRET]'", sep.as_str());
            }
            return caps[0].to_string();
        }
        // Standard assignment branch: `key=value`, `key: value`, `key := value`
        let sep = &caps[5];
        if let Some(val) = caps.get(6) {
            if is_redactable_secret_value(key, val.as_str(), true, false) {
                return format!("{key}{sep}\"[REDACTED_SECRET]\"");
            }
        } else if let Some(val) = caps.get(7) {
            if is_redactable_secret_value(key, val.as_str(), true, false) {
                return format!("{key}{sep}'[REDACTED_SECRET]'");
            }
        } else if let Some(val) = caps.get(8) {
            let trailing = caps.get(9).map(|m| m.as_str()).unwrap_or("");
            if is_redactable_secret_value(key, val.as_str(), false, !trailing.is_empty()) {
                return format!("{key}{sep}[REDACTED_SECRET]{trailing}");
            }
        }
        caps[0].to_string()
    }) {
        out = Cow::Owned(updated);
    }

    out.into_owned()
}

fn looks_like_bearer_token(token: &str) -> bool {
    if token.len() >= 16 {
        return true;
    }
    let has_non_alpha = token.bytes().any(|b| !b.is_ascii_alphabetic());
    let has_internal_upper = token.bytes().skip(1).any(|b| b.is_ascii_uppercase())
        && token.bytes().any(|b| b.is_ascii_lowercase());
    has_non_alpha || has_internal_upper
}

fn split_key_segments(key: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = key.chars().collect();

    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '_' || ch == '-' {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current));
            }
            continue;
        }
        if !current.is_empty() && ch.is_ascii_uppercase() {
            let prev = chars[idx - 1];
            let next_is_lower = chars
                .get(idx + 1)
                .is_some_and(|next| next.is_ascii_lowercase());
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_is_lower)
            {
                segments.push(std::mem::take(&mut current));
            }
        }
        current.push(ch.to_ascii_lowercase());
    }

    if !current.is_empty() {
        segments.push(current);
    }
    segments
}

fn contains_ascii_ci(haystack: &str, needle_lower: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle_lower.len())
        .any(|w| w.eq_ignore_ascii_case(needle_lower))
}

fn is_secret_key(key: &str) -> bool {
    if !contains_ascii_ci(key, b"secret")
        && !contains_ascii_ci(key, b"token")
        && !contains_ascii_ci(key, b"key")
        && !contains_ascii_ci(key, b"pass")
    {
        return false;
    }

    let segments = split_key_segments(key);
    let Some(last) = segments.last().map(String::as_str) else {
        return false;
    };

    if matches!(
        last,
        "env"
            | "url"
            | "uri"
            | "path"
            | "file"
            | "dir"
            | "header"
            | "prefix"
            | "suffix"
            | "usage"
            | "count"
            | "limit"
            | "budget"
            | "len"
            | "length"
            | "timeout"
            | "ttl"
            | "at"
            | "ms"
            | "secs"
            | "seconds"
            | "days"
            | "enabled"
            | "disabled"
            | "required"
            | "optional"
            | "valid"
            | "expired"
            | "type"
            | "kind"
            | "format"
            | "scheme"
            | "name"
            | "field"
            | "param"
            | "label"
            | "placeholder"
            | "example"
            | "pattern"
            | "regex"
            | "mode"
            | "source"
    ) {
        return false;
    }

    let has_direct_segment = segments.iter().any(|s| {
        matches!(
            s.as_str(),
            "secret" | "token" | "apikey" | "password" | "passwd"
        )
    });
    let has_api_key_pair = segments.windows(2).any(|w| w[0] == "api" && w[1] == "key");

    has_direct_segment || has_api_key_pair
}

fn is_redactable_secret_value(
    key: &str,
    value: &str,
    quoted: bool,
    has_trailing_delim: bool,
) -> bool {
    let trimmed = value.trim();
    if trimmed.len() < 4 {
        return false;
    }
    if trimmed.contains("[REDACTED_") {
        return false;
    }
    if trimmed.starts_with('$')
        || trimmed.starts_with("{{")
        || (trimmed.starts_with('<') && trimmed.ends_with('>'))
        || trimmed.contains("{}")
    {
        return false;
    }
    if trimmed.eq_ignore_ascii_case(key) {
        return false;
    }

    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "true"
            | "false"
            | "null"
            | "none"
            | "nil"
            | "undefined"
            | "nan"
            | "string"
            | "str"
            | "bool"
            | "boolean"
            | "int"
            | "integer"
            | "number"
            | "float"
            | "object"
            | "any"
            | "unknown"
            | "void"
            | "never"
            | "bytes"
            | "usize"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "f32"
            | "f64"
    ) {
        return false;
    }

    if !quoted {
        if lower == "bearer"
            || trimmed.contains(['(', ')', '[', ']', '{', '}', '<', '>', ';'])
            || trimmed.contains("::")
            || trimmed.contains("=>")
            || trimmed.contains("->")
        {
            return false;
        }
        // In code statements/struct literals like `let api_key = resolved_key;` or
        // `Config { api_key: resolved_key, }`, skip short plain-identifier values.
        if has_trailing_delim
            && trimmed.len() < 20
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_alphabetic() || b == b'_')
        {
            return false;
        }
        if trimmed.starts_with(['&', '*', '!', '%'])
            || [
                "self.", "this.", "cfg.", "config.", "env.", "process.", "os.", "req.", "params.",
                "args.", "std.", "crate.",
            ]
            .iter()
            .any(|prefix| lower.starts_with(prefix))
        {
            return false;
        }
    }

    true
}

pub fn truncate_str(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{TRUNCATION_SUFFIX}", &s[..end])
}

fn build_globset(patterns: &[String]) -> Result<GlobSet> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        builder.add(Glob::new(pat).with_context(|| format!("Invalid ignore glob '{pat}'"))?);
    }
    Ok(builder.build()?)
}

fn is_excluded(rel: &str, ignore_set: &GlobSet) -> bool {
    ignore_set.is_match(rel) || is_secret_path(Path::new(rel))
}

fn filter_paths<'a>(lines: impl Iterator<Item = &'a str>, ignore_set: &GlobSet) -> Vec<String> {
    lines
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .filter(|l| !is_excluded(l, ignore_set))
        .map(String::from)
        .collect()
}

fn run_git(cwd: &Path, args: &[&str]) -> Result<String> {
    let output = Command::new("git")
        .current_dir(cwd)
        .args(args)
        .output()
        .with_context(|| format!("Failed to execute git {:?}", args))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        anyhow::bail!("git {:?} failed: {}", args, stderr.trim());
    }

    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn parses_github_remote_urls() {
        assert_eq!(
            parse_github_remote("git@github.com:jcucci/issuefox.git"),
            Some("jcucci/issuefox".to_string())
        );
        assert_eq!(
            parse_github_remote("https://github.com/jcucci/issuefox.git"),
            Some("jcucci/issuefox".to_string())
        );
        assert_eq!(
            parse_github_remote("ssh://git@github.com/jcucci/issuefox"),
            Some("jcucci/issuefox".to_string())
        );
        assert_eq!(parse_github_remote("https://gitlab.com/foo/bar.git"), None);
    }

    #[test]
    fn parses_gitlab_remote_urls_including_subgroups_and_self_hosted() {
        assert_eq!(
            parse_gitlab_remote("git@gitlab.com:acme/platform/service.git", None),
            Some("acme/platform/service".to_string())
        );
        assert_eq!(
            parse_gitlab_remote("https://gitlab.com/acme/service.git", None),
            Some("acme/service".to_string())
        );
        assert_eq!(
            parse_gitlab_remote("ssh://git@gitlab.com:2222/acme/sub/repo.git", None),
            Some("acme/sub/repo".to_string())
        );
        assert_eq!(
            parse_gitlab_remote(
                "https://gitlab.corp.internal/eng/core/api.git",
                Some("gitlab.corp.internal")
            ),
            Some("eng/core/api".to_string())
        );
        assert_eq!(
            parse_gitlab_remote("git@github.com:octo/demo.git", None),
            None
        );

        // Self-hosted GitLab mounted under a relative URL subpath (/gitlab/api/v4).
        let (host, prefix) =
            extract_gitlab_url_base("https://corp.example.com/gitlab/api/v4").unwrap();
        assert_eq!(host, "corp.example.com");
        assert_eq!(prefix.as_deref(), Some("gitlab"));
        assert_eq!(
            parse_gitlab_remote_with_prefix(
                "https://corp.example.com/gitlab/eng/core/api.git",
                Some(&host),
                prefix.as_deref()
            ),
            Some("eng/core/api".to_string())
        );
    }

    #[test]
    fn redacts_common_secret_tokens() {
        let sample = "token=ghp_1234567890abcdefghij123456 key=sk-proj-abcdefghijklmnopqrstuvwxyz1234 gl=glpat-abcdefghijklmnopqrstuv lin=lin_api_1234567890abcdefghij";
        let clean = redact_secrets(sample);
        assert!(clean.contains("[REDACTED_GITHUB_TOKEN]"));
        assert!(clean.contains("[REDACTED_API_KEY]"));
        assert!(clean.contains("[REDACTED_GITLAB_TOKEN]"));
        assert!(clean.contains("[REDACTED_LINEAR_KEY]"));
        assert!(!clean.contains("ghp_"));
        assert!(!clean.contains("sk-proj-"));
        assert!(!clean.contains("glpat-"));
        assert!(!clean.contains("lin_api_"));
    }

    #[test]
    fn redacts_aws_secret_and_generic_credential_assignments() {
        let sample = "\
AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
export STRIPE_SECRET=\"rk_live_1234567890abcdef\"
MY_API_KEY = 'super-secret-api-key-value'
DB_PASSWORD=hunter2supersecret # inline comment
DB_PASSWORD=p@ss#word1234
\"client_secret\": \"shh_client_secret_9876\"
X-API-Key: header-secret-key-value
API_KEY: part1=part2secret
AUTH_TOKEN=tok_abcdef1234567890
const AWS_SECRET_ACCESS_KEY: &str = \"wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\";
const apiKey: string = \"ts_secret_value_12345\";
Server=db.prod;User=sa;Password=MyProdPass123!;Encrypt=True
token=abc123def456, user=alice
+API_TOKEN=diff_added_token_value";

        let clean = redact_secrets(sample);

        assert!(clean.contains("AWS_SECRET_ACCESS_KEY=[REDACTED_SECRET]"));
        assert!(clean.contains("export STRIPE_SECRET=\"[REDACTED_SECRET]\""));
        assert!(clean.contains("MY_API_KEY = '[REDACTED_SECRET]'"));
        assert!(clean.contains("DB_PASSWORD=[REDACTED_SECRET] # inline comment"));
        assert!(clean.contains("DB_PASSWORD=[REDACTED_SECRET]\n"));
        assert!(clean.contains("\"client_secret\": \"[REDACTED_SECRET]\""));
        assert!(clean.contains("X-API-Key: [REDACTED_SECRET]"));
        assert!(clean.contains("API_KEY: [REDACTED_SECRET]"));
        assert!(clean.contains("AUTH_TOKEN=[REDACTED_SECRET]"));
        assert!(clean.contains("const AWS_SECRET_ACCESS_KEY: &str = \"[REDACTED_SECRET]\";"));
        assert!(clean.contains("const apiKey: string = \"[REDACTED_SECRET]\";"));
        assert!(clean.contains("Server=db.prod;User=sa;Password=[REDACTED_SECRET];Encrypt=True"));
        assert!(clean.contains("token=[REDACTED_SECRET], user=alice"));
        assert!(clean.contains("+API_TOKEN=[REDACTED_SECRET]"));

        for leaked in [
            "wJalrXUtnFEMI",
            "rk_live_1234567890abcdef",
            "super-secret-api-key-value",
            "hunter2supersecret",
            "p@ss",
            "word1234",
            "shh_client_secret_9876",
            "header-secret-key-value",
            "part1=",
            "part2secret",
            "tok_abcdef1234567890",
            "ts_secret_value_12345",
            "MyProdPass123!",
            "abc123def456",
            "diff_added_token_value",
        ] {
            assert!(
                !clean.contains(leaked),
                "expected '{leaked}' to be redacted in:\n{clean}"
            );
        }
    }

    #[test]
    fn redacts_bearer_credentials_without_mangling_prose_or_templates() {
        let sample = "\
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTYifQ.sig12345
\"Authorization\": \"Bearer opaque-secret-token-9876\"
authorization: bearer shortsecret
Authorization: Bearer YWJjMTIz==
Authorization: Bearer YWJj==
standalone=Bearer my_opaque_token_12345
AUTH_TOKEN: Bearer eyJhbGciOiJIUzI1NiJ9.payload.signature
Authorization: Bearer ghp_1234567890abcdefghij123456
format!(\"Bearer {}\", key.trim())
// OAuth tokens include \"Bearer <token>\" (no Bearer prefix otherwise)
// Bearer credentials are sent in the header";

        let clean = redact_secrets(sample);

        assert!(clean.contains("Authorization: Bearer [REDACTED_BEARER_TOKEN]"));
        assert!(clean.contains("\"Authorization\": \"Bearer [REDACTED_BEARER_TOKEN]\""));
        assert!(clean.contains("authorization: bearer [REDACTED_BEARER_TOKEN]"));
        assert!(clean.contains("Authorization: Bearer [REDACTED_BEARER_TOKEN]\nAuthorization: Bearer [REDACTED_BEARER_TOKEN]\n"));
        assert!(!clean.contains("[REDACTED_BEARER_TOKEN]="));
        assert!(clean.contains("standalone=Bearer [REDACTED_BEARER_TOKEN]"));
        assert!(clean.contains("AUTH_TOKEN: Bearer [REDACTED_BEARER_TOKEN]"));
        assert!(clean.contains("Authorization: Bearer [REDACTED_GITHUB_TOKEN]"));
        assert!(clean.contains("format!(\"Bearer {}\", key.trim())"));
        assert!(clean.contains("Bearer <token>"));
        assert!(clean.contains("no Bearer prefix otherwise"));
        assert!(clean.contains("Bearer credentials are sent"));

        for leaked in [
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "opaque-secret-token-9876",
            "shortsecret",
            "YWJjMTIz",
            "YWJj==",
            "my_opaque_token_12345",
            "payload.signature",
        ] {
            assert!(
                !clean.contains(leaked),
                "expected '{leaked}' to be redacted in:\n{clean}"
            );
        }
    }

    #[test]
    fn redacts_complete_and_truncated_pem_private_key_blocks() {
        let full_pem = "\
header_line = 1
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7M
bPxRfiCYEXAMPLEKEYDATA1234567890abcdef
-----END RSA PRIVATE KEY-----
footer_line = 2";

        let clean_full = redact_secrets(full_pem);
        assert!(clean_full.contains("header_line = 1"));
        assert!(clean_full.contains("[REDACTED_PRIVATE_KEY]"));
        assert!(clean_full.contains("footer_line = 2"));
        assert!(!clean_full.contains("MIIEowIBAAKCAQEA"));

        // Truncated by truncate_str before the END marker
        let truncated_pem = truncate_str(full_pem, 90);
        assert!(!truncated_pem.contains("-----END RSA PRIVATE KEY-----"));
        let clean_truncated = redact_secrets(&truncated_pem);
        assert!(clean_truncated.contains("[REDACTED_PRIVATE_KEY]"));
        assert!(clean_truncated.contains("... [truncated]"));
        assert!(!clean_truncated.contains("MIIEowIBAAKCAQEA"));

        // Truncated PEM inside a unified diff followed by another file section
        let diff_with_truncated_pem = "\
diff --git a/key.txt b/key.txt
@@ -1,3 +1,3 @@
+-----BEGIN EC PRIVATE KEY-----
+MHcCAQEEIPsecretBase64LineOne
+MHcCAQEEIPsecretBase64LineTwo
diff --git a/src/lib.rs b/src/lib.rs
@@ -10,2 +10,3 @@
+pub fn safe_code() {}";

        let clean_diff = redact_secrets(diff_with_truncated_pem);
        assert!(clean_diff.contains("+[REDACTED_PRIVATE_KEY]"));
        assert!(!clean_diff.contains("MHcCAQEEIPsecret"));
        assert!(clean_diff.contains("diff --git a/src/lib.rs b/src/lib.rs"));
        assert!(clean_diff.contains("+pub fn safe_code() {}"));
    }

    #[test]
    fn redacts_unterminated_pem_blocks_without_swallowing_following_content() {
        let diff = "\
diff --git a/key.txt b/key.txt
@@ -1,2 +1,3 @@
+-----BEGIN RSA PRIVATE KEY-----
+MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn
diff --git a/src/lib.rs b/src/lib.rs
@@ -10,2 +10,3 @@
+-----BEGIN EC PRIVATE KEY-----
+MHcCAQEEIPsecretBase64LineOne
+-----END EC PRIVATE KEY-----
+pub fn safe_code() {}";

        let clean_diff = redact_secrets(diff);
        assert_eq!(clean_diff.matches("[REDACTED_PRIVATE_KEY]").count(), 2);
        assert!(clean_diff.contains("+[REDACTED_PRIVATE_KEY]"));
        assert!(!clean_diff.contains("MIIEowIBAAKCAQEA"));
        assert!(!clean_diff.contains("MHcCAQEEIPsecret"));
        assert!(clean_diff.contains("diff --git a/src/lib.rs b/src/lib.rs"));
        assert!(clean_diff.contains("@@ -10,2 +10,3 @@"));
        assert!(clean_diff.contains("+pub fn safe_code() {}"));

        let source = "\
const KEY: &str = \"-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn
\";
fn after_pem() -> bool { true }";

        let clean_source = redact_secrets(source);
        assert!(clean_source.contains("const KEY: &str = \"[REDACTED_PRIVATE_KEY]"));
        assert!(clean_source.contains("\";"));
        assert!(clean_source.contains("fn after_pem() -> bool { true }"));
        assert!(!clean_source.contains("MIIEowIBAAKCAQEA"));
    }

    #[test]
    fn preserves_non_secret_code_and_config_lines() {
        let code = "\
let api_key = cfg.resolve_api_key().ok().flatten();
let api_key = resolved_key;
pub api_key: Option<String>,
pub password: String,
max_tokens: 4096,
inputTokenLimit: 1048576,
api_key_env: Some(\"OPENAI_API_KEY\".into()),
API_KEY=$OPENAI_API_KEY
DB_PASSWORD=${DB_PASSWORD}
SECRET_TOKEN=<your-token-here>
password = \"\"
secret = false
token = None
Config { api_key: resolved_key, timeout: 30 }";

        let clean = redact_secrets(code);
        assert_eq!(clean, code);
    }

    #[test]
    fn detects_secret_paths() {
        assert!(is_secret_path(Path::new(".env")));
        assert!(is_secret_path(Path::new(".env.production")));
        assert!(is_secret_path(Path::new("certs/server.pem")));
        assert!(!is_secret_path(Path::new("src/main.rs")));
    }

    #[test]
    fn collects_commit_range_scope() {
        let dir = tempdir().unwrap();
        run_git(dir.path(), &["init", "-b", "main"]).unwrap();
        run_git(dir.path(), &["config", "user.email", "test@example.com"]).unwrap();
        run_git(dir.path(), &["config", "user.name", "Test"]).unwrap();

        std::fs::write(dir.path().join("README.md"), "# Demo Repo\n").unwrap();
        std::fs::write(
            dir.path().join("lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        )
        .unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "initial"]).unwrap();

        std::fs::write(
            dir.path().join("lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\npub fn div(a: i32, b: i32) -> i32 { a / b }\n",
        )
        .unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "add div"]).unwrap();

        let scope = collect_scope(
            dir.path(),
            ScopeSelection::Range("HEAD~1..HEAD".to_string()),
            &[],
            &["README.md".to_string()],
            50_000,
        )
        .unwrap();

        assert_eq!(scope.changed_files, vec!["lib.rs"]);
        assert!(scope.diff_text.contains("pub fn div"));
        assert_eq!(scope.context_files.len(), 1);
        assert_eq!(scope.context_files[0].path, "README.md");
    }

    #[test]
    fn clamps_code_scope_to_smaller_budget() {
        let mut scope = CodeScope {
            label: "test".into(),
            head_sha: "abc1234".into(),
            commit_log: vec![],
            changed_files: vec!["big.rs".into()],
            diff_text: "a".repeat(20_000),
            file_snapshots: vec![FileSnapshot {
                path: "big.rs".into(),
                content: "b".repeat(10_000),
                truncated: false,
            }],
            context_files: vec![FileSnapshot {
                path: "README.md".into(),
                content: "c".repeat(5_000),
                truncated: false,
            }],
        };

        scope.clamp_to_budget(5_000);

        // 20% docs budget (1,000), 80% code budget (4,000)
        assert_eq!(scope.context_files.len(), 1);
        assert!(scope.context_files[0].truncated);
        assert!(scope.context_files[0].content.len() <= 1_000 + 32);
        assert!(scope.diff_text.contains("[truncated]"));
        assert!(scope.diff_text.len() <= 4_000 + 32);
        // Diff consumed the full code budget, leaving no room for trailing snapshots
        assert!(scope.file_snapshots.is_empty());

        // Re-clamping an already-truncated diff near its length preserves a single clean marker.
        let prev_len = scope.diff_text.len();
        scope.clamp_to_budget(prev_len); // 80% code budget lands inside or below the old suffix
        assert_eq!(scope.diff_text.matches("[truncated]").count(), 1);
        assert!(scope.diff_text.ends_with(TRUNCATION_SUFFIX));
    }
}
