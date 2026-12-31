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

fn resolve_merge_base(root: &Path, left: &str, right: &str) -> Result<String> {
    let out = run_git(root, &["merge-base", "--", left, right])?;
    let sha = out.trim();
    if sha.is_empty() {
        anyhow::bail!("git merge-base returned empty output for '{left}' and '{right}'");
    }
    Ok(sha.to_string())
}

fn resolve_git_range<'a>(root: &Path, range: &'a str) -> Result<Cow<'a, str>> {
    let Some((raw_left, raw_right)) = range.split_once("...") else {
        return Ok(Cow::Borrowed(range));
    };

    let left = if raw_left.is_empty() {
        "HEAD"
    } else {
        raw_left
    };
    let right = if raw_right.is_empty() {
        "HEAD"
    } else {
        raw_right
    };

    let merge_base = resolve_merge_base(root, left, right)
        .with_context(|| format!("Failed to resolve merge-base for git range '{range}'"))?;
    Ok(Cow::Owned(format!("{merge_base}..{right}")))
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
        let range = match resolve_merge_base(root, &base, "HEAD") {
            Ok(merge_base) => format!("{merge_base}..HEAD"),
            Err(_) => format!("{base}..HEAD"),
        };
        return ScopeSelection::Range(range);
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
    let effective_range = resolve_git_range(root, range)?;

    let commit_log = run_git(
        root,
        &["log", "--oneline", "-n", "50", effective_range.as_ref()],
    )
    .unwrap_or_default()
    .lines()
    .map(str::trim)
    .filter(|l| !l.is_empty())
    .map(String::from)
    .collect::<Vec<_>>();

    let raw_files = run_git(root, &["diff", "--name-only", effective_range.as_ref()])
        .with_context(|| format!("Failed to inspect git range '{range}'"))?;

    let changed_files = filter_paths(raw_files.lines(), ignore_set);
    let diff_raw = if changed_files.is_empty() {
        String::new()
    } else {
        let mut args = vec!["diff", "--unified=3", effective_range.as_ref(), "--"];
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
    let canonical_root = root.canonicalize().with_context(|| {
        format!(
            "Failed to canonicalize repository root '{}'",
            root.display()
        )
    })?;

    let mut candidate_files = Vec::new();
    for p in paths {
        let full = root.join(p);
        match resolve_safe_canonical_path(&canonical_root, &full) {
            Some(ResolvedRepoPath::File(canonical)) => {
                if let Ok(rel) = canonical.strip_prefix(&canonical_root) {
                    let rel_s = rel.to_string_lossy().replace('\\', "/");
                    if !is_excluded(&rel_s, ignore_set) {
                        candidate_files.push(rel_s);
                    }
                }
            }
            Some(ResolvedRepoPath::Dir(canonical)) => {
                for entry in WalkBuilder::new(&canonical).hidden(true).build().flatten() {
                    if !entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
                        continue;
                    }
                    if let Ok(lexical_rel) = entry.path().strip_prefix(&canonical_root) {
                        let lexical_s = lexical_rel.to_string_lossy().replace('\\', "/");
                        if is_excluded(&lexical_s, ignore_set) {
                            continue;
                        }
                    }
                    let Some(ResolvedRepoPath::File(entry_canonical)) =
                        resolve_safe_canonical_path(&canonical_root, entry.path())
                    else {
                        continue;
                    };
                    if let Ok(rel) = entry_canonical.strip_prefix(&canonical_root) {
                        let rel_s = rel.to_string_lossy().replace('\\', "/");
                        if !is_excluded(&rel_s, ignore_set) {
                            candidate_files.push(rel_s);
                        }
                    }
                }
            }
            None => {}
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

enum ResolvedRepoPath {
    File(PathBuf),
    Dir(PathBuf),
}

fn resolve_safe_canonical_path(
    canonical_root: &Path,
    candidate: &Path,
) -> Option<ResolvedRepoPath> {
    let canonical = candidate.canonicalize().ok()?;
    if !canonical.starts_with(canonical_root) {
        return None;
    }
    let meta = std::fs::metadata(&canonical).ok()?;
    if meta.is_file() {
        if is_secret_path(candidate) || is_secret_path(&canonical) {
            return None;
        }
        Some(ResolvedRepoPath::File(canonical))
    } else if meta.is_dir() {
        Some(ResolvedRepoPath::Dir(canonical))
    } else {
        None
    }
}

pub fn read_safe_snapshot(root: &Path, rel_path: &str, max_chars: usize) -> Option<FileSnapshot> {
    let requested = Path::new(rel_path);
    if requested.is_absolute() || requested.has_root() {
        return None;
    }
    let canonical_root = root.canonicalize().ok()?;
    let path = root.join(requested);
    let ResolvedRepoPath::File(canonical) = resolve_safe_canonical_path(&canonical_root, &path)?
    else {
        return None;
    };
    let bytes = std::fs::read(&canonical).ok()?;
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

    let mut out = redact_pem_private_keys(input);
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

pub(crate) const REDACTED_PRIVATE_KEY: &str = "[REDACTED_PRIVATE_KEY]";

fn pem_begin_re() -> &'static Regex {
    static PEM_BEGIN_RE: OnceLock<Regex> = OnceLock::new();
    PEM_BEGIN_RE.get_or_init(|| Regex::new(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----").unwrap())
}

fn pem_end_re() -> &'static Regex {
    static PEM_END_RE: OnceLock<Regex> = OnceLock::new();
    PEM_END_RE.get_or_init(|| Regex::new(r"^-----END [A-Z0-9 ]*PRIVATE KEY-----").unwrap())
}

fn redact_pem_private_keys(input: &str) -> Cow<'_, str> {
    if !input.contains("-----BEGIN ") {
        return Cow::Borrowed(input);
    }

    let begin_re = pem_begin_re();
    let mut search_from = 0;
    let mut out: Option<String> = None;

    while let Some(m) = begin_re.find_at(input, search_from) {
        let block_end = find_pem_private_key_end(input, m.start(), m.end());
        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
        buf.push_str(&input[search_from..m.start()]);
        buf.push_str(REDACTED_PRIVATE_KEY);
        search_from = block_end;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[search_from..]);
            Cow::Owned(buf)
        }
        None => Cow::Borrowed(input),
    }
}

/// Redacts multi-line PEM private key blocks while preserving exact physical line count and
/// line endings. Single-line inline/escaped PEM blocks are left for per-line `redact_secrets`.
pub(crate) fn redact_pem_private_keys_preserving_lines<'a>(
    input: &'a str,
    placeholder: &str,
) -> Cow<'a, str> {
    if !input.contains("-----BEGIN ") {
        return Cow::Borrowed(input);
    }

    let begin_re = pem_begin_re();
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

/// Finds the end byte offset of a PEM private-key block starting at `begin_start..begin_end`,
/// consuming only valid PEM body lines (optional unified-diff prefix `[+ -]`, PEM metadata
/// headers such as `Proc-Type:`/`DEK-Info:`, blank lines, and base64 lines) plus an immediately
/// following `-----END [A-Z0-9 ]*PRIVATE KEY-----` footer if present.
fn find_pem_private_key_end(input: &str, begin_start: usize, begin_end: usize) -> usize {
    if let Some((block_end, _allow_diff_prefix)) =
        find_multiline_pem_end(input, begin_start, begin_end)
    {
        return block_end;
    }

    let (same_line_tail, _) = split_same_line_tail(input, begin_end);
    let end_re = pem_end_re();
    find_escaped_newline_pem_end(same_line_tail, begin_end, end_re)
        .or_else(|| find_inline_pem_end(same_line_tail, begin_end, end_re))
        .unwrap_or(begin_end)
}

/// Finds the end byte offset and unified-diff prefix mode of a multi-line PEM private-key block.
/// Returns `None` when non-whitespace text follows the BEGIN marker on the same physical line
/// (single-line inline or `\n`-escaped PEM blocks).
fn find_multiline_pem_end(
    input: &str,
    begin_start: usize,
    begin_end: usize,
) -> Option<(usize, bool)> {
    let (same_line_tail, next_line_rel) = split_same_line_tail(input, begin_end);
    if !same_line_tail.trim_matches([' ', '\t']).is_empty() {
        return None;
    }

    let allow_diff_prefix = pem_allow_diff_prefix(input, begin_start);
    let Some(next_rel) = next_line_rel else {
        return Some((begin_end, allow_diff_prefix));
    };

    let block_end = scan_multiline_pem_body(
        input,
        begin_end + next_rel,
        begin_end,
        allow_diff_prefix,
        pem_end_re(),
    );
    Some((block_end, allow_diff_prefix))
}

fn split_same_line_tail(input: &str, begin_end: usize) -> (&str, Option<usize>) {
    let rest = &input[begin_end..];
    match rest.find('\n') {
        Some(nl) => (
            rest[..nl].strip_suffix('\r').unwrap_or(&rest[..nl]),
            Some(nl + 1),
        ),
        None => (rest, None),
    }
}

fn pem_allow_diff_prefix(input: &str, begin_start: usize) -> bool {
    let line_start = input[..begin_start]
        .rfind('\n')
        .map(|idx| idx + 1)
        .unwrap_or(0);
    let line_prefix = &input[line_start..begin_start];
    line_prefix.starts_with(['+', '-'])
        || (line_prefix.starts_with(' ') && is_in_unified_diff_hunk(input, line_start))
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

fn find_escaped_newline_pem_end(
    same_line_tail: &str,
    begin_end: usize,
    pem_end_re: &Regex,
) -> Option<usize> {
    let ws_len = same_line_tail.len() - same_line_tail.trim_start_matches([' ', '\t']).len();
    let after_ws = &same_line_tail[ws_len..];
    let after_first_nl = strip_escaped_newline_prefix(after_ws)?;
    let first_nl_len = after_ws.len() - after_first_nl.len();

    let mut pos = ws_len + first_nl_len;
    let mut block_end = begin_end;
    let mut seen_body = false;

    while pos < same_line_tail.len() {
        let rem = &same_line_tail[pos..];
        let (seg, seg_end_rel, next_pos_rel, has_more) = match next_escaped_newline(rem) {
            Some((nl_start, nl_end)) => (&rem[..nl_start], nl_start, nl_end, true),
            None => (rem, rem.len(), rem.len(), false),
        };

        let trimmed_start = seg.trim_start_matches([' ', '\t']);
        let leading_ws = seg.len() - trimmed_start.len();

        if let Some(end_match) = pem_end_re.find(trimmed_start) {
            block_end = begin_end + pos + leading_ws + end_match.end();
            break;
        }

        if has_more {
            let trimmed = trimmed_start.trim_end_matches([' ', '\t']);
            if trimmed.is_empty() {
                pos += next_pos_rel;
                continue;
            }
            if !seen_body && is_pem_metadata_header(trimmed) {
                block_end = begin_end + pos + seg_end_rel;
                pos += next_pos_rel;
                continue;
            }
            if is_pem_base64_segment(trimmed, true) {
                seen_body = true;
                block_end = begin_end + pos + seg_end_rel;
                pos += next_pos_rel;
                continue;
            }
        }

        // Terminal segment (either end of line, or a string closed before another `\n` later on
        // the same physical line such as minified JSON): stop right before any closing quote.
        if let Some(consumed_len) = match_escaped_pem_terminal_segment(trimmed_start, seen_body) {
            block_end = begin_end + pos + leading_ws + consumed_len;
        }
        break;
    }

    (block_end > begin_end).then_some(block_end)
}

fn match_escaped_pem_terminal_segment(trimmed_start: &str, seen_body: bool) -> Option<usize> {
    let end_before_quote = trimmed_start
        .find(['"', '\'', '`'])
        .unwrap_or(trimmed_start.len());
    let final_candidate = trimmed_start[..end_before_quote].trim_end_matches([' ', '\t']);
    if !seen_body && is_pem_metadata_header(final_candidate) {
        return Some(final_candidate.len());
    }

    let b64_len = scan_pem_base64_prefix_len(trimmed_start, true);
    if b64_len == 0 {
        return None;
    }

    let candidate = &trimmed_start[..b64_len];
    let after_b64 = trimmed_start[b64_len..].trim_start_matches([' ', '\t']);
    let terminated_cleanly = after_b64.is_empty()
        || after_b64.starts_with(['"', '\'', '`'])
        || after_b64.starts_with(r#"\""#)
        || after_b64.starts_with("...")
        || after_b64 == r"\";
    let looks_like_key_chunk =
        seen_body || candidate.len() >= 8 || !candidate.bytes().all(|b| b.is_ascii_lowercase());
    (terminated_cleanly && looks_like_key_chunk && is_pem_base64_segment(candidate, true))
        .then_some(b64_len)
}

fn strip_escaped_newline_prefix(s: &str) -> Option<&str> {
    s.strip_prefix(r"\r\n").or_else(|| s.strip_prefix(r"\n"))
}

fn next_escaped_newline(s: &str) -> Option<(usize, usize)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 3 < bytes.len() && &bytes[i..i + 4] == br"\r\n" {
                return Some((i, i + 4));
            }
            if bytes[i + 1] == b'n' {
                return Some((i, i + 2));
            }
        }
        i += 1;
    }
    None
}

fn find_inline_pem_end(
    same_line_tail: &str,
    begin_end: usize,
    pem_end_re: &Regex,
) -> Option<usize> {
    let leading_ws = leading_inline_ws_len(same_line_tail);
    let trimmed_start = &same_line_tail[leading_ws..];

    if let Some(end_match) = pem_end_re.find(trimmed_start) {
        return Some(begin_end + leading_ws + end_match.end());
    }

    find_terminated_inline_pem_end(trimmed_start, leading_ws, begin_end, pem_end_re)
        .or_else(|| find_unterminated_inline_pem_end(trimmed_start, leading_ws, begin_end))
}

fn find_terminated_inline_pem_end(
    trimmed_start: &str,
    leading_ws: usize,
    begin_end: usize,
    pem_end_re: &Regex,
) -> Option<usize> {
    let footer_rel = trimmed_start.find("-----END ")?;
    let end_match = pem_end_re.find(&trimmed_start[footer_rel..])?;
    let between = trimmed_start[..footer_rel].trim_end_matches([' ', '\t']);
    let mut saw_token = false;
    let mut all_short_lowercase = true;

    for tok in between
        .split([' ', '\t'])
        .filter(|segment| !segment.is_empty())
    {
        if !is_pem_base64_segment(tok, true) {
            return None;
        }
        saw_token = true;
        if tok.len() >= 16 || !tok.bytes().all(|b| b.is_ascii_lowercase()) {
            all_short_lowercase = false;
        }
    }
    if !saw_token {
        return None;
    }

    // Avoid bridging prose with short lowercase words between BEGIN and END markers
    // (for example: "Replace <BEGIN> with <END>" or "Match <BEGIN> up to <END>").
    let separated_by_spaces = leading_ws > 0 && footer_rel > between.len();
    if separated_by_spaces && all_short_lowercase {
        return None;
    }

    Some(begin_end + leading_ws + footer_rel + end_match.end())
}

fn find_unterminated_inline_pem_end(
    trimmed_start: &str,
    leading_ws: usize,
    begin_end: usize,
) -> Option<usize> {
    let mut pos = 0usize;
    let mut consumed_end = 0usize;

    loop {
        let rem = &trimmed_start[pos..];
        let chunk_len = scan_pem_base64_prefix_len(rem, true);
        if chunk_len == 0 {
            break;
        }

        let chunk = &rem[..chunk_len];
        let after = &rem[chunk_len..];
        if !is_pem_base64_segment(chunk, true) || !is_inline_pem_chunk_boundary(after) {
            break;
        }

        if !accepts_unterminated_inline_chunk(chunk, after, consumed_end == 0, leading_ws == 0) {
            break;
        }

        consumed_end = pos + chunk_len;
        if chunk.ends_with('=') {
            break;
        }

        let ws_len = leading_inline_ws_len(after);
        if ws_len == 0 {
            break;
        }
        pos = consumed_end + ws_len;
    }

    (consumed_end > 0).then_some(begin_end + leading_ws + consumed_end)
}

fn accepts_unterminated_inline_chunk(
    chunk: &str,
    after: &str,
    is_first: bool,
    compact_start: bool,
) -> bool {
    if is_first {
        if compact_start {
            return chunk.len() >= 4 || !chunk.bytes().all(|b| b.is_ascii_lowercase());
        }
        return looks_like_strong_pem_chunk(chunk);
    }
    looks_like_strong_pem_chunk(chunk) || is_terminal_inline_pem_tail(after)
}

fn leading_inline_ws_len(s: &str) -> usize {
    s.len() - s.trim_start_matches([' ', '\t']).len()
}

fn is_inline_pem_chunk_boundary(after: &str) -> bool {
    let bytes = after.as_bytes();
    let Some(&first) = bytes.first() else {
        return true;
    };
    if first.is_ascii_alphanumeric() || matches!(first, b'_' | b':' | b'=' | b'+' | b'/') {
        return false;
    }
    if first == b'\\' && bytes.get(1) == Some(&b'/') {
        return false;
    }
    if matches!(first, b'-' | b'.') {
        return !bytes.get(1).is_some_and(|b| b.is_ascii_alphanumeric());
    }
    true
}

fn is_terminal_inline_pem_tail(after: &str) -> bool {
    let trimmed = after.trim_start_matches([' ', '\t']);
    trimmed.is_empty()
        || trimmed.starts_with(['"', '\'', '`', ',', ';', ')', ']', '}', '#', '\\'])
        || trimmed.starts_with("...")
        || trimmed.starts_with("--")
}

fn looks_like_strong_pem_chunk(chunk: &str) -> bool {
    if chunk.len() >= 16 && !chunk.bytes().all(|b| b.is_ascii_lowercase() || b == b'/') {
        return true;
    }
    if chunk.len() >= 4 && (chunk.contains('=') || chunk.contains(r"\/")) {
        return true;
    }
    if chunk.len() < 8 {
        return false;
    }
    let has_alpha = chunk.bytes().any(|b| b.is_ascii_alphabetic());
    let has_digit = chunk.bytes().any(|b| b.is_ascii_digit());
    let has_lower = chunk.bytes().any(|b| b.is_ascii_lowercase());
    let has_internal_upper = chunk.bytes().skip(1).any(|b| b.is_ascii_uppercase());
    (has_alpha && has_digit) || (has_lower && has_internal_upper)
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

fn scan_pem_base64_prefix_len(s: &str, allow_escaped_slash: bool) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || b == b'+' || b == b'/' {
            i += 1;
        } else if allow_escaped_slash && b == b'\\' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
        } else {
            break;
        }
    }
    if i == 0 {
        return 0;
    }
    let mut pad = 0;
    while pad < 2 && bytes.get(i + pad) == Some(&b'=') {
        pad += 1;
    }
    i + pad
}

fn is_pem_base64_line(line: &str) -> bool {
    is_pem_base64_segment(line, false)
}

fn is_pem_base64_segment(line: &str, allow_escaped_slash: bool) -> bool {
    if line.is_empty() {
        return false;
    }
    let bytes = line.as_bytes();
    let mut pad = 0usize;
    while pad < 2 && pad < bytes.len() && bytes[bytes.len() - 1 - pad] == b'=' {
        pad += 1;
    }
    let core = &bytes[..bytes.len() - pad];
    if core.is_empty() {
        return false;
    }

    let mut i = 0;
    let mut has_alnum = false;
    while i < core.len() {
        let b = core[i];
        if b.is_ascii_alphanumeric() {
            has_alnum = true;
            i += 1;
        } else if b == b'+' || b == b'/' {
            i += 1;
        } else if allow_escaped_slash && b == b'\\' && core.get(i + 1) == Some(&b'/') {
            i += 2;
        } else {
            return false;
        }
    }
    has_alnum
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
    fn unterminated_pem_in_multi_file_diff_does_not_bridge_into_later_file() {
        let multi_file_diff = "\
diff --git a/crates/issuefox-core/src/agent/tools.rs b/crates/issuefox-core/src/agent/tools.rs
index 1111111..2222222 100644
--- a/crates/issuefox-core/src/agent/tools.rs
+++ b/crates/issuefox-core/src/agent/tools.rs
@@ -440,6 +440,8 @@
+-----BEGIN RSA PRIVATE KEY-----
+MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn
+\",
+        )
+        .unwrap();
+pub fn preserved_in_file_one() {}
diff --git a/crates/issuefox-core/src/git/mod.rs b/crates/issuefox-core/src/git/mod.rs
index 3333333..4444444 100644
--- a/crates/issuefox-core/src/git/mod.rs
+++ b/crates/issuefox-core/src/git/mod.rs
@@ -1190,6 +1190,10 @@
+pub fn before_second_key() {}
+-----BEGIN RSA PRIVATE KEY-----
+Proc-Type: 4,ENCRYPTED
+DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF
+
+MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7M
+bPxRfiCYEXAMPLEKEYDATA1234567890abcdef==
+-----END RSA PRIVATE KEY-----
+pub fn after_second_key() {}";

        let clean = redact_secrets(multi_file_diff);

        assert_eq!(clean.matches("[REDACTED_PRIVATE_KEY]").count(), 2);
        assert!(clean.contains("+[REDACTED_PRIVATE_KEY]\n+\","));
        assert!(clean.contains("+pub fn preserved_in_file_one() {}"));
        assert!(clean.contains(
            "diff --git a/crates/issuefox-core/src/git/mod.rs b/crates/issuefox-core/src/git/mod.rs"
        ));
        assert!(clean.contains("@@ -1190,6 +1190,10 @@"));
        assert!(clean.contains("+pub fn before_second_key() {}"));
        assert!(clean.contains("+pub fn after_second_key() {}"));
        assert!(!clean.contains("MIIEowIBAAKCAQEA"));
        assert!(!clean.contains("bPxRfiCYEXAMPLEKEYDATA"));
        assert!(!clean.contains("DEK-Info:"));
        assert!(!clean.contains("-----END RSA PRIVATE KEY-----"));

        // Even when file 1 ends right at the diff boundary and file 2 has a bare END footer,
        // the unterminated block in file 1 must stop before `diff --git` and `@@`.
        let boundary_diff = "\
diff --git a/file1.txt b/file1.txt
@@ -1,2 +1,2 @@
+-----BEGIN EC PRIVATE KEY-----
+MHcCAQEEIPsecretBase64LineOne
diff --git a/file2.txt b/file2.txt
@@ -1,2 +1,2 @@
+pub fn untouched_between_files() {}
+-----END EC PRIVATE KEY-----";

        let clean_boundary = redact_secrets(boundary_diff);
        assert!(
            clean_boundary.contains("+[REDACTED_PRIVATE_KEY]\ndiff --git a/file2.txt b/file2.txt")
        );
        assert!(clean_boundary.contains("@@ -1,2 +1,2 @@\n+pub fn untouched_between_files() {}"));
        assert!(!clean_boundary.contains("MHcCAQEEIPsecretBase64LineOne"));
    }

    #[test]
    fn unterminated_pem_in_source_file_stops_at_first_non_pem_line() {
        let source_file = "\
fn read_file_fixture() {
    let fixture = \"\\
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn
\",
    );
    assert!(!fixture.is_empty());
}

pub fn trailing_helper() -> usize {
    42
}

const HEADER_ONLY: &str = \"-----BEGIN PRIVATE KEY-----\";
const HOST: &str = \"localhost\";
";

        let clean = redact_secrets(source_file);

        assert!(clean.contains("[REDACTED_PRIVATE_KEY]\n\","));
        assert!(clean.contains("assert!(!fixture.is_empty());"));
        assert!(clean.contains("pub fn trailing_helper() -> usize"));
        assert!(clean.contains("42"));
        assert!(clean.contains("const HEADER_ONLY: &str = \"[REDACTED_PRIVATE_KEY]\";"));
        assert!(clean.contains("const HOST: &str = \"localhost\";"));
        assert!(!clean.contains("MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn"));
    }

    #[test]
    fn pem_redaction_handles_metadata_crlf_diff_rotation_and_lookalikes() {
        // Encrypted PEM with RFC 1421 metadata headers, blank separator, and CRLF line endings
        let encrypted_crlf = concat!(
            "before = 1\r\n",
            "-----BEGIN RSA PRIVATE KEY-----\r\n",
            "Proc-Type: 4,ENCRYPTED\r\n",
            "DEK-Info: AES-128-CBC,0123456789ABCDEF0123456789ABCDEF\r\n",
            "\r\n",
            "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7M\r\n",
            "AQ==\r\n",
            "-----END RSA PRIVATE KEY-----\r\n",
            "after = 2\r\n",
        );
        assert_eq!(
            redact_secrets(encrypted_crlf),
            "before = 1\r\n[REDACTED_PRIVATE_KEY]\r\nafter = 2\r\n"
        );

        // Unterminated PEM followed by blank lines, assignments, dividers, and YAML keys
        let lookalikes = "\
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn

HOST=localhost
===
///
timeout: 30";
        assert_eq!(
            redact_secrets(lookalikes),
            "[REDACTED_PRIVATE_KEY]\n\nHOST=localhost\n===\n///\ntimeout: 30"
        );

        // Diff removing old key and adding new key (including 6-hyphen `------END` line)
        let rotated_diff = "\
@@ -1,4 +1,4 @@
 -----BEGIN RSA PRIVATE KEY-----
-MIIEowIBAAKCAQEAoldKeyData123456
+MIIEowIBAAKCAQEAnewKeyData654321
 -----END RSA PRIVATE KEY-----
------BEGIN EC PRIVATE KEY-----
-MHcCAQEEIPremovedKeyData1234567
------END EC PRIVATE KEY-----
+pub fn keep_me() {}";
        assert_eq!(
            redact_secrets(rotated_diff),
            "@@ -1,4 +1,4 @@\n [REDACTED_PRIVATE_KEY]\n-[REDACTED_PRIVATE_KEY]\n+pub fn keep_me() {}"
        );

        // Indented non-diff YAML block scalar followed by a YAML list item does not swallow `- item`
        let yaml_indented = "\
key: |
  -----BEGIN RSA PRIVATE KEY-----
  MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn
- item
- next_item";
        assert_eq!(
            redact_secrets(yaml_indented),
            "key: |\n  [REDACTED_PRIVATE_KEY]\n- item\n- next_item"
        );
    }

    #[test]
    fn pem_redaction_handles_inline_and_escaped_single_line_keys() {
        // Single-line compact and space-flattened PEM vs prose mentioning both markers
        let inline = "\
compact=\"-----BEGIN PRIVATE KEY-----MIIEowIBAAKCAQEA==-----END PRIVATE KEY-----\"
flattened=\"-----BEGIN PRIVATE KEY----- MIIEowIBAAKCAQEA bPxRfiCYEXAMPLEKEY== -----END PRIVATE KEY-----\"
// Replace -----BEGIN PRIVATE KEY----- with -----END PRIVATE KEY-----
// Match -----BEGIN PRIVATE KEY----- up to -----END PRIVATE KEY-----";
        let clean_inline = redact_secrets(inline);
        assert!(clean_inline.contains("compact=\"[REDACTED_PRIVATE_KEY]\""));
        assert!(clean_inline.contains("flattened=\"[REDACTED_PRIVATE_KEY]\""));
        assert!(
            clean_inline
                .contains("// Replace [REDACTED_PRIVATE_KEY] with -----END PRIVATE KEY-----")
        );
        assert!(
            clean_inline
                .contains("// Match [REDACTED_PRIVATE_KEY] up to -----END PRIVATE KEY-----")
        );

        // Single-line `\n`-escaped PEM keys (JSON credentials, `.env`, minified multi-key JSON)
        let escaped_json = r#"{"private_key": "-----BEGIN RSA PRIVATE KEY-----\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,0123456789ABCDEF\n\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\nbPxRfiCYEXAMPLEKEYDATA==\n-----END RSA PRIVATE KEY-----", "client_email": "bot@example.com"}"#;
        assert_eq!(
            redact_secrets(escaped_json),
            r#"{"private_key": "[REDACTED_PRIVATE_KEY]", "client_email": "bot@example.com"}"#
        );

        let escaped_minified = r#"{"k1": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn", "k2": "-----BEGIN EC PRIVATE KEY-----\r\nMHcCAQEEIPsecretBase64\r\n-----END EC PRIVATE KEY-----"}"#;
        assert_eq!(
            redact_secrets(escaped_minified),
            r#"{"k1": "[REDACTED_PRIVATE_KEY]", "k2": "[REDACTED_PRIVATE_KEY]"}"#
        );

        let escaped_header_only = r#"assert!(s.contains("-----BEGIN RSA PRIVATE KEY-----\n"));"#;
        assert_eq!(
            redact_secrets(escaped_header_only),
            r#"assert!(s.contains("[REDACTED_PRIVATE_KEY]\n"));"#
        );
    }

    #[test]
    fn pem_redaction_handles_unterminated_inline_pem_payloads() {
        // Truncated compact and space-flattened inline PEMs, including secret-named assignments
        // where `kv_re` would skip the value after `[REDACTED_PRIVATE_KEY]` is inserted.
        let sample = "\
secret_key = \"-----BEGIN PRIVATE KEY-----MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWy\"
secret_key = \"-----BEGIN PRIVATE KEY----- MIIEowIBAAKCAQEA bPxRfiCYEXAMPLEKEY\"
secret_key = \"-----BEGIN PRIVATE KEY----- MIIEowIBAAKCAQEA bPx\"
key = '-----BEGIN RSA PRIVATE KEY-----MIIEowIBAAKCAQEA=='
unquoted=-----BEGIN PRIVATE KEY-----MIIEowIBAAKCAQEA0Z3, other=1
ellipsis=\"-----BEGIN PRIVATE KEY-----MIIEowIBAAKCAQEA0Z3... [truncated]\"
half_footer=\"-----BEGIN PRIVATE KEY----- MIIEowIBAAKCAQEA bPxRfiCYEXAMPLEKEY== -----END PR\"
multi={\"k1\": \"-----BEGIN PRIVATE KEY-----MIIEowIBAAKCAQEA\", \"k2\": \"-----BEGIN PRIVATE KEY-----MIIEow==-----END PRIVATE KEY-----\"}
-----BEGIN EC PRIVATE KEY-----MHcCAQEEIPsecretBase64
-----BEGIN RSA PRIVATE KEY----- MIIEowIBAAKCAQEA bPxRfiCYEXAMPLEKEY";

        let clean = redact_secrets(sample);

        assert!(clean.contains("secret_key = \"[REDACTED_PRIVATE_KEY]\""));
        assert!(clean.contains("key = '[REDACTED_PRIVATE_KEY]'"));
        assert!(clean.contains("unquoted=[REDACTED_PRIVATE_KEY], other=1"));
        assert!(clean.contains("ellipsis=\"[REDACTED_PRIVATE_KEY]... [truncated]\""));
        assert!(clean.contains("half_footer=\"[REDACTED_PRIVATE_KEY] -----END PR\""));
        assert!(clean.contains(
            "multi={\"k1\": \"[REDACTED_PRIVATE_KEY]\", \"k2\": \"[REDACTED_PRIVATE_KEY]\"}"
        ));
        assert!(clean.ends_with("\n[REDACTED_PRIVATE_KEY]\n[REDACTED_PRIVATE_KEY]"));

        for leaked in [
            "MIIEowIBAAKCAQEA",
            "0Z3VS5JJcds3xfn",
            "bPxRfiCYEXAMPLEKEY",
            "bPx",
            "MHcCAQEEIPsecretBase64",
        ] {
            assert!(
                !clean.contains(leaked),
                "expected '{leaked}' to be redacted in:\n{clean}"
            );
        }
    }

    #[test]
    fn pem_redaction_handles_json_escaped_slash_base64_lines() {
        // Complete RFC 8259 JSON key with `\/` escaped slashes (e.g., PHP json_encode).
        let complete_json = r#"{"private_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\/ygWyF8PbnGy0AHB7M\nbPxRfiCY\/EXAMPLEKEYDATA==\n-----END RSA PRIVATE KEY-----", "client_email": "bot@example.com"}"#;
        assert_eq!(
            redact_secrets(complete_json),
            r#"{"private_key": "[REDACTED_PRIVATE_KEY]", "client_email": "bot@example.com"}"#
        );

        // CRLF-escaped JSON key with consecutive `\/` sequences before padding.
        let crlf_json = r#"{"private_key": "-----BEGIN EC PRIVATE KEY-----\r\nMHcCAQEE\/IPsecretBase64\/\/==\r\n-----END EC PRIVATE KEY-----"}"#;
        assert_eq!(
            redact_secrets(crlf_json),
            r#"{"private_key": "[REDACTED_PRIVATE_KEY]"}"#
        );

        // Truncated JSON key with `\/` in the terminal segment (no END footer).
        let truncated_terminal = r#"{"secret_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\/ygWyF8PbnGy0AHB7M"}"#;
        assert_eq!(
            redact_secrets(truncated_terminal),
            r#"{"secret_key": "[REDACTED_PRIVATE_KEY]"}"#
        );

        // Minified JSON with multiple keys containing `\/` on both intermediate and terminal lines.
        let minified_multi = r#"{"k1": "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\/IBAAKCAQEA\nbPxRfiCY\/EXAMPLEKEY", "k2": "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEE\/IPsecret\n-----END EC PRIVATE KEY-----"}"#;
        assert_eq!(
            redact_secrets(minified_multi),
            r#"{"k1": "[REDACTED_PRIVATE_KEY]", "k2": "[REDACTED_PRIVATE_KEY]"}"#
        );

        // Inline compact and space-flattened JSON keys containing `\/`.
        let inline_escaped_slash = r#"{"k1": "-----BEGIN PRIVATE KEY-----MIIEow\/IBAAKCAQEA", "k2": "-----BEGIN PRIVATE KEY----- MIIEow\/IBAAKCAQEA bPxRfiCY\/EXAMPLEKEY"}"#;
        assert_eq!(
            redact_secrets(inline_escaped_slash),
            r#"{"k1": "[REDACTED_PRIVATE_KEY]", "k2": "[REDACTED_PRIVATE_KEY]"}"#
        );

        // Non-alphanumeric escaped slashes alone are not treated as base64 key material.
        let slash_only = r#"{"note": "-----BEGIN PRIVATE KEY-----\n\/\/\/"}"#;
        assert_eq!(
            redact_secrets(slash_only),
            r#"{"note": "[REDACTED_PRIVATE_KEY]\n\/\/\/"}"#
        );

        // Truncated mid-escape (e.g., `truncate_str` cutting between `\` and `/` or `n`).
        let truncated_escape =
            "-----BEGIN RSA PRIVATE KEY-----\\nMIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\\";
        assert_eq!(redact_secrets(truncated_escape), "[REDACTED_PRIVATE_KEY]\\");
    }

    #[test]
    fn pem_redaction_preserves_header_only_literals_and_prose_after_begin_marker() {
        let sample = "\
const HEADER_ONLY = \"-----BEGIN PRIVATE KEY-----\";
// Replace -----BEGIN PRIVATE KEY----- with -----END PRIVATE KEY-----
// Match -----BEGIN PRIVATE KEY----- up to -----END PRIVATE KEY-----
// Keys start with -----BEGIN PRIVATE KEY----- and contain base64
// Header -----BEGIN PRIVATE KEY----- followed by Base64 data
// Strip -----BEGIN PRIVATE KEY----- from PEM
// -----BEGIN PRIVATE KEY----- PEM header
// -----BEGIN PRIVATE KEY----- PKCS8 private key
// -----BEGIN PRIVATE KEY----- public/private key
// -----BEGIN PRIVATE KEY----- configuration/default
// -----BEGIN PRIVATE KEY----- MySecretKey_v2
// -----BEGIN PRIVATE KEY----- Format: PKCS8";

        let expected = "\
const HEADER_ONLY = \"[REDACTED_PRIVATE_KEY]\";
// Replace [REDACTED_PRIVATE_KEY] with -----END PRIVATE KEY-----
// Match [REDACTED_PRIVATE_KEY] up to -----END PRIVATE KEY-----
// Keys start with [REDACTED_PRIVATE_KEY] and contain base64
// Header [REDACTED_PRIVATE_KEY] followed by Base64 data
// Strip [REDACTED_PRIVATE_KEY] from PEM
// [REDACTED_PRIVATE_KEY] PEM header
// [REDACTED_PRIVATE_KEY] PKCS8 private key
// [REDACTED_PRIVATE_KEY] public/private key
// [REDACTED_PRIVATE_KEY] configuration/default
// [REDACTED_PRIVATE_KEY] MySecretKey_v2
// [REDACTED_PRIVATE_KEY] Format: PKCS8";

        assert_eq!(redact_secrets(sample), expected);
    }

    #[test]
    fn redact_pem_private_keys_preserving_lines_keeps_line_layout_and_diff_prefixes() {
        // Single-line escaped PEM with no multi-line block returns Borrowed unchanged.
        let single_line = r#"const K: &str = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow==\n-----END RSA PRIVATE KEY-----";"#;
        assert!(matches!(
            redact_pem_private_keys_preserving_lines(single_line, REDACTED_PRIVATE_KEY),
            Cow::Borrowed(s) if s == single_line
        ));

        // Single-line escaped PEM followed by a multi-line PEM preserves the single-line entry
        // verbatim and redacts only the multi-line block with CRLF and blank lines intact.
        let mixed = concat!(
            "const ESC: &str = \"-----BEGIN PRIVATE KEY-----\\nMIIEow==\\n-----END PRIVATE KEY-----\";\r\n",
            "  -----BEGIN RSA PRIVATE KEY-----\r\n",
            "  Proc-Type: 4,ENCRYPTED\r\n",
            "\r\n",
            "  MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn\r\n",
            "  -----END RSA PRIVATE KEY-----\";\r\n",
        );
        let expected_mixed = concat!(
            "const ESC: &str = \"-----BEGIN PRIVATE KEY-----\\nMIIEow==\\n-----END PRIVATE KEY-----\";\r\n",
            "  [REDACTED_PRIVATE_KEY]\r\n",
            "  [REDACTED_PRIVATE_KEY]\r\n",
            "\r\n",
            "  [REDACTED_PRIVATE_KEY]\r\n",
            "  [REDACTED_PRIVATE_KEY]\";\r\n",
        );
        assert_eq!(
            redact_pem_private_keys_preserving_lines(mixed, REDACTED_PRIVATE_KEY),
            expected_mixed
        );

        // Unified-diff hunk preserves `+`, `-`, ` ` prefixes (including 6-hyphen `------END`)
        // and supports empty placeholder mode for search matching.
        let diff_pem = "\
@@ -1,4 +1,4 @@
 -----BEGIN RSA PRIVATE KEY-----
-MIIEowIBAAKCAQEAoldKeyData123456
+MIIEowIBAAKCAQEAnewKeyData654321
------END RSA PRIVATE KEY-----
+pub fn after() {}";
        let expected_diff = "\
@@ -1,4 +1,4 @@
 [REDACTED_PRIVATE_KEY]
-[REDACTED_PRIVATE_KEY]
+[REDACTED_PRIVATE_KEY]
-[REDACTED_PRIVATE_KEY]
+pub fn after() {}";
        assert_eq!(
            redact_pem_private_keys_preserving_lines(diff_pem, REDACTED_PRIVATE_KEY),
            expected_diff
        );

        let expected_stripped = "\
@@ -1,4 +1,4 @@
 
-
+
-
+pub fn after() {}";
        assert_eq!(
            redact_pem_private_keys_preserving_lines(diff_pem, ""),
            expected_stripped
        );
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
    fn collects_merge_base_range_excluding_post_branch_base_commits() {
        let dir = tempdir().unwrap();
        run_git(dir.path(), &["init", "-b", "main"]).unwrap();
        run_git(dir.path(), &["config", "user.email", "test@example.com"]).unwrap();
        run_git(dir.path(), &["config", "user.name", "Test"]).unwrap();

        std::fs::write(dir.path().join("base.rs"), "pub fn base() {}\n").unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "initial"]).unwrap();

        // Branch off for a PR and add a feature commit.
        run_git(dir.path(), &["checkout", "-b", "feat/pr"]).unwrap();
        std::fs::write(dir.path().join("feature.rs"), "pub fn feature() {}\n").unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "add feature"]).unwrap();
        let pr_head_sha = run_git(dir.path(), &["rev-parse", "HEAD"])
            .unwrap()
            .trim()
            .to_string();

        // Advance main after the PR branched off.
        run_git(dir.path(), &["checkout", "main"]).unwrap();
        std::fs::write(
            dir.path().join("unrelated_on_main.rs"),
            "pub fn unrelated() {}\n",
        )
        .unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "unrelated main commit"]).unwrap();
        let pr_base_sha = run_git(dir.path(), &["rev-parse", "HEAD"])
            .unwrap()
            .trim()
            .to_string();

        let merge_base = run_git(dir.path(), &["merge-base", &pr_base_sha, &pr_head_sha])
            .unwrap()
            .trim()
            .to_string();

        let scope = collect_scope(
            dir.path(),
            ScopeSelection::Range(format!("{merge_base}..{pr_head_sha}")),
            &[],
            &[],
            50_000,
        )
        .unwrap();

        assert_eq!(scope.changed_files, vec!["feature.rs"]);
        assert_eq!(scope.commit_log.len(), 1);
        assert!(scope.commit_log[0].contains("add feature"));
        assert!(scope.diff_text.contains("pub fn feature"));
        assert!(!scope.diff_text.contains("unrelated_on_main"));
    }

    fn init_diverged_feature_repo() -> (tempfile::TempDir, String) {
        let dir = tempdir().unwrap();
        run_git(dir.path(), &["init", "-b", "main"]).unwrap();
        run_git(dir.path(), &["config", "user.email", "test@example.com"]).unwrap();
        run_git(dir.path(), &["config", "user.name", "Test"]).unwrap();

        std::fs::write(dir.path().join("base.rs"), "pub fn base() {}\n").unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "initial"]).unwrap();
        let merge_base = run_git(dir.path(), &["rev-parse", "HEAD"])
            .unwrap()
            .trim()
            .to_string();

        run_git(dir.path(), &["checkout", "-b", "feat/pr"]).unwrap();
        std::fs::write(dir.path().join("feature.rs"), "pub fn feature() {}\n").unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "add feature"]).unwrap();

        run_git(dir.path(), &["checkout", "main"]).unwrap();
        std::fs::write(
            dir.path().join("unrelated_on_main.rs"),
            "pub fn unrelated() {}\n",
        )
        .unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "unrelated main commit"]).unwrap();

        run_git(dir.path(), &["checkout", "feat/pr"]).unwrap();
        (dir, merge_base)
    }

    fn assert_feature_only_scope(scope: &CodeScope) {
        assert_eq!(scope.changed_files, vec!["feature.rs"]);
        assert_eq!(scope.commit_log.len(), 1);
        assert!(scope.commit_log[0].contains("add feature"));
        assert!(
            !scope
                .commit_log
                .iter()
                .any(|line| line.contains("unrelated main commit"))
        );
        assert!(scope.diff_text.contains("pub fn feature"));
        assert!(!scope.diff_text.contains("unrelated_on_main"));
        assert!(!scope.diff_text.contains("pub fn unrelated"));
    }

    #[test]
    fn auto_scope_on_diverged_feature_branch_excludes_post_branch_base_commits() {
        let (dir, merge_base) = init_diverged_feature_repo();

        let scope = collect_scope(dir.path(), ScopeSelection::Auto, &[], &[], 50_000).unwrap();

        assert_eq!(scope.label, format!("commit range `{merge_base}..HEAD`"));
        assert_feature_only_scope(&scope);
    }

    #[test]
    fn triple_dot_range_excludes_post_branch_base_commits_and_supports_omitted_endpoints() {
        let (dir, _merge_base) = init_diverged_feature_repo();

        for range in ["main...HEAD", "main..."] {
            let scope = collect_scope(
                dir.path(),
                ScopeSelection::Range(range.to_string()),
                &[],
                &[],
                50_000,
            )
            .unwrap();

            assert_eq!(scope.label, format!("commit range `{range}`"));
            assert_feature_only_scope(&scope);
        }

        let empty_scope = collect_scope(
            dir.path(),
            ScopeSelection::Range("...".to_string()),
            &[],
            &[],
            50_000,
        )
        .unwrap();
        assert!(empty_scope.changed_files.is_empty());
        assert!(empty_scope.commit_log.is_empty());
        assert!(empty_scope.diff_text.is_empty());

        // From `main`, `...feat/pr` defaults the left endpoint to HEAD (`main`).
        run_git(dir.path(), &["checkout", "main"]).unwrap();
        let left_omitted = collect_scope(
            dir.path(),
            ScopeSelection::Range("...feat/pr".to_string()),
            &[],
            &[],
            50_000,
        )
        .unwrap();
        assert_eq!(left_omitted.label, "commit range `...feat/pr`");
        assert_feature_only_scope(&left_omitted);
    }

    #[test]
    fn resolve_auto_scope_falls_back_when_merge_base_fails() {
        let dir = tempdir().unwrap();
        run_git(dir.path(), &["init", "-b", "main"]).unwrap();
        run_git(dir.path(), &["config", "user.email", "test@example.com"]).unwrap();
        run_git(dir.path(), &["config", "user.name", "Test"]).unwrap();

        std::fs::write(dir.path().join("base.rs"), "pub fn base() {}\n").unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "initial"]).unwrap();

        run_git(dir.path(), &["checkout", "--orphan", "orphan"]).unwrap();
        run_git(dir.path(), &["rm", "-rf", "."]).unwrap();
        std::fs::write(dir.path().join("orphan.rs"), "pub fn orphan() {}\n").unwrap();
        run_git(dir.path(), &["add", "."]).unwrap();
        run_git(dir.path(), &["commit", "-m", "orphan commit"]).unwrap();

        assert!(resolve_merge_base(dir.path(), "main", "HEAD").is_err());

        match resolve_auto_scope(dir.path()) {
            ScopeSelection::Range(range) => assert_eq!(range, "main..HEAD"),
            other => panic!("expected fallback Range(\"main..HEAD\"), got {other:?}"),
        }

        // Explicit triple-dot range with no common ancestor surfaces an error cleanly.
        let err = collect_scope(
            dir.path(),
            ScopeSelection::Range("main...HEAD".to_string()),
            &[],
            &[],
            50_000,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Failed to resolve merge-base for git range 'main...HEAD'")
        );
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

    #[test]
    fn read_safe_snapshot_enforces_containment_and_secret_checks() {
        let parent = tempdir().unwrap();
        let repo = parent.path().join("repo");
        let sibling = parent.path().join("repo-sibling");
        std::fs::create_dir_all(repo.join("sub")).unwrap();
        std::fs::create_dir_all(repo.join("certs")).unwrap();
        std::fs::create_dir_all(&sibling).unwrap();

        let outside_file = parent.path().join("outside.txt");
        let sibling_file = sibling.join("leak.txt");
        let in_repo_file = repo.join("README.md");
        let env_file = repo.join(".env");
        let pem_file = repo.join("certs/server.pem");

        std::fs::write(&outside_file, "outside secret data\n").unwrap();
        std::fs::write(&sibling_file, "sibling prefix trap\n").unwrap();
        std::fs::write(&in_repo_file, "# Safe Readme\n").unwrap();
        std::fs::write(&env_file, "APP_ENV=test\n").unwrap();
        std::fs::write(&pem_file, "fake cert payload\n").unwrap();

        // Legitimate in-repo relative path succeeds.
        let ok = read_safe_snapshot(&repo, "README.md", 1_000).unwrap();
        assert_eq!(ok.path, "README.md");
        assert!(ok.content.contains("# Safe Readme"));

        // Direct secret files are rejected.
        assert!(read_safe_snapshot(&repo, ".env", 1_000).is_none());
        assert!(read_safe_snapshot(&repo, "certs/server.pem", 1_000).is_none());

        // Relative `../` traversals escaping the repo (including sibling prefix trap) are rejected.
        assert!(read_safe_snapshot(&repo, "../outside.txt", 1_000).is_none());
        assert!(read_safe_snapshot(&repo, "sub/../../outside.txt", 1_000).is_none());
        assert!(read_safe_snapshot(&repo, "../repo-sibling/leak.txt", 1_000).is_none());

        // Absolute paths (both outside and inside the repo) are rejected.
        let outside_abs = outside_file.to_string_lossy().into_owned();
        let in_repo_abs = in_repo_file.to_string_lossy().into_owned();
        assert!(read_safe_snapshot(&repo, &outside_abs, 1_000).is_none());
        assert!(read_safe_snapshot(&repo, &in_repo_abs, 1_000).is_none());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            symlink(&outside_file, repo.join("escape_link.txt")).unwrap();
            symlink(&env_file, repo.join("notes.md")).unwrap();
            symlink(&pem_file, repo.join("cert_link.txt")).unwrap();
            symlink(&in_repo_file, repo.join(".env.symlink")).unwrap();
            symlink(&in_repo_file, repo.join("safe_link.md")).unwrap();

            // Symlinks pointing outside the repo or to secret files are rejected.
            assert!(read_safe_snapshot(&repo, "escape_link.txt", 1_000).is_none());
            assert!(read_safe_snapshot(&repo, "notes.md", 1_000).is_none());
            assert!(read_safe_snapshot(&repo, "cert_link.txt", 1_000).is_none());
            // Secret-named symlink is rejected even when pointing at a non-secret in-repo file.
            assert!(read_safe_snapshot(&repo, ".env.symlink", 1_000).is_none());
            // Safe in-repo symlink pointing at a non-secret in-repo file is permitted.
            let safe = read_safe_snapshot(&repo, "safe_link.md", 1_000).unwrap();
            assert!(safe.content.contains("# Safe Readme"));
        }
    }

    #[cfg(unix)]
    fn create_paths_scope_symlinks(
        repo: &Path,
        outside_file: &Path,
        outside_dir: &Path,
        safe_src: &Path,
        env_file: &Path,
        pem_file: &Path,
    ) -> Vec<String> {
        use std::os::unix::fs::symlink;

        symlink(outside_file, repo.join("escape_link.txt")).unwrap();
        symlink(outside_dir, repo.join("escape_dir_link")).unwrap();
        symlink(env_file, repo.join("notes.md")).unwrap();
        symlink(pem_file, repo.join("cert_link.txt")).unwrap();
        symlink(safe_src, repo.join(".env.alias")).unwrap();
        symlink(env_file, repo.join("docs/nested_env_link.md")).unwrap();
        symlink(outside_file, repo.join("docs/nested_escape_link.txt")).unwrap();

        [
            "escape_link.txt",
            "escape_dir_link",
            "notes.md",
            "cert_link.txt",
            ".env.alias",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }

    #[cfg(not(unix))]
    fn create_paths_scope_symlinks(
        _repo: &Path,
        _outside_file: &Path,
        _outside_dir: &Path,
        _safe_src: &Path,
        _env_file: &Path,
        _pem_file: &Path,
    ) -> Vec<String> {
        Vec::new()
    }

    #[test]
    fn collect_paths_scope_excludes_traversals_absolute_and_secret_or_external_symlinks() {
        let parent = tempdir().unwrap();
        let repo = parent.path().join("repo");
        let outside_dir = parent.path().join("outside_dir");
        for dir in [
            repo.join("src"),
            repo.join("docs"),
            repo.join("certs"),
            outside_dir.clone(),
        ] {
            std::fs::create_dir_all(dir).unwrap();
        }

        let outside_file = parent.path().join("outside.txt");
        let safe_src = repo.join("src/lib.rs");
        let env_file = repo.join(".env");
        let pem_file = repo.join("certs/server.pem");
        std::fs::write(&outside_file, "top secret outside file\n").unwrap();
        std::fs::write(outside_dir.join("external.txt"), "external file\n").unwrap();
        std::fs::write(&safe_src, "pub fn ok() -> bool { true }\n").unwrap();
        std::fs::write(repo.join("docs/guide.md"), "# Guide\n").unwrap();
        std::fs::write(&env_file, "APP_ENV=test\n").unwrap();
        std::fs::write(&pem_file, "pem key contents\n").unwrap();

        let unix_paths = create_paths_scope_symlinks(
            &repo,
            &outside_file,
            &outside_dir,
            &safe_src,
            &env_file,
            &pem_file,
        );
        let requested_paths: Vec<String> = [
            "src/lib.rs",
            "docs",
            "../outside.txt",
            "docs/../../outside.txt",
            "../outside_dir",
            ".env",
            "certs/server.pem",
        ]
        .into_iter()
        .map(String::from)
        .chain([
            outside_file.to_string_lossy().into_owned(),
            outside_dir.to_string_lossy().into_owned(),
        ])
        .chain(unix_paths)
        .collect();

        let ignore_set = build_globset(&[]).unwrap();
        let scope = collect_paths_scope(
            &repo,
            &requested_paths,
            "HEAD",
            &ignore_set,
            Vec::new(),
            50_000,
        )
        .unwrap();

        assert_eq!(scope.changed_files, vec!["docs/guide.md", "src/lib.rs"]);
        let snapshot_paths: Vec<&str> = scope
            .file_snapshots
            .iter()
            .map(|s| s.path.as_str())
            .collect();
        assert_eq!(snapshot_paths, vec!["docs/guide.md", "src/lib.rs"]);
    }

    #[test]
    fn collect_paths_scope_allows_dot_when_repo_dir_matches_secret_pattern() {
        let parent = tempdir().unwrap();
        let key_named_repo = parent.path().join("service.key");
        std::fs::create_dir_all(&key_named_repo).unwrap();
        std::fs::write(key_named_repo.join("lib.rs"), "pub fn works() {}\n").unwrap();
        std::fs::write(key_named_repo.join(".env"), "APP_ENV=test\n").unwrap();

        let ignore_set = build_globset(&[]).unwrap();
        let dot_scope = collect_paths_scope(
            &key_named_repo,
            &[".".to_string()],
            "HEAD",
            &ignore_set,
            Vec::new(),
            50_000,
        )
        .unwrap();
        assert_eq!(dot_scope.changed_files, vec!["lib.rs"]);
    }

    #[test]
    fn collect_context_files_rejects_escape_and_secret_targets() {
        let parent = tempdir().unwrap();
        let repo = parent.path().join("repo");
        std::fs::create_dir_all(repo.join("certs")).unwrap();

        let outside_file = parent.path().join("outside.env");
        let readme = repo.join("README.md");
        let env_file = repo.join(".env");
        let pem_file = repo.join("certs/key.pem");

        std::fs::write(&outside_file, "OUTSIDE=1\n").unwrap();
        std::fs::write(&readme, "# Repo\n").unwrap();
        std::fs::write(&env_file, "APP_ENV=test\n").unwrap();
        std::fs::write(&pem_file, "PEM=1\n").unwrap();

        let base_names = vec![
            "README.md".to_string(),
            "../outside.env".to_string(),
            outside_file.to_string_lossy().into_owned(),
            ".env".to_string(),
            "certs/key.pem".to_string(),
        ];

        let unix_names: Vec<String> = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::symlink;

                symlink(&env_file, repo.join("AGENTS.md")).unwrap();
                symlink(&pem_file, repo.join("CLAUDE.md")).unwrap();
                symlink(&outside_file, repo.join("CONTRIBUTING.md")).unwrap();
                vec![
                    "AGENTS.md".to_string(),
                    "CLAUDE.md".to_string(),
                    "CONTRIBUTING.md".to_string(),
                ]
            }
            #[cfg(not(unix))]
            {
                Vec::new()
            }
        };

        let names: Vec<String> = base_names.into_iter().chain(unix_names).collect();

        let context = collect_context_files(&repo, &names, 20_000);
        assert_eq!(context.len(), 1);
        assert_eq!(context[0].path, "README.md");
    }
}
