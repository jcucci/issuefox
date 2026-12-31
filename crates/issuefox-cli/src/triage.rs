use std::fmt;
use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use inquire::validator::Validation;
use inquire::{InquireError, Select, Text};
use owo_colors::OwoColorize;
use tempfile::Builder;

use issuefox_core::ci::{ScanReport, format_cost_usd, format_token_usage_summary};
use issuefox_core::scoring::{
    Quadrant, ScoredSuggestion, build_issue_labels, render_issue_body, render_issue_comment_body,
};
use issuefox_core::state::DismissalStore;
use issuefox_core::tracker::{
    CreatedIssue, ExistingIssue, IssueComment, IssueTracker, NewIssueRequest,
};

#[derive(Debug, Default)]
pub struct TriageOutcome {
    pub created: Vec<CreatedIssue>,
    pub commented: Vec<IssueComment>,
    pub skipped: usize,
    pub dismissed: usize,
}

pub struct TriageParams<'a> {
    pub repo_root: &'a Path,
    pub suggestions: &'a [ScoredSuggestion],
    pub existing_issues: &'a [ExistingIssue],
    pub base_labels: &'a [String],
    pub head_sha: &'a str,
    pub scope_label: &'a str,
    pub dry_run: bool,
    pub tracker: Option<&'a dyn IssueTracker>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum TriageAction {
    Approve { dry_run: bool },
    MergeRelated { issue_number: u64, dry_run: bool },
    MergeManual { has_related: bool, dry_run: bool },
    EditAndCreate,
    Skip,
    Dismiss,
    Quit,
}

impl fmt::Display for TriageAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Approve { dry_run: true } => write!(f, "Approve (dry-run preview)"),
            Self::Approve { dry_run: false } => write!(f, "Approve & create issue"),
            Self::MergeRelated {
                issue_number,
                dry_run: true,
            } => write!(
                f,
                "[m] Merge as comment on #{issue_number} (dry-run preview)"
            ),
            Self::MergeRelated {
                issue_number,
                dry_run: false,
            } => write!(f, "[m] Merge as comment on #{issue_number}"),
            Self::MergeManual {
                has_related: false,
                dry_run: true,
            } => write!(
                f,
                "[m] Merge as comment on existing issue... (dry-run preview)"
            ),
            Self::MergeManual {
                has_related: false,
                dry_run: false,
            } => write!(f, "[m] Merge as comment on existing issue..."),
            Self::MergeManual {
                has_related: true,
                dry_run: true,
            } => write!(f, "Merge as comment on another issue... (dry-run preview)"),
            Self::MergeManual {
                has_related: true,
                dry_run: false,
            } => write!(f, "Merge as comment on another issue..."),
            Self::EditAndCreate => write!(f, "Edit in $EDITOR, then create"),
            Self::Skip => write!(f, "Skip for now"),
            Self::Dismiss => write!(f, "Dismiss forever (remember fingerprint)"),
            Self::Quit => write!(f, "Quit triage"),
        }
    }
}

fn build_triage_actions(related_issue: Option<u64>, dry_run: bool) -> Vec<TriageAction> {
    let mut actions = vec![TriageAction::Approve { dry_run }];
    if let Some(issue_number) = related_issue.filter(|&n| n >= 1) {
        actions.push(TriageAction::MergeRelated {
            issue_number,
            dry_run,
        });
        actions.push(TriageAction::MergeManual {
            has_related: true,
            dry_run,
        });
    } else {
        actions.push(TriageAction::MergeManual {
            has_related: false,
            dry_run,
        });
    }
    actions.push(TriageAction::EditAndCreate);
    actions.push(TriageAction::Skip);
    actions.push(TriageAction::Dismiss);
    actions.push(TriageAction::Quit);
    actions
}

fn format_related_issue(related_issue: Option<u64>, existing_issues: &[ExistingIssue]) -> String {
    match related_issue.filter(|&n| n >= 1) {
        None => "none".to_string(),
        Some(n) => match existing_issues.iter().find(|i| i.number == n) {
            Some(issue) => {
                let state = if issue.state != "open" {
                    format!(" [{}]", issue.state)
                } else {
                    String::new()
                };
                let title = truncate_title(&issue.title, 50);
                format!("#{n}{state} ({title})")
            }
            None => format!("#{n}"),
        },
    }
}

fn truncate_title(title: &str, max_chars: usize) -> String {
    let count = title.chars().count();
    if count <= max_chars {
        title.to_string()
    } else {
        let truncated: String = title.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{truncated}…")
    }
}

pub fn print_suggestion_card(
    index: usize,
    total: usize,
    s: &ScoredSuggestion,
    existing_issues: &[ExistingIssue],
) {
    let rule = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━";
    println!("\n{}", rule.dimmed());
    println!(
        " {} {}",
        format!("[{}/{}]", index + 1, total).bold().cyan(),
        s.title.bold()
    );

    let related = format_related_issue(s.related_issue, existing_issues);
    let fp_short = &s.fingerprint[..8.min(s.fingerprint.len())];
    println!(
        "       Category: {} | Related: {} | FP: {}",
        s.category.yellow(),
        related.dimmed(),
        fp_short.dimmed()
    );

    let badge = format_quadrant_badge(s.quadrant);
    println!(
        "       Human Value: {}/10  |  AI Readiness: {}/10  →  {}",
        s.human_value.to_string().bold(),
        s.ai_readiness.to_string().bold(),
        badge
    );

    if !s.witty_rationale.is_empty() {
        println!("       Why: \"{}\"", s.witty_rationale.italic());
    }
    println!("{}", rule.dimmed());

    if !s.evidence.is_empty() {
        println!(" {}", "Evidence:".bold());
        for ev in &s.evidence {
            println!("   • {}", ev.cyan());
        }
    }

    println!(" {}", "Summary:".bold());
    for line in s.summary.lines() {
        println!("   {line}");
    }

    if !s.why_it_matters.is_empty() {
        println!(" {}", "Why It Matters:".bold());
        for line in s.why_it_matters.lines() {
            println!("   {line}");
        }
    }

    if !s.acceptance_criteria.is_empty() {
        println!(" {}", "Acceptance Criteria:".bold());
        for ac in &s.acceptance_criteria {
            let cleaned = ac.trim_start_matches("- [ ] ").trim_start_matches("- ");
            println!("   - [ ] {cleaned}");
        }
    }
    println!();
}

pub fn render_tty_report(report: &ScanReport) {
    if report.suggestions.is_empty() {
        println!(
            "No high-signal follow-up issues found for {}.",
            report.scope
        );
    } else {
        for (idx, s) in report.suggestions.iter().enumerate() {
            print_suggestion_card(idx, report.suggestions.len(), s, &[]);
        }
        if !report.created.is_empty() {
            println!(
                "Created {} issue(s){}:",
                report.created.len(),
                if report.dry_run { " (dry-run)" } else { "" }
            );
            for c in &report.created {
                println!("  • #{}: {} ({})", c.number, c.title, c.html_url);
            }
        }
    }

    if !report.token_usage.is_empty() {
        let cost_part = report
            .estimated_cost_usd
            .map(|c| format!(" | Est. cost: {}", format_cost_usd(c)))
            .unwrap_or_default();
        println!(
            "{}",
            format!(
                "Tokens: {}{}",
                format_token_usage_summary(report.token_usage),
                cost_part
            )
            .dimmed()
        );
    }
    if let Some(ref note) = report.budget_guard_note {
        println!("{}", format!("Budget guard: {note}").yellow());
    }
}

fn format_quadrant_badge(q: Quadrant) -> String {
    match q {
        Quadrant::PrimeBotSnack => format!("{}", q.display_name().bright_green().bold()),
        Quadrant::ArchitectQuest => format!("{}", q.display_name().bright_cyan().bold()),
        Quadrant::BackgroundPolish => format!("{}", q.display_name().yellow().bold()),
        Quadrant::CertifiedYakShave => format!("{}", q.display_name().dimmed()),
    }
}

pub async fn run_interactive_triage(
    params: &TriageParams<'_>,
    dismissals: &mut DismissalStore,
) -> Result<TriageOutcome> {
    let TriageParams {
        repo_root,
        suggestions,
        existing_issues,
        base_labels,
        head_sha,
        scope_label,
        dry_run,
        tracker,
    } = *params;
    let mut outcome = TriageOutcome::default();

    for (idx, suggestion) in suggestions.iter().enumerate() {
        print_suggestion_card(idx, suggestions.len(), suggestion, existing_issues);

        loop {
            let options = build_triage_actions(suggestion.related_issue, dry_run);
            let choice = Select::new("Action:", options)
                .with_help_message(
                    "Use ↑↓ arrows or type to filter (e.g. 'm' to merge), then Enter",
                )
                .prompt();

            match choice {
                Ok(TriageAction::Approve { .. }) => {
                    let req = NewIssueRequest {
                        title: suggestion.title.clone(),
                        body: render_issue_body(suggestion, head_sha, scope_label),
                        labels: build_issue_labels(base_labels, suggestion),
                    };
                    if try_create_or_preview(&req, dry_run, tracker, &mut outcome).await {
                        break;
                    }
                }
                Ok(TriageAction::MergeRelated { issue_number, .. }) => {
                    if try_comment_or_preview(
                        issue_number,
                        suggestion,
                        head_sha,
                        scope_label,
                        dry_run,
                        tracker,
                        &mut outcome,
                    )
                    .await
                    {
                        break;
                    }
                }
                Ok(TriageAction::MergeManual { .. }) => match prompt_issue_number() {
                    PromptIssueResult::Selected(issue_number) => {
                        if try_comment_or_preview(
                            issue_number,
                            suggestion,
                            head_sha,
                            scope_label,
                            dry_run,
                            tracker,
                            &mut outcome,
                        )
                        .await
                        {
                            break;
                        }
                    }
                    PromptIssueResult::Back => continue,
                    PromptIssueResult::Quit => return Ok(outcome),
                },
                Ok(TriageAction::EditAndCreate) => {
                    let initial_body = render_issue_body(suggestion, head_sha, scope_label);
                    let initial_labels = build_issue_labels(base_labels, suggestion);
                    match edit_issue_in_editor(&suggestion.title, &initial_labels, &initial_body)? {
                        Some(edited) => {
                            if try_create_or_preview(&edited, dry_run, tracker, &mut outcome).await
                            {
                                break;
                            }
                        }
                        None => {
                            println!("{}", "Edit aborted (empty title); skipped.".yellow());
                            outcome.skipped += 1;
                            break;
                        }
                    }
                }
                Ok(TriageAction::Skip) => {
                    outcome.skipped += 1;
                    break;
                }
                Ok(TriageAction::Dismiss) => {
                    dismissals.dismiss(
                        suggestion.fingerprint.clone(),
                        suggestion.title.clone(),
                        suggestion.category.clone(),
                    );
                    dismissals.save(repo_root)?;
                    let fp_short = &suggestion.fingerprint[..8.min(suggestion.fingerprint.len())];
                    println!(
                        "{}",
                        format!(
                            "Dismissed '{}' (fp: {}). Saved to .issuefox/dismissed.json.",
                            suggestion.title, fp_short
                        )
                        .dimmed()
                    );
                    outcome.dismissed += 1;
                    break;
                }
                Ok(TriageAction::Quit) | Err(_) => {
                    return Ok(outcome);
                }
            }
        }
    }

    Ok(outcome)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromptIssueResult {
    Selected(u64),
    Back,
    Quit,
}

fn extract_issue_digits(trimmed: &str) -> Option<&str> {
    if let Some(rest) = trimmed.strip_prefix('#') {
        return Some(rest.trim());
    }
    if let Some((prefix, num)) = trimmed.split_once('-') {
        let valid_prefix = prefix.chars().all(|c| c.is_ascii_alphanumeric())
            && prefix.chars().any(|c| c.is_ascii_alphabetic());
        return valid_prefix.then_some(num);
    }
    Some(trimmed)
}

fn parse_issue_number_input(raw: &str) -> std::result::Result<Option<u64>, String> {
    const ERR_MSG: &str = "Enter a positive issue number or key (e.g. 42, #42, or ENG-42), or leave empty to go back.";

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    extract_issue_digits(trimmed)
        .filter(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|d| d.parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .map(Some)
        .ok_or_else(|| ERR_MSG.to_string())
}

fn prompt_issue_number() -> PromptIssueResult {
    let prompt = Text::new("Target issue number (e.g. 42, #42, or ENG-42; leave empty to cancel):")
        .with_help_message("Enter an issue number or key to append this suggestion as a comment")
        .with_validator(|input: &str| match parse_issue_number_input(input) {
            Ok(_) => Ok(Validation::Valid),
            Err(msg) => Ok(Validation::Invalid(msg.into())),
        })
        .prompt();

    match prompt {
        Ok(raw) => match parse_issue_number_input(&raw) {
            Ok(Some(n)) => PromptIssueResult::Selected(n),
            Ok(None) | Err(_) => PromptIssueResult::Back,
        },
        Err(InquireError::OperationCanceled) => PromptIssueResult::Back,
        Err(_) => PromptIssueResult::Quit,
    }
}

async fn try_comment_or_preview(
    issue_number: u64,
    suggestion: &ScoredSuggestion,
    head_sha: &str,
    scope_label: &str,
    dry_run: bool,
    tracker: Option<&dyn IssueTracker>,
    outcome: &mut TriageOutcome,
) -> bool {
    let body = render_issue_comment_body(suggestion, head_sha, scope_label);
    match comment_or_preview(
        issue_number,
        &suggestion.title,
        &body,
        dry_run,
        tracker,
        outcome,
    )
    .await
    {
        Ok(()) => true,
        Err(err) => {
            eprintln!(
                "{} Failed to comment on #{issue_number}: {err}",
                "error:".red().bold()
            );
            false
        }
    }
}

async fn comment_or_preview(
    issue_number: u64,
    title: &str,
    body: &str,
    dry_run: bool,
    tracker: Option<&dyn IssueTracker>,
    outcome: &mut TriageOutcome,
) -> Result<()> {
    if dry_run {
        println!(
            "{} Would comment on #{}: {}",
            "[dry-run]".yellow().bold(),
            issue_number,
            title.bold()
        );
        outcome.commented.push(IssueComment {
            id: 0,
            issue_number,
            html_url: "(dry-run)".into(),
            deduplicated: false,
        });
        return Ok(());
    }

    let tracker = tracker.ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot comment on issue without a configured issue tracker (or run with --dry-run)."
        )
    })?;

    let comment = tracker.comment_on_issue(issue_number, body).await?;
    if comment.deduplicated {
        println!(
            "{} Comment already exists on #{} (matching fingerprint): {}",
            "↷".yellow().bold(),
            comment.issue_number,
            comment.html_url.underline()
        );
        outcome.skipped += 1;
    } else {
        println!(
            "{} Commented on #{}: {}",
            "✓".bright_green().bold(),
            comment.issue_number,
            comment.html_url.underline()
        );
        outcome.commented.push(comment);
    }
    Ok(())
}

async fn try_create_or_preview(
    req: &NewIssueRequest,
    dry_run: bool,
    tracker: Option<&dyn IssueTracker>,
    outcome: &mut TriageOutcome,
) -> bool {
    match create_or_preview(req, dry_run, tracker, outcome).await {
        Ok(()) => true,
        Err(err) => {
            eprintln!(
                "{} Failed to create issue '{}': {err}",
                "error:".red().bold(),
                req.title
            );
            false
        }
    }
}

async fn create_or_preview(
    req: &NewIssueRequest,
    dry_run: bool,
    tracker: Option<&dyn IssueTracker>,
    outcome: &mut TriageOutcome,
) -> Result<()> {
    if dry_run {
        println!(
            "{} Would create issue: {} [labels: {}]",
            "[dry-run]".yellow().bold(),
            req.title.bold(),
            req.labels.join(", ")
        );
        outcome.created.push(CreatedIssue {
            number: 0,
            html_url: "(dry-run)".into(),
            title: req.title.clone(),
        });
        return Ok(());
    }

    let tracker = tracker.ok_or_else(|| {
        anyhow::anyhow!(
            "Cannot create issue without a configured issue tracker (or run with --dry-run)."
        )
    })?;

    let created = tracker.create_issue(req).await?;
    println!(
        "{} Created #{}: {}",
        "✓".bright_green().bold(),
        created.number,
        created.html_url.underline()
    );
    outcome.created.push(created);
    Ok(())
}

fn edit_issue_in_editor(
    title: &str,
    labels: &[String],
    body: &str,
) -> Result<Option<NewIssueRequest>> {
    let mut temp = Builder::new()
        .prefix("issuefox-")
        .suffix(".md")
        .tempfile()
        .context("Failed to create temporary file for editor")?;

    let template = format!(
        "# Edit the issue below. Save and close to create; leave Title empty to cancel.\nTitle: {title}\nLabels: {}\n---\n{body}",
        labels.join(", ")
    );
    std::io::Write::write_all(&mut temp, template.as_bytes())?;
    let path = temp.into_temp_path();

    let editor = std::env::var("VISUAL")
        .or_else(|_| std::env::var("EDITOR"))
        .unwrap_or_else(|_| "vi".to_string());

    let mut parts = editor.split_whitespace();
    let bin = parts.next().unwrap_or("vi");
    let mut cmd = Command::new(bin);
    for arg in parts {
        cmd.arg(arg);
    }
    cmd.arg(&path);

    let status = cmd
        .status()
        .with_context(|| format!("Failed to launch editor '{editor}'"))?;
    if !status.success() {
        return Ok(None);
    }

    let edited = std::fs::read_to_string(&path)?;
    Ok(parse_edited_issue(&edited))
}

fn parse_edited_issue(raw: &str) -> Option<NewIssueRequest> {
    let mut title = String::new();
    let mut labels = Vec::new();
    let mut body_lines = Vec::new();
    let mut in_body = false;

    for line in raw.lines() {
        if !in_body {
            if line.trim_start().starts_with('#') {
                continue;
            }
            if line.trim() == "---" {
                in_body = true;
                continue;
            }
            if let Some(rest) = line.strip_prefix("Title:") {
                title = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("Labels:") {
                labels = rest
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
            }
        } else {
            body_lines.push(line);
        }
    }

    if title.is_empty() {
        return None;
    }

    Some(NewIssueRequest {
        title,
        body: body_lines.join("\n").trim().to_string(),
        labels,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use issuefox_core::scoring::{extract_fingerprint_marker, has_fingerprint_marker};
    use issuefox_core::tracker::{FetchIssuesOptions, PrComment};

    use super::*;

    struct FakeTracker {
        comments: Mutex<Vec<(u64, String, u64)>>,
        fail_create_remaining: Mutex<usize>,
        created_count: Mutex<u64>,
    }

    impl FakeTracker {
        fn new() -> Self {
            Self {
                comments: Mutex::new(Vec::new()),
                fail_create_remaining: Mutex::new(0),
                created_count: Mutex::new(0),
            }
        }

        fn failing_create_times(times: usize) -> Self {
            Self {
                comments: Mutex::new(Vec::new()),
                fail_create_remaining: Mutex::new(times),
                created_count: Mutex::new(0),
            }
        }
    }

    #[async_trait]
    impl IssueTracker for FakeTracker {
        async fn fetch_issues(&self, _opts: &FetchIssuesOptions) -> Result<Vec<ExistingIssue>> {
            Ok(Vec::new())
        }

        async fn create_issue(&self, req: &NewIssueRequest) -> Result<CreatedIssue> {
            let mut remaining = self.fail_create_remaining.lock().unwrap();
            if *remaining > 0 {
                *remaining -= 1;
                anyhow::bail!("simulated transient tracker API failure");
            }
            let mut count = self.created_count.lock().unwrap();
            *count += 1;
            let number = *count;
            Ok(CreatedIssue {
                number,
                html_url: format!("https://github.com/o/r/issues/{number}"),
                title: req.title.clone(),
            })
        }

        async fn comment_on_issue(&self, number: u64, body: &str) -> Result<IssueComment> {
            let mut guard = self.comments.lock().unwrap();
            if let Some(fp) = extract_fingerprint_marker(body)
                && let Some((_, _, existing_id)) = guard
                    .iter()
                    .find(|(n, b, _)| *n == number && has_fingerprint_marker(b, &fp))
            {
                return Ok(IssueComment {
                    id: *existing_id,
                    issue_number: number,
                    html_url: format!(
                        "https://github.com/o/r/issues/{number}#issuecomment-{existing_id}"
                    ),
                    deduplicated: true,
                });
            }

            let id = 100 + guard.len() as u64;
            guard.push((number, body.to_string(), id));
            Ok(IssueComment {
                id,
                issue_number: number,
                html_url: format!("https://github.com/o/r/issues/{number}#issuecomment-{id}"),
                deduplicated: false,
            })
        }

        async fn upsert_pr_comment(&self, pr_number: u64, _body: &str) -> Result<PrComment> {
            Ok(PrComment {
                id: pr_number,
                html_url: format!("https://github.com/o/r/pull/{pr_number}#issuecomment-1"),
                updated: false,
            })
        }
    }

    #[test]
    fn parses_edited_issue_template() {
        let raw = "# comment\nTitle: Fix race condition\nLabels: issuefox, bug\n---\n## Summary\nDetails here.\n";
        let req = parse_edited_issue(raw).unwrap();
        assert_eq!(req.title, "Fix race condition");
        assert_eq!(req.labels, vec!["issuefox", "bug"]);
        assert_eq!(req.body, "## Summary\nDetails here.");
    }

    #[test]
    fn builds_triage_actions_with_and_without_related_issue() {
        let with_related = build_triage_actions(Some(42), false);
        assert_eq!(
            with_related[1],
            TriageAction::MergeRelated {
                issue_number: 42,
                dry_run: false,
            }
        );
        assert_eq!(with_related[1].to_string(), "[m] Merge as comment on #42");
        assert_eq!(
            with_related[2],
            TriageAction::MergeManual {
                has_related: true,
                dry_run: false,
            }
        );
        assert_eq!(
            with_related[2].to_string(),
            "Merge as comment on another issue..."
        );

        let without_related = build_triage_actions(None, false);
        assert_eq!(
            without_related[1],
            TriageAction::MergeManual {
                has_related: false,
                dry_run: false,
            }
        );
        assert_eq!(
            without_related[1].to_string(),
            "[m] Merge as comment on existing issue..."
        );

        let dry_related = build_triage_actions(Some(7), true);
        assert_eq!(
            dry_related[1].to_string(),
            "[m] Merge as comment on #7 (dry-run preview)"
        );

        // Zero is treated as no related issue.
        let zero_related = build_triage_actions(Some(0), false);
        assert_eq!(
            zero_related[1],
            TriageAction::MergeManual {
                has_related: false,
                dry_run: false,
            }
        );
    }

    #[test]
    fn parses_manual_issue_number_input() {
        assert_eq!(parse_issue_number_input("").unwrap(), None);
        assert_eq!(parse_issue_number_input("   ").unwrap(), None);
        assert_eq!(parse_issue_number_input("42").unwrap(), Some(42));
        assert_eq!(parse_issue_number_input("#42").unwrap(), Some(42));
        assert_eq!(parse_issue_number_input("  #123  ").unwrap(), Some(123));
        assert_eq!(parse_issue_number_input("ENG-42").unwrap(), Some(42));
        assert_eq!(parse_issue_number_input("eng-42").unwrap(), Some(42));
        assert_eq!(parse_issue_number_input("  ENG-42  ").unwrap(), Some(42));
        assert_eq!(parse_issue_number_input("TEAM2-7").unwrap(), Some(7));
        assert_eq!(parse_issue_number_input("2FA-12").unwrap(), Some(12));
        assert_eq!(parse_issue_number_input("A-1").unwrap(), Some(1));
        assert!(parse_issue_number_input("0").is_err());
        assert!(parse_issue_number_input("#0").is_err());
        assert!(parse_issue_number_input("-5").is_err());
        assert!(parse_issue_number_input("+42").is_err());
        assert!(parse_issue_number_input("abc").is_err());
        assert!(parse_issue_number_input("ENG-0").is_err());
        assert!(parse_issue_number_input("ENG-").is_err());
        assert!(parse_issue_number_input("ENG-abc").is_err());
        assert!(parse_issue_number_input("ENG--42").is_err());
        assert!(parse_issue_number_input("ENG-42-1").is_err());
        assert!(parse_issue_number_input("ENG-+42").is_err());
        assert!(parse_issue_number_input("ENG- 42").is_err());
        assert!(parse_issue_number_input("123-42").is_err());
        assert!(parse_issue_number_input("#ENG-42").is_err());
    }

    #[test]
    fn formats_related_issue_with_existing_context() {
        let existing = vec![
            ExistingIssue {
                number: 12,
                title: "Fix retry backoff".into(),
                body: String::new(),
                state: "open".into(),
                state_reason: None,
                labels: vec![],
                html_url: "https://github.com/o/r/issues/12".into(),
                updated_at: "2026-12-01T00:00:00Z".into(),
                fingerprint: None,
            },
            ExistingIssue {
                number: 19,
                title: "Legacy parser cleanup".into(),
                body: String::new(),
                state: "closed".into(),
                state_reason: Some("completed".into()),
                labels: vec![],
                html_url: "https://github.com/o/r/issues/19".into(),
                updated_at: "2026-12-01T00:00:00Z".into(),
                fingerprint: None,
            },
        ];

        assert_eq!(format_related_issue(None, &existing), "none");
        assert_eq!(format_related_issue(Some(0), &existing), "none");
        assert_eq!(
            format_related_issue(Some(12), &existing),
            "#12 (Fix retry backoff)"
        );
        assert_eq!(
            format_related_issue(Some(19), &existing),
            "#19 [closed] (Legacy parser cleanup)"
        );
        assert_eq!(format_related_issue(Some(99), &existing), "#99");
    }

    #[tokio::test]
    async fn comment_or_preview_handles_dry_run_creation_dedup_and_missing_tracker() {
        let tracker = FakeTracker::new();
        let body = "### Follow-up: Details\n\n<!-- issuefox:fp=deadbeef12345678 -->\n";

        // Dry run records preview without calling tracker.
        let mut dry_outcome = TriageOutcome::default();
        comment_or_preview(42, "Details", body, true, Some(&tracker), &mut dry_outcome)
            .await
            .unwrap();
        assert_eq!(dry_outcome.commented.len(), 1);
        assert_eq!(dry_outcome.commented[0].issue_number, 42);
        assert_eq!(dry_outcome.commented[0].html_url, "(dry-run)");
        assert!(tracker.comments.lock().unwrap().is_empty());

        // Missing tracker without dry-run returns error.
        let mut err_outcome = TriageOutcome::default();
        let err = comment_or_preview(42, "Details", body, false, None, &mut err_outcome).await;
        assert!(err.is_err());

        // Real comment posts once, then deduplicates on rerun.
        let mut outcome = TriageOutcome::default();
        comment_or_preview(42, "Details", body, false, Some(&tracker), &mut outcome)
            .await
            .unwrap();
        assert_eq!(outcome.commented.len(), 1);
        assert_eq!(outcome.commented[0].id, 100);
        assert_eq!(outcome.skipped, 0);

        comment_or_preview(42, "Details", body, false, Some(&tracker), &mut outcome)
            .await
            .unwrap();
        assert_eq!(outcome.commented.len(), 1);
        assert_eq!(outcome.skipped, 1);

        // try_comment_or_preview recovers gracefully on errors (e.g. missing tracker / API error).
        let suggestion = ScoredSuggestion {
            title: "Details".into(),
            category: "bug".into(),
            summary: "Summary".into(),
            why_it_matters: "Why".into(),
            evidence: vec!["src/lib.rs:1".into()],
            acceptance_criteria: vec![],
            related_issue: Some(42),
            human_value: 8,
            ai_readiness: 8,
            quadrant: Quadrant::PrimeBotSnack,
            witty_rationale: String::new(),
            critique_notes: String::new(),
            fingerprint: "deadbeef12345678".into(),
        };
        let mut recovery_outcome = TriageOutcome::default();
        let succeeded = try_comment_or_preview(
            42,
            &suggestion,
            "abc1234",
            "range main..HEAD",
            false,
            None,
            &mut recovery_outcome,
        )
        .await;
        assert!(!succeeded);
        assert!(recovery_outcome.commented.is_empty());
        assert_eq!(recovery_outcome.skipped, 0);
    }

    #[tokio::test]
    async fn try_create_or_preview_handles_dry_run_missing_tracker_and_transient_error_recovery() {
        let req = NewIssueRequest {
            title: "Recover from transient failure".into(),
            body: "## Summary\nDetails".into(),
            labels: vec!["issuefox".into()],
        };

        // Dry run succeeds and records preview without calling tracker.
        let dry_tracker = FakeTracker::failing_create_times(1);
        let mut dry_outcome = TriageOutcome::default();
        assert!(try_create_or_preview(&req, true, Some(&dry_tracker), &mut dry_outcome).await);
        assert_eq!(dry_outcome.created.len(), 1);
        assert_eq!(dry_outcome.created[0].number, 0);
        assert_eq!(dry_outcome.created[0].html_url, "(dry-run)");
        assert_eq!(*dry_tracker.created_count.lock().unwrap(), 0);

        // Missing tracker without dry-run returns false without mutating outcome.
        let mut missing_outcome = TriageOutcome::default();
        assert!(!try_create_or_preview(&req, false, None, &mut missing_outcome).await);
        assert!(missing_outcome.created.is_empty());

        // Transient API error returns false so caller can stay in loop and retry successfully.
        let flaky_tracker = FakeTracker::failing_create_times(1);
        let mut outcome = TriageOutcome::default();
        assert!(!try_create_or_preview(&req, false, Some(&flaky_tracker), &mut outcome).await);
        assert!(outcome.created.is_empty());

        assert!(try_create_or_preview(&req, false, Some(&flaky_tracker), &mut outcome).await);
        assert_eq!(outcome.created.len(), 1);
        assert_eq!(outcome.created[0].number, 1);
        assert_eq!(outcome.created[0].title, req.title);
    }
}
