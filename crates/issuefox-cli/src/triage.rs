use std::path::Path;
use std::process::Command;

use anyhow::{Context, Result};
use inquire::Select;
use owo_colors::OwoColorize;
use tempfile::Builder;

use issuefox_core::ci::{ScanReport, format_cost_usd, format_token_count};
use issuefox_core::scoring::{Quadrant, ScoredSuggestion, build_issue_labels, render_issue_body};
use issuefox_core::state::DismissalStore;
use issuefox_core::tracker::{CreatedIssue, IssueTracker, NewIssueRequest};

#[derive(Debug, Default)]
pub struct TriageOutcome {
    pub created: Vec<CreatedIssue>,
    pub skipped: usize,
    pub dismissed: usize,
}

pub struct TriageParams<'a> {
    pub repo_root: &'a Path,
    pub suggestions: &'a [ScoredSuggestion],
    pub base_labels: &'a [String],
    pub head_sha: &'a str,
    pub scope_label: &'a str,
    pub dry_run: bool,
    pub tracker: Option<&'a dyn IssueTracker>,
}

pub fn print_suggestion_card(index: usize, total: usize, s: &ScoredSuggestion) {
    let rule = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━";
    println!("\n{}", rule.dimmed());
    println!(
        " {} {}",
        format!("[{}/{}]", index + 1, total).bold().cyan(),
        s.title.bold()
    );

    let related = s
        .related_issue
        .map(|n| format!("#{n}"))
        .unwrap_or_else(|| "none".to_string());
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
            print_suggestion_card(idx, report.suggestions.len(), s);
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
                "Tokens: {} in / {} out ({} total){}",
                format_token_count(report.token_usage.input_tokens),
                format_token_count(report.token_usage.output_tokens),
                format_token_count(report.token_usage.total_tokens()),
                cost_part
            )
            .dimmed()
        );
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
        base_labels,
        head_sha,
        scope_label,
        dry_run,
        tracker,
    } = *params;
    let mut outcome = TriageOutcome::default();

    for (idx, suggestion) in suggestions.iter().enumerate() {
        print_suggestion_card(idx, suggestions.len(), suggestion);

        let approve_label = if dry_run {
            "Approve (dry-run preview)"
        } else {
            "Approve & create GitHub issue"
        };
        let options = vec![
            approve_label,
            "Edit in $EDITOR, then create",
            "Skip for now",
            "Dismiss forever (remember fingerprint)",
            "Quit triage",
        ];

        let choice = Select::new("Action:", options)
            .with_help_message("Use ↑↓ arrows and Enter")
            .prompt();

        match choice {
            Ok(sel) if sel == approve_label => {
                let req = NewIssueRequest {
                    title: suggestion.title.clone(),
                    body: render_issue_body(suggestion, head_sha, scope_label),
                    labels: build_issue_labels(base_labels, suggestion),
                };
                create_or_preview(&req, dry_run, tracker, &mut outcome).await?;
            }
            Ok("Edit in $EDITOR, then create") => {
                let initial_body = render_issue_body(suggestion, head_sha, scope_label);
                let initial_labels = build_issue_labels(base_labels, suggestion);
                match edit_issue_in_editor(&suggestion.title, &initial_labels, &initial_body)? {
                    Some(edited) => {
                        create_or_preview(&edited, dry_run, tracker, &mut outcome).await?;
                    }
                    None => {
                        println!("{}", "Edit aborted (empty title); skipped.".yellow());
                        outcome.skipped += 1;
                    }
                }
            }
            Ok("Skip for now") => {
                outcome.skipped += 1;
            }
            Ok("Dismiss forever (remember fingerprint)") => {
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
            }
            Ok("Quit triage") | Err(_) => {
                break;
            }
            Ok(_) => {}
        }
    }

    Ok(outcome)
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
            "Cannot create GitHub issue without a configured GitHub token/repo (or run with --dry-run)."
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
    use super::*;

    #[test]
    fn parses_edited_issue_template() {
        let raw = "# comment\nTitle: Fix race condition\nLabels: issuefox, bug\n---\n## Summary\nDetails here.\n";
        let req = parse_edited_issue(raw).unwrap();
        assert_eq!(req.title, "Fix race condition");
        assert_eq!(req.labels, vec!["issuefox", "bug"]);
        assert_eq!(req.body, "## Summary\nDetails here.");
    }
}
