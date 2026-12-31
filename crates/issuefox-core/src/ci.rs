use std::collections::HashSet;
use std::sync::LazyLock;

use anyhow::Result;
use regex::Regex;
use serde::Serialize;

use crate::config::CiConfig;
use crate::llm::TokenUsage;
use crate::scoring::{ScoredSuggestion, build_issue_labels, render_issue_body};
use crate::tracker::{
    CreatedIssue, ExistingIssue, IssueTracker, NewIssueRequest, PR_COMMENT_MARKER, PrComment,
};

pub const MAX_PR_COMMENT_CHARS: usize = 65_536;

static CLOSING_DETAILS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)</details\s*>").expect("valid regex"));

#[derive(Debug, Clone, Serialize)]
pub struct ScanReport {
    pub scope: String,
    pub head_sha: String,
    pub provider: String,
    pub model: String,
    pub scorer_model: String,
    pub dry_run: bool,
    pub suggestions: Vec<ScoredSuggestion>,
    pub created: Vec<CreatedIssue>,
    pub below_ci_threshold: usize,
    pub capped_by_max_create: usize,
    #[serde(default)]
    pub token_usage: TokenUsage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_guard_note: Option<String>,
}

pub fn format_token_count(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().enumerate() {
        if idx > 0 && (s.len() - idx).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Formats token usage with optional cached-input and thinking-token breakdowns when non-zero.
pub fn format_token_usage_summary(usage: TokenUsage) -> String {
    let input_part = if usage.cached_input_tokens > 0 {
        format!(
            "{} input ({} cached)",
            format_token_count(usage.input_tokens),
            format_token_count(usage.cached_input_tokens)
        )
    } else {
        format!("{} input", format_token_count(usage.input_tokens))
    };

    let output_part = if usage.thoughts_tokens > 0 {
        format!(
            "{} output ({} thinking)",
            format_token_count(usage.output_tokens),
            format_token_count(usage.thoughts_tokens)
        )
    } else {
        format!("{} output", format_token_count(usage.output_tokens))
    };

    format!(
        "{input_part} / {output_part} ({} total)",
        format_token_count(usage.total_tokens())
    )
}

pub fn format_cost_usd(cost: f64) -> String {
    if cost < 1.0 {
        format!("${cost:.4}")
    } else {
        format!("${cost:.2}")
    }
}

pub struct CiCreationParams<'a> {
    pub suggestions: &'a [ScoredSuggestion],
    pub existing_issues: &'a [ExistingIssue],
    pub ci: &'a CiConfig,
    pub base_labels: &'a [String],
    pub head_sha: &'a str,
    pub scope_label: &'a str,
    pub dry_run: bool,
    pub tracker: Option<&'a dyn IssueTracker>,
}

pub async fn run_ci_creation(
    params: &CiCreationParams<'_>,
) -> Result<(Vec<CreatedIssue>, usize, usize)> {
    let CiCreationParams {
        suggestions,
        existing_issues,
        ci,
        base_labels,
        head_sha,
        scope_label,
        dry_run,
        tracker,
    } = *params;

    let existing_fps: HashSet<&str> = existing_issues
        .iter()
        .filter_map(|i| i.fingerprint.as_deref())
        .collect();

    let mut created = Vec::new();
    let mut below_threshold = 0usize;
    let mut capped = 0usize;

    for suggestion in suggestions {
        let meets_human = suggestion.human_value >= ci.auto_create_min_human_score;
        let meets_ai = ci
            .auto_create_min_ai_score
            .map(|min| suggestion.ai_readiness >= min)
            .unwrap_or(true);

        if !meets_human || !meets_ai {
            below_threshold += 1;
            continue;
        }

        if existing_fps.contains(suggestion.fingerprint.as_str()) {
            continue;
        }

        if !ci.auto_create {
            continue;
        }

        if created.len() >= ci.max_create {
            capped += 1;
            continue;
        }

        let req = NewIssueRequest {
            title: suggestion.title.clone(),
            body: render_issue_body(suggestion, head_sha, scope_label),
            labels: build_issue_labels(base_labels, suggestion),
        };

        if dry_run {
            created.push(CreatedIssue {
                number: 0,
                html_url: "(dry-run)".into(),
                title: req.title,
            });
        } else {
            let tracker = tracker.ok_or_else(|| {
                anyhow::anyhow!(
                    "CI auto-creation requires configured tracker credentials and target (e.g. GITHUB_TOKEN + repo, GITLAB_TOKEN + project, or LINEAR_API_KEY + team), or pass --no-create / --dry-run."
                )
            })?;
            let issue = tracker.create_issue(&req).await?;
            created.push(issue);
        }
    }

    Ok((created, below_threshold, capped))
}

pub fn render_markdown(report: &ScanReport) -> String {
    let mut out = String::new();
    out.push_str("## IssueFox Scan Summary\n\n");
    out.push_str(&format!(
        "- **Scope:** {} (`{}`)\n- **Provider:** `{}` (scout: `{}`, skeptic: `{}`)\n- **Suggestions surfaced:** {}\n- **Issues created:** {}{}\n",
        report.scope,
        report.head_sha,
        report.provider,
        report.model,
        report.scorer_model,
        report.suggestions.len(),
        report.created.len(),
        if report.dry_run { " *(dry-run)*" } else { "" },
    ));
    if !report.token_usage.is_empty() {
        out.push_str(&format!(
            "- **Token usage:** {}\n",
            format_token_usage_summary(report.token_usage),
        ));
    }
    if let Some(cost) = report.estimated_cost_usd {
        out.push_str(&format!(
            "- **Estimated cost:** {}\n",
            format_cost_usd(cost)
        ));
    }
    if let Some(ref note) = report.budget_guard_note {
        out.push_str(&format!("- **Budget guard:** {note}\n"));
    }
    out.push('\n');

    if report.suggestions.is_empty() {
        out.push_str("_No high-signal follow-up issues found for this scope. Nice work!_\n");
        return out;
    }

    append_suggestions_table(&mut out, report);

    out.push('\n');
    for (idx, s) in report.suggestions.iter().enumerate() {
        out.push_str(&format!(
            "<details>\n<summary>{}. {} ({})</summary>\n\n",
            idx + 1,
            sanitize_details_content(&s.title),
            s.quadrant.display_name()
        ));
        if !s.witty_rationale.is_empty() {
            out.push_str(&format!(
                "> {}\n\n",
                sanitize_details_content(&s.witty_rationale)
            ));
        }
        out.push_str(&format!("{}\n\n", sanitize_details_content(&s.summary)));
        if !s.evidence.is_empty() {
            out.push_str("**Evidence:**\n");
            for ev in &s.evidence {
                out.push_str(&format!("- `{}`\n", sanitize_details_content(ev)));
            }
            out.push('\n');
        }
        if !s.acceptance_criteria.is_empty() {
            out.push_str("**Acceptance Criteria:**\n");
            for ac in &s.acceptance_criteria {
                let cleaned = ac.trim_start_matches("- [ ] ").trim_start_matches("- ");
                out.push_str(&format!("- [ ] {}\n", sanitize_details_content(cleaned)));
            }
            out.push('\n');
        }
        out.push_str("</details>\n\n");
    }

    out
}

pub fn render_pr_comment(report: &ScanReport) -> String {
    let mut out = String::new();
    out.push_str(PR_COMMENT_MARKER);
    out.push('\n');
    out.push_str("## IssueFox Follow-Up Suggestions\n\n");

    if report.suggestions.is_empty() {
        out.push_str(&format!(
            "_No high-signal follow-up issues found for {} (`{}`). Nice work!_\n",
            report.scope, report.head_sha
        ));
        return out;
    }

    let total = report.suggestions.len();
    let created_count = report.created.len();
    let review_count = total.saturating_sub(created_count);
    let dry_run_suffix = if report.dry_run { " *(dry-run)*" } else { "" };

    out.push_str(&format!(
        "Scouted **{}** (`{}`): **{}** suggestion(s) surfaced · **{}** auto-created{} · **{}** suggested for review.\n\n",
        report.scope, report.head_sha, total, created_count, dry_run_suffix, review_count
    ));

    out.push_str(&format!(
        "<details>\n<summary>View {} follow-up suggestion(s) ({} auto-created, {} for review)</summary>\n\n",
        total, created_count, review_count
    ));

    append_suggestions_table(&mut out, report);

    out.push('\n');
    for (idx, s) in report.suggestions.iter().enumerate() {
        out.push_str(&format!(
            "### {}. {} ({})\n\n",
            idx + 1,
            sanitize_details_content(&s.title),
            s.quadrant.display_name()
        ));
        if !s.witty_rationale.is_empty() {
            out.push_str(&format!(
                "> {}\n\n",
                sanitize_details_content(&s.witty_rationale)
            ));
        }
        out.push_str(&format!("{}\n\n", sanitize_details_content(&s.summary)));
        if !s.why_it_matters.is_empty() {
            out.push_str(&format!(
                "**Why It Matters:** {}\n\n",
                sanitize_details_content(&s.why_it_matters)
            ));
        }
        if !s.evidence.is_empty() {
            out.push_str("**Evidence:**\n");
            for ev in &s.evidence {
                out.push_str(&format!("- `{}`\n", sanitize_details_content(ev)));
            }
            out.push('\n');
        }
        if !s.acceptance_criteria.is_empty() {
            out.push_str("**Acceptance Criteria:**\n");
            for ac in &s.acceptance_criteria {
                let cleaned = ac.trim_start_matches("- [ ] ").trim_start_matches("- ");
                out.push_str(&format!("- [ ] {}\n", sanitize_details_content(cleaned)));
            }
            out.push('\n');
        }
    }

    out.push_str(&format!(
        "<sub>Provider: `{}` (scout: `{}`, skeptic: `{}`)</sub>\n",
        report.provider, report.model, report.scorer_model
    ));
    out.push_str("</details>\n");
    truncate_pr_comment(out, MAX_PR_COMMENT_CHARS)
}

pub async fn post_pr_comment(
    report: &ScanReport,
    pr_number: u64,
    tracker: Option<&dyn IssueTracker>,
) -> Result<Option<PrComment>> {
    if report.dry_run {
        return Ok(None);
    }

    let tracker = tracker.ok_or_else(|| {
        anyhow::anyhow!(
            "PR comment mode requires a configured GitHub or GitLab tracker (token + repo/project), or pass --dry-run."
        )
    })?;

    let body = render_pr_comment(report);
    let comment = tracker.upsert_pr_comment(pr_number, &body).await?;
    Ok(Some(comment))
}

pub fn render_json(report: &ScanReport) -> Result<String> {
    Ok(serde_json::to_string_pretty(report)?)
}

fn append_suggestions_table(out: &mut String, report: &ScanReport) {
    out.push_str("| # | Title | Category | Human | AI | Quadrant | Status |\n");
    out.push_str("| :--- | :--- | :--- | :---: | :---: | :--- | :--- |\n");

    for (idx, s) in report.suggestions.iter().enumerate() {
        let status = match report.created.iter().find(|c| c.title == s.title) {
            Some(_) if report.dry_run => "Would create (dry-run)".to_string(),
            Some(c) => format!("[#{}]({})", c.number, c.html_url),
            None => "Suggested only".to_string(),
        };
        out.push_str(&format!(
            "| {} | {} | `{}` | {}/10 | {}/10 | **{}** | {} |\n",
            idx + 1,
            sanitize_details_content(&s.title).replace('|', "\\|"),
            s.category,
            s.human_value,
            s.ai_readiness,
            s.quadrant.display_name(),
            status
        ));
    }
}

fn sanitize_details_content(input: &str) -> String {
    CLOSING_DETAILS_RE
        .replace_all(input, "&lt;/details&gt;")
        .into_owned()
}

fn truncate_pr_comment(body: String, max_chars: usize) -> String {
    if body.chars().count() <= max_chars {
        return body;
    }

    let suffix = if body.contains("<details>") {
        "\n\n_...truncated to fit GitHub's 65,536-character PR comment limit._\n</details>\n"
    } else {
        "\n\n_...truncated to fit GitHub's 65,536-character PR comment limit._\n"
    };
    let suffix_chars = suffix.chars().count();
    let keep_chars = max_chars.saturating_sub(suffix_chars);

    let cut_byte = body
        .char_indices()
        .nth(keep_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(body.len());
    let mut prefix = &body[..cut_byte];
    if let Some(last_nl) = prefix.rfind('\n') {
        prefix = &prefix[..last_nl];
    }

    format!("{prefix}{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::Quadrant;
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct FakeTracker {
        created: Mutex<Vec<NewIssueRequest>>,
        comments: Mutex<Vec<(u64, String)>>,
    }

    impl FakeTracker {
        fn new() -> Self {
            Self {
                created: Mutex::new(vec![]),
                comments: Mutex::new(vec![]),
            }
        }
    }

    #[async_trait]
    impl IssueTracker for FakeTracker {
        async fn fetch_issues(
            &self,
            _opts: &crate::tracker::FetchIssuesOptions,
        ) -> Result<Vec<ExistingIssue>> {
            Ok(vec![])
        }

        async fn create_issue(&self, req: &NewIssueRequest) -> Result<CreatedIssue> {
            let mut guard = self.created.lock().unwrap();
            guard.push(req.clone());
            let num = guard.len() as u64;
            Ok(CreatedIssue {
                number: num,
                html_url: format!("https://github.com/o/r/issues/{num}"),
                title: req.title.clone(),
            })
        }

        async fn comment_on_issue(
            &self,
            number: u64,
            body: &str,
        ) -> Result<crate::tracker::IssueComment> {
            let mut guard = self.comments.lock().unwrap();
            guard.push((number, body.to_string()));
            let id = 700 + guard.len() as u64;
            Ok(crate::tracker::IssueComment {
                id,
                issue_number: number,
                html_url: format!("https://github.com/o/r/issues/{number}#issuecomment-{id}"),
                deduplicated: false,
            })
        }

        async fn upsert_pr_comment(&self, pr_number: u64, body: &str) -> Result<PrComment> {
            let mut guard = self.comments.lock().unwrap();
            let updated = guard.iter().any(|(pr, _)| *pr == pr_number);
            guard.push((pr_number, body.to_string()));
            Ok(PrComment {
                id: 500 + pr_number,
                html_url: format!(
                    "https://github.com/o/r/pull/{pr_number}#issuecomment-{}",
                    500 + pr_number
                ),
                updated,
            })
        }
    }

    fn make_suggestion(title: &str, human: u8, ai: u8, fp: &str) -> ScoredSuggestion {
        ScoredSuggestion {
            title: title.into(),
            category: "bug".into(),
            summary: "Summary".into(),
            why_it_matters: "Impact".into(),
            evidence: vec!["src/lib.rs:1".into()],
            acceptance_criteria: vec!["Fix it".into()],
            related_issue: None,
            human_value: human,
            ai_readiness: ai,
            quadrant: Quadrant::classify(human, ai),
            witty_rationale: "Do it!".into(),
            critique_notes: "Good".into(),
            fingerprint: fp.into(),
        }
    }

    #[tokio::test]
    async fn ci_mode_enforces_thresholds_max_create_and_idempotency() {
        let suggestions = vec![
            make_suggestion("High 1", 9, 8, "fp1"),
            make_suggestion("High 2", 8, 8, "fp2"),
            make_suggestion("High 3 (capped)", 8, 7, "fp3"),
            make_suggestion("Mid (below threshold)", 7, 8, "fp4"),
        ];
        let ci = CiConfig {
            auto_create: true,
            auto_create_min_human_score: 8,
            auto_create_min_ai_score: Some(6),
            max_create: 2,
        };
        let tracker = FakeTracker::new();

        let base_labels = vec!["issuefox".to_string()];
        let (created, below, capped) = run_ci_creation(&CiCreationParams {
            suggestions: &suggestions,
            existing_issues: &[],
            ci: &ci,
            base_labels: &base_labels,
            head_sha: "abc1234",
            scope_label: "range main..HEAD",
            dry_run: false,
            tracker: Some(&tracker),
        })
        .await
        .unwrap();

        assert_eq!(created.len(), 2);
        assert_eq!(below, 1);
        assert_eq!(capped, 1);

        let existing = vec![
            ExistingIssue {
                number: 1,
                title: "High 1".into(),
                body: "<!-- issuefox:fp=fp1 -->".into(),
                state: "open".into(),
                state_reason: None,
                labels: vec![],
                html_url: "https://github.com/o/r/issues/1".into(),
                updated_at: "2026-12-22T00:00:00Z".into(),
                fingerprint: Some("fp1".into()),
            },
            ExistingIssue {
                number: 2,
                title: "High 2".into(),
                body: "<!-- issuefox:fp=fp2 -->".into(),
                state: "open".into(),
                state_reason: None,
                labels: vec![],
                html_url: "https://github.com/o/r/issues/2".into(),
                updated_at: "2026-12-22T00:00:00Z".into(),
                fingerprint: Some("fp2".into()),
            },
        ];

        let (created_again, _, _) = run_ci_creation(&CiCreationParams {
            suggestions: &suggestions[..2],
            existing_issues: &existing,
            ci: &ci,
            base_labels: &base_labels,
            head_sha: "abc1234",
            scope_label: "range main..HEAD",
            dry_run: false,
            tracker: Some(&tracker),
        })
        .await
        .unwrap();

        assert!(created_again.is_empty());
    }

    #[test]
    fn renders_token_usage_and_cost_in_markdown_and_json() {
        let report = ScanReport {
            scope: "range HEAD~1..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "anthropic".into(),
            model: "claude-sonnet-5-6".into(),
            scorer_model: "claude-haiku-5-5".into(),
            dry_run: true,
            suggestions: vec![],
            created: vec![],
            below_ci_threshold: 0,
            capped_by_max_create: 0,
            token_usage: TokenUsage {
                input_tokens: 12_500,
                output_tokens: 1_250,
                thoughts_tokens: 800,
                cached_input_tokens: 6_000,
            },
            estimated_cost_usd: Some(0.0425),
            budget_guard_note: Some(
                "Stopped tool exploration early (token budget 10,000 reached)".into(),
            ),
        };

        let md = render_markdown(&report);
        assert!(md.contains(
            "**Token usage:** 12,500 input (6,000 cached) / 1,250 output (800 thinking) (13,750 total)"
        ));
        assert!(md.contains("**Estimated cost:** $0.0425"));
        assert!(md.contains("**Budget guard:** Stopped tool exploration early"));

        let json_str = render_json(&report).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["token_usage"]["input_tokens"], 12_500);
        assert_eq!(parsed["token_usage"]["output_tokens"], 1_250);
        assert_eq!(parsed["token_usage"]["thoughts_tokens"], 800);
        assert_eq!(parsed["token_usage"]["cached_input_tokens"], 6_000);
        assert_eq!(parsed["estimated_cost_usd"], 0.0425);
        assert_eq!(
            parsed["budget_guard_note"],
            "Stopped tool exploration early (token budget 10,000 reached)"
        );
    }

    #[test]
    fn render_pr_comment_includes_marker_collapsible_summary_and_mid_tier_suggestions() {
        let report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: false,
            suggestions: vec![
                make_suggestion("High 1", 9, 8, "fp1"),
                make_suggestion("Mid 1", 7, 8, "fp2"),
            ],
            created: vec![CreatedIssue {
                number: 10,
                html_url: "https://github.com/o/r/issues/10".into(),
                title: "High 1".into(),
            }],
            below_ci_threshold: 1,
            capped_by_max_create: 0,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };

        let md = render_pr_comment(&report);
        assert!(md.starts_with(PR_COMMENT_MARKER));
        assert!(md.contains("<details>"));
        assert!(md.contains(
            "<summary>View 2 follow-up suggestion(s) (1 auto-created, 1 for review)</summary>"
        ));
        assert!(md.contains("[#10](https://github.com/o/r/issues/10)"));
        assert!(md.contains("Suggested only"));
        assert!(md.contains("**Why It Matters:** Impact"));
        assert!(md.contains("</details>"));
    }

    #[test]
    fn render_pr_comment_handles_empty_suggestions() {
        let report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: false,
            suggestions: vec![],
            created: vec![],
            below_ci_threshold: 0,
            capped_by_max_create: 0,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };

        let md = render_pr_comment(&report);
        assert!(md.starts_with(PR_COMMENT_MARKER));
        assert!(md.contains("No high-signal follow-up issues found"));
    }

    #[tokio::test]
    async fn post_pr_comment_respects_dry_run_and_requires_tracker() {
        let mut report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: true,
            suggestions: vec![make_suggestion("Mid 1", 7, 8, "fp2")],
            created: vec![],
            below_ci_threshold: 1,
            capped_by_max_create: 0,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };
        let tracker = FakeTracker::new();

        // Dry run must not post any comment.
        let dry = post_pr_comment(&report, 42, Some(&tracker)).await.unwrap();
        assert!(dry.is_none());
        assert!(tracker.comments.lock().unwrap().is_empty());

        // Missing tracker without dry-run must error.
        report.dry_run = false;
        let err = post_pr_comment(&report, 42, None).await;
        assert!(err.is_err());

        // First post creates; second post updates.
        let first = post_pr_comment(&report, 42, Some(&tracker))
            .await
            .unwrap()
            .unwrap();
        assert!(!first.updated);
        let second = post_pr_comment(&report, 42, Some(&tracker))
            .await
            .unwrap()
            .unwrap();
        assert!(second.updated);
        assert_eq!(tracker.comments.lock().unwrap().len(), 2);
    }

    #[test]
    fn render_markdown_sanitizes_closing_details_tags() {
        let mut s = make_suggestion("Fix </details> in title", 9, 8, "fp-md-html");
        s.witty_rationale = "Watch out for </DETAILS> tags".into();
        s.summary = "Summary contains </details > tag".into();
        s.evidence = vec!["src/ci.rs:10 literal </details>".into()];
        s.acceptance_criteria = vec!["- [ ] Escape </DeTaIlS  > everywhere".into()];

        let report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: false,
            suggestions: vec![s],
            created: vec![],
            below_ci_threshold: 0,
            capped_by_max_create: 0,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };

        let md = render_markdown(&report);
        assert_eq!(md.matches("<details>").count(), 1);
        assert_eq!(CLOSING_DETAILS_RE.find_iter(&md).count(), 1);
        assert!(md.ends_with("</details>\n\n"));
        // 1 in the summary table title + 5 across title, witty_rationale, summary, evidence, acceptance_criteria.
        assert_eq!(md.matches("&lt;/details&gt;").count(), 6);
        assert!(md.contains("<summary>1. Fix &lt;/details&gt; in title"));
        assert!(md.contains("> Watch out for &lt;/details&gt; tags"));
        assert!(md.contains("Summary contains &lt;/details&gt; tag"));
        assert!(md.contains("- `src/ci.rs:10 literal &lt;/details&gt;`"));
        assert!(md.contains("- [ ] Escape &lt;/details&gt; everywhere"));
    }

    #[test]
    fn render_pr_comment_sanitizes_closing_details_and_enforces_length_limit() {
        let mut s = make_suggestion("Fix </details> rendering", 7, 8, "fp-html");
        s.summary = format!("Contains </DETAILS> and {}", "x".repeat(70_000));
        let report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: false,
            suggestions: vec![s],
            created: vec![],
            below_ci_threshold: 1,
            capped_by_max_create: 0,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };

        let md = render_pr_comment(&report);
        assert!(md.starts_with(PR_COMMENT_MARKER));
        assert!(md.chars().count() <= MAX_PR_COMMENT_CHARS);
        assert!(md.ends_with("</details>\n"));
        assert_eq!(md.matches("</details>").count(), 1);
        assert!(md.contains("&lt;/details&gt;"));
        assert!(md.contains("truncated to fit GitHub's 65,536-character PR comment limit"));
    }

    #[tokio::test]
    async fn no_create_mode_posts_and_updates_pr_comment_without_creating_issues() {
        let mut cfg = crate::config::Config::default();
        cfg.apply_overrides(&crate::config::ScanOverrides {
            ci_mode: true,
            no_create: true,
            ..crate::config::ScanOverrides::default()
        });
        assert!(!cfg.ci.auto_create);

        let suggestions = vec![
            make_suggestion("High 1", 9, 8, "fp1"),
            make_suggestion("Mid 1", 7, 8, "fp2"),
        ];
        let tracker = FakeTracker::new();
        let base_labels = vec!["issuefox".to_string()];

        let (created, below, capped) = run_ci_creation(&CiCreationParams {
            suggestions: &suggestions,
            existing_issues: &[],
            ci: &cfg.ci,
            base_labels: &base_labels,
            head_sha: "abc1234",
            scope_label: "range main..HEAD",
            dry_run: false,
            tracker: Some(&tracker),
        })
        .await
        .unwrap();

        assert!(created.is_empty());
        assert_eq!(below, 1);
        assert_eq!(capped, 0);
        assert!(tracker.created.lock().unwrap().is_empty());

        let report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: false,
            suggestions,
            created,
            below_ci_threshold: below,
            capped_by_max_create: capped,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };

        let first = post_pr_comment(&report, 42, Some(&tracker))
            .await
            .unwrap()
            .expect("first comment should be posted");
        assert!(!first.updated);

        let second = post_pr_comment(&report, 42, Some(&tracker))
            .await
            .unwrap()
            .expect("second comment should update in place");
        assert!(second.updated);

        assert!(tracker.created.lock().unwrap().is_empty());
        let comments = tracker.comments.lock().unwrap();
        assert_eq!(comments.len(), 2);
        assert!(comments[0].1.starts_with(PR_COMMENT_MARKER));
        assert!(
            comments[0]
                .1
                .contains("**0** auto-created · **2** suggested for review")
        );
        assert!(comments[0].1.contains("Suggested only"));
        assert!(!comments[0].1.contains("dry-run"));
    }

    #[tokio::test]
    async fn dry_run_mode_skips_both_issue_creation_and_pr_comment() {
        let cfg = crate::config::Config::default();
        assert!(cfg.ci.auto_create);

        let suggestions = vec![make_suggestion("High 1", 9, 8, "fp1")];
        let tracker = FakeTracker::new();
        let base_labels = vec!["issuefox".to_string()];

        let (created, below, capped) = run_ci_creation(&CiCreationParams {
            suggestions: &suggestions,
            existing_issues: &[],
            ci: &cfg.ci,
            base_labels: &base_labels,
            head_sha: "abc1234",
            scope_label: "range main..HEAD",
            dry_run: true,
            tracker: Some(&tracker),
        })
        .await
        .unwrap();

        assert_eq!(created.len(), 1);
        assert_eq!(created[0].number, 0);
        assert_eq!(created[0].html_url, "(dry-run)");
        assert!(tracker.created.lock().unwrap().is_empty());

        let report = ScanReport {
            scope: "range main..HEAD".into(),
            head_sha: "abc1234".into(),
            provider: "antigravity".into(),
            model: "gemini-4-neon".into(),
            scorer_model: "gemini-4-hydrogen".into(),
            dry_run: true,
            suggestions,
            created,
            below_ci_threshold: below,
            capped_by_max_create: capped,
            token_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
        };

        let comment = post_pr_comment(&report, 42, Some(&tracker)).await.unwrap();
        assert!(comment.is_none());
        assert!(tracker.created.lock().unwrap().is_empty());
        assert!(tracker.comments.lock().unwrap().is_empty());
    }
}
