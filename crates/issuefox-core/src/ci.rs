use std::collections::HashSet;

use anyhow::Result;
use serde::Serialize;

use crate::config::CiConfig;
use crate::llm::TokenUsage;
use crate::scoring::{ScoredSuggestion, build_issue_labels, render_issue_body};
use crate::tracker::{CreatedIssue, ExistingIssue, IssueTracker, NewIssueRequest};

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
                    "CI auto-creation requires GitHub credentials (GITHUB_TOKEN) and repo slug, or pass --dry-run."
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
            "- **Token usage:** {} input / {} output ({} total)\n",
            format_token_count(report.token_usage.input_tokens),
            format_token_count(report.token_usage.output_tokens),
            format_token_count(report.token_usage.total_tokens()),
        ));
    }
    if let Some(cost) = report.estimated_cost_usd {
        out.push_str(&format!(
            "- **Estimated cost:** {}\n",
            format_cost_usd(cost)
        ));
    }
    out.push('\n');

    if report.suggestions.is_empty() {
        out.push_str("_No high-signal follow-up issues found for this scope. Nice work!_\n");
        return out;
    }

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
            s.title.replace('|', "\\|"),
            s.category,
            s.human_value,
            s.ai_readiness,
            s.quadrant.display_name(),
            status
        ));
    }

    out.push('\n');
    for (idx, s) in report.suggestions.iter().enumerate() {
        out.push_str(&format!(
            "<details>\n<summary>{}. {} ({})</summary>\n\n",
            idx + 1,
            s.title,
            s.quadrant.display_name()
        ));
        if !s.witty_rationale.is_empty() {
            out.push_str(&format!("> {}\n\n", s.witty_rationale));
        }
        out.push_str(&format!("{}\n\n", s.summary));
        if !s.evidence.is_empty() {
            out.push_str("**Evidence:**\n");
            for ev in &s.evidence {
                out.push_str(&format!("- `{ev}`\n"));
            }
            out.push('\n');
        }
        if !s.acceptance_criteria.is_empty() {
            out.push_str("**Acceptance Criteria:**\n");
            for ac in &s.acceptance_criteria {
                let cleaned = ac.trim_start_matches("- [ ] ").trim_start_matches("- ");
                out.push_str(&format!("- [ ] {cleaned}\n"));
            }
            out.push('\n');
        }
        out.push_str("</details>\n\n");
    }

    out
}

pub fn render_json(report: &ScanReport) -> Result<String> {
    Ok(serde_json::to_string_pretty(report)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::Quadrant;
    use async_trait::async_trait;
    use std::sync::Mutex;

    struct FakeTracker {
        created: Mutex<Vec<NewIssueRequest>>,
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
        let tracker = FakeTracker {
            created: Mutex::new(vec![]),
        };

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
            },
            estimated_cost_usd: Some(0.0425),
        };

        let md = render_markdown(&report);
        assert!(md.contains("**Token usage:** 12,500 input / 1,250 output (13,750 total)"));
        assert!(md.contains("**Estimated cost:** $0.0425"));

        let json_str = render_json(&report).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["token_usage"]["input_tokens"], 12_500);
        assert_eq!(parsed["token_usage"]["output_tokens"], 1_250);
        assert_eq!(parsed["estimated_cost_usd"], 0.0425);
    }
}
