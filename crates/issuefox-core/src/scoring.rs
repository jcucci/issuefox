use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::state::DismissalStore;
use crate::tracker::ExistingIssue;

pub const FINGERPRINT_PREFIX: &str = "<!-- issuefox:fp=";
pub const FINGERPRINT_SUFFIX: &str = " -->";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Quadrant {
    PrimeBotSnack,
    ArchitectQuest,
    BackgroundPolish,
    CertifiedYakShave,
}

impl Quadrant {
    pub fn classify(human_value: u8, ai_readiness: u8) -> Self {
        match (human_value >= 7, ai_readiness >= 7) {
            (true, true) => Self::PrimeBotSnack,
            (true, false) => Self::ArchitectQuest,
            (false, true) => Self::BackgroundPolish,
            (false, false) => Self::CertifiedYakShave,
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::PrimeBotSnack => "Prime Bot Snack",
            Self::ArchitectQuest => "Architect Quest",
            Self::BackgroundPolish => "Background Polish",
            Self::CertifiedYakShave => "Certified Yak Shave",
        }
    }

    pub fn slug(&self) -> &'static str {
        match self {
            Self::PrimeBotSnack => "prime-bot-snack",
            Self::ArchitectQuest => "architect-quest",
            Self::BackgroundPolish => "background-polish",
            Self::CertifiedYakShave => "yak-shave",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateIssue {
    pub id: String,
    pub title: String,
    pub category: String,
    pub summary: String,
    pub why_it_matters: String,
    #[serde(default)]
    pub evidence: Vec<String>,
    #[serde(default)]
    pub acceptance_criteria: Vec<String>,
    #[serde(default)]
    pub related_issue: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkepticRating {
    pub candidate_id: String,
    pub keep: bool,
    pub human_value: u8,
    pub ai_readiness: u8,
    #[serde(default)]
    pub duplicate_of: Option<u64>,
    #[serde(default)]
    pub witty_rationale: String,
    #[serde(default)]
    pub critique_notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoredSuggestion {
    pub title: String,
    pub category: String,
    pub summary: String,
    pub why_it_matters: String,
    pub evidence: Vec<String>,
    pub acceptance_criteria: Vec<String>,
    pub related_issue: Option<u64>,
    pub human_value: u8,
    pub ai_readiness: u8,
    pub quadrant: Quadrant,
    pub witty_rationale: String,
    pub critique_notes: String,
    pub fingerprint: String,
}

#[derive(Debug, Clone)]
pub struct FilterOptions {
    pub min_human_score: u8,
    pub min_ai_score: Option<u8>,
    pub include_low: bool,
    pub max_suggestions: usize,
}

pub fn compute_fingerprint(category: &str, title: &str, evidence: &[String]) -> String {
    let norm_title: String = title
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    let mut files: Vec<String> = evidence
        .iter()
        .map(|e| {
            e.split(|c: char| c == ':' || c.is_whitespace())
                .next()
                .unwrap_or("")
                .to_ascii_lowercase()
        })
        .filter(|f| !f.is_empty())
        .collect();
    files.sort();
    files.dedup();

    let mut hasher = Sha256::new();
    hasher.update(category.to_ascii_lowercase().as_bytes());
    hasher.update(b"|");
    hasher.update(norm_title.as_bytes());
    hasher.update(b"|");
    hasher.update(files.join(",").as_bytes());
    let digest = hasher.finalize();
    hex::encode(&digest[..8])
}

pub fn format_fingerprint_marker(fp: &str) -> String {
    format!("{FINGERPRINT_PREFIX}{fp}{FINGERPRINT_SUFFIX}")
}

fn parse_standalone_fingerprint_line(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix(FINGERPRINT_PREFIX)?;
    let fp = rest.strip_suffix(FINGERPRINT_SUFFIX)?.trim();
    if fp.is_empty() || fp.contains(FINGERPRINT_SUFFIX) {
        None
    } else {
        Some(fp)
    }
}

pub fn extract_fingerprint_marker(body: &str) -> Option<String> {
    body.lines()
        .rev()
        .find_map(parse_standalone_fingerprint_line)
        .map(str::to_string)
}

pub fn has_fingerprint_marker(body: &str, fingerprint: &str) -> bool {
    let target = fingerprint.trim();
    if target.is_empty() {
        return false;
    }

    body.lines()
        .filter_map(parse_standalone_fingerprint_line)
        .any(|fp| fp == target)
}

pub fn combine_and_filter(
    candidates: Vec<CandidateIssue>,
    ratings: Vec<SkepticRating>,
    existing_issues: &[ExistingIssue],
    dismissals: &DismissalStore,
    opts: &FilterOptions,
) -> Vec<ScoredSuggestion> {
    let existing_fps: HashSet<&str> = existing_issues
        .iter()
        .filter_map(|i| i.fingerprint.as_deref())
        .collect();

    let mut seen_fps: HashSet<String> = HashSet::new();
    let mut scored = Vec::new();

    for cand in candidates {
        let Some(rating) = ratings.iter().find(|r| r.candidate_id == cand.id) else {
            continue;
        };
        if !rating.keep || rating.duplicate_of.is_some() {
            continue;
        }

        // Enforce evidence guardrail: suggestions without concrete file/symbol citations cap at 4.
        let mut human_value = rating.human_value.clamp(1, 10);
        if cand.evidence.is_empty() {
            human_value = human_value.min(4);
        }
        let ai_readiness = rating.ai_readiness.clamp(1, 10);
        let quadrant = Quadrant::classify(human_value, ai_readiness);

        if !opts.include_low && quadrant == Quadrant::CertifiedYakShave {
            continue;
        }
        if human_value < opts.min_human_score {
            continue;
        }
        if let Some(min_ai) = opts.min_ai_score
            && ai_readiness < min_ai
        {
            continue;
        }

        let fp = compute_fingerprint(&cand.category, &cand.title, &cand.evidence);
        if existing_fps.contains(fp.as_str())
            || dismissals.is_dismissed(&fp)
            || !seen_fps.insert(fp.clone())
        {
            continue;
        }

        scored.push(ScoredSuggestion {
            title: cand.title.trim().to_string(),
            category: normalize_category(&cand.category),
            summary: cand.summary.trim().to_string(),
            why_it_matters: cand.why_it_matters.trim().to_string(),
            evidence: cand.evidence,
            acceptance_criteria: cand.acceptance_criteria,
            related_issue: cand.related_issue.filter(|&n| n >= 1),
            human_value,
            ai_readiness,
            quadrant,
            witty_rationale: rating.witty_rationale.trim().to_string(),
            critique_notes: rating.critique_notes.trim().to_string(),
            fingerprint: fp,
        });
    }

    scored.sort_by(|a, b| {
        b.human_value
            .cmp(&a.human_value)
            .then_with(|| b.ai_readiness.cmp(&a.ai_readiness))
            .then_with(|| a.title.cmp(&b.title))
    });
    scored.truncate(opts.max_suggestions);
    scored
}

pub fn render_issue_body(
    suggestion: &ScoredSuggestion,
    head_sha: &str,
    scope_label: &str,
) -> String {
    let mut out = String::new();
    out.push_str("## Summary\n\n");
    out.push_str(&suggestion.summary);
    out.push_str("\n\n## Why It Matters\n\n");
    out.push_str(&suggestion.why_it_matters);

    if !suggestion.evidence.is_empty() {
        out.push_str("\n\n## Code References\n\n");
        for ev in &suggestion.evidence {
            out.push_str(&format!("- `{ev}`\n"));
        }
    }

    if !suggestion.acceptance_criteria.is_empty() {
        out.push_str("\n\n## Acceptance Criteria\n\n");
        for ac in &suggestion.acceptance_criteria {
            let cleaned = ac.trim_start_matches("- [ ] ").trim_start_matches("- ");
            out.push_str(&format!("- [ ] {cleaned}\n"));
        }
    }

    if let Some(rel) = suggestion.related_issue {
        out.push_str(&format!("\n## Related\n\n- Related to #{rel}\n"));
    }

    out.push_str("\n---\n");
    out.push_str(&format!(
        "_Scouted by **issuefox** on `{head_sha}` ({scope_label}) · Human Value: **{}/10** · AI Readiness: **{}/10** · **{}**_\n",
        suggestion.human_value,
        suggestion.ai_readiness,
        suggestion.quadrant.display_name(),
    ));
    if !suggestion.witty_rationale.is_empty() {
        out.push_str(&format!("> {}\n", suggestion.witty_rationale));
    }
    out.push('\n');
    out.push_str(&format_fingerprint_marker(&suggestion.fingerprint));
    out.push('\n');
    out
}

pub fn render_issue_comment_body(
    suggestion: &ScoredSuggestion,
    head_sha: &str,
    scope_label: &str,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("### Follow-up: {}\n\n", suggestion.title));
    out.push_str(&suggestion.summary);

    if !suggestion.why_it_matters.is_empty() {
        out.push_str("\n\n#### Why It Matters\n\n");
        out.push_str(&suggestion.why_it_matters);
    }

    if !suggestion.evidence.is_empty() {
        out.push_str("\n\n#### Code References\n\n");
        for ev in &suggestion.evidence {
            out.push_str(&format!("- `{ev}`\n"));
        }
    }

    if !suggestion.acceptance_criteria.is_empty() {
        out.push_str("\n\n#### Suggested Acceptance Criteria\n\n");
        for ac in &suggestion.acceptance_criteria {
            let cleaned = ac.trim_start_matches("- [ ] ").trim_start_matches("- ");
            out.push_str(&format!("- [ ] {cleaned}\n"));
        }
    }

    out.push_str("\n---\n");
    out.push_str(&format!(
        "_Scouted by **issuefox** on `{head_sha}` ({scope_label}) · Category: `{}` · Human Value: **{}/10** · AI Readiness: **{}/10** · **{}**_\n",
        suggestion.category,
        suggestion.human_value,
        suggestion.ai_readiness,
        suggestion.quadrant.display_name(),
    ));
    if !suggestion.witty_rationale.is_empty() {
        out.push_str(&format!("> {}\n", suggestion.witty_rationale));
    }
    out.push('\n');
    out.push_str(&format_fingerprint_marker(&suggestion.fingerprint));
    out.push('\n');
    out
}

pub fn build_issue_labels(base_labels: &[String], suggestion: &ScoredSuggestion) -> Vec<String> {
    let mut labels = base_labels.to_vec();
    if !suggestion.category.is_empty()
        && !labels
            .iter()
            .any(|l| l.eq_ignore_ascii_case(&suggestion.category))
    {
        labels.push(suggestion.category.clone());
    }
    labels
}

fn normalize_category(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "bug" | "bugs" => "bug".to_string(),
        "test" | "tests" | "testing" => "tests".to_string(),
        "tech-debt" | "tech_debt" | "refactor" => "tech-debt".to_string(),
        "security" | "sec" => "security".to_string(),
        "perf" | "performance" => "perf".to_string(),
        "doc" | "docs" | "documentation" => "docs".to_string(),
        "dx" | "ergonomics" => "dx".to_string(),
        other if !other.is_empty() => other.to_string(),
        _ => "enhancement".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_quadrants_accurately() {
        assert_eq!(Quadrant::classify(8, 8), Quadrant::PrimeBotSnack);
        assert_eq!(Quadrant::classify(9, 5), Quadrant::ArchitectQuest);
        assert_eq!(Quadrant::classify(5, 8), Quadrant::BackgroundPolish);
        assert_eq!(Quadrant::classify(4, 3), Quadrant::CertifiedYakShave);
    }

    #[test]
    fn extracts_and_formats_fingerprint_marker() {
        let marker = format_fingerprint_marker("a1b2c3d4e5f60708");
        let body = format!("Hello\n\n{marker}\n");
        assert_eq!(
            extract_fingerprint_marker(&body).as_deref(),
            Some("a1b2c3d4e5f60708")
        );
        assert!(has_fingerprint_marker(&body, "a1b2c3d4e5f60708"));
        assert!(!has_fingerprint_marker(&body, "a1b2c3d4"));
        assert!(!has_fingerprint_marker(&body, ""));

        let multi = format!(
            "First\n{}\nSecond\n{}\n",
            format_fingerprint_marker("1111111111111111"),
            format_fingerprint_marker("2222222222222222")
        );
        assert_eq!(
            extract_fingerprint_marker(&multi).as_deref(),
            Some("2222222222222222")
        );
        assert!(has_fingerprint_marker(&multi, "1111111111111111"));
        assert!(has_fingerprint_marker(&multi, "2222222222222222"));
        assert!(!has_fingerprint_marker(&multi, "3333333333333333"));

        // Inline/quoted markers in prose must not be extracted or treated as real markers.
        let quoted = format!(
            "Discussing `{}` inline\n\n{}\n",
            format_fingerprint_marker("quoted0000000000"),
            format_fingerprint_marker("real999999999999")
        );
        assert_eq!(
            extract_fingerprint_marker(&quoted).as_deref(),
            Some("real999999999999")
        );
        assert!(!has_fingerprint_marker(&quoted, "quoted0000000000"));
        assert!(has_fingerprint_marker(&quoted, "real999999999999"));

        let inline_only = format!("See `{}` in tests", format_fingerprint_marker("quoted1234"));
        assert_eq!(extract_fingerprint_marker(&inline_only), None);
        assert!(!has_fingerprint_marker(&inline_only, "quoted1234"));
    }

    #[test]
    fn renders_issue_comment_body_with_evidence_and_fingerprint() {
        let suggestion = ScoredSuggestion {
            title: "Document reproduction path for timeout flake".into(),
            category: "bug".into(),
            summary: "New retries expose the timeout path under slow networks.".into(),
            why_it_matters: "Makes #42 reliably reproducible in CI.".into(),
            evidence: vec!["src/http.rs:42-60 (send_with_retry)".into()],
            acceptance_criteria: vec!["- [ ] Add regression test with delayed mock".into()],
            related_issue: Some(42),
            human_value: 8,
            ai_readiness: 9,
            quadrant: Quadrant::PrimeBotSnack,
            witty_rationale: "Repro beats guesswork every time.".into(),
            critique_notes: "Concrete follow-up.".into(),
            fingerprint: "deadbeef12345678".into(),
        };

        let body = render_issue_comment_body(&suggestion, "abc1234", "range main..HEAD");
        assert!(body.contains("### Follow-up: Document reproduction path for timeout flake"));
        assert!(body.contains("#### Why It Matters"));
        assert!(body.contains("- `src/http.rs:42-60 (send_with_retry)`"));
        assert!(body.contains("- [ ] Add regression test with delayed mock"));
        assert!(body.contains("Category: `bug`"));
        assert!(body.contains("> Repro beats guesswork every time."));
        assert_eq!(
            extract_fingerprint_marker(&body).as_deref(),
            Some("deadbeef12345678")
        );
        assert!(has_fingerprint_marker(&body, "deadbeef12345678"));
    }

    #[test]
    fn enforces_evidence_guardrail_and_dedupe() {
        let c1 = CandidateIssue {
            id: "c1".into(),
            title: "Add timeout to HTTP client".into(),
            category: "bugs".into(),
            summary: "Missing timeout".into(),
            why_it_matters: "Hangs CI".into(),
            evidence: vec!["src/client.rs:10-25 (fetch)".into()],
            acceptance_criteria: vec!["Set 30s timeout".into()],
            related_issue: Some(0),
        };
        let c2 = CandidateIssue {
            id: "c2".into(),
            title: "Vague improvement".into(),
            category: "tech-debt".into(),
            summary: "Refactor stuff".into(),
            why_it_matters: "Cleaner".into(),
            evidence: vec![], // no evidence -> capped at 4
            acceptance_criteria: vec![],
            related_issue: None,
        };

        let ratings = vec![
            SkepticRating {
                candidate_id: "c1".into(),
                keep: true,
                human_value: 9,
                ai_readiness: 8,
                duplicate_of: None,
                witty_rationale: "Saves your 2am CI run.".into(),
                critique_notes: "Solid.".into(),
            },
            SkepticRating {
                candidate_id: "c2".into(),
                keep: true,
                human_value: 9, // will be capped at 4
                ai_readiness: 8,
                duplicate_of: None,
                witty_rationale: "Too vague.".into(),
                critique_notes: "No file citation.".into(),
            },
        ];

        let opts = FilterOptions {
            min_human_score: 6,
            min_ai_score: None,
            include_low: false,
            max_suggestions: 5,
        };

        let results = combine_and_filter(
            vec![c1.clone(), c2],
            ratings.clone(),
            &[],
            &DismissalStore::default(),
            &opts,
        );
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].quadrant, Quadrant::PrimeBotSnack);
        assert_eq!(results[0].related_issue, None);

        // If an existing issue already carries c1's fingerprint, it must be filtered out
        let existing = vec![ExistingIssue {
            number: 10,
            title: c1.title.clone(),
            body: format_fingerprint_marker(&results[0].fingerprint),
            state: "open".into(),
            state_reason: None,
            labels: vec![],
            html_url: "https://github.com/o/r/issues/10".into(),
            updated_at: "2026-12-01T00:00:00Z".into(),
            fingerprint: Some(results[0].fingerprint.clone()),
        }];

        let after_dedupe = combine_and_filter(
            vec![c1],
            ratings,
            &existing,
            &DismissalStore::default(),
            &opts,
        );
        assert!(after_dedupe.is_empty());
    }
}
