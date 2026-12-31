use anyhow::{Context, Result};
use serde::Deserialize;
use tracing::{info, warn};

use crate::agent::StageUsageError;
use crate::catalog::ModelPricing;
use crate::ci::{format_cost_usd, format_token_usage_summary};
use crate::config::ThinkingLevel;
use crate::git::truncate_str;
use crate::llm::{
    CompletionRequest, LlmProvider, Message, TokenUsage, ToolChoice, extract_json_payload,
};
use crate::scoring::{CandidateIssue, SkepticRating};
use crate::state::DismissalStore;
use crate::tracker::ExistingIssue;

#[derive(Debug, Deserialize)]
struct SkepticOutput {
    #[serde(default)]
    ratings: Vec<SkepticRating>,
}

pub struct SkepticParams<'a> {
    pub model: &'a str,
    pub thinking_level: Option<ThinkingLevel>,
    pub candidates: &'a [CandidateIssue],
    pub issues: &'a [ExistingIssue],
    pub dismissals: &'a DismissalStore,
    pub pricing: Option<ModelPricing>,
}

pub struct SkepticResult {
    pub ratings: Vec<SkepticRating>,
    pub usage: TokenUsage,
}

pub async fn run_skeptic(
    provider: &dyn LlmProvider,
    params: &SkepticParams<'_>,
) -> Result<SkepticResult> {
    if params.candidates.is_empty() {
        return Ok(SkepticResult {
            ratings: Vec::new(),
            usage: TokenUsage::default(),
        });
    }

    let system_prompt = build_skeptic_system_prompt();
    let user_prompt =
        build_skeptic_user_prompt(params.candidates, params.issues, params.dismissals);

    let req = CompletionRequest {
        model: params.model.to_string(),
        messages: vec![Message::system(system_prompt), Message::user(user_prompt)],
        tools: Vec::new(),
        tool_choice: ToolChoice::Auto,
        temperature: 0.1,
        max_tokens: ThinkingLevel::output_token_budget(params.thinking_level, 3072),
        json_mode: true,
        thinking_level: params.thinking_level,
    };

    let resp = match provider
        .complete(&req)
        .await
        .context("Stage 2 (Skeptic/Scorer) LLM call failed")
    {
        Ok(resp) => resp,
        Err(err) => {
            warn!(
                stage = "skeptic",
                model = params.model,
                error = %format!("{err:#}"),
                "Stage 2 (Skeptic) LLM call failed (failed in-flight request may still incur provider billing)"
            );
            return Err(anyhow::Error::new(StageUsageError {
                stage: "skeptic",
                model: params.model.to_string(),
                turns_completed: 0,
                usage: TokenUsage::default(),
                estimated_cost_usd: None,
                source: err,
            }));
        }
    };

    let usage = resp.usage.unwrap_or_default();
    let estimated_cost_usd = (!usage.is_empty())
        .then(|| params.pricing.map(|p| p.estimate_cost(usage)))
        .flatten();

    info!(
        stage = "skeptic",
        model = params.model,
        input_tokens = usage.input_tokens,
        output_tokens = usage.output_tokens,
        thoughts_tokens = usage.thoughts_tokens,
        cached_input_tokens = usage.cached_input_tokens,
        total_tokens = usage.total_tokens(),
        estimated_cost_usd,
        "Skeptic scoring turn completed"
    );

    let json_str = extract_json_payload(&resp.content);
    let parsed: SkepticOutput = match serde_json::from_str(json_str).with_context(|| {
        let finish_note = resp
            .finish_reason
            .as_deref()
            .map(|r| format!(" (finish_reason: {r})"))
            .unwrap_or_default();
        format!(
            "Stage 2 (Skeptic) returned invalid JSON{finish_note}. Raw output snippet: {}",
            truncate_str(&resp.content, 500)
        )
    }) {
        Ok(parsed) => parsed,
        Err(err) => {
            warn!(
                stage = "skeptic",
                model = params.model,
                input_tokens = usage.input_tokens,
                output_tokens = usage.output_tokens,
                thoughts_tokens = usage.thoughts_tokens,
                cached_input_tokens = usage.cached_input_tokens,
                total_tokens = usage.total_tokens(),
                estimated_cost_usd,
                usage_summary = %format_token_usage_summary(usage),
                cost_summary = %estimated_cost_usd.map(format_cost_usd).unwrap_or_else(|| "unknown".into()),
                error = %format!("{err:#}"),
                "Stage 2 (Skeptic) failed while parsing response"
            );
            return Err(anyhow::Error::new(StageUsageError {
                stage: "skeptic",
                model: params.model.to_string(),
                turns_completed: 1,
                usage,
                estimated_cost_usd,
                source: err,
            }));
        }
    };

    Ok(SkepticResult {
        ratings: parsed.ratings,
        usage,
    })
}

fn build_skeptic_system_prompt() -> String {
    r#"You are IssueFox Skeptic — a brutally honest, playful senior engineer guarding a team's issue tracker from backlog slop.

You will receive candidate follow-up issues generated by a Scout pass, plus the repository's existing issues and previously dismissed suggestions.

Evaluate EACH candidate independently using two calibrated 1-10 axes:

1. human_value (1-10) — "Future-You Gratitude":
   - 9-10: Prevents real bugs, data loss, security holes, CI hangs, or major maintenance pain.
   - 7-8: Clearly valuable improvement with strong concrete evidence.
   - 5-6: Nice-to-have cleanup or modest test/doc coverage gap.
   - 1-4: Nitpick, speculative over-engineering, or lacks concrete file/symbol evidence.

2. ai_readiness (1-10) — "Bot-Bite Size":
   - 9-10: Tightly scoped, unambiguous, clear acceptance criteria, easily verifiable by automated tests — prime fuel for an AI coding agent.
   - 7-8: Well-bounded and implementable with minimal human clarification.
   - 4-6: Requires design judgment, cross-module coordination, or subtle trade-offs.
   - 1-3: Broad architectural quest or ambiguous product decision.

Calibration Rules:
- Be genuinely skeptical! Do NOT hand out 8s and 9s by default. Most average suggestions are 5-6.
- Set `keep: false` if it is a nitpick, duplicates an open/closed issue, or contradicts a `not_planned`, `canceled`, or `duplicate` issue or dismissed suggestion.
- If it duplicates an existing issue, set `duplicate_of` to that issue number and `keep: false`.
- Write a sharp, playful 1-sentence `witty_rationale` (under 140 chars) explaining why future-you cares (or doesn't).

Return ONLY valid JSON matching this exact schema:
{
  "ratings": [
    {
      "candidate_id": "c1",
      "keep": true,
      "human_value": 8,
      "ai_readiness": 9,
      "duplicate_of": null,
      "witty_rationale": "Short, playful, sharp one-liner.",
      "critique_notes": "Brief justification of the score."
    }
  ]
}"#
    .to_string()
}

fn build_skeptic_user_prompt(
    candidates: &[CandidateIssue],
    issues: &[ExistingIssue],
    dismissals: &DismissalStore,
) -> String {
    let mut out = String::new();

    out.push_str("## Candidate Issues to Critique & Score\n```json\n");
    out.push_str(&serde_json::to_string_pretty(candidates).unwrap_or_else(|_| "[]".to_string()));
    out.push_str("\n```\n\n");

    out.push_str("## Existing Issues (for duplicate & not_planned rejection checks)\n");
    if issues.is_empty() {
        out.push_str("_None._\n\n");
    } else {
        for issue in issues.iter().take(120) {
            let reason = issue
                .state_reason
                .as_deref()
                .map(|r| format!("/{r}"))
                .unwrap_or_default();
            out.push_str(&format!(
                "- #{} ({}{}): {}\n",
                issue.number, issue.state, reason, issue.title
            ));
        }
        out.push('\n');
    }

    if !dismissals.entries.is_empty() {
        out.push_str("## Previously Dismissed Suggestions\n");
        for d in dismissals.entries.iter().take(40) {
            out.push_str(&format!("- [{}] {}\n", d.category, d.title));
        }
        out.push('\n');
    }

    out
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;

    use super::*;
    use crate::llm::CompletionResponse;

    struct StaticProvider {
        result: std::sync::Mutex<Option<Result<CompletionResponse>>>,
    }

    #[async_trait]
    impl LlmProvider for StaticProvider {
        async fn complete(&self, _req: &CompletionRequest) -> Result<CompletionResponse> {
            self.result
                .lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| Err(anyhow::anyhow!("timeout")))
        }

        fn name(&self) -> &'static str {
            "static-mock"
        }
    }

    fn sample_candidate() -> CandidateIssue {
        CandidateIssue {
            id: "c1".into(),
            title: "Fix unwrap".into(),
            category: "bugs".into(),
            summary: "Panics on bad input".into(),
            why_it_matters: "Crash risk".into(),
            evidence: vec!["src/lib.rs:1".into()],
            acceptance_criteria: vec!["Return Result".into()],
            related_issue: None,
        }
    }

    #[tokio::test]
    async fn skeptic_preserves_usage_on_json_error_and_wraps_llm_errors() {
        let candidates = vec![sample_candidate()];
        let dismissals = DismissalStore::default();
        let pricing = ModelPricing::new(1.5, 7.5, Some(0.075));

        // Invalid JSON preserves token usage and cost estimate.
        let bad_json = StaticProvider {
            result: std::sync::Mutex::new(Some(Ok(CompletionResponse {
                content: "{truncated".into(),
                tool_calls: Vec::new(),
                thinking_blocks: Vec::new(),
                usage: Some(TokenUsage {
                    input_tokens: 10_000,
                    output_tokens: 2_000,
                    thoughts_tokens: 1_500,
                    cached_input_tokens: 0,
                }),
                finish_reason: Some("MAX_TOKENS".into()),
            }))),
        };
        let err = run_skeptic(
            &bad_json,
            &SkepticParams {
                model: "gemini-4-hydrogen",
                thinking_level: Some(ThinkingLevel::Low),
                candidates: &candidates,
                issues: &[],
                dismissals: &dismissals,
                pricing: Some(pricing),
            },
        )
        .await
        .err()
        .expect("should fail on invalid JSON");
        let stage_err = err
            .downcast_ref::<StageUsageError>()
            .expect("expected StageUsageError");
        assert_eq!(stage_err.stage, "skeptic");
        assert_eq!(stage_err.turns_completed, 1);
        assert_eq!(stage_err.usage.thoughts_tokens, 1_500);
        // (10k * 1.5 + 2k * 7.5) / 1e6 = 0.03
        assert!((stage_err.estimated_cost_usd.unwrap() - 0.03).abs() < 1e-9);

        // LLM transport failure wraps cleanly with 0 completed turns.
        let transport_err = StaticProvider {
            result: std::sync::Mutex::new(Some(Err(anyhow::anyhow!("operation timed out")))),
        };
        let err2 = run_skeptic(
            &transport_err,
            &SkepticParams {
                model: "gemini-4-hydrogen",
                thinking_level: Some(ThinkingLevel::Low),
                candidates: &candidates,
                issues: &[],
                dismissals: &dismissals,
                pricing: Some(pricing),
            },
        )
        .await
        .err()
        .expect("should fail on timeout");
        let stage_err2 = err2
            .downcast_ref::<StageUsageError>()
            .expect("expected StageUsageError");
        assert_eq!(stage_err2.stage, "skeptic");
        assert_eq!(stage_err2.turns_completed, 0);
        assert!(stage_err2.usage.is_empty());
    }
}
