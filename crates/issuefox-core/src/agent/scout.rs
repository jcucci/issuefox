use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use tracing::{debug, info, warn};

use crate::agent::tools::RepoToolbox;
use crate::agent::{BudgetBreach, ScanBudget, StageUsageError};
use crate::catalog::ModelPricing;
use crate::ci::{format_cost_usd, format_token_usage_summary};
use crate::config::ThinkingLevel;
use crate::git::{CodeScope, truncate_str};
use crate::llm::{
    CompletionRequest, LlmProvider, Message, TokenUsage, ToolChoice, extract_json_payload,
};
use crate::scoring::CandidateIssue;
use crate::state::DismissalStore;
use crate::tracker::ExistingIssue;

#[derive(Debug, Deserialize)]
struct ScoutOutput {
    #[serde(default)]
    candidates: Vec<CandidateIssue>,
}

pub struct ScoutParams<'a> {
    pub repo_root: &'a Path,
    pub scope: &'a CodeScope,
    pub issues: &'a [ExistingIssue],
    pub dismissals: &'a DismissalStore,
    pub focus: &'a [String],
    pub model: &'a str,
    pub thinking_level: Option<ThinkingLevel>,
    pub supports_tools: bool,
    pub max_tool_turns: usize,
    pub max_candidates: usize,
    pub pricing: Option<ModelPricing>,
    pub budget: ScanBudget,
}

pub struct ScoutResult {
    pub candidates: Vec<CandidateIssue>,
    pub usage: TokenUsage,
    pub budget_breach: Option<BudgetBreach>,
}

pub async fn run_scout(
    provider: &dyn LlmProvider,
    params: &ScoutParams<'_>,
) -> Result<ScoutResult> {
    let toolbox = RepoToolbox::new(params.repo_root, params.issues);
    let system_prompt = build_scout_system_prompt(params.focus, params.max_candidates);
    let user_prompt = build_scout_user_prompt(params.scope, params.issues, params.dismissals);

    let mut messages = vec![Message::system(system_prompt), Message::user(user_prompt)];
    let tools = if params.supports_tools && params.max_tool_turns > 0 {
        RepoToolbox::tool_specs()
    } else {
        Vec::new()
    };

    if let Some(limit_usd) = params.budget.max_cost_usd
        && params.pricing.is_none()
    {
        warn!(
            model = params.model,
            max_cost_usd = limit_usd,
            "max_cost_usd is configured, but no pricing is available for this model; USD cost guard cannot be enforced"
        );
    }

    let mut turns_used = 0usize;
    let mut turns_completed = 0usize;
    let mut total_usage = TokenUsage::default();
    let mut budget_breach: Option<BudgetBreach> = None;

    loop {
        let allow_tools =
            !tools.is_empty() && turns_used < params.max_tool_turns && budget_breach.is_none();
        let (req_tools, tool_choice) = if allow_tools {
            (tools.clone(), ToolChoice::Auto)
        } else if !tools.is_empty() && turns_used > 0 {
            // Keep tool definitions attached once prior tool_use/tool_result turns exist
            // in message history, while explicitly disabling further tool calls.
            (tools.clone(), ToolChoice::None)
        } else {
            (Vec::new(), ToolChoice::Auto)
        };
        let req = CompletionRequest {
            model: params.model.to_string(),
            messages: messages.clone(),
            tools: req_tools,
            tool_choice,
            temperature: 0.25,
            max_tokens: ThinkingLevel::output_token_budget(params.thinking_level, 4096),
            json_mode: !allow_tools,
            thinking_level: params.thinking_level,
        };

        let resp = match provider
            .complete(&req)
            .await
            .context("Stage 1 (Scout) LLM call failed")
        {
            Ok(resp) => resp,
            Err(err) => {
                let estimated_cost_usd = (!total_usage.is_empty())
                    .then(|| params.pricing.map(|p| p.estimate_cost(total_usage)))
                    .flatten();
                log_scout_failure(
                    params.model,
                    turns_completed,
                    total_usage,
                    estimated_cost_usd,
                    &err,
                );
                return Err(anyhow::Error::new(StageUsageError {
                    stage: "scout",
                    model: params.model.to_string(),
                    turns_completed,
                    usage: total_usage,
                    estimated_cost_usd,
                    source: err,
                }));
            }
        };

        turns_completed += 1;
        let turn_usage = resp.usage.unwrap_or_default();
        if resp.usage.is_some() {
            total_usage += turn_usage;
        }
        let cumulative_cost = (!total_usage.is_empty())
            .then(|| params.pricing.map(|p| p.estimate_cost(total_usage)))
            .flatten();

        info!(
            stage = "scout",
            turn = turns_completed,
            model = params.model,
            turn_input_tokens = turn_usage.input_tokens,
            turn_output_tokens = turn_usage.output_tokens,
            turn_thoughts_tokens = turn_usage.thoughts_tokens,
            turn_cached_input_tokens = turn_usage.cached_input_tokens,
            cumulative_input_tokens = total_usage.input_tokens,
            cumulative_output_tokens = total_usage.output_tokens,
            cumulative_thoughts_tokens = total_usage.thoughts_tokens,
            cumulative_cached_input_tokens = total_usage.cached_input_tokens,
            cumulative_total_tokens = total_usage.total_tokens(),
            estimated_cost_usd = cumulative_cost,
            "Scout turn completed"
        );

        if allow_tools && !resp.tool_calls.is_empty() {
            turns_used += 1;
            info!(
                turn = turns_used,
                calls = resp.tool_calls.len(),
                "Scout invoking read-only repo tools"
            );
            messages.push(
                Message::assistant(resp.content, resp.tool_calls.clone())
                    .with_thinking_blocks(resp.thinking_blocks),
            );
            for call in resp.tool_calls {
                debug!(tool = %call.name, args = %call.arguments, "Executing repo tool");
                let result = toolbox.execute(&call.name, &call.arguments);
                messages.push(Message::tool_result(call.id, call.name, result));
            }

            if let Some(breach) = params.budget.check(total_usage, cumulative_cost) {
                warn!(
                    stage = "scout",
                    turn = turns_completed,
                    model = params.model,
                    usage = %format_token_usage_summary(total_usage),
                    cost = %cumulative_cost.map(format_cost_usd).unwrap_or_else(|| "unknown".into()),
                    breach = %breach,
                    "Scout scan budget reached; stopping further tool turns and forcing final synthesis"
                );
                messages.push(Message::user(format!(
                    "Scan budget reached ({breach}). Stop calling tools and return ONLY the final JSON object matching the required schema with no surrounding commentary."
                )));
                budget_breach = Some(breach);
            } else if turns_used >= params.max_tool_turns {
                messages.push(Message::user(
                    "Tool budget reached. Now return ONLY the final JSON object matching the required schema with no surrounding commentary.",
                ));
            }
            continue;
        }

        let json_str = extract_json_payload(&resp.content);
        let parsed: ScoutOutput = match serde_json::from_str(json_str).with_context(|| {
            let finish_note = resp
                .finish_reason
                .as_deref()
                .map(|r| format!(" (finish_reason: {r})"))
                .unwrap_or_default();
            format!(
                "Stage 1 (Scout) returned invalid JSON{finish_note}. Raw output snippet: {}",
                truncate_str(&resp.content, 500)
            )
        }) {
            Ok(parsed) => parsed,
            Err(err) => {
                log_scout_failure(
                    params.model,
                    turns_completed,
                    total_usage,
                    cumulative_cost,
                    &err,
                );
                return Err(anyhow::Error::new(StageUsageError {
                    stage: "scout",
                    model: params.model.to_string(),
                    turns_completed,
                    usage: total_usage,
                    estimated_cost_usd: cumulative_cost,
                    source: err,
                }));
            }
        };

        return Ok(ScoutResult {
            candidates: parsed.candidates,
            usage: total_usage,
            budget_breach,
        });
    }
}

fn log_scout_failure(
    model: &str,
    turns_completed: usize,
    usage: TokenUsage,
    estimated_cost_usd: Option<f64>,
    err: &anyhow::Error,
) {
    warn!(
        stage = "scout",
        model,
        turns_completed,
        input_tokens = usage.input_tokens,
        output_tokens = usage.output_tokens,
        thoughts_tokens = usage.thoughts_tokens,
        cached_input_tokens = usage.cached_input_tokens,
        total_tokens = usage.total_tokens(),
        estimated_cost_usd,
        usage_summary = %format_token_usage_summary(usage),
        cost_summary = %estimated_cost_usd.map(format_cost_usd).unwrap_or_else(|| "unknown".into()),
        error = %format!("{err:#}"),
        "Stage 1 (Scout) failed; accumulated token usage prior to failure (failed in-flight request may also incur provider billing)"
    );
}

fn build_scout_system_prompt(focus: &[String], max_candidates: usize) -> String {
    let focus_list = if focus.is_empty() {
        "bugs, tests, tech-debt".to_string()
    } else {
        focus.join(", ")
    };

    format!(
        r#"You are IssueFox Scout — a sharp, pragmatic staff engineer reviewing code alongside a repository's existing issues.

Your job is to propose up to {max_candidates} high-signal, concrete follow-up issues that genuinely improve the codebase.

Rules:
1. Prioritize these focus lenses: {focus_list}.
2. NEVER propose duplicates of existing open issues, recently completed issues, closed-as-not_planned/canceled/duplicate issues, or previously dismissed topics.
3. Every candidate MUST cite exact file paths and symbols/line ranges you actually observed (use the read-only tools to verify assumptions if available).
4. Do NOT nitpick formatting, trivial style preferences, or speculative enterprise abstractions. If the code looks solid, return an empty candidates array.
5. Do NOT assign numeric scores — an independent Skeptic pass will score your candidates.
6. If a candidate relates to (but does not duplicate) an existing open issue, set `related_issue` to that issue number.

Return ONLY valid JSON matching this exact schema:
{{
  "candidates": [
    {{
      "id": "c1",
      "title": "Concise, actionable issue title",
      "category": "bugs|tests|tech-debt|security|perf|docs|dx",
      "summary": "Clear technical description of the gap or risk",
      "why_it_matters": "Concrete user or engineering impact",
      "evidence": ["path/to/file.rs:10-42 (symbol_name)"],
      "acceptance_criteria": [
        "Specific, verifiable criterion 1",
        "Specific, verifiable criterion 2"
      ],
      "related_issue": null
    }}
  ]
}}"#
    )
}

fn build_scout_user_prompt(
    scope: &CodeScope,
    issues: &[ExistingIssue],
    dismissals: &DismissalStore,
) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Code Scope: {} (HEAD `{}`)\n\n",
        scope.label, scope.head_sha
    ));

    if !scope.commit_log.is_empty() {
        out.push_str("## Commits in Scope\n");
        for line in &scope.commit_log {
            out.push_str(&format!("- {line}\n"));
        }
        out.push('\n');
    }

    if !scope.changed_files.is_empty() {
        out.push_str("## Files in Scope\n");
        for f in &scope.changed_files {
            out.push_str(&format!("- `{f}`\n"));
        }
        out.push('\n');
    }

    if !scope.context_files.is_empty() {
        out.push_str("## Repository Guidelines & Context Docs\n");
        for doc in &scope.context_files {
            out.push_str(&format!("### {}\n{}\n\n", doc.path, doc.content));
        }
    }

    out.push_str("## Existing Issues (Open & Recently Closed)\n");
    if issues.is_empty() {
        out.push_str("_None fetched._\n\n");
    } else {
        for issue in issues.iter().take(120) {
            let reason = issue
                .state_reason
                .as_deref()
                .map(|r| format!("/{r}"))
                .unwrap_or_default();
            let labels = if issue.labels.is_empty() {
                String::new()
            } else {
                format!(" [{}]", issue.labels.join(", "))
            };
            out.push_str(&format!(
                "- #{} ({}{}): {}{}\n",
                issue.number, issue.state, reason, issue.title, labels
            ));
        }
        out.push('\n');
    }

    if !dismissals.entries.is_empty() {
        out.push_str("## Previously Dismissed Suggestions (Do NOT re-suggest)\n");
        for d in dismissals.entries.iter().take(40) {
            out.push_str(&format!("- [{}] {}\n", d.category, d.title));
        }
        out.push('\n');
    }

    if !scope.diff_text.is_empty() {
        out.push_str("## Git Diff\n```diff\n");
        out.push_str(&scope.diff_text);
        out.push_str("\n```\n\n");
    }

    if !scope.file_snapshots.is_empty() {
        out.push_str("## File Snapshots\n");
        for snap in &scope.file_snapshots {
            out.push_str(&format!(
                "### `{}`\n```\n{}\n```\n\n",
                snap.path, snap.content
            ));
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use serde_json::json;
    use tempfile::tempdir;

    use super::*;
    use crate::llm::{CompletionResponse, Role, ToolCall};

    struct RecordingProvider {
        responses: Mutex<VecDeque<CompletionResponse>>,
        requests: Mutex<Vec<CompletionRequest>>,
    }

    impl RecordingProvider {
        fn new(responses: Vec<CompletionResponse>) -> Self {
            Self {
                responses: Mutex::new(VecDeque::from(responses)),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn recorded_requests(&self) -> Vec<CompletionRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl LlmProvider for RecordingProvider {
        async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| anyhow::anyhow!("unexpected extra LLM call"))
        }

        fn name(&self) -> &'static str {
            "recording-mock"
        }
    }

    fn sample_scope() -> CodeScope {
        CodeScope {
            label: "diff".into(),
            head_sha: "abc1234".into(),
            commit_log: vec!["abc1234 test commit".into()],
            changed_files: vec!["lib.rs".into()],
            diff_text: "+pub fn demo() {}".into(),
            file_snapshots: Vec::new(),
            context_files: Vec::new(),
        }
    }

    fn tool_call_response(
        content: &str,
        id: &str,
        name: &str,
        arguments: serde_json::Value,
        input_tokens: u64,
        output_tokens: u64,
    ) -> CompletionResponse {
        CompletionResponse {
            content: content.into(),
            tool_calls: vec![ToolCall {
                id: id.into(),
                name: name.into(),
                arguments,
                thought_signature: None,
            }],
            thinking_blocks: Vec::new(),
            usage: Some(TokenUsage {
                input_tokens,
                output_tokens,
                thoughts_tokens: 0,
                cached_input_tokens: 0,
            }),
            finish_reason: Some("tool_use".into()),
        }
    }

    fn text_response(content: &str, usage: Option<TokenUsage>) -> CompletionResponse {
        CompletionResponse {
            content: content.into(),
            tool_calls: Vec::new(),
            thinking_blocks: Vec::new(),
            usage,
            finish_reason: Some("end_turn".into()),
        }
    }

    fn test_scout_params<'a>(
        repo_root: &'a Path,
        scope: &'a CodeScope,
        dismissals: &'a DismissalStore,
        supports_tools: bool,
        max_tool_turns: usize,
    ) -> ScoutParams<'a> {
        ScoutParams {
            repo_root,
            scope,
            issues: &[],
            dismissals,
            focus: &[],
            model: "claude-sonnet-5-6",
            thinking_level: None,
            supports_tools,
            max_tool_turns,
            max_candidates: 5,
            pricing: None,
            budget: ScanBudget::default(),
        }
    }

    #[tokio::test]
    async fn retains_tools_with_tool_choice_none_on_final_turn_after_max_tool_turns() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("lib.rs"), "pub fn demo() {}\n").unwrap();

        let provider = RecordingProvider::new(vec![
            tool_call_response(
                "Inspecting lib.rs",
                "tu_1",
                "read_file",
                json!({ "path": "lib.rs" }),
                100,
                20,
            ),
            tool_call_response("", "tu_2", "list_files", json!({}), 150, 25),
            text_response(
                r#"{"candidates": []}"#,
                Some(TokenUsage {
                    input_tokens: 200,
                    output_tokens: 30,
                    thoughts_tokens: 0,
                    cached_input_tokens: 0,
                }),
            ),
        ]);

        let scope = sample_scope();
        let dismissals = DismissalStore::default();
        let params = test_scout_params(dir.path(), &scope, &dismissals, true, 2);
        let result = run_scout(&provider, &params).await.unwrap();

        assert!(result.candidates.is_empty());
        assert_eq!(result.budget_breach, None);
        assert_eq!(
            result.usage,
            TokenUsage {
                input_tokens: 450,
                output_tokens: 75,
                thoughts_tokens: 0,
                cached_input_tokens: 0,
            }
        );

        let recorded = provider.recorded_requests();
        assert_eq!(recorded.len(), 3);

        let expected_names: Vec<String> = RepoToolbox::tool_specs()
            .into_iter()
            .map(|t| t.name)
            .collect();

        // Turns 0 and 1: tools enabled with ToolChoice::Auto and json_mode disabled.
        for req in &recorded[..2] {
            let names: Vec<String> = req.tools.iter().map(|t| t.name.clone()).collect();
            assert_eq!(names, expected_names);
            assert_eq!(req.tool_choice, ToolChoice::Auto);
            assert!(!req.json_mode);
        }

        // Turn 2 (post-budget final turn): tools retained with ToolChoice::None and json_mode enabled.
        let final_req = &recorded[2];
        let final_names: Vec<String> = final_req.tools.iter().map(|t| t.name.clone()).collect();
        assert_eq!(final_names, expected_names);
        assert_eq!(final_req.tool_choice, ToolChoice::None);
        assert!(final_req.json_mode);
        assert!(
            final_req
                .messages
                .iter()
                .any(|m| m.role == Role::Assistant && !m.tool_calls.is_empty())
        );
        assert!(final_req.messages.iter().any(|m| m.role == Role::Tool));
        let last_msg = final_req.messages.last().unwrap();
        assert_eq!(last_msg.role, Role::User);
        assert!(last_msg.content.contains("Tool budget reached"));
    }

    #[tokio::test]
    async fn omits_tools_when_max_tool_turns_is_zero_or_tools_unsupported() {
        let dir = tempdir().unwrap();
        let scope = sample_scope();
        let dismissals = DismissalStore::default();

        for (supports_tools, max_tool_turns) in [(true, 0), (false, 3)] {
            let provider =
                RecordingProvider::new(vec![text_response(r#"{"candidates": []}"#, None)]);
            let params = test_scout_params(
                dir.path(),
                &scope,
                &dismissals,
                supports_tools,
                max_tool_turns,
            );
            run_scout(&provider, &params).await.unwrap();

            let recorded = provider.recorded_requests();
            assert_eq!(recorded.len(), 1);
            assert!(recorded[0].tools.is_empty());
            assert_eq!(recorded[0].tool_choice, ToolChoice::Auto);
            assert!(recorded[0].json_mode);
        }
    }

    #[tokio::test]
    async fn stops_tool_turns_and_forces_synthesis_when_token_budget_reached() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("lib.rs"), "pub fn demo() {}\n").unwrap();
        let scope = sample_scope();
        let dismissals = DismissalStore::default();

        // Token budget reached on turn 1 out of 4 allowed tool turns -> forces immediate synthesis on turn 2.
        let token_provider = RecordingProvider::new(vec![
            tool_call_response(
                "Reading lib.rs",
                "tu_1",
                "read_file",
                json!({ "path": "lib.rs" }),
                9_000,
                1_500,
            ),
            text_response(
                r#"{"candidates": []}"#,
                Some(TokenUsage {
                    input_tokens: 10_000,
                    output_tokens: 400,
                    thoughts_tokens: 200,
                    cached_input_tokens: 8_000,
                }),
            ),
        ]);

        let mut token_params = test_scout_params(dir.path(), &scope, &dismissals, true, 4);
        token_params.budget = ScanBudget {
            max_total_tokens: Some(10_000),
            max_cost_usd: None,
        };
        let token_res = run_scout(&token_provider, &token_params).await.unwrap();
        assert_eq!(
            token_res.budget_breach,
            Some(BudgetBreach::MaxTokens {
                used: 10_500,
                limit: 10_000,
            })
        );
        assert_eq!(token_res.usage.thoughts_tokens, 200);
        assert_eq!(token_res.usage.cached_input_tokens, 8_000);

        let reqs = token_provider.recorded_requests();
        assert_eq!(reqs.len(), 2, "must stop tool loop after turn 1");
        assert_eq!(reqs[0].tool_choice, ToolChoice::Auto);
        assert_eq!(reqs[1].tool_choice, ToolChoice::None);
        assert!(reqs[1].json_mode);
        assert!(
            reqs[1]
                .messages
                .last()
                .unwrap()
                .content
                .contains("Scan budget reached")
        );
    }

    #[tokio::test]
    async fn stops_tool_turns_and_forces_synthesis_when_cost_budget_reached() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("lib.rs"), "pub fn demo() {}\n").unwrap();
        let scope = sample_scope();
        let dismissals = DismissalStore::default();

        // Cost budget reached on turn 1 using Gemini 4 Neon pricing ($3/M in, $15/M out).
        let cost_provider = RecordingProvider::new(vec![
            tool_call_response(
                "Inspecting",
                "tu_1",
                "list_files",
                json!({}),
                50_000,
                10_000,
            ),
            text_response(
                r#"{"candidates": []}"#,
                Some(TokenUsage {
                    input_tokens: 55_000,
                    output_tokens: 500,
                    thoughts_tokens: 100,
                    cached_input_tokens: 45_000,
                }),
            ),
        ]);

        let mut cost_params = test_scout_params(dir.path(), &scope, &dismissals, true, 4);
        cost_params.pricing = Some(ModelPricing::new(3.0, 15.0, Some(0.15)));
        cost_params.budget = ScanBudget {
            max_total_tokens: None,
            max_cost_usd: Some(0.25),
        };
        // Turn 1 cost = (50k * 3 + 10k * 15) / 1e6 = $0.30 >= $0.25
        let cost_res = run_scout(&cost_provider, &cost_params).await.unwrap();
        assert!(matches!(
            cost_res.budget_breach,
            Some(BudgetBreach::MaxCostUsd { used_usd, limit_usd })
                if (used_usd - 0.30).abs() < 1e-9 && (limit_usd - 0.25).abs() < 1e-9
        ));
        assert_eq!(cost_provider.recorded_requests().len(), 2);
    }

    #[tokio::test]
    async fn preserves_accumulated_usage_and_cost_on_mid_loop_and_json_failures() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("lib.rs"), "pub fn demo() {}\n").unwrap();
        let scope = sample_scope();
        let dismissals = DismissalStore::default();
        let pricing = ModelPricing::new(3.0, 15.0, Some(0.15));

        // Turn 1 succeeds with tool call; Turn 2 fails (provider returns error, simulating timeout).
        let timeout_provider = RecordingProvider::new(vec![CompletionResponse {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: "tu_1".into(),
                name: "read_file".into(),
                arguments: json!({ "path": "lib.rs" }),
                thought_signature: None,
            }],
            thinking_blocks: Vec::new(),
            usage: Some(TokenUsage {
                input_tokens: 40_000,
                output_tokens: 4_000,
                thoughts_tokens: 3_500,
                cached_input_tokens: 10_000,
            }),
            finish_reason: Some("STOP".into()),
        }]);

        let mut params = test_scout_params(dir.path(), &scope, &dismissals, true, 4);
        params.pricing = Some(pricing);
        let err = run_scout(&timeout_provider, &params)
            .await
            .err()
            .expect("turn 2 should fail");
        let stage_err = err
            .downcast_ref::<StageUsageError>()
            .expect("error should carry StageUsageError telemetry");
        assert_eq!(stage_err.stage, "scout");
        assert_eq!(stage_err.turns_completed, 1);
        assert_eq!(stage_err.usage.input_tokens, 40_000);
        assert_eq!(stage_err.usage.output_tokens, 4_000);
        assert_eq!(stage_err.usage.thoughts_tokens, 3_500);
        assert_eq!(stage_err.usage.cached_input_tokens, 10_000);
        // (30k * 3.0 + 10k * 0.15 + 4k * 15.0) / 1e6 = 0.09 + 0.0015 + 0.06 = 0.1515
        let est = stage_err.estimated_cost_usd.expect("expected cost");
        assert!((est - 0.1515).abs() < 1e-9, "unexpected cost: {est}");

        // Invalid JSON on final response also preserves that turn's usage in StageUsageError.
        let bad_json_provider = RecordingProvider::new(vec![text_response(
            "{not valid json",
            Some(TokenUsage {
                input_tokens: 20_000,
                output_tokens: 2_000,
                thoughts_tokens: 1_800,
                cached_input_tokens: 0,
            }),
        )]);
        let mut json_params = test_scout_params(dir.path(), &scope, &dismissals, false, 0);
        json_params.pricing = Some(pricing);
        let json_err = run_scout(&bad_json_provider, &json_params)
            .await
            .err()
            .expect("invalid JSON should fail");
        let json_stage_err = json_err
            .downcast_ref::<StageUsageError>()
            .expect("JSON error should carry StageUsageError");
        assert_eq!(json_stage_err.turns_completed, 1);
        assert_eq!(json_stage_err.usage.total_tokens(), 22_000);
        assert_eq!(json_stage_err.usage.thoughts_tokens, 1_800);
        // (20k * 3.0 + 2k * 15.0) / 1e6 = 0.09
        assert!((json_stage_err.estimated_cost_usd.unwrap() - 0.09).abs() < 1e-9);
    }
}
