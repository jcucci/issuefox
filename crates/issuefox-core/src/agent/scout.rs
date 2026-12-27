use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use tracing::{debug, info};

use crate::agent::tools::RepoToolbox;
use crate::config::ThinkingLevel;
use crate::git::{CodeScope, truncate_str};
use crate::llm::{CompletionRequest, LlmProvider, Message, TokenUsage, extract_json_payload};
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
}

pub struct ScoutResult {
    pub candidates: Vec<CandidateIssue>,
    pub usage: TokenUsage,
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

    let mut turns_used = 0usize;
    let mut total_usage = TokenUsage::default();
    loop {
        let allow_tools = !tools.is_empty() && turns_used < params.max_tool_turns;
        let req = CompletionRequest {
            model: params.model.to_string(),
            messages: messages.clone(),
            tools: if allow_tools {
                tools.clone()
            } else {
                Vec::new()
            },
            temperature: 0.25,
            max_tokens: ThinkingLevel::output_token_budget(params.thinking_level, 4096),
            json_mode: !allow_tools,
            thinking_level: params.thinking_level,
        };

        let resp = provider
            .complete(&req)
            .await
            .context("Stage 1 (Scout) LLM call failed")?;
        if let Some(usage) = resp.usage {
            total_usage += usage;
        }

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
            if turns_used >= params.max_tool_turns {
                messages.push(Message::user(
                    "Tool budget reached. Now return ONLY the final JSON object matching the required schema with no surrounding commentary.",
                ));
            }
            continue;
        }

        let json_str = extract_json_payload(&resp.content);
        let parsed: ScoutOutput = serde_json::from_str(json_str).with_context(|| {
            let finish_note = resp
                .finish_reason
                .as_deref()
                .map(|r| format!(" (finish_reason: {r})"))
                .unwrap_or_default();
            format!(
                "Stage 1 (Scout) returned invalid JSON{finish_note}. Raw output snippet: {}",
                truncate_str(&resp.content, 500)
            )
        })?;

        return Ok(ScoutResult {
            candidates: parsed.candidates,
            usage: total_usage,
        });
    }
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
