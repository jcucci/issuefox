use std::path::Path;

use anyhow::Result;
use tracing::warn;

use crate::agent::scout::{ScoutParams, run_scout};
use crate::agent::skeptic::{SkepticParams, run_skeptic};
use crate::agent::{ScanBudget, StageUsageError};
use crate::catalog::{
    ModelInfo, curated_models, estimate_run_cost_with_fallback, find_model_info,
    find_model_pricing_with_fallback, list_models_from_catalog, load_cached_catalog,
    lookup_cached_model_info, resolve_runtime_models_with_catalog,
};
use crate::ci::{format_cost_usd, format_token_usage_summary};
use crate::config::{Config, ProviderConfig, ThinkingLevel};
use crate::git::{CodeScope, ScopeSelection, collect_scope};
use crate::llm::{TokenUsage, build_provider};
use crate::scoring::{FilterOptions, ScoredSuggestion, combine_and_filter};
use crate::state::DismissalStore;
use crate::tracker::{ExistingIssue, FetchIssuesOptions, IssueTracker};

struct AbortOnDrop<T>(Option<tokio::task::JoinHandle<T>>);

impl<T> AbortOnDrop<T> {
    fn new(handle: tokio::task::JoinHandle<T>) -> Self {
        Self(Some(handle))
    }

    async fn join(mut self) -> Option<T> {
        let handle = self.0.take()?;
        handle.await.ok()
    }
}

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
        }
    }
}

const CHARS_PER_TOKEN_ESTIMATE: u128 = 4;
const CONTEXT_BUDGET_NUMERATOR: u128 = 3;
const CONTEXT_BUDGET_DENOMINATOR: u128 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextClampInfo {
    pub context_window: u64,
    pub configured_chars: usize,
    pub clamped_chars: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelAdjustments {
    pub supports_tools: bool,
    pub max_context_chars: usize,
    pub tools_auto_disabled: bool,
    pub context_clamped: Option<ContextClampInfo>,
}

/// Computes the recommended prompt context character budget (~75% of `context_window * 4` chars),
/// reserving ~25% headroom for the system prompt, issue list, tool turns, and model output.
pub fn recommended_max_context_chars(context_window: u64) -> Option<usize> {
    if context_window == 0 {
        return None;
    }
    let budget_u128 =
        u128::from(context_window) * CHARS_PER_TOKEN_ESTIMATE * CONTEXT_BUDGET_NUMERATOR
            / CONTEXT_BUDGET_DENOMINATOR;
    let budget = usize::try_from(budget_u128).unwrap_or(usize::MAX);
    Some(budget.max(1))
}

/// Derives effective `supports_tools` and `max_context_chars` from cached/resolved catalog metadata
/// without overriding an explicitly configured `supports_tools = true`.
pub fn resolve_model_adjustments(
    provider_cfg: &ProviderConfig,
    model_info: Option<&ModelInfo>,
) -> ModelAdjustments {
    let mut supports_tools = provider_cfg.supports_tools;
    let mut tools_auto_disabled = false;

    if supports_tools
        && provider_cfg.max_tool_turns > 0
        && !provider_cfg.supports_tools_explicit
        && model_info.and_then(|m| m.tool_call) == Some(false)
    {
        supports_tools = false;
        tools_auto_disabled = true;
    }

    let mut max_context_chars = provider_cfg.max_context_chars;
    let mut context_clamped = None;

    if let Some(context_window) = model_info.and_then(|m| m.context_window)
        && let Some(limit_chars) = recommended_max_context_chars(context_window)
        && max_context_chars > limit_chars
    {
        context_clamped = Some(ContextClampInfo {
            context_window,
            configured_chars: max_context_chars,
            clamped_chars: limit_chars,
        });
        max_context_chars = limit_chars;
    }

    ModelAdjustments {
        supports_tools,
        max_context_chars,
        tools_auto_disabled,
        context_clamped,
    }
}

fn merge_model_metadata(
    primary: Option<ModelInfo>,
    fallback: Option<ModelInfo>,
) -> Option<ModelInfo> {
    match (primary, fallback) {
        (Some(mut p), Some(f)) => {
            if p.tool_call.is_none() {
                p.tool_call = f.tool_call;
            }
            if p.context_window.is_none() {
                p.context_window = f.context_window;
            }
            if p.max_output.is_none() {
                p.max_output = f.max_output;
            }
            if p.pricing.is_none() {
                p.pricing = f.pricing;
            }
            Some(p)
        }
        (Some(p), None) => Some(p),
        (None, Some(f)) => Some(f),
        (None, None) => None,
    }
}

/// Structured lifecycle events emitted by `run_scan_pipeline` so any frontend
/// (CLI, TUI, MCP server, CI runner) can render progress in its own way.
#[derive(Debug, Clone)]
pub enum ProgressEvent {
    ScopeCollected {
        label: String,
        file_count: usize,
    },
    ModelsResolved {
        provider: String,
        scout_model: String,
        scorer_model: String,
        scout_thinking_level: Option<ThinkingLevel>,
        scorer_thinking_level: Option<ThinkingLevel>,
    },
    ToolsAutoDisabled {
        model: String,
        reason: String,
    },
    ContextBudgetClamped {
        model: String,
        context_window: u64,
        configured_chars: usize,
        clamped_chars: usize,
    },
    IssuesFetched {
        count: usize,
    },
    IssuesFetchWarning {
        message: String,
    },
    RunningScout {
        model: String,
    },
    BudgetReached {
        stage: String,
        reason: String,
        token_usage: TokenUsage,
        estimated_cost_usd: Option<f64>,
    },
    RunningSkeptic {
        model: String,
        candidate_count: usize,
    },
    StageFailed {
        stage: String,
        model: String,
        turns_completed: usize,
        token_usage: TokenUsage,
        estimated_cost_usd: Option<f64>,
        error: String,
    },
    Completed {
        suggestion_count: usize,
        token_usage: TokenUsage,
        estimated_cost_usd: Option<f64>,
    },
}

pub struct ScanPipelineOptions<'a> {
    pub repo_root: &'a Path,
    pub config: &'a Config,
    pub scope: ScopeSelection,
    pub fetch_existing_issues: bool,
    pub tracker: Option<&'a dyn IssueTracker>,
}

pub struct ScanPipelineOutput {
    pub scope: CodeScope,
    pub scout_model: String,
    pub scorer_model: String,
    pub existing_issues: Vec<ExistingIssue>,
    pub dismissals: DismissalStore,
    pub suggestions: Vec<ScoredSuggestion>,
    pub token_usage: TokenUsage,
    pub scout_usage: TokenUsage,
    pub skeptic_usage: TokenUsage,
    pub estimated_cost_usd: Option<f64>,
    pub budget_guard_note: Option<String>,
    pub empty_scope: bool,
}

pub async fn run_scan_pipeline<F>(
    opts: &ScanPipelineOptions<'_>,
    mut on_progress: F,
) -> Result<ScanPipelineOutput>
where
    F: FnMut(ProgressEvent),
{
    let cfg = opts.config;
    let mut scope = collect_scope(
        opts.repo_root,
        opts.scope.clone(),
        &cfg.scan.ignore_paths,
        &cfg.scan.context_files,
        cfg.provider.max_context_chars,
    )?;

    on_progress(ProgressEvent::ScopeCollected {
        label: scope.label.clone(),
        file_count: scope.changed_files.len(),
    });

    let dismissals = DismissalStore::load(opts.repo_root)?;

    if scope.changed_files.is_empty()
        && scope.diff_text.is_empty()
        && scope.file_snapshots.is_empty()
    {
        let (scout_model, scorer_model) = (
            cfg.provider.resolved_model(),
            cfg.provider.resolved_scorer_model(),
        );
        return Ok(ScanPipelineOutput {
            scope,
            scout_model,
            scorer_model,
            existing_issues: Vec::new(),
            dismissals,
            suggestions: Vec::new(),
            token_usage: TokenUsage::default(),
            scout_usage: TokenUsage::default(),
            skeptic_usage: TokenUsage::default(),
            estimated_cost_usd: None,
            budget_guard_note: None,
            empty_scope: true,
        });
    }

    let (scout_model, scorer_model, resolved_catalog, stale_cached_models, model_info) =
        if cfg.provider.wants_dynamic_latest() {
            let (scout, scorer, models) = resolve_runtime_models_with_catalog(&cfg.provider).await;
            let primary = find_model_info(&models, &scout).cloned();
            let needs_fallback = primary
                .as_ref()
                .is_none_or(|m| m.tool_call.is_none() || m.context_window.is_none());
            let fallback = if needs_fallback {
                let kind = cfg.provider.kind;
                let catalog_url = cfg.provider.catalog_url.clone();
                let cache_dir = cfg.provider.catalog_cache_dir.clone();
                let model_id = scout.clone();
                tokio::task::spawn_blocking(move || {
                    lookup_cached_model_info(kind, &catalog_url, cache_dir.as_deref(), &model_id)
                })
                .await
                .ok()
                .flatten()
            } else {
                None
            };
            let merged = merge_model_metadata(primary, fallback);
            (scout, scorer, Some(models), None, merged)
        } else {
            let scout = cfg.provider.resolved_model();
            let scorer = cfg.provider.resolved_scorer_model();
            let kind = cfg.provider.kind;
            let catalog_url = cfg.provider.catalog_url.clone();
            let cache_dir = cfg.provider.catalog_cache_dir.clone();
            let cached = tokio::task::spawn_blocking(move || {
                load_cached_catalog(kind, &catalog_url, cache_dir.as_deref())
            })
            .await
            .ok()
            .flatten();

            let (fresh_models, stale_models, info) = match cached {
                Some(cached) => {
                    let info = find_model_info(&cached.models, &scout)
                        .cloned()
                        .or_else(|| find_model_info(&curated_models(kind), &scout).cloned());
                    if cached.fresh {
                        (Some(cached.models), None, info)
                    } else {
                        (None, Some(cached.models), info)
                    }
                }
                None => (
                    None,
                    None,
                    find_model_info(&curated_models(kind), &scout).cloned(),
                ),
            };
            (scout, scorer, fresh_models, stale_models, info)
        };

    let adjustments = resolve_model_adjustments(&cfg.provider, model_info.as_ref());
    if adjustments.max_context_chars < cfg.provider.max_context_chars {
        scope.clamp_to_budget(adjustments.max_context_chars);
    }

    let scout_thinking = cfg.provider.effective_thinking_level(&scout_model);
    let scorer_thinking = cfg.provider.effective_scorer_thinking_level(&scorer_model);

    on_progress(ProgressEvent::ModelsResolved {
        provider: cfg.provider.kind.as_str().to_string(),
        scout_model: scout_model.clone(),
        scorer_model: scorer_model.clone(),
        scout_thinking_level: scout_thinking,
        scorer_thinking_level: scorer_thinking,
    });

    if adjustments.tools_auto_disabled {
        on_progress(ProgressEvent::ToolsAutoDisabled {
            model: scout_model.clone(),
            reason: "catalog metadata reports tool_call = false".to_string(),
        });
    }
    if let Some(clamp) = adjustments.context_clamped {
        on_progress(ProgressEvent::ContextBudgetClamped {
            model: scout_model.clone(),
            context_window: clamp.context_window,
            configured_chars: clamp.configured_chars,
            clamped_chars: clamp.clamped_chars,
        });
    }

    // When models were statically configured, fetch pricing catalog in the background so it
    // overlaps with issue fetching and LLM calls instead of blocking Stage 1 startup.
    let background_catalog: Option<AbortOnDrop<Vec<ModelInfo>>> =
        if resolved_catalog.is_none() && cfg.provider.kind.models_dev_provider_id().is_some() {
            let kind = cfg.provider.kind;
            let catalog_url = cfg.provider.catalog_url.clone();
            let cache_dir = cfg.provider.catalog_cache_dir.clone();
            Some(AbortOnDrop::new(tokio::spawn(async move {
                list_models_from_catalog(kind, &catalog_url, cache_dir.as_deref(), false)
                    .await
                    .models
            })))
        } else {
            None
        };

    let existing_issues = if opts.fetch_existing_issues
        && let Some(tracker) = opts.tracker
    {
        match tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: cfg.tracker.include_closed_days,
                max_open_issues: cfg.tracker.max_open_issues,
            })
            .await
        {
            Ok(issues) => {
                on_progress(ProgressEvent::IssuesFetched {
                    count: issues.len(),
                });
                issues
            }
            Err(err) => {
                on_progress(ProgressEvent::IssuesFetchWarning {
                    message: err.to_string(),
                });
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    let provider = build_provider(&cfg.provider)?;
    let max_candidates = (cfg.scan.max_suggestions * 2).clamp(4, 12);

    let pre_run_catalog = resolved_catalog
        .as_deref()
        .or(stale_cached_models.as_deref())
        .unwrap_or(&[]);
    let scout_pricing =
        find_model_pricing_with_fallback(pre_run_catalog, cfg.provider.kind, &scout_model);
    let scorer_pricing =
        find_model_pricing_with_fallback(pre_run_catalog, cfg.provider.kind, &scorer_model);
    let budget = ScanBudget {
        max_total_tokens: cfg.provider.max_total_tokens,
        max_cost_usd: cfg.provider.max_cost_usd,
    };

    on_progress(ProgressEvent::RunningScout {
        model: scout_model.clone(),
    });
    let scout_out = match run_scout(
        provider.as_ref(),
        &ScoutParams {
            repo_root: opts.repo_root,
            scope: &scope,
            issues: &existing_issues,
            dismissals: &dismissals,
            focus: &cfg.scan.default_focus,
            model: &scout_model,
            thinking_level: scout_thinking,
            supports_tools: adjustments.supports_tools,
            max_tool_turns: cfg.provider.max_tool_turns,
            max_candidates,
            pricing: scout_pricing,
            budget,
        },
    )
    .await
    {
        Ok(out) => out,
        Err(err) => {
            let (turns_completed, token_usage, estimated_cost_usd) =
                if let Some(stage_err) = err.downcast_ref::<StageUsageError>() {
                    (
                        stage_err.turns_completed,
                        stage_err.usage,
                        stage_err.estimated_cost_usd,
                    )
                } else {
                    (0, TokenUsage::default(), None)
                };
            on_progress(ProgressEvent::StageFailed {
                stage: "scout".to_string(),
                model: scout_model.clone(),
                turns_completed,
                token_usage,
                estimated_cost_usd,
                error: format!("{err:#}"),
            });
            return Err(err);
        }
    };

    let budget_guard_note = scout_out.budget_breach.as_ref().map(|breach| {
        let scout_cost = (!scout_out.usage.is_empty())
            .then(|| scout_pricing.map(|p| p.estimate_cost(scout_out.usage)))
            .flatten();
        let note = format!("Stopped tool exploration early ({breach})");
        on_progress(ProgressEvent::BudgetReached {
            stage: "scout".to_string(),
            reason: note.clone(),
            token_usage: scout_out.usage,
            estimated_cost_usd: scout_cost,
        });
        note
    });

    on_progress(ProgressEvent::RunningSkeptic {
        model: scorer_model.clone(),
        candidate_count: scout_out.candidates.len(),
    });
    let skeptic_out = match run_skeptic(
        provider.as_ref(),
        &SkepticParams {
            model: &scorer_model,
            thinking_level: scorer_thinking,
            candidates: &scout_out.candidates,
            issues: &existing_issues,
            dismissals: &dismissals,
            pricing: scorer_pricing,
        },
    )
    .await
    {
        Ok(out) => out,
        Err(err) => {
            let (skeptic_turns, skeptic_usage) =
                if let Some(stage_err) = err.downcast_ref::<StageUsageError>() {
                    (stage_err.turns_completed, stage_err.usage)
                } else {
                    (0, TokenUsage::default())
                };
            let combined_usage = scout_out.usage + skeptic_usage;
            let combined_cost = estimate_run_cost_with_fallback(
                pre_run_catalog,
                cfg.provider.kind,
                &scout_model,
                scout_out.usage,
                &scorer_model,
                skeptic_usage,
            );
            if !scout_out.usage.is_empty() {
                warn!(
                    stage = "skeptic",
                    scout_model = %scout_model,
                    scorer_model = %scorer_model,
                    input_tokens = combined_usage.input_tokens,
                    output_tokens = combined_usage.output_tokens,
                    thoughts_tokens = combined_usage.thoughts_tokens,
                    cached_input_tokens = combined_usage.cached_input_tokens,
                    total_tokens = combined_usage.total_tokens(),
                    estimated_cost_usd = combined_cost,
                    usage_summary = %format_token_usage_summary(combined_usage),
                    cost_summary = %combined_cost.map(format_cost_usd).unwrap_or_else(|| "unknown".into()),
                    "Pipeline failed during Stage 2 (Skeptic); combined accumulated token usage across Stage 1 + Stage 2"
                );
            }
            on_progress(ProgressEvent::StageFailed {
                stage: "skeptic".to_string(),
                model: scorer_model.clone(),
                turns_completed: skeptic_turns,
                token_usage: combined_usage,
                estimated_cost_usd: combined_cost,
                error: format!("{err:#}"),
            });
            return Err(err);
        }
    };

    let token_usage = scout_out.usage + skeptic_out.usage;
    let catalog_models = if token_usage.is_empty() {
        drop(background_catalog);
        Vec::new()
    } else if let Some(models) = resolved_catalog {
        models
    } else if let Some(task) = background_catalog {
        task.join().await.unwrap_or_default()
    } else {
        Vec::new()
    };
    let estimated_cost_usd = estimate_run_cost_with_fallback(
        &catalog_models,
        cfg.provider.kind,
        &scout_model,
        scout_out.usage,
        &scorer_model,
        skeptic_out.usage,
    );

    let suggestions = combine_and_filter(
        scout_out.candidates,
        skeptic_out.ratings,
        &existing_issues,
        &dismissals,
        &FilterOptions {
            min_human_score: cfg.scoring.min_human_score,
            min_ai_score: cfg.scoring.min_ai_score,
            include_low: cfg.scoring.include_low,
            max_suggestions: cfg.scan.max_suggestions,
        },
    );

    on_progress(ProgressEvent::Completed {
        suggestion_count: suggestions.len(),
        token_usage,
        estimated_cost_usd,
    });

    Ok(ScanPipelineOutput {
        scope,
        scout_model,
        scorer_model,
        existing_issues,
        dismissals,
        suggestions,
        token_usage,
        scout_usage: scout_out.usage,
        skeptic_usage: skeptic_out.usage,
        estimated_cost_usd,
        budget_guard_note,
        empty_scope: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_model(tool_call: Option<bool>, context_window: Option<u64>) -> ModelInfo {
        ModelInfo {
            id: "test-model".into(),
            name: "Test Model".into(),
            provider: "openai".into(),
            context_window,
            max_output: Some(4_096),
            tool_call,
            reasoning: None,
            release_date: None,
            recommended_role: None,
            pricing: None,
        }
    }

    #[test]
    fn auto_disables_tools_when_catalog_reports_false_and_not_forced() {
        let cfg = ProviderConfig::default();
        let model = sample_model(Some(false), Some(128_000));

        let adj = resolve_model_adjustments(&cfg, Some(&model));
        assert!(!adj.supports_tools);
        assert!(adj.tools_auto_disabled);
        assert_eq!(adj.max_context_chars, cfg.max_context_chars);
        assert_eq!(adj.context_clamped, None);
    }

    #[test]
    fn preserves_tools_when_user_explicitly_forced_supports_tools() {
        let cfg = ProviderConfig {
            supports_tools: true,
            supports_tools_explicit: true,
            ..ProviderConfig::default()
        };
        let model = sample_model(Some(false), Some(128_000));

        let adj = resolve_model_adjustments(&cfg, Some(&model));
        assert!(adj.supports_tools);
        assert!(!adj.tools_auto_disabled);
    }

    #[test]
    fn skips_auto_disable_notice_when_tools_already_disabled_or_supported() {
        let disabled_cfg = ProviderConfig {
            supports_tools: false,
            ..ProviderConfig::default()
        };
        let no_tool_model = sample_model(Some(false), Some(128_000));
        let adj = resolve_model_adjustments(&disabled_cfg, Some(&no_tool_model));
        assert!(!adj.supports_tools);
        assert!(!adj.tools_auto_disabled);

        let zero_turns_cfg = ProviderConfig {
            max_tool_turns: 0,
            ..ProviderConfig::default()
        };
        let adj_zero = resolve_model_adjustments(&zero_turns_cfg, Some(&no_tool_model));
        assert!(adj_zero.supports_tools);
        assert!(!adj_zero.tools_auto_disabled);

        let default_cfg = ProviderConfig::default();
        let tool_model = sample_model(Some(true), Some(128_000));
        let adj_supported = resolve_model_adjustments(&default_cfg, Some(&tool_model));
        assert!(adj_supported.supports_tools);
        assert!(!adj_supported.tools_auto_disabled);

        let unknown_tool_model = sample_model(None, Some(128_000));
        let adj_unknown = resolve_model_adjustments(&default_cfg, Some(&unknown_tool_model));
        assert!(adj_unknown.supports_tools);
        assert!(!adj_unknown.tools_auto_disabled);
    }

    #[test]
    fn clamps_max_context_chars_to_75_percent_of_context_window() {
        assert_eq!(recommended_max_context_chars(0), None);
        assert_eq!(recommended_max_context_chars(8_192), Some(24_576));
        assert_eq!(recommended_max_context_chars(32_768), Some(98_304));
        assert_eq!(recommended_max_context_chars(128_000), Some(384_000));

        // Default 80,000 exceeds 75% of 8,192 * 4 (24,576) -> clamped
        let cfg = ProviderConfig::default();
        let small_model = sample_model(Some(true), Some(8_192));
        let adj = resolve_model_adjustments(&cfg, Some(&small_model));
        assert_eq!(adj.max_context_chars, 24_576);
        assert_eq!(
            adj.context_clamped,
            Some(ContextClampInfo {
                context_window: 8_192,
                configured_chars: 80_000,
                clamped_chars: 24_576,
            })
        );

        // User already configured smaller budget -> no clamp
        let small_cfg = ProviderConfig {
            max_context_chars: 20_000,
            ..ProviderConfig::default()
        };
        let adj_small = resolve_model_adjustments(&small_cfg, Some(&small_model));
        assert_eq!(adj_small.max_context_chars, 20_000);
        assert_eq!(adj_small.context_clamped, None);

        // Large context window -> no clamp
        let large_model = sample_model(Some(true), Some(200_000));
        let adj_large = resolve_model_adjustments(&cfg, Some(&large_model));
        assert_eq!(adj_large.max_context_chars, 80_000);
        assert_eq!(adj_large.context_clamped, None);

        // Missing or zero context window -> no clamp
        let zero_ctx = sample_model(Some(true), Some(0));
        assert_eq!(
            resolve_model_adjustments(&cfg, Some(&zero_ctx)).context_clamped,
            None
        );
        assert_eq!(resolve_model_adjustments(&cfg, None).context_clamped, None);
    }

    #[test]
    fn merges_missing_metadata_from_curated_fallback_without_overwriting_primary() {
        let live_partial = ModelInfo {
            id: "qwen2.5-coder:14b".into(),
            name: "qwen2.5-coder:14b".into(),
            provider: "ollama".into(),
            context_window: None,
            max_output: None,
            tool_call: None,
            reasoning: None,
            release_date: None,
            recommended_role: None,
            pricing: None,
        };
        let curated = ModelInfo {
            id: "qwen2.5-coder:14b".into(),
            name: "Qwen 2.5 Coder 14B".into(),
            provider: "ollama".into(),
            context_window: Some(32_768),
            max_output: Some(8_192),
            tool_call: Some(true),
            reasoning: Some(false),
            release_date: None,
            recommended_role: None,
            pricing: None,
        };

        let merged = merge_model_metadata(Some(live_partial), Some(curated.clone())).unwrap();
        assert_eq!(merged.context_window, Some(32_768));
        assert_eq!(merged.tool_call, Some(true));
        assert_eq!(merged.max_output, Some(8_192));

        // Primary explicit values take precedence over fallback values.
        let live_explicit = ModelInfo {
            context_window: Some(16_384),
            tool_call: Some(false),
            ..curated.clone()
        };
        let merged_primary = merge_model_metadata(Some(live_explicit), Some(curated)).unwrap();
        assert_eq!(merged_primary.context_window, Some(16_384));
        assert_eq!(merged_primary.tool_call, Some(false));
    }
}
