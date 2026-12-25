use std::path::Path;

use anyhow::Result;

use crate::agent::scout::{ScoutParams, run_scout};
use crate::agent::skeptic::run_skeptic;
use crate::catalog::{
    ModelInfo, estimate_run_cost, list_models_from_catalog, resolve_runtime_models_with_catalog,
};
use crate::config::Config;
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
    RunningSkeptic {
        model: String,
        candidate_count: usize,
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
    let scope = collect_scope(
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
            empty_scope: true,
        });
    }

    let (scout_model, scorer_model, resolved_catalog) = if cfg.provider.wants_dynamic_latest() {
        let (scout, scorer, models) = resolve_runtime_models_with_catalog(&cfg.provider).await;
        (scout, scorer, Some(models))
    } else {
        (
            cfg.provider.resolved_model(),
            cfg.provider.resolved_scorer_model(),
            None,
        )
    };
    on_progress(ProgressEvent::ModelsResolved {
        provider: cfg.provider.kind.as_str().to_string(),
        scout_model: scout_model.clone(),
        scorer_model: scorer_model.clone(),
    });

    // When models were statically configured, fetch pricing catalog in the background so it
    // overlaps with issue fetching and LLM calls instead of blocking Stage 1 startup.
    let background_catalog: Option<AbortOnDrop<Vec<ModelInfo>>> =
        if resolved_catalog.is_none() && cfg.provider.kind.models_dev_provider_id().is_some() {
            let kind = cfg.provider.kind;
            let catalog_url = cfg.provider.catalog_url.clone();
            Some(AbortOnDrop::new(tokio::spawn(async move {
                list_models_from_catalog(kind, &catalog_url, None, false)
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
                include_closed_days: cfg.github.include_closed_days,
                max_open_issues: cfg.github.max_open_issues,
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

    on_progress(ProgressEvent::RunningScout {
        model: scout_model.clone(),
    });
    let scout_out = run_scout(
        provider.as_ref(),
        &ScoutParams {
            repo_root: opts.repo_root,
            scope: &scope,
            issues: &existing_issues,
            dismissals: &dismissals,
            focus: &cfg.scan.default_focus,
            model: &scout_model,
            thinking_level: cfg.provider.resolved_thinking_level(),
            supports_tools: cfg.provider.supports_tools,
            max_tool_turns: cfg.provider.max_tool_turns,
            max_candidates,
        },
    )
    .await?;

    on_progress(ProgressEvent::RunningSkeptic {
        model: scorer_model.clone(),
        candidate_count: scout_out.candidates.len(),
    });
    let skeptic_out = run_skeptic(
        provider.as_ref(),
        &scorer_model,
        cfg.provider.resolved_scorer_thinking_level(),
        &scout_out.candidates,
        &existing_issues,
        &dismissals,
    )
    .await?;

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
    let estimated_cost_usd = estimate_run_cost(
        &catalog_models,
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
        empty_scope: false,
    })
}
