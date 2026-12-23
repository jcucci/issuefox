use std::path::Path;

use anyhow::Result;

use crate::agent::scout::{ScoutParams, run_scout};
use crate::agent::skeptic::run_skeptic;
use crate::catalog::resolve_runtime_models;
use crate::config::Config;
use crate::git::{CodeScope, ScopeSelection, collect_scope};
use crate::llm::build_provider;
use crate::scoring::{FilterOptions, ScoredSuggestion, combine_and_filter};
use crate::state::DismissalStore;
use crate::tracker::{ExistingIssue, FetchIssuesOptions, IssueTracker};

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
            empty_scope: true,
        });
    }

    let (scout_model, scorer_model) = resolve_runtime_models(&cfg.provider).await;
    on_progress(ProgressEvent::ModelsResolved {
        provider: cfg.provider.kind.as_str().to_string(),
        scout_model: scout_model.clone(),
        scorer_model: scorer_model.clone(),
    });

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
    let candidates = run_scout(
        provider.as_ref(),
        &ScoutParams {
            repo_root: opts.repo_root,
            scope: &scope,
            issues: &existing_issues,
            dismissals: &dismissals,
            focus: &cfg.scan.default_focus,
            model: &scout_model,
            supports_tools: cfg.provider.supports_tools,
            max_tool_turns: cfg.provider.max_tool_turns,
            max_candidates,
        },
    )
    .await?;

    on_progress(ProgressEvent::RunningSkeptic {
        model: scorer_model.clone(),
        candidate_count: candidates.len(),
    });
    let ratings = run_skeptic(
        provider.as_ref(),
        &scorer_model,
        &candidates,
        &existing_issues,
        &dismissals,
    )
    .await?;

    let suggestions = combine_and_filter(
        candidates,
        ratings,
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
    });

    Ok(ScanPipelineOutput {
        scope,
        scout_model,
        scorer_model,
        existing_issues,
        dismissals,
        suggestions,
        empty_scope: false,
    })
}
