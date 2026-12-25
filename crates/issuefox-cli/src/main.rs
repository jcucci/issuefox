mod cli;
mod triage;

use std::path::Path;

use anyhow::{Context, Result};
use clap::Parser;
use owo_colors::OwoColorize;
use tracing_subscriber::EnvFilter;

use cli::{Cli, Commands, DismissalsAction, ModelsArgs, OutputFormat, ScanArgs};
use issuefox_core::catalog::{CatalogSource, list_models_from_catalog, list_models_live};
use issuefox_core::ci::{
    CiCreationParams, ScanReport, format_cost_usd, format_token_count, post_pr_comment,
    render_json, render_markdown, run_ci_creation,
};
use issuefox_core::config::{Config, DEFAULT_CATALOG_URL, ProviderConfig, ProviderKind};
use issuefox_core::git::{ScopeSelection, detect_github_repo, repo_root};
use issuefox_core::pipeline::{ProgressEvent, ScanPipelineOptions, run_scan_pipeline};
use issuefox_core::state::DismissalStore;
use issuefox_core::tracker::IssueTracker;
use issuefox_core::tracker::github::GitHubTracker;
use triage::{TriageParams, render_tty_report, run_interactive_triage};

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    init_tracing(cli.verbose);

    match cli.command {
        Commands::Init(args) => handle_init(args.force),
        Commands::Providers => {
            handle_providers();
            Ok(())
        }
        Commands::Models(args) => handle_models(args).await,
        Commands::Dismissals(args) => handle_dismissals(args.action),
        Commands::Scan(args) => handle_scan(cli.config.as_deref(), *args).await,
    }
}

fn init_tracing(verbose: bool) {
    let filter = if verbose {
        EnvFilter::new("issuefox=debug,issuefox_core=debug")
    } else {
        EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| EnvFilter::new("issuefox=warn,issuefox_core=warn"))
    };
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .try_init();
}

fn handle_init(force: bool) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let root = repo_root(&cwd).unwrap_or(cwd);
    let target = root.join(".issuefox.toml");

    if target.exists() && !force {
        anyhow::bail!(
            "{} already exists. Pass --force to overwrite.",
            target.display()
        );
    }

    std::fs::write(&target, Config::starter_toml())
        .with_context(|| format!("Failed to write {}", target.display()))?;

    println!(
        "{} Created starter config at {}",
        "✓".bright_green().bold(),
        target.display()
    );
    Ok(())
}

fn handle_providers() {
    println!(
        "{}\n",
        "Supported LLM Provider Presets (2026 Curated Defaults)".bold()
    );
    println!(
        "{:<15} {:<7} {:<28} {:<26} {:<24} {}",
        "PROVIDER".bold(),
        "TYPE".bold(),
        "SCOUT DEFAULT".bold(),
        "SCORER DEFAULT".bold(),
        "API KEY ENV".bold(),
        "BASE URL".bold()
    );
    for kind in ProviderKind::all() {
        let locality = if kind.is_local() { "local" } else { "cloud" };
        let key_env = if kind.requires_api_key() {
            kind.default_api_key_env().to_string()
        } else {
            format!("{} (optional)", kind.default_api_key_env())
        };
        println!(
            "{:<15} {:<7} {:<28} {:<26} {:<24} {}",
            kind.as_str().cyan(),
            locality,
            kind.default_model(),
            kind.default_scorer_model().dimmed(),
            key_env.dimmed(),
            kind.default_base_url().dimmed()
        );
    }
    println!(
        "\nTips:\n  • Run {} to browse dynamically updated models from models.dev (cached 24h) or live local servers (--live).\n  • Pass {} or set {} to dynamically pick the newest model.\n  • For local models without reliable tool calling, pass {} or set {}.",
        "issuefox models [--provider <name>] [--live]".bold(),
        "--latest".bold(),
        "model = \"latest\"".bold(),
        "--no-tools".bold(),
        "supports_tools = false".bold()
    );
}

async fn handle_models(args: ModelsArgs) -> Result<()> {
    let providers: Vec<ProviderKind> = match args.provider {
        Some(p) => vec![p.into()],
        None => ProviderKind::all().to_vec(),
    };

    for kind in providers {
        let listing = if args.live {
            let cfg = ProviderConfig {
                kind,
                base_url: args.base_url.clone(),
                ..ProviderConfig::default()
            };
            match list_models_live(&cfg).await {
                Ok(l) => l,
                Err(err) => {
                    eprintln!("{} {}: {}", "warn:".yellow().bold(), kind.as_str(), err);
                    continue;
                }
            }
        } else {
            list_models_from_catalog(kind, DEFAULT_CATALOG_URL, None, args.refresh).await
        };

        let source_label = match listing.source {
            CatalogSource::Curated => "curated baseline",
            CatalogSource::ModelsDev => "models.dev (live)",
            CatalogSource::ModelsDevCache => "models.dev (cached)",
            CatalogSource::ProviderLive => "provider live /models",
        };

        println!(
            "\n{} {}",
            kind.as_str().cyan().bold(),
            format!("[{source_label}]").dimmed()
        );
        if listing.models.is_empty() {
            println!("  {}", "(no models found)".dimmed());
            continue;
        }
        println!(
            "  {:<34} {:<10} {:<8} {:<16} {}",
            "MODEL ID".bold(),
            "CONTEXT".bold(),
            "TOOLS".bold(),
            "COST (/1M)".bold(),
            "NOTES".bold()
        );
        for m in listing.models.iter().take(args.limit) {
            let ctx = m
                .context_window
                .map(format_tokens)
                .unwrap_or_else(|| "-".into());
            let tools = match m.tool_call {
                Some(true) => "yes",
                Some(false) => "no",
                None => "?",
            };
            let cost = m
                .pricing
                .map(|p| format!("${:.2}/${:.2}", p.input_per_million, p.output_per_million))
                .unwrap_or_else(|| "-".into());
            let note = m.recommended_role.as_deref().unwrap_or(&m.name);
            println!(
                "  {:<34} {:<10} {:<8} {:<16} {}",
                m.id,
                ctx.dimmed(),
                tools,
                cost.dimmed(),
                note.dimmed()
            );
        }
        if listing.models.len() > args.limit {
            println!(
                "  {}",
                format!(
                    "... and {} more (pass --limit {} to view more)",
                    listing.models.len() - args.limit,
                    listing.models.len()
                )
                .dimmed()
            );
        }
    }

    Ok(())
}

fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{}k", n / 1_000)
    } else {
        n.to_string()
    }
}

fn handle_dismissals(action: DismissalsAction) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let root = repo_root(&cwd).unwrap_or(cwd);
    let mut store = DismissalStore::load(&root)?;

    match action {
        DismissalsAction::List => {
            if store.entries.is_empty() {
                println!("No dismissed suggestions recorded.");
                return Ok(());
            }
            for e in &store.entries {
                let fp_short = &e.fingerprint[..8.min(e.fingerprint.len())];
                println!(
                    "{}  [{}]  {}  ({})",
                    fp_short.cyan(),
                    e.category.yellow(),
                    e.title,
                    e.dismissed_at.dimmed()
                );
            }
        }
        DismissalsAction::Clear => {
            let count = store.clear();
            store.save(&root)?;
            println!("Cleared {count} dismissed suggestion(s).");
        }
        DismissalsAction::Remove { id } => {
            let removed = store.remove_by_prefix(&id);
            store.save(&root)?;
            println!("Removed {removed} dismissed suggestion(s) matching '{id}'.");
        }
    }
    Ok(())
}

async fn handle_scan(explicit_config: Option<&Path>, args: ScanArgs) -> Result<()> {
    let cwd = std::env::current_dir()?;
    let root = repo_root(&cwd).context("issuefox scan must be run inside a git repository")?;

    let mut cfg = Config::load(&root, explicit_config)?;
    cfg.apply_overrides(&args.to_overrides());

    let pr_comment = args.resolved_pr_comment()?;

    let format = args.format.unwrap_or(if args.ci {
        OutputFormat::Md
    } else {
        OutputFormat::Tty
    });
    let show_tty_progress = format == OutputFormat::Tty;

    let repo_slug = cfg
        .github
        .repo
        .clone()
        .or_else(|| detect_github_repo(&root));
    let gh_token = GitHubTracker::resolve_token(&cfg.github.token_env);

    let tracker: Option<GitHubTracker> = match (&repo_slug, args.no_issues) {
        (Some(slug), false) => Some(GitHubTracker::new(
            cfg.github.api_base_url.clone(),
            slug.clone(),
            gh_token,
        )?),
        (Some(slug), true) if !args.dry_run => Some(GitHubTracker::new(
            cfg.github.api_base_url.clone(),
            slug.clone(),
            gh_token,
        )?),
        _ => None,
    };

    let tracker_ref: Option<&dyn IssueTracker> = tracker.as_ref().map(|t| t as &dyn IssueTracker);

    let mut pipeline_out = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: &root,
            config: &cfg,
            scope: resolve_scope_selection(&args),
            fetch_existing_issues: !args.no_issues,
            tracker: tracker_ref,
        },
        |event| {
            if !show_tty_progress {
                match event {
                    ProgressEvent::ToolsAutoDisabled { model, reason } => {
                        eprintln!(
                            "notice: model {model} does not support tool calling ({reason}); falling back to single-shot mode"
                        );
                    }
                    ProgressEvent::ContextBudgetClamped {
                        model,
                        context_window,
                        configured_chars,
                        clamped_chars,
                    } => {
                        eprintln!(
                            "warn: clamping max_context_chars from {} to {} for {model} (context window: {} tokens)",
                            format_token_count(configured_chars as u64),
                            format_token_count(clamped_chars as u64),
                            format_token_count(context_window)
                        );
                    }
                    ProgressEvent::IssuesFetchWarning { message } => {
                        eprintln!("warn: could not fetch GitHub issues ({message})");
                    }
                    _ => {}
                }
                return;
            }
            match event {
                ProgressEvent::ScopeCollected { label, file_count } => {
                    eprintln!(
                        "{} Scope: {} ({} file(s))",
                        "🦊".bold(),
                        label.cyan(),
                        file_count
                    );
                }
                ProgressEvent::ModelsResolved {
                    provider,
                    scout_model,
                    scorer_model,
                } => {
                    let scout_thinking = cfg
                        .provider
                        .resolved_thinking_level()
                        .map(|t| format!(" [thinking: {t}]"))
                        .unwrap_or_default();
                    let scorer_thinking = cfg
                        .provider
                        .resolved_scorer_thinking_level()
                        .map(|t| format!(" [thinking: {t}]"))
                        .unwrap_or_default();
                    eprintln!(
                        "   Provider: {} (scout: {}{}, skeptic: {}{})",
                        provider.yellow(),
                        scout_model,
                        scout_thinking.dimmed(),
                        scorer_model.dimmed(),
                        scorer_thinking.dimmed()
                    );
                }
                ProgressEvent::ToolsAutoDisabled { model, reason } => {
                    eprintln!(
                        "{} Model {} does not support tool calling ({reason}); falling back to single-shot mode.",
                        "notice:".cyan().bold(),
                        model
                    );
                }
                ProgressEvent::ContextBudgetClamped {
                    model,
                    context_window,
                    configured_chars,
                    clamped_chars,
                } => {
                    eprintln!(
                        "{} Clamping max_context_chars from {} to {} for {} (context window: {} tokens).",
                        "warn:".yellow().bold(),
                        format_token_count(configured_chars as u64),
                        format_token_count(clamped_chars as u64),
                        model,
                        format_token_count(context_window)
                    );
                }
                ProgressEvent::IssuesFetched { count } => {
                    eprintln!("   Loaded {count} existing GitHub issue(s) for deduplication");
                }
                ProgressEvent::IssuesFetchWarning { message } => {
                    eprintln!(
                        "{} Could not fetch GitHub issues ({message}); continuing without tracker context.",
                        "warn:".yellow().bold()
                    );
                }
                ProgressEvent::RunningScout { model } => {
                    eprintln!("   Stage 1: Scouting code with {}...", model.cyan());
                }
                ProgressEvent::RunningSkeptic {
                    model,
                    candidate_count,
                } => {
                    eprintln!(
                        "   Stage 2: Skeptic scoring {candidate_count} candidate(s) with {}...",
                        model.cyan()
                    );
                }
                ProgressEvent::Completed {
                    token_usage,
                    estimated_cost_usd,
                    ..
                } => {
                    if !args.ci && !token_usage.is_empty() {
                        let cost_part = estimated_cost_usd
                            .map(|c| format!(" | Est. cost: {}", format_cost_usd(c).green()))
                            .unwrap_or_default();
                        eprintln!(
                            "   Tokens: {} in / {} out ({} total){}",
                            format_token_count(token_usage.input_tokens),
                            format_token_count(token_usage.output_tokens),
                            format_token_count(token_usage.total_tokens()),
                            cost_part
                        );
                    }
                }
            }
        },
    )
    .await?;

    if pipeline_out.empty_scope {
        eprintln!(
            "{} Nothing in scope ({}) to analyze.",
            "!".yellow().bold(),
            pipeline_out.scope.label
        );
        if let Some(pr_number) = pr_comment {
            let report = ScanReport {
                scope: pipeline_out.scope.label.clone(),
                head_sha: pipeline_out.scope.head_sha.clone(),
                provider: cfg.provider.kind.as_str().to_string(),
                model: pipeline_out.scout_model,
                scorer_model: pipeline_out.scorer_model,
                dry_run: args.dry_run,
                suggestions: Vec::new(),
                created: Vec::new(),
                below_ci_threshold: 0,
                capped_by_max_create: 0,
                token_usage: pipeline_out.token_usage,
                estimated_cost_usd: pipeline_out.estimated_cost_usd,
            };
            post_and_log_pr_comment(&report, pr_number, tracker_ref).await?;
        }
        return Ok(());
    }

    if args.ci || pr_comment.is_some() || format != OutputFormat::Tty {
        let (created, below_ci_threshold, capped_by_max_create) = if args.ci {
            run_ci_creation(&CiCreationParams {
                suggestions: &pipeline_out.suggestions,
                existing_issues: &pipeline_out.existing_issues,
                ci: &cfg.ci,
                base_labels: &cfg.github.labels,
                head_sha: &pipeline_out.scope.head_sha,
                scope_label: &pipeline_out.scope.label,
                dry_run: args.dry_run,
                tracker: tracker_ref,
            })
            .await?
        } else {
            (Vec::new(), 0, 0)
        };

        let report = ScanReport {
            scope: pipeline_out.scope.label.clone(),
            head_sha: pipeline_out.scope.head_sha.clone(),
            provider: cfg.provider.kind.as_str().to_string(),
            model: pipeline_out.scout_model,
            scorer_model: pipeline_out.scorer_model,
            dry_run: args.dry_run,
            suggestions: pipeline_out.suggestions,
            created,
            below_ci_threshold,
            capped_by_max_create,
            token_usage: pipeline_out.token_usage,
            estimated_cost_usd: pipeline_out.estimated_cost_usd,
        };

        if let Some(pr_number) = pr_comment {
            post_and_log_pr_comment(&report, pr_number, tracker_ref).await?;
        }

        match format {
            OutputFormat::Md => print!("{}", render_markdown(&report)),
            OutputFormat::Json => println!("{}", render_json(&report)?),
            OutputFormat::Tty => render_tty_report(&report),
        }
        return Ok(());
    }

    if pipeline_out.suggestions.is_empty() {
        println!(
            "{} No high-signal follow-up issues found for {}.",
            "✓".bright_green().bold(),
            pipeline_out.scope.label
        );
        return Ok(());
    }

    let outcome = run_interactive_triage(
        &TriageParams {
            repo_root: &root,
            suggestions: &pipeline_out.suggestions,
            existing_issues: &pipeline_out.existing_issues,
            base_labels: &cfg.github.labels,
            head_sha: &pipeline_out.scope.head_sha,
            scope_label: &pipeline_out.scope.label,
            dry_run: args.dry_run,
            tracker: tracker_ref,
        },
        &mut pipeline_out.dismissals,
    )
    .await?;

    println!(
        "\n{} Triage complete: {} created, {} commented, {} skipped, {} dismissed.",
        "✓".bright_green().bold(),
        outcome.created.len(),
        outcome.commented.len(),
        outcome.skipped,
        outcome.dismissed
    );

    Ok(())
}

async fn post_and_log_pr_comment(
    report: &ScanReport,
    pr_number: u64,
    tracker: Option<&dyn IssueTracker>,
) -> Result<()> {
    match post_pr_comment(report, pr_number, tracker).await? {
        Some(comment) => {
            let action = if comment.updated { "Updated" } else { "Posted" };
            eprintln!(
                "{} {action} PR comment on #{pr_number}: {}",
                "✓".bright_green().bold(),
                comment.html_url
            );
        }
        None => {
            eprintln!(
                "{} Would upsert sticky PR comment on #{pr_number}",
                "[dry-run]".yellow().bold()
            );
        }
    }
    Ok(())
}

fn resolve_scope_selection(args: &ScanArgs) -> ScopeSelection {
    if let Some(ref range) = args.range {
        ScopeSelection::Range(range.clone())
    } else if args.diff {
        ScopeSelection::Diff
    } else if args.staged {
        ScopeSelection::Staged
    } else if let Some(ref paths) = args.paths {
        ScopeSelection::Paths(paths.clone())
    } else if args.repo {
        ScopeSelection::RepoChurn
    } else {
        ScopeSelection::Auto
    }
}
