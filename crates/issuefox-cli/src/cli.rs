use std::path::PathBuf;

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};
use issuefox_core::config::{ProviderKind, ScanOverrides, ThinkingLevel, TrackerKind};

#[derive(Debug, Parser)]
#[command(
    name = "issuefox",
    version,
    about = "AI-driven codebase issue scout — scores, triages, and creates high-signal follow-up issues."
)]
pub struct Cli {
    /// Path to an explicit config file (overrides .issuefox.toml discovery)
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// Enable verbose debug logging
    #[arg(short, long, global = true)]
    pub verbose: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Create a starter .issuefox.toml configuration file in the repository root
    Init(InitArgs),

    /// Scan scoped code and existing issues to propose, score, and triage new issues
    Scan(Box<ScanArgs>),

    /// Inspect or manage locally dismissed suggestion fingerprints
    Dismissals(DismissalsArgs),

    /// List supported cloud and local LLM provider presets with recommended Scout/Scorer defaults
    Providers,

    /// Browse curated or dynamically discovered models (via models.dev or live provider /models)
    Models(ModelsArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliProvider {
    Antigravity,
    Gemini,
    Anthropic,
    Openai,
    Openrouter,
    Ollama,
    Lmstudio,
    OpenaiCompat,
}

impl From<CliProvider> for ProviderKind {
    fn from(value: CliProvider) -> Self {
        match value {
            CliProvider::Antigravity => ProviderKind::Antigravity,
            CliProvider::Gemini => ProviderKind::Gemini,
            CliProvider::Anthropic => ProviderKind::Anthropic,
            CliProvider::Openai => ProviderKind::Openai,
            CliProvider::Openrouter => ProviderKind::Openrouter,
            CliProvider::Ollama => ProviderKind::Ollama,
            CliProvider::Lmstudio => ProviderKind::Lmstudio,
            CliProvider::OpenaiCompat => ProviderKind::OpenaiCompat,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliThinkingLevel {
    Off,
    Low,
    Medium,
    High,
}

impl From<CliThinkingLevel> for ThinkingLevel {
    fn from(value: CliThinkingLevel) -> Self {
        match value {
            CliThinkingLevel::Off => ThinkingLevel::Off,
            CliThinkingLevel::Low => ThinkingLevel::Low,
            CliThinkingLevel::Medium => ThinkingLevel::Medium,
            CliThinkingLevel::High => ThinkingLevel::High,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CliTracker {
    Github,
    Gitlab,
    Linear,
}

impl From<CliTracker> for TrackerKind {
    fn from(value: CliTracker) -> Self {
        match value {
            CliTracker::Github => TrackerKind::Github,
            CliTracker::Gitlab => TrackerKind::Gitlab,
            CliTracker::Linear => TrackerKind::Linear,
        }
    }
}

#[derive(Debug, Args)]
pub struct InitArgs {
    /// Overwrite an existing .issuefox.toml file
    #[arg(long)]
    pub force: bool,
}

#[derive(Debug, Args)]
pub struct ModelsArgs {
    /// Filter models to a specific provider preset
    #[arg(long, value_enum)]
    pub provider: Option<CliProvider>,

    /// Force-refresh the dynamic models.dev catalog (bypassing 24h local cache)
    #[arg(long)]
    pub refresh: bool,

    /// Query the provider's own live /models endpoint directly (ideal for Ollama / LM Studio)
    #[arg(long)]
    pub live: bool,

    /// Override provider base URL when using --live
    #[arg(long)]
    pub base_url: Option<String>,

    /// Maximum models to display per provider (default: 15)
    #[arg(long, default_value_t = 15)]
    pub limit: usize,
}

#[derive(Debug, Args)]
pub struct ScanArgs {
    /// Analyze a git commit range (e.g. main..HEAD or BASE..HEAD)
    #[arg(long, conflicts_with_all = ["diff", "staged", "paths", "repo"])]
    pub range: Option<String>,

    /// Analyze unstaged + staged working tree diff
    #[arg(long, conflicts_with_all = ["range", "staged", "paths", "repo"])]
    pub diff: bool,

    /// Analyze staged git changes only
    #[arg(long, conflicts_with_all = ["range", "diff", "paths", "repo"])]
    pub staged: bool,

    /// Limit analysis to specific comma-separated files or directories
    #[arg(long, value_delimiter = ',', conflicts_with_all = ["range", "diff", "staged", "repo"])]
    pub paths: Option<Vec<String>>,

    /// Full-repository sweep prioritized by recent git churn
    #[arg(long, conflicts_with_all = ["range", "diff", "staged", "paths"])]
    pub repo: bool,

    /// Focus lenses (comma-separated): bugs,tests,tech-debt,security,perf,docs,dx
    #[arg(long, value_delimiter = ',')]
    pub focus: Option<Vec<String>>,

    /// Maximum ranked suggestions to surface
    #[arg(long)]
    pub max_suggestions: Option<usize>,

    /// Minimum Human Value score (1-10) required to display or create
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=10))]
    pub min_human_score: Option<u8>,

    /// Minimum AI Readiness score (1-10) filter
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=10))]
    pub min_ai_score: Option<u8>,

    /// Include low-scoring ("Certified Yak Shave") suggestions
    #[arg(long)]
    pub include_low: bool,

    /// Run in non-interactive CI mode (auto-creates issues exceeding thresholds)
    #[arg(long)]
    pub ci: bool,

    /// Hard cap on issues auto-created in CI mode
    #[arg(long)]
    pub max_create: Option<usize>,

    /// Disable issue creation in CI mode (sets ci.auto_create = false; still allows --pr-comment)
    #[arg(long)]
    pub no_create: bool,

    /// Post or update a sticky summary comment on the given pull request number [env: ISSUEFOX_PR_NUMBER]
    #[arg(
        long,
        value_name = "NUMBER",
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub pr_comment: Option<u64>,

    /// Never create issues or post PR comments; side-effect-free preview
    #[arg(long)]
    pub dry_run: bool,

    /// Output format (defaults to tty interactively, md in --ci mode)
    #[arg(long, value_enum)]
    pub format: Option<OutputFormat>,

    /// LLM provider preset
    #[arg(long, value_enum)]
    pub provider: Option<CliProvider>,

    /// Override LLM API base URL (e.g., http://localhost:8080/v1 for llama.cpp)
    #[arg(long)]
    pub base_url: Option<String>,

    /// Stage 1 (Scout) model identifier (or "latest" for dynamic catalog resolution)
    #[arg(long)]
    pub model: Option<String>,

    /// Stage 2 (Skeptic/Scorer) model identifier
    #[arg(long)]
    pub scorer_model: Option<String>,

    /// Thinking/reasoning effort level (applied to Stage 1 Scout, and Stage 2 unless --scorer-thinking is set)
    #[arg(long, value_enum)]
    pub thinking: Option<CliThinkingLevel>,

    /// Override thinking/reasoning effort level for Stage 2 (Skeptic/Scorer)
    #[arg(long, value_enum)]
    pub scorer_thinking: Option<CliThinkingLevel>,

    /// Dynamically resolve the latest model from models.dev (or live local server)
    #[arg(long)]
    pub latest: bool,

    /// Maximum read-only exploration tool turns during Stage 1
    #[arg(long)]
    pub max_turns: Option<usize>,

    /// Disable tool calling (single-shot mode for local models without reliable tools)
    #[arg(long)]
    pub no_tools: bool,

    /// HTTP timeout in seconds for LLM requests
    #[arg(long)]
    pub timeout_secs: Option<u64>,

    /// Optional per-scan cumulative token budget (stops further tool turns once reached)
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub max_total_tokens: Option<u64>,

    /// Optional per-scan estimated USD cost budget (stops further tool turns once reached)
    #[arg(long, value_parser = parse_positive_usd)]
    pub max_cost_usd: Option<f64>,

    /// Issue tracker backend (github, gitlab, linear)
    #[arg(long, value_enum)]
    pub tracker: Option<CliTracker>,

    /// Override GitHub repository slug (owner/name)
    #[arg(long)]
    pub repo_slug: Option<String>,

    /// Override GitLab project ID or namespace/project path
    #[arg(long)]
    pub gitlab_project: Option<String>,

    /// Override Linear team key (e.g. ENG) or team UUID
    #[arg(long)]
    pub linear_team: Option<String>,

    /// Skip fetching existing tracker issues (useful for offline or local-only dry runs)
    #[arg(long)]
    pub no_issues: bool,
}

impl ScanArgs {
    pub fn to_overrides(&self) -> ScanOverrides {
        ScanOverrides {
            provider: self.provider.map(Into::into),
            base_url: self.base_url.clone(),
            model: self.model.clone(),
            scorer_model: self.scorer_model.clone(),
            thinking_level: self.thinking.map(Into::into),
            scorer_thinking_level: self.scorer_thinking.map(Into::into),
            max_turns: self.max_turns,
            no_tools: self.no_tools,
            timeout_secs: self.timeout_secs,
            max_total_tokens: self.max_total_tokens,
            max_cost_usd: self.max_cost_usd,
            resolve_latest: self.latest,
            focus: self.focus.clone(),
            max_suggestions: self.max_suggestions,
            min_human_score: self.min_human_score,
            min_ai_score: self.min_ai_score,
            include_low: self.include_low,
            ci_mode: self.ci,
            no_create: self.no_create,
            max_create: self.max_create,
            tracker: self.tracker.map(Into::into),
            repo_slug: self.repo_slug.clone(),
            gitlab_project: self.gitlab_project.clone(),
            linear_team: self.linear_team.clone(),
        }
    }

    pub fn resolved_pr_comment(&self) -> Result<Option<u64>> {
        let env_val = std::env::var("ISSUEFOX_PR_NUMBER").ok();
        resolve_pr_comment_from(self.pr_comment, env_val.as_deref())
    }
}

fn parse_positive_usd(raw: &str) -> std::result::Result<f64, String> {
    let val: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid USD amount '{raw}': expected a positive number"))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(format!(
            "invalid USD amount '{raw}': must be a finite number greater than 0"
        ));
    }
    Ok(val)
}

fn resolve_pr_comment_from(cli_value: Option<u64>, env_value: Option<&str>) -> Result<Option<u64>> {
    if let Some(pr) = cli_value {
        return Ok(Some(pr));
    }

    let Some(raw) = env_value else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let parsed: u64 = trimmed.parse().map_err(|_| {
        anyhow::anyhow!(
            "Invalid ISSUEFOX_PR_NUMBER '{}': expected a positive pull request number",
            raw
        )
    })?;
    if parsed == 0 {
        anyhow::bail!("Invalid ISSUEFOX_PR_NUMBER '0': pull request number must be >= 1");
    }

    Ok(Some(parsed))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Tty,
    Md,
    Json,
}

#[derive(Debug, Args)]
pub struct DismissalsArgs {
    #[command(subcommand)]
    pub action: DismissalsAction,
}

#[derive(Debug, Subcommand)]
pub enum DismissalsAction {
    /// List all dismissed suggestion fingerprints
    List,
    /// Clear all dismissed suggestion fingerprints
    Clear,
    /// Remove a specific dismissed fingerprint by ID or prefix
    Remove { id: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pr_comment_flag_and_env_fallback() {
        // Explicit CLI flag parses cleanly.
        let parsed = Cli::try_parse_from(["issuefox", "scan", "--ci", "--pr-comment", "42"])
            .expect("should parse --pr-comment 42");
        let Commands::Scan(scan) = parsed.command else {
            panic!("expected scan subcommand");
        };
        assert_eq!(scan.pr_comment, Some(42));

        // Zero and empty CLI values are rejected as invalid PR numbers.
        assert!(Cli::try_parse_from(["issuefox", "scan", "--pr-comment", "0"]).is_err());
        assert!(Cli::try_parse_from(["issuefox", "scan", "--pr-comment", ""]).is_err());

        // Environment variable fallback handles set, empty/whitespace, invalid, and CLI override.
        assert_eq!(resolve_pr_comment_from(None, None).unwrap(), None);
        assert_eq!(resolve_pr_comment_from(None, Some("")).unwrap(), None);
        assert_eq!(resolve_pr_comment_from(None, Some("   ")).unwrap(), None);
        assert_eq!(resolve_pr_comment_from(None, Some("77")).unwrap(), Some(77));
        assert_eq!(
            resolve_pr_comment_from(Some(88), Some("77")).unwrap(),
            Some(88)
        );
        assert_eq!(
            resolve_pr_comment_from(Some(88), Some("invalid")).unwrap(),
            Some(88)
        );
        assert!(resolve_pr_comment_from(None, Some("0")).is_err());
        assert!(resolve_pr_comment_from(None, Some("not-a-number")).is_err());
    }

    #[test]
    fn parses_thinking_and_scorer_thinking_flags() {
        let parsed = Cli::try_parse_from([
            "issuefox",
            "scan",
            "--thinking",
            "high",
            "--scorer-thinking",
            "low",
        ])
        .expect("should parse thinking flags");
        let Commands::Scan(scan) = parsed.command else {
            panic!("expected scan subcommand");
        };
        assert_eq!(scan.thinking, Some(CliThinkingLevel::High));
        assert_eq!(scan.scorer_thinking, Some(CliThinkingLevel::Low));

        let ov = scan.to_overrides();
        assert_eq!(ov.thinking_level, Some(ThinkingLevel::High));
        assert_eq!(ov.scorer_thinking_level, Some(ThinkingLevel::Low));

        assert!(Cli::try_parse_from(["issuefox", "scan", "--thinking", "invalid"]).is_err());
    }

    #[test]
    fn parses_tracker_backend_and_target_flags() {
        let gl = Cli::try_parse_from([
            "issuefox",
            "scan",
            "--tracker",
            "gitlab",
            "--gitlab-project",
            "acme/platform/api",
        ])
        .expect("should parse gitlab tracker flags");
        let Commands::Scan(gl_scan) = gl.command else {
            panic!("expected scan subcommand");
        };
        let gl_ov = gl_scan.to_overrides();
        assert_eq!(gl_ov.tracker, Some(TrackerKind::Gitlab));
        assert_eq!(gl_ov.gitlab_project.as_deref(), Some("acme/platform/api"));

        let lin = Cli::try_parse_from([
            "issuefox",
            "scan",
            "--tracker",
            "linear",
            "--linear-team",
            "ENG",
        ])
        .expect("should parse linear tracker flags");
        let Commands::Scan(lin_scan) = lin.command else {
            panic!("expected scan subcommand");
        };
        let lin_ov = lin_scan.to_overrides();
        assert_eq!(lin_ov.tracker, Some(TrackerKind::Linear));
        assert_eq!(lin_ov.linear_team.as_deref(), Some("ENG"));

        assert!(Cli::try_parse_from(["issuefox", "scan", "--tracker", "jira"]).is_err());
    }

    #[test]
    fn parses_budget_guard_flags_and_rejects_non_positive_values() {
        let parsed = Cli::try_parse_from([
            "issuefox",
            "scan",
            "--max-total-tokens",
            "150000",
            "--max-cost-usd",
            "0.50",
        ])
        .expect("should parse budget flags");
        let Commands::Scan(scan) = parsed.command else {
            panic!("expected scan subcommand");
        };
        assert_eq!(scan.max_total_tokens, Some(150_000));
        assert_eq!(scan.max_cost_usd, Some(0.50));
        let ov = scan.to_overrides();
        assert_eq!(ov.max_total_tokens, Some(150_000));
        assert_eq!(ov.max_cost_usd, Some(0.50));

        assert!(Cli::try_parse_from(["issuefox", "scan", "--max-total-tokens", "0"]).is_err());
        assert!(Cli::try_parse_from(["issuefox", "scan", "--max-cost-usd", "0"]).is_err());
        assert!(Cli::try_parse_from(["issuefox", "scan", "--max-cost-usd", "-0.5"]).is_err());
        assert!(Cli::try_parse_from(["issuefox", "scan", "--max-cost-usd", "NaN"]).is_err());
    }

    #[test]
    fn parses_no_create_flag_and_maps_to_scan_overrides() {
        let parsed = Cli::try_parse_from([
            "issuefox",
            "scan",
            "--ci",
            "--no-create",
            "--pr-comment",
            "42",
        ])
        .expect("should parse --ci --no-create --pr-comment 42");
        let Commands::Scan(scan) = parsed.command else {
            panic!("expected scan subcommand");
        };
        assert!(scan.ci);
        assert!(scan.no_create);
        assert!(!scan.dry_run);
        assert_eq!(scan.pr_comment, Some(42));

        let ov = scan.to_overrides();
        assert!(ov.no_create);
        let mut cfg = issuefox_core::config::Config::default();
        assert!(cfg.ci.auto_create);
        cfg.apply_overrides(&ov);
        assert!(!cfg.ci.auto_create);

        let default_parsed =
            Cli::try_parse_from(["issuefox", "scan", "--ci", "--pr-comment", "42"])
                .expect("should parse without --no-create");
        let Commands::Scan(default_scan) = default_parsed.command else {
            panic!("expected scan subcommand");
        };
        assert!(!default_scan.no_create);
        assert!(!default_scan.to_overrides().no_create);
    }
}
