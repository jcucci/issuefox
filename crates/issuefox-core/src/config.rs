use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::llm::gemini::is_default_thinking_model;

pub const DEFAULT_CATALOG_URL: &str = "https://models.dev/api.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    #[serde(alias = "none", alias = "disabled")]
    Off,
    Low,
    #[serde(alias = "med")]
    Medium,
    High,
}

impl FromStr for ThinkingLevel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => anyhow::bail!(
                "Unknown thinking level '{other}'. Valid levels: off, low, medium, high"
            ),
        }
    }
}

impl ThinkingLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Adds output-token headroom for internal reasoning tokens, which count against
    /// `maxOutputTokens` / `max_tokens` / `max_completion_tokens` on Gemini, Anthropic,
    /// and OpenAI.
    pub fn output_token_budget(level: Option<Self>, base_max_tokens: u32) -> u32 {
        match level {
            None | Some(Self::Off) => base_max_tokens,
            Some(Self::Low) => base_max_tokens.saturating_add(4_096),
            Some(Self::Medium) => base_max_tokens.saturating_add(8_192),
            Some(Self::High) => base_max_tokens.saturating_add(16_384),
        }
    }
}

impl fmt::Display for ThinkingLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProviderKind {
    Antigravity,
    Gemini,
    Anthropic,
    Openai,
    Openrouter,
    Ollama,
    Lmstudio,
    #[serde(alias = "openai_compat")]
    OpenaiCompat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireProtocol {
    OpenAiCompat,
    Anthropic,
    Gemini,
}

impl FromStr for ProviderKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "antigravity" | "agy" => Ok(Self::Antigravity),
            "gemini" | "google" => Ok(Self::Gemini),
            "anthropic" | "claude" => Ok(Self::Anthropic),
            "openai" => Ok(Self::Openai),
            "openrouter" => Ok(Self::Openrouter),
            "ollama" => Ok(Self::Ollama),
            "lmstudio" | "lm-studio" => Ok(Self::Lmstudio),
            "openai-compat" | "openai_compat" | "local" => Ok(Self::OpenaiCompat),
            other => anyhow::bail!(
                "Unknown provider '{other}'. Valid providers: antigravity, gemini, anthropic, openai, openrouter, ollama, lmstudio, openai-compat"
            ),
        }
    }
}

impl ProviderKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Antigravity => "antigravity",
            Self::Gemini => "gemini",
            Self::Anthropic => "anthropic",
            Self::Openai => "openai",
            Self::Openrouter => "openrouter",
            Self::Ollama => "ollama",
            Self::Lmstudio => "lmstudio",
            Self::OpenaiCompat => "openai-compat",
        }
    }

    pub fn wire_protocol(&self) -> WireProtocol {
        match self {
            Self::Anthropic => WireProtocol::Anthropic,
            Self::Antigravity | Self::Gemini => WireProtocol::Gemini,
            Self::Openai
            | Self::Openrouter
            | Self::Ollama
            | Self::Lmstudio
            | Self::OpenaiCompat => WireProtocol::OpenAiCompat,
        }
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::Antigravity | Self::Gemini => "https://generativelanguage.googleapis.com",
            Self::Anthropic => "https://api.anthropic.com",
            Self::Openai => "https://api.openai.com/v1",
            Self::Openrouter => "https://openrouter.ai/api/v1",
            Self::Ollama => "http://localhost:11434/v1",
            Self::Lmstudio => "http://localhost:1234/v1",
            Self::OpenaiCompat => "http://localhost:8080/v1",
        }
    }

    pub fn default_api_key_env(&self) -> &'static str {
        match self {
            Self::Antigravity | Self::Gemini => "GEMINI_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Openai => "OPENAI_API_KEY",
            Self::Openrouter => "OPENROUTER_API_KEY",
            Self::Ollama => "OLLAMA_API_KEY",
            Self::Lmstudio => "LMSTUDIO_API_KEY",
            Self::OpenaiCompat => "OPENAI_API_KEY",
        }
    }

    /// Recommended Stage 1 (Scout) default model (curated Dec 2026 baseline).
    pub fn default_model(&self) -> &'static str {
        match self {
            Self::Antigravity => "gemini-4-neon",
            Self::Gemini => "gemini-4-hydrogen",
            Self::Anthropic => "claude-sonnet-5-6",
            Self::Openai => "gpt-6.2-sol",
            Self::Openrouter => "anthropic/claude-sonnet-5-6",
            Self::Ollama => "qwen2.5-coder:14b",
            Self::Lmstudio => "local-model",
            Self::OpenaiCompat => "local-model",
        }
    }

    /// Recommended Stage 2 (Skeptic/Scorer) default model — fast & cost-efficient where available.
    pub fn default_scorer_model(&self) -> &'static str {
        match self {
            Self::Antigravity => "gemini-4-hydrogen",
            Self::Gemini => "gemini-3.8-flash",
            Self::Anthropic => "claude-haiku-5-5",
            Self::Openai => "gpt-6.2-sol",
            Self::Openrouter => "anthropic/claude-haiku-5-5",
            Self::Ollama => "qwen2.5-coder:14b",
            Self::Lmstudio => "local-model",
            Self::OpenaiCompat => "local-model",
        }
    }

    /// Provider key in the `models.dev/api.json` registry, if applicable.
    pub fn models_dev_provider_id(&self) -> Option<&'static str> {
        match self {
            Self::Antigravity | Self::Gemini => Some("google"),
            Self::Anthropic => Some("anthropic"),
            Self::Openai => Some("openai"),
            Self::Openrouter => Some("openrouter"),
            Self::Ollama | Self::Lmstudio | Self::OpenaiCompat => None,
        }
    }

    pub fn requires_api_key(&self) -> bool {
        matches!(
            self,
            Self::Antigravity | Self::Gemini | Self::Anthropic | Self::Openai | Self::Openrouter
        )
    }

    pub fn is_local(&self) -> bool {
        matches!(self, Self::Ollama | Self::Lmstudio | Self::OpenaiCompat)
    }

    pub fn all() -> &'static [ProviderKind] {
        &[
            Self::Antigravity,
            Self::Gemini,
            Self::Anthropic,
            Self::Openai,
            Self::Openrouter,
            Self::Ollama,
            Self::Lmstudio,
            Self::OpenaiCompat,
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrackerKind {
    #[default]
    Github,
    Gitlab,
    Linear,
}

impl FromStr for TrackerKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "github" | "gh" => Ok(Self::Github),
            "gitlab" | "gl" => Ok(Self::Gitlab),
            "linear" => Ok(Self::Linear),
            other => {
                anyhow::bail!("Unknown tracker '{other}'. Valid trackers: github, gitlab, linear")
            }
        }
    }
}

impl TrackerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Github => "github",
            Self::Gitlab => "gitlab",
            Self::Linear => "linear",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Github => "GitHub",
            Self::Gitlab => "GitLab",
            Self::Linear => "Linear",
        }
    }

    pub fn default_api_base_url(&self) -> &'static str {
        match self {
            Self::Github => "https://api.github.com",
            Self::Gitlab => "https://gitlab.com/api/v4",
            Self::Linear => "https://api.linear.app/graphql",
        }
    }

    pub fn default_token_env(&self) -> &'static str {
        match self {
            Self::Github => "GITHUB_TOKEN",
            Self::Gitlab => "GITLAB_TOKEN",
            Self::Linear => "LINEAR_API_KEY",
        }
    }
}

impl fmt::Display for TrackerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Config {
    pub provider: ProviderConfig,
    pub tracker: TrackerConfig,
    pub github: GitHubConfig,
    pub scan: ScanConfig,
    pub scoring: ScoringConfig,
    pub ci: CiConfig,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrackerConfig {
    pub kind: TrackerKind,
    /// GitHub repository slug ("owner/name").
    pub repo: Option<String>,
    /// GitLab project ID ("12345") or path ("group/subgroup/project").
    pub project: Option<String>,
    /// Linear team key (e.g. "ENG") or team UUID.
    pub team: Option<String>,
    /// Optional API base URL override; defaults per tracker kind when unset.
    pub api_base_url: Option<String>,
    /// Optional token environment variable override; defaults per tracker kind when unset.
    pub token_env: Option<String>,
    pub labels: Vec<String>,
    pub include_closed_days: u32,
    pub max_open_issues: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProviderConfig {
    pub kind: ProviderKind,
    pub model: Option<String>,
    pub scorer_model: Option<String>,
    pub thinking_level: Option<ThinkingLevel>,
    pub scorer_thinking_level: Option<ThinkingLevel>,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    pub max_tool_turns: usize,
    pub supports_tools: bool,
    /// True when `supports_tools` was explicitly configured by the user (disables catalog auto-fallback).
    #[serde(skip)]
    pub supports_tools_explicit: bool,
    pub timeout_secs: u64,
    pub max_context_chars: usize,
    /// Optional per-scan cumulative token cap (input + output) before stopping tool exploration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_total_tokens: Option<u64>,
    /// Optional per-scan estimated USD cost cap before stopping tool exploration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    /// Dynamic model catalog URL (defaults to <https://models.dev/api.json>)
    pub catalog_url: String,
    /// Optional override directory for the local `models.dev.json` cache (primarily for tests).
    #[serde(skip)]
    pub catalog_cache_dir: Option<PathBuf>,
    /// When true (or when model = "latest"), resolve defaults dynamically from the catalog/live server
    pub resolve_latest: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GitHubConfig {
    pub repo: Option<String>,
    pub api_base_url: String,
    pub token_env: String,
    pub labels: Vec<String>,
    pub include_closed_days: u32,
    pub max_open_issues: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScanConfig {
    pub default_focus: Vec<String>,
    pub ignore_paths: Vec<String>,
    pub context_files: Vec<String>,
    pub max_suggestions: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoringConfig {
    pub min_human_score: u8,
    pub min_ai_score: Option<u8>,
    pub include_low: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CiConfig {
    pub auto_create: bool,
    pub auto_create_min_human_score: u8,
    pub auto_create_min_ai_score: Option<u8>,
    pub max_create: usize,
}

/// UI-agnostic override bag that CLI, TUI, or library callers can apply on top of `Config`.
#[derive(Debug, Default, Clone)]
pub struct ScanOverrides {
    pub provider: Option<ProviderKind>,
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub scorer_model: Option<String>,
    pub thinking_level: Option<ThinkingLevel>,
    pub scorer_thinking_level: Option<ThinkingLevel>,
    pub max_turns: Option<usize>,
    pub no_tools: bool,
    pub timeout_secs: Option<u64>,
    pub max_total_tokens: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub resolve_latest: bool,
    pub focus: Option<Vec<String>>,
    pub max_suggestions: Option<usize>,
    pub min_human_score: Option<u8>,
    pub min_ai_score: Option<u8>,
    pub include_low: bool,
    pub ci_mode: bool,
    pub no_create: bool,
    pub max_create: Option<usize>,
    pub tracker: Option<TrackerKind>,
    pub repo_slug: Option<String>,
    pub gitlab_project: Option<String>,
    pub linear_team: Option<String>,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            kind: TrackerKind::Github,
            repo: None,
            project: None,
            team: None,
            api_base_url: None,
            token_env: None,
            labels: vec!["issuefox".to_string()],
            include_closed_days: 90,
            max_open_issues: 200,
        }
    }
}

impl TrackerConfig {
    pub fn resolved_api_base_url(&self) -> String {
        self.api_base_url
            .clone()
            .unwrap_or_else(|| self.kind.default_api_base_url().to_string())
    }

    pub fn resolved_token_env(&self) -> String {
        self.token_env
            .clone()
            .unwrap_or_else(|| self.kind.default_token_env().to_string())
    }

    /// Switches tracker kind and clears kind-specific connection/target settings
    /// (`api_base_url`, `token_env`, and the previous kind's target identifier) so settings
    /// from one tracker backend never leak into another.
    pub fn set_kind(&mut self, kind: TrackerKind) {
        if self.kind != kind {
            self.api_base_url = None;
            self.token_env = None;
            match self.kind {
                TrackerKind::Github => self.repo = None,
                TrackerKind::Gitlab => self.project = None,
                TrackerKind::Linear => self.team = None,
            }
            self.kind = kind;
        }
    }

    fn apply_partial(&mut self, t: PartialTrackerConfig) {
        if let Some(kind) = t.kind {
            self.set_kind(kind);
        }
        if let Some(v) = t.repo {
            self.repo = Some(v);
        }
        if let Some(v) = t.project {
            self.project = Some(v);
        }
        if let Some(v) = t.team {
            self.team = Some(v);
        }
        if let Some(v) = t.api_base_url {
            self.api_base_url = Some(v);
        }
        if let Some(v) = t.token_env {
            self.token_env = Some(v);
        }
        if let Some(v) = t.labels {
            self.labels = v;
        }
        if let Some(v) = t.include_closed_days {
            self.include_closed_days = v;
        }
        if let Some(v) = t.max_open_issues {
            self.max_open_issues = v;
        }
    }
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            kind: ProviderKind::Antigravity,
            model: None,
            scorer_model: None,
            thinking_level: None,
            scorer_thinking_level: None,
            base_url: None,
            api_key_env: None,
            max_tool_turns: 4,
            supports_tools: true,
            supports_tools_explicit: false,
            timeout_secs: 180,
            max_context_chars: 80_000,
            max_total_tokens: None,
            max_cost_usd: None,
            catalog_url: DEFAULT_CATALOG_URL.to_string(),
            catalog_cache_dir: None,
            resolve_latest: false,
        }
    }
}

impl Default for GitHubConfig {
    fn default() -> Self {
        Self {
            repo: None,
            api_base_url: "https://api.github.com".to_string(),
            token_env: "GITHUB_TOKEN".to_string(),
            labels: vec!["issuefox".to_string()],
            include_closed_days: 90,
            max_open_issues: 200,
        }
    }
}

impl Default for ScanConfig {
    fn default() -> Self {
        Self {
            default_focus: vec![
                "bugs".to_string(),
                "tests".to_string(),
                "tech-debt".to_string(),
            ],
            ignore_paths: vec![
                "target/**".to_string(),
                "node_modules/**".to_string(),
                "dist/**".to_string(),
                "build/**".to_string(),
                "*.lock".to_string(),
                "package-lock.json".to_string(),
                "Cargo.lock".to_string(),
            ],
            context_files: vec![
                "README.md".to_string(),
                "AGENTS.md".to_string(),
                "CLAUDE.md".to_string(),
                "CONTRIBUTING.md".to_string(),
            ],
            max_suggestions: 5,
        }
    }
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            min_human_score: 6,
            min_ai_score: None,
            include_low: false,
        }
    }
}

impl Default for CiConfig {
    fn default() -> Self {
        Self {
            auto_create: true,
            auto_create_min_human_score: 8,
            auto_create_min_ai_score: Some(6),
            max_create: 3,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct PartialConfig {
    provider: Option<PartialProviderConfig>,
    tracker: Option<PartialTrackerConfig>,
    github: Option<PartialGitHubConfig>,
    scan: Option<PartialScanConfig>,
    scoring: Option<PartialScoringConfig>,
    ci: Option<PartialCiConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialTrackerConfig {
    kind: Option<TrackerKind>,
    repo: Option<String>,
    project: Option<String>,
    team: Option<String>,
    api_base_url: Option<String>,
    token_env: Option<String>,
    labels: Option<Vec<String>>,
    include_closed_days: Option<u32>,
    max_open_issues: Option<usize>,
}

fn deserialize_positive_u64<'de, D>(deserializer: D) -> std::result::Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<u64>::deserialize(deserializer)?;
    if let Some(0) = val {
        return Err(serde::de::Error::custom(
            "value must be greater than 0 (omit the field to disable the limit)",
        ));
    }
    Ok(val)
}

fn deserialize_positive_f64<'de, D>(deserializer: D) -> std::result::Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<f64>::deserialize(deserializer)?;
    if let Some(v) = val
        && (!v.is_finite() || v <= 0.0)
    {
        return Err(serde::de::Error::custom(
            "value must be a finite number greater than 0 (omit the field to disable the limit)",
        ));
    }
    Ok(val)
}

#[derive(Debug, Default, Deserialize)]
struct PartialProviderConfig {
    kind: Option<ProviderKind>,
    model: Option<String>,
    scorer_model: Option<String>,
    thinking_level: Option<ThinkingLevel>,
    scorer_thinking_level: Option<ThinkingLevel>,
    base_url: Option<String>,
    api_key_env: Option<String>,
    max_tool_turns: Option<usize>,
    supports_tools: Option<bool>,
    timeout_secs: Option<u64>,
    max_context_chars: Option<usize>,
    #[serde(default, deserialize_with = "deserialize_positive_u64")]
    max_total_tokens: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_positive_f64")]
    max_cost_usd: Option<f64>,
    catalog_url: Option<String>,
    resolve_latest: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialGitHubConfig {
    repo: Option<String>,
    api_base_url: Option<String>,
    token_env: Option<String>,
    labels: Option<Vec<String>>,
    include_closed_days: Option<u32>,
    max_open_issues: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialScanConfig {
    default_focus: Option<Vec<String>>,
    ignore_paths: Option<Vec<String>>,
    context_files: Option<Vec<String>>,
    max_suggestions: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialScoringConfig {
    min_human_score: Option<u8>,
    min_ai_score: Option<u8>,
    include_low: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
struct PartialCiConfig {
    auto_create: Option<bool>,
    auto_create_min_human_score: Option<u8>,
    auto_create_min_ai_score: Option<u8>,
    max_create: Option<usize>,
}

impl<'de> Deserialize<'de> for Config {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let partial = PartialConfig::deserialize(deserializer)?;
        let mut cfg = Self::default();
        cfg.apply_partial(partial);
        Ok(cfg)
    }
}

impl<'de> Deserialize<'de> for TrackerConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let partial = PartialTrackerConfig::deserialize(deserializer)?;
        let mut cfg = Self::default();
        cfg.apply_partial(partial);
        Ok(cfg)
    }
}

impl<'de> Deserialize<'de> for ProviderConfig {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let partial = PartialProviderConfig::deserialize(deserializer)?;
        let mut cfg = Self::default();
        cfg.apply_partial(partial);
        Ok(cfg)
    }
}

impl ProviderConfig {
    fn apply_partial(&mut self, p: PartialProviderConfig) {
        if let Some(v) = p.kind {
            self.kind = v;
        }
        if let Some(v) = p.model {
            self.model = Some(v);
        }
        if let Some(v) = p.scorer_model {
            self.scorer_model = Some(v);
        }
        if let Some(v) = p.thinking_level {
            self.thinking_level = Some(v);
        }
        if let Some(v) = p.scorer_thinking_level {
            self.scorer_thinking_level = Some(v);
        }
        if let Some(v) = p.base_url {
            self.base_url = Some(v);
        }
        if let Some(v) = p.api_key_env {
            self.api_key_env = Some(v);
        }
        if let Some(v) = p.max_tool_turns {
            self.max_tool_turns = v;
        }
        if let Some(v) = p.supports_tools {
            self.supports_tools = v;
            self.supports_tools_explicit = true;
        }
        if let Some(v) = p.timeout_secs {
            self.timeout_secs = v;
        }
        if let Some(v) = p.max_context_chars {
            self.max_context_chars = v;
        }
        if let Some(v) = p.max_total_tokens {
            self.max_total_tokens = Some(v);
        }
        if let Some(v) = p.max_cost_usd {
            self.max_cost_usd = Some(v);
        }
        if let Some(v) = p.catalog_url {
            self.catalog_url = v;
        }
        if let Some(v) = p.resolve_latest {
            self.resolve_latest = v;
        }
    }

    pub fn resolved_base_url(&self) -> String {
        self.base_url
            .clone()
            .unwrap_or_else(|| self.kind.default_base_url().to_string())
    }

    pub fn resolved_model(&self) -> String {
        self.model
            .clone()
            .filter(|m| !m.eq_ignore_ascii_case("latest"))
            .unwrap_or_else(|| self.kind.default_model().to_string())
    }

    pub fn resolved_scorer_model(&self) -> String {
        if let Some(ref s) = self.scorer_model
            && !s.eq_ignore_ascii_case("latest")
        {
            return s.clone();
        }
        // If the user explicitly pinned a custom Scout model without a separate scorer_model,
        // reuse their explicit model; otherwise use the curated Stage 2 scorer default.
        if let Some(ref m) = self.model
            && !m.eq_ignore_ascii_case("latest")
        {
            return m.clone();
        }
        self.kind.default_scorer_model().to_string()
    }

    pub fn resolved_thinking_level(&self) -> Option<ThinkingLevel> {
        self.thinking_level
    }

    pub fn resolved_scorer_thinking_level(&self) -> Option<ThinkingLevel> {
        self.scorer_thinking_level.or(self.thinking_level)
    }

    /// Effective Stage 1 (Scout) thinking level for `model`.
    /// Honors explicit `thinking_level`; otherwise bounds default-thinking Gemini models to `Medium`
    /// so they do not run unbounded deep reasoning on every tool turn.
    pub fn effective_thinking_level(&self, model: &str) -> Option<ThinkingLevel> {
        self.thinking_level.or_else(|| {
            (self.kind.wire_protocol() == WireProtocol::Gemini && is_default_thinking_model(model))
                .then_some(ThinkingLevel::Medium)
        })
    }

    /// Effective Stage 2 (Skeptic/Scorer) thinking level for `model`.
    /// Honors explicit `scorer_thinking_level` (or explicit `thinking_level`); otherwise bounds
    /// default-thinking Gemini models to `Low`.
    pub fn effective_scorer_thinking_level(&self, model: &str) -> Option<ThinkingLevel> {
        self.scorer_thinking_level
            .or(self.thinking_level)
            .or_else(|| {
                (self.kind.wire_protocol() == WireProtocol::Gemini
                    && is_default_thinking_model(model))
                .then_some(ThinkingLevel::Low)
            })
    }

    pub fn wants_dynamic_latest(&self) -> bool {
        self.resolve_latest
            || self
                .model
                .as_deref()
                .map(|m| m.eq_ignore_ascii_case("latest"))
                .unwrap_or(false)
    }

    pub fn resolved_api_key_env(&self) -> String {
        self.api_key_env
            .clone()
            .unwrap_or_else(|| self.kind.default_api_key_env().to_string())
    }

    pub fn resolve_api_key(&self) -> Result<Option<String>> {
        let env_name = self.resolved_api_key_env();
        match std::env::var(&env_name) {
            Ok(val) if !val.trim().is_empty() => Ok(Some(val)),
            _ if !self.kind.requires_api_key() => Ok(None),
            _ => anyhow::bail!(
                "Missing API key for provider '{}'. Set the {} environment variable.",
                self.kind.as_str(),
                env_name
            ),
        }
    }
}

impl Config {
    pub fn load(repo_root: &Path, explicit_path: Option<&Path>) -> Result<Self> {
        let mut config = Config::default();

        if let Some(user_cfg) = user_config_path()
            && user_cfg.exists()
        {
            config.merge_file(&user_cfg)?;
        }

        if let Some(path) = explicit_path {
            config.merge_file(path)?;
        } else {
            let repo_cfg = repo_root.join(".issuefox.toml");
            if repo_cfg.exists() {
                config.merge_file(&repo_cfg)?;
            }
        }

        config.apply_env_overrides(|name| std::env::var(name).ok())?;

        Ok(config)
    }

    fn apply_env_overrides(&mut self, get: impl Fn(&str) -> Option<String>) -> Result<()> {
        let get = |name: &str| get(name).filter(|v| !v.trim().is_empty());
        let trimmed = |name: &str| get(name).map(|v| v.trim().to_string());

        if let Some(kind_str) = trimmed("ISSUEFOX_PROVIDER") {
            let kind = ProviderKind::from_str(&kind_str).with_context(|| {
                format!(
                    "Invalid ISSUEFOX_PROVIDER value '{kind_str}'. Valid providers: antigravity, gemini, anthropic, openai, openrouter, ollama, lmstudio, openai-compat"
                )
            })?;
            self.provider.kind = kind;
        }
        if let Some(model) = get("ISSUEFOX_MODEL") {
            self.provider.model = Some(model);
        }
        if let Some(base_url) = get("ISSUEFOX_BASE_URL") {
            self.provider.base_url = Some(base_url);
        }
        if let Some(level_str) = trimmed("ISSUEFOX_THINKING_LEVEL") {
            let level = ThinkingLevel::from_str(&level_str).with_context(|| {
                format!(
                    "Invalid ISSUEFOX_THINKING_LEVEL value '{level_str}'. Valid levels: off, low, medium, high"
                )
            })?;
            self.provider.thinking_level = Some(level);
        }
        if let Some(level_str) = trimmed("ISSUEFOX_SCORER_THINKING_LEVEL") {
            let level = ThinkingLevel::from_str(&level_str).with_context(|| {
                format!(
                    "Invalid ISSUEFOX_SCORER_THINKING_LEVEL value '{level_str}'. Valid levels: off, low, medium, high"
                )
            })?;
            self.provider.scorer_thinking_level = Some(level);
        }
        if let Some(tokens_str) = trimmed("ISSUEFOX_MAX_TOTAL_TOKENS") {
            let tokens: u64 = tokens_str.parse().with_context(|| {
                format!(
                    "Invalid ISSUEFOX_MAX_TOTAL_TOKENS value '{tokens_str}': expected a positive integer"
                )
            })?;
            if tokens == 0 {
                anyhow::bail!(
                    "Invalid ISSUEFOX_MAX_TOTAL_TOKENS value '0': must be greater than 0"
                );
            }
            self.provider.max_total_tokens = Some(tokens);
        }
        if let Some(cost_str) = trimmed("ISSUEFOX_MAX_COST_USD") {
            let cost: f64 = cost_str.parse().with_context(|| {
                format!(
                    "Invalid ISSUEFOX_MAX_COST_USD value '{cost_str}': expected a positive USD amount"
                )
            })?;
            if !cost.is_finite() || cost <= 0.0 {
                anyhow::bail!(
                    "Invalid ISSUEFOX_MAX_COST_USD value '{cost_str}': must be a finite number greater than 0"
                );
            }
            self.provider.max_cost_usd = Some(cost);
        }
        if let Some(kind_str) = trimmed("ISSUEFOX_TRACKER") {
            let kind = TrackerKind::from_str(&kind_str).with_context(|| {
                format!(
                    "Invalid ISSUEFOX_TRACKER value '{kind_str}'. Valid trackers: github, gitlab, linear"
                )
            })?;
            self.switch_tracker_kind(kind);
        }
        if let Some(url) = trimmed("ISSUEFOX_TRACKER_URL") {
            self.tracker.api_base_url = Some(url);
        }
        if let Some(project) = trimmed("ISSUEFOX_GITLAB_PROJECT") {
            self.tracker.project = Some(project);
        }
        if let Some(team) = trimmed("ISSUEFOX_LINEAR_TEAM") {
            self.tracker.team = Some(team);
        }
        Ok(())
    }

    fn merge_file(&mut self, path: &Path) -> Result<()> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file {}", path.display()))?;
        let partial: PartialConfig = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML in {}", path.display()))?;
        self.apply_partial(partial);
        Ok(())
    }

    fn switch_tracker_kind(&mut self, kind: TrackerKind) {
        let changed = self.tracker.kind != kind;
        self.tracker.set_kind(kind);
        if changed && kind == TrackerKind::Github {
            self.hydrate_tracker_from_github();
        }
    }

    fn hydrate_tracker_from_github(&mut self) {
        let defaults = GitHubConfig::default();
        if self.tracker.repo.is_none() && self.github.repo.is_some() {
            self.tracker.repo = self.github.repo.clone();
        }
        if self.tracker.api_base_url.is_none() && self.github.api_base_url != defaults.api_base_url
        {
            self.tracker.api_base_url = Some(self.github.api_base_url.clone());
        }
        if self.tracker.token_env.is_none() && self.github.token_env != defaults.token_env {
            self.tracker.token_env = Some(self.github.token_env.clone());
        }
        if self.github.labels != defaults.labels {
            self.tracker.labels = self.github.labels.clone();
        }
        if self.github.include_closed_days != defaults.include_closed_days {
            self.tracker.include_closed_days = self.github.include_closed_days;
        }
        if self.github.max_open_issues != defaults.max_open_issues {
            self.tracker.max_open_issues = self.github.max_open_issues;
        }
    }

    fn apply_partial(&mut self, partial: PartialConfig) {
        if let Some(p) = partial.provider {
            self.provider.apply_partial(p);
        }

        // If a higher-precedence config file contains only a legacy `[github]` section (no
        // `[tracker]` section), switch tracker kind back to GitHub so repo-level legacy configs
        // properly override a user-level non-GitHub `[tracker]`.
        if partial.github.is_some() && partial.tracker.is_none() {
            self.tracker.set_kind(TrackerKind::Github);
        }

        // Apply legacy `[github]` first so `[tracker]` in the same file always takes precedence.
        // Mirror `[github]` fields onto `self.tracker` only when the effective tracker kind for
        // this file remains GitHub, preserving `self.github` separately for hybrid setups
        // (e.g. Linear issues + GitHub PR comments).
        let effective_kind = partial
            .tracker
            .as_ref()
            .and_then(|t| t.kind)
            .unwrap_or(self.tracker.kind);
        if let Some(g) = partial.github {
            let mirror_to_tracker = effective_kind == TrackerKind::Github;
            if let Some(v) = g.repo {
                if mirror_to_tracker {
                    self.tracker.repo = Some(v.clone());
                }
                self.github.repo = Some(v);
            }
            if let Some(v) = g.api_base_url {
                if mirror_to_tracker {
                    self.tracker.api_base_url = Some(v.clone());
                }
                self.github.api_base_url = v;
            }
            if let Some(v) = g.token_env {
                if mirror_to_tracker {
                    self.tracker.token_env = Some(v.clone());
                }
                self.github.token_env = v;
            }
            if let Some(v) = g.labels {
                if mirror_to_tracker {
                    self.tracker.labels = v.clone();
                }
                self.github.labels = v;
            }
            if let Some(v) = g.include_closed_days {
                if mirror_to_tracker {
                    self.tracker.include_closed_days = v;
                }
                self.github.include_closed_days = v;
            }
            if let Some(v) = g.max_open_issues {
                if mirror_to_tracker {
                    self.tracker.max_open_issues = v;
                }
                self.github.max_open_issues = v;
            }
        }
        if let Some(t) = partial.tracker {
            self.tracker.apply_partial(t);
            if self.tracker.kind == TrackerKind::Github {
                if let Some(ref repo) = self.tracker.repo {
                    self.github.repo = Some(repo.clone());
                }
                if let Some(ref api_base_url) = self.tracker.api_base_url {
                    self.github.api_base_url = api_base_url.clone();
                }
                if let Some(ref token_env) = self.tracker.token_env {
                    self.github.token_env = token_env.clone();
                }
                self.github.labels = self.tracker.labels.clone();
                self.github.include_closed_days = self.tracker.include_closed_days;
                self.github.max_open_issues = self.tracker.max_open_issues;
            }
        }
        if let Some(s) = partial.scan {
            if let Some(v) = s.default_focus {
                self.scan.default_focus = v;
            }
            if let Some(v) = s.ignore_paths {
                self.scan.ignore_paths = v;
            }
            if let Some(v) = s.context_files {
                self.scan.context_files = v;
            }
            if let Some(v) = s.max_suggestions {
                self.scan.max_suggestions = v;
            }
        }
        if let Some(sc) = partial.scoring {
            if let Some(v) = sc.min_human_score {
                self.scoring.min_human_score = v;
            }
            if let Some(v) = sc.min_ai_score {
                self.scoring.min_ai_score = Some(v);
            }
            if let Some(v) = sc.include_low {
                self.scoring.include_low = v;
            }
        }
        if let Some(ci) = partial.ci {
            if let Some(v) = ci.auto_create {
                self.ci.auto_create = v;
            }
            if let Some(v) = ci.auto_create_min_human_score {
                self.ci.auto_create_min_human_score = v;
            }
            if let Some(v) = ci.auto_create_min_ai_score {
                self.ci.auto_create_min_ai_score = Some(v);
            }
            if let Some(v) = ci.max_create {
                self.ci.max_create = v;
            }
        }
    }

    pub fn apply_overrides(&mut self, ov: &ScanOverrides) {
        if let Some(kind) = ov.provider {
            self.provider.kind = kind;
        }
        if let Some(ref url) = ov.base_url {
            self.provider.base_url = Some(url.clone());
        }
        if let Some(ref model) = ov.model {
            self.provider.model = Some(model.clone());
        }
        if let Some(ref scorer_model) = ov.scorer_model {
            self.provider.scorer_model = Some(scorer_model.clone());
        }
        if let Some(level) = ov.thinking_level {
            self.provider.thinking_level = Some(level);
        }
        if let Some(level) = ov.scorer_thinking_level {
            self.provider.scorer_thinking_level = Some(level);
        }
        if let Some(turns) = ov.max_turns {
            self.provider.max_tool_turns = turns;
        }
        if ov.no_tools {
            self.provider.supports_tools = false;
            self.provider.supports_tools_explicit = true;
        }
        if let Some(timeout) = ov.timeout_secs {
            self.provider.timeout_secs = timeout;
        }
        if let Some(max_tokens) = ov.max_total_tokens {
            self.provider.max_total_tokens = Some(max_tokens);
        }
        if let Some(max_cost) = ov.max_cost_usd {
            self.provider.max_cost_usd = Some(max_cost);
        }
        if ov.resolve_latest {
            self.provider.resolve_latest = true;
        }
        if let Some(ref focus) = ov.focus {
            self.scan.default_focus = focus.clone();
        }
        if let Some(max) = ov.max_suggestions {
            self.scan.max_suggestions = max;
        }
        if let Some(min_h) = ov.min_human_score {
            self.scoring.min_human_score = min_h;
            if ov.ci_mode {
                self.ci.auto_create_min_human_score = min_h;
            }
        }
        if let Some(min_a) = ov.min_ai_score {
            self.scoring.min_ai_score = Some(min_a);
            if ov.ci_mode {
                self.ci.auto_create_min_ai_score = Some(min_a);
            }
        }
        if ov.include_low {
            self.scoring.include_low = true;
        }
        if ov.no_create {
            self.ci.auto_create = false;
        }
        if let Some(max_c) = ov.max_create {
            self.ci.max_create = max_c;
        }
        if let Some(kind) = ov.tracker {
            self.switch_tracker_kind(kind);
        }
        if let Some(ref slug) = ov.repo_slug {
            self.github.repo = Some(slug.clone());
            self.tracker.repo = Some(slug.clone());
        }
        if let Some(ref project) = ov.gitlab_project {
            self.tracker.project = Some(project.clone());
        }
        if let Some(ref team) = ov.linear_team {
            self.tracker.team = Some(team.clone());
        }
    }

    pub fn starter_toml() -> &'static str {
        r#"# issuefox configuration
# Precedence: CLI flags > env vars > .issuefox.toml > ~/.config/issuefox/config.toml > defaults

[provider]
# Cloud presets: antigravity | gemini | anthropic | openai | openrouter
# Local presets: ollama | lmstudio | openai-compat
kind = "antigravity"
model = "gemini-4-neon"                # Or set "latest" to resolve dynamically via models.dev
scorer_model = "gemini-4-hydrogen"     # Fast/calibrated Stage 2 Skeptic model
# thinking_level = "medium"            # Reasoning effort: off | low | medium | high (Gemini reasoning models default to medium for Scout)
# scorer_thinking_level = "low"        # Optional Stage 2 Skeptic override (Gemini reasoning models default to low when unset)
# base_url = "http://localhost:11434/v1" # Override for Ollama, LM Studio, llama.cpp, vLLM, etc.
# api_key_env = "GEMINI_API_KEY"       # Optional for local providers
max_tool_turns = 4
# supports_tools = true                # Auto-disabled if catalog reports no tool calling; uncomment to force
timeout_secs = 180
max_context_chars = 80000
# max_total_tokens = 150000            # Optional per-scan token budget guardrail
# max_cost_usd = 0.50                  # Optional per-scan estimated USD cost guardrail
resolve_latest = false                 # Set true to dynamically pick the newest model from models.dev

[tracker]
# Supported issue trackers: github | gitlab | linear
# (Legacy [github] sections remain fully supported for backward compatibility.)
kind = "github"
# repo = "owner/name"                  # GitHub: auto-detected from git remote 'origin' if omitted
# project = "group/subgroup/project"   # GitLab: project ID or path (auto-detected from origin if omitted)
# team = "ENG"                         # Linear: team key (e.g. "ENG") or team UUID
# api_base_url = "https://api.github.com"  # Defaults per kind (GitLab: https://gitlab.com/api/v4, Linear: https://api.linear.app/graphql)
# token_env = "GITHUB_TOKEN"           # Defaults per kind (GitLab: GITLAB_TOKEN, Linear: LINEAR_API_KEY)
labels = ["issuefox"]
include_closed_days = 90
max_open_issues = 200

[scan]
default_focus = ["bugs", "tests", "tech-debt"]
ignore_paths = ["target/**", "node_modules/**", "dist/**", "*.lock"]
context_files = ["README.md", "AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md"]
max_suggestions = 5

[scoring]
min_human_score = 6
# min_ai_score = 1
include_low = false

[ci]
auto_create = true
auto_create_min_human_score = 8
auto_create_min_ai_score = 6
max_create = 3
"#
    }
}

pub fn user_config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("issuefox").join("config.toml"))
}

pub fn user_cache_dir() -> Option<PathBuf> {
    dirs::cache_dir().map(|d| d.join("issuefox"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn loads_and_merges_repo_config() {
        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join(".issuefox.toml");
        std::fs::write(
            &cfg_path,
            r#"
[provider]
kind = "ollama"
model = "qwen2.5-coder:32b"
supports_tools = false

[ci]
max_create = 2
"#,
        )
        .unwrap();

        let cfg = Config::load(dir.path(), Some(&cfg_path)).unwrap();
        assert_eq!(cfg.provider.kind, ProviderKind::Ollama);
        assert_eq!(cfg.provider.resolved_model(), "qwen2.5-coder:32b");
        assert_eq!(
            cfg.provider.resolved_base_url(),
            "http://localhost:11434/v1"
        );
        assert!(!cfg.provider.supports_tools);
        assert!(!cfg.provider.kind.requires_api_key());
        assert_eq!(cfg.ci.max_create, 2);
        assert_eq!(cfg.scan.max_suggestions, 5);
    }

    #[test]
    fn starter_toml_parses_with_antigravity_defaults() {
        let partial: PartialConfig = toml::from_str(Config::starter_toml()).unwrap();
        let mut cfg = Config::default();
        cfg.apply_partial(partial);
        assert_eq!(cfg.provider.kind, ProviderKind::Antigravity);
        assert_eq!(cfg.provider.resolved_model(), "gemini-4-neon");
        assert_eq!(cfg.provider.resolved_scorer_model(), "gemini-4-hydrogen");
    }

    #[test]
    fn provider_defaults_reflect_latest_2026_models() {
        assert_eq!(ProviderKind::Antigravity.default_model(), "gemini-4-neon");
        assert_eq!(
            ProviderKind::Antigravity.default_scorer_model(),
            "gemini-4-hydrogen"
        );
        assert_eq!(ProviderKind::Anthropic.default_model(), "claude-sonnet-5-6");
        assert_eq!(
            ProviderKind::Anthropic.default_scorer_model(),
            "claude-haiku-5-5"
        );
        assert_eq!(ProviderKind::Openai.default_model(), "gpt-6.2-sol");
    }

    #[test]
    fn parses_thinking_level_from_toml_and_overrides() {
        assert_eq!(ThinkingLevel::from_str("off").unwrap(), ThinkingLevel::Off);
        assert_eq!(ThinkingLevel::from_str("LOW").unwrap(), ThinkingLevel::Low);
        assert_eq!(
            ThinkingLevel::from_str("medium").unwrap(),
            ThinkingLevel::Medium
        );
        assert_eq!(
            ThinkingLevel::from_str("high").unwrap(),
            ThinkingLevel::High
        );
        assert!(ThinkingLevel::from_str("turbo").is_err());

        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join(".issuefox.toml");
        std::fs::write(
            &cfg_path,
            r#"
[provider]
kind = "antigravity"
thinking_level = "high"
"#,
        )
        .unwrap();

        let mut cfg = Config::load(dir.path(), Some(&cfg_path)).unwrap();
        assert_eq!(
            cfg.provider.resolved_thinking_level(),
            Some(ThinkingLevel::High)
        );
        // Scorer falls back to thinking_level when scorer_thinking_level is unset.
        assert_eq!(
            cfg.provider.resolved_scorer_thinking_level(),
            Some(ThinkingLevel::High)
        );

        // CLI overrides update Scout and Skeptic independently.
        cfg.apply_overrides(&ScanOverrides {
            thinking_level: Some(ThinkingLevel::Medium),
            scorer_thinking_level: Some(ThinkingLevel::Low),
            ..ScanOverrides::default()
        });
        assert_eq!(
            cfg.provider.resolved_thinking_level(),
            Some(ThinkingLevel::Medium)
        );
        assert_eq!(
            cfg.provider.resolved_scorer_thinking_level(),
            Some(ThinkingLevel::Low)
        );

        // Default config leaves thinking levels unset (clean for local servers).
        let default_cfg = Config::default();
        assert_eq!(default_cfg.provider.resolved_thinking_level(), None);
        assert_eq!(default_cfg.provider.resolved_scorer_thinking_level(), None);

        // Serde aliases match FromStr aliases in TOML.
        let alias_partial: PartialConfig = toml::from_str(
            r#"
[provider]
thinking_level = "med"
scorer_thinking_level = "none"
"#,
        )
        .unwrap();
        let mut alias_cfg = Config::default();
        alias_cfg.apply_partial(alias_partial);
        assert_eq!(
            alias_cfg.provider.resolved_thinking_level(),
            Some(ThinkingLevel::Medium)
        );
        assert_eq!(
            alias_cfg.provider.resolved_scorer_thinking_level(),
            Some(ThinkingLevel::Off)
        );

        // Output token budget adds reasoning headroom only for active thinking levels.
        assert_eq!(ThinkingLevel::output_token_budget(None, 4096), 4096);
        assert_eq!(
            ThinkingLevel::output_token_budget(Some(ThinkingLevel::Off), 4096),
            4096
        );
        assert!(ThinkingLevel::output_token_budget(Some(ThinkingLevel::Low), 4096) > 4096);
        assert!(
            ThinkingLevel::output_token_budget(Some(ThinkingLevel::High), 4096)
                > ThinkingLevel::output_token_budget(Some(ThinkingLevel::Medium), 4096)
        );
    }

    #[test]
    fn tracks_explicit_supports_tools_vs_starter_defaults() {
        let default_cfg = Config::default();
        assert!(default_cfg.provider.supports_tools);
        assert!(!default_cfg.provider.supports_tools_explicit);

        let partial: PartialConfig = toml::from_str(Config::starter_toml()).unwrap();
        let mut starter_cfg = Config::default();
        starter_cfg.apply_partial(partial);
        assert!(starter_cfg.provider.supports_tools);
        assert!(!starter_cfg.provider.supports_tools_explicit);

        let dir = tempdir().unwrap();
        let cfg_path = dir.path().join(".issuefox.toml");
        std::fs::write(
            &cfg_path,
            r#"
[provider]
kind = "openai"
supports_tools = true
"#,
        )
        .unwrap();

        let mut forced_cfg = Config::load(dir.path(), Some(&cfg_path)).unwrap();
        assert!(forced_cfg.provider.supports_tools);
        assert!(forced_cfg.provider.supports_tools_explicit);

        forced_cfg.apply_overrides(&ScanOverrides {
            no_tools: true,
            ..ScanOverrides::default()
        });
        assert!(!forced_cfg.provider.supports_tools);
        assert!(forced_cfg.provider.supports_tools_explicit);

        // Direct serde deserialization of Config / ProviderConfig also tracks explicitness.
        let direct_default: Config = toml::from_str("[provider]\nkind = \"openai\"\n").unwrap();
        assert!(direct_default.provider.supports_tools);
        assert!(!direct_default.provider.supports_tools_explicit);

        let direct_explicit: Config =
            toml::from_str("[provider]\nkind = \"openai\"\nsupports_tools = true\n").unwrap();
        assert!(direct_explicit.provider.supports_tools);
        assert!(direct_explicit.provider.supports_tools_explicit);
    }

    #[test]
    fn tracker_config_supports_github_gitlab_linear_and_legacy_github_compat() {
        // Legacy [github]-only config mirrors cleanly into cfg.tracker.
        let legacy: Config = toml::from_str(
            r#"
[github]
repo = "octo/demo"
api_base_url = "https://ghe.internal/api/v3"
token_env = "GHE_TOKEN"
labels = ["issuefox", "legacy"]
include_closed_days = 30
max_open_issues = 75
"#,
        )
        .unwrap();
        assert_eq!(legacy.tracker.kind, TrackerKind::Github);
        assert_eq!(legacy.tracker.repo.as_deref(), Some("octo/demo"));
        assert_eq!(
            legacy.tracker.resolved_api_base_url(),
            "https://ghe.internal/api/v3"
        );
        assert_eq!(legacy.tracker.resolved_token_env(), "GHE_TOKEN");
        assert_eq!(legacy.tracker.labels, vec!["issuefox", "legacy"]);
        assert_eq!(legacy.tracker.include_closed_days, 30);
        assert_eq!(legacy.tracker.max_open_issues, 75);

        // GitLab [tracker] config uses GitLab defaults when api_base_url / token_env omitted.
        let gitlab: Config = toml::from_str(
            r#"
[tracker]
kind = "gitlab"
project = "acme/platform/api"
labels = ["issuefox", "backend"]
"#,
        )
        .unwrap();
        assert_eq!(gitlab.tracker.kind, TrackerKind::Gitlab);
        assert_eq!(gitlab.tracker.project.as_deref(), Some("acme/platform/api"));
        assert_eq!(
            gitlab.tracker.resolved_api_base_url(),
            "https://gitlab.com/api/v4"
        );
        assert_eq!(gitlab.tracker.resolved_token_env(), "GITLAB_TOKEN");
        assert_eq!(gitlab.tracker.labels, vec!["issuefox", "backend"]);

        // Linear [tracker] config alongside [github] preserves GitHub PR config without bleeding
        // GitHub URLs/tokens into Linear.
        let hybrid: Config = toml::from_str(
            r#"
[github]
repo = "acme/web"
api_base_url = "https://ghe.corp/api/v3"
token_env = "GHE_TOKEN"

[tracker]
kind = "linear"
team = "ENG"
"#,
        )
        .unwrap();
        assert_eq!(hybrid.tracker.kind, TrackerKind::Linear);
        assert_eq!(hybrid.tracker.team.as_deref(), Some("ENG"));
        assert_eq!(
            hybrid.tracker.resolved_api_base_url(),
            "https://api.linear.app/graphql"
        );
        assert_eq!(hybrid.tracker.resolved_token_env(), "LINEAR_API_KEY");
        assert_eq!(hybrid.github.repo.as_deref(), Some("acme/web"));
        assert_eq!(hybrid.github.api_base_url, "https://ghe.corp/api/v3");
        assert_eq!(hybrid.github.token_env, "GHE_TOKEN");

        // Layering: user config has [github], repo config switches to [tracker] kind = "linear".
        let mut layered = Config::default();
        layered.apply_partial(
            toml::from_str(
                r#"
[github]
repo = "user/default"
token_env = "CUSTOM_GH_TOKEN"
api_base_url = "https://ghe.user/api/v3"
"#,
            )
            .unwrap(),
        );
        assert_eq!(layered.tracker.resolved_token_env(), "CUSTOM_GH_TOKEN");
        layered.apply_partial(
            toml::from_str(
                r#"
[tracker]
kind = "linear"
team = "CORE"
"#,
            )
            .unwrap(),
        );
        assert_eq!(layered.tracker.kind, TrackerKind::Linear);
        assert_eq!(layered.tracker.team.as_deref(), Some("CORE"));
        assert_eq!(layered.tracker.resolved_token_env(), "LINEAR_API_KEY");
        assert_eq!(
            layered.tracker.resolved_api_base_url(),
            "https://api.linear.app/graphql"
        );
        assert_eq!(layered.tracker.repo, None);
        assert_eq!(layered.github.token_env, "CUSTOM_GH_TOKEN");

        // Same file with both [github] and [tracker] (kind = github): [tracker] wins.
        let both_gh: Config = toml::from_str(
            r#"
[github]
repo = "old/repo"
labels = ["old"]

[tracker]
kind = "github"
repo = "new/repo"
labels = ["new"]
"#,
        )
        .unwrap();
        assert_eq!(both_gh.tracker.repo.as_deref(), Some("new/repo"));
        assert_eq!(both_gh.tracker.labels, vec!["new"]);
        assert_eq!(both_gh.github.repo.as_deref(), Some("new/repo"));

        // Layering: user `[tracker] kind = "github"` with custom URL/token overridden by repo
        // `[tracker] kind = "linear"` must NOT leak GitHub URL/token into Linear.
        let mut tracker_switch = Config::default();
        tracker_switch.apply_partial(
            toml::from_str(
                r#"
[tracker]
kind = "github"
api_base_url = "https://ghe.user/api/v3"
token_env = "USER_GHE_TOKEN"
"#,
            )
            .unwrap(),
        );
        tracker_switch.apply_partial(
            toml::from_str(
                r#"
[tracker]
kind = "linear"
team = "ENG"
"#,
            )
            .unwrap(),
        );
        assert_eq!(tracker_switch.tracker.kind, TrackerKind::Linear);
        assert_eq!(
            tracker_switch.tracker.resolved_api_base_url(),
            "https://api.linear.app/graphql"
        );
        assert_eq!(
            tracker_switch.tracker.resolved_token_env(),
            "LINEAR_API_KEY"
        );

        // Layering: user `[tracker] kind = "gitlab"` overridden by legacy `[github]`-only repo config.
        let mut legacy_over_gitlab = Config::default();
        legacy_over_gitlab.apply_partial(
            toml::from_str(
                r#"
[tracker]
kind = "gitlab"
project = "acme/global"
api_base_url = "https://gitlab.corp/api/v4"
token_env = "CORP_GL_TOKEN"
"#,
            )
            .unwrap(),
        );
        legacy_over_gitlab.apply_partial(
            toml::from_str(
                r#"
[github]
repo = "octo/legacy-repo"
"#,
            )
            .unwrap(),
        );
        assert_eq!(legacy_over_gitlab.tracker.kind, TrackerKind::Github);
        assert_eq!(
            legacy_over_gitlab.tracker.repo.as_deref(),
            Some("octo/legacy-repo")
        );
        assert_eq!(
            legacy_over_gitlab.tracker.resolved_api_base_url(),
            "https://api.github.com"
        );
        assert_eq!(
            legacy_over_gitlab.tracker.resolved_token_env(),
            "GITHUB_TOKEN"
        );

        // CLI `--tracker github` on a hybrid `[github]` + `[tracker] kind = "linear"` config
        // hydrates GitHub settings from `[github]`.
        let mut hybrid_override = hybrid.clone();
        hybrid_override.apply_overrides(&ScanOverrides {
            tracker: Some(TrackerKind::Github),
            ..ScanOverrides::default()
        });
        assert_eq!(hybrid_override.tracker.kind, TrackerKind::Github);
        assert_eq!(hybrid_override.tracker.repo.as_deref(), Some("acme/web"));
        assert_eq!(
            hybrid_override.tracker.resolved_api_base_url(),
            "https://ghe.corp/api/v3"
        );
        assert_eq!(hybrid_override.tracker.resolved_token_env(), "GHE_TOKEN");
    }

    #[test]
    fn invalid_enum_env_values_are_reported_with_name_and_valid_options() {
        let cases = [
            ("ISSUEFOX_PROVIDER", "gpt", "antigravity, gemini"),
            ("ISSUEFOX_THINKING_LEVEL", "max", "off, low, medium, high"),
            (
                "ISSUEFOX_SCORER_THINKING_LEVEL",
                "max",
                "off, low, medium, high",
            ),
            ("ISSUEFOX_TRACKER", "gitalb", "github, gitlab, linear"),
        ];
        for (name, value, valid) in cases {
            let mut cfg = Config::default();
            let env = std::collections::HashMap::from([(name.to_string(), value.to_string())]);
            let err = cfg
                .apply_env_overrides(|key| env.get(key).cloned())
                .unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains(name), "{msg}");
            assert!(msg.contains(valid), "{msg}");
        }
    }

    #[test]
    fn empty_enum_env_values_are_treated_as_unset() {
        let mut cfg = Config::default();
        let env = std::collections::HashMap::from([
            ("ISSUEFOX_PROVIDER".to_string(), " \t ".to_string()),
            ("ISSUEFOX_THINKING_LEVEL".to_string(), "".to_string()),
            (
                "ISSUEFOX_SCORER_THINKING_LEVEL".to_string(),
                "  ".to_string(),
            ),
            ("ISSUEFOX_TRACKER".to_string(), "\n".to_string()),
        ]);
        cfg.apply_env_overrides(|key| env.get(key).cloned())
            .unwrap();
        assert_eq!(cfg.provider.kind, ProviderKind::Antigravity);
        assert!(cfg.provider.thinking_level.is_none());
        assert!(cfg.provider.scorer_thinking_level.is_none());
        assert_eq!(cfg.tracker.kind, TrackerKind::Github);
    }

    #[test]
    fn bounds_default_thinking_and_turn_defaults_for_gemini_reasoning_models() {
        let default_cfg = Config::default();
        assert_eq!(default_cfg.provider.max_tool_turns, 4);
        assert_eq!(default_cfg.provider.timeout_secs, 180);
        assert_eq!(default_cfg.provider.max_context_chars, 80_000);
        assert_eq!(default_cfg.provider.max_total_tokens, None);
        assert_eq!(default_cfg.provider.max_cost_usd, None);

        assert_eq!(
            default_cfg
                .provider
                .effective_thinking_level("gemini-4-neon"),
            Some(ThinkingLevel::Medium)
        );
        assert_eq!(
            default_cfg
                .provider
                .effective_scorer_thinking_level("gemini-4-hydrogen"),
            Some(ThinkingLevel::Low)
        );
        assert_eq!(
            default_cfg
                .provider
                .effective_thinking_level("gemini-2.0-flash"),
            None
        );
        let ollama = ProviderConfig {
            kind: ProviderKind::Ollama,
            ..ProviderConfig::default()
        };
        assert_eq!(ollama.effective_thinking_level("qwen2.5-coder:14b"), None);
        assert_eq!(
            ollama.effective_scorer_thinking_level("qwen2.5-coder:14b"),
            None
        );

        let explicit = ProviderConfig {
            kind: ProviderKind::Antigravity,
            thinking_level: Some(ThinkingLevel::High),
            ..ProviderConfig::default()
        };
        assert_eq!(
            explicit.effective_thinking_level("gemini-4-neon"),
            Some(ThinkingLevel::High)
        );
        assert_eq!(
            explicit.effective_scorer_thinking_level("gemini-4-hydrogen"),
            Some(ThinkingLevel::High)
        );
    }

    #[test]
    fn parses_and_validates_budget_guard_config_and_env_overrides() {
        let budgeted: Config = toml::from_str(
            r#"
[provider]
max_total_tokens = 120000
max_cost_usd = 0.75
"#,
        )
        .unwrap();
        assert_eq!(budgeted.provider.max_total_tokens, Some(120_000));
        assert_eq!(budgeted.provider.max_cost_usd, Some(0.75));

        assert!(toml::from_str::<Config>("[provider]\nmax_total_tokens = 0\n").is_err());
        assert!(toml::from_str::<Config>("[provider]\nmax_cost_usd = 0.0\n").is_err());
        assert!(toml::from_str::<Config>("[provider]\nmax_cost_usd = -0.25\n").is_err());

        let mut env_cfg = Config::default();
        let env = std::collections::HashMap::from([
            ("ISSUEFOX_MAX_TOTAL_TOKENS".to_string(), "95000".to_string()),
            ("ISSUEFOX_MAX_COST_USD".to_string(), "0.40".to_string()),
        ]);
        env_cfg
            .apply_env_overrides(|key| env.get(key).cloned())
            .unwrap();
        assert_eq!(env_cfg.provider.max_total_tokens, Some(95_000));
        assert_eq!(env_cfg.provider.max_cost_usd, Some(0.40));

        for (k, v) in [
            ("ISSUEFOX_MAX_TOTAL_TOKENS", "0"),
            ("ISSUEFOX_MAX_TOTAL_TOKENS", "abc"),
            ("ISSUEFOX_MAX_COST_USD", "0"),
            ("ISSUEFOX_MAX_COST_USD", "-1.5"),
            ("ISSUEFOX_MAX_COST_USD", "NaN"),
        ] {
            let mut bad = Config::default();
            let bad_env = std::collections::HashMap::from([(k.to_string(), v.to_string())]);
            assert!(
                bad.apply_env_overrides(|key| bad_env.get(key).cloned())
                    .is_err(),
                "expected {k}={v} to fail"
            );
        }
    }

    #[test]
    fn no_create_override_disables_ci_auto_create_without_enabling_when_unset() {
        let mut cfg = Config::default();
        assert!(cfg.ci.auto_create);

        cfg.apply_overrides(&ScanOverrides {
            no_create: true,
            ..ScanOverrides::default()
        });
        assert!(!cfg.ci.auto_create);

        let mut from_toml: Config = toml::from_str("[ci]\nauto_create = false\n").unwrap();
        from_toml.apply_overrides(&ScanOverrides::default());
        assert!(!from_toml.ci.auto_create);

        let mut enabled_toml: Config = toml::from_str("[ci]\nauto_create = true\n").unwrap();
        enabled_toml.apply_overrides(&ScanOverrides::default());
        assert!(enabled_toml.ci.auto_create);
    }
}
