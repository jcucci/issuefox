use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub provider: ProviderConfig,
    pub github: GitHubConfig,
    pub scan: ScanConfig,
    pub scoring: ScoringConfig,
    pub ci: CiConfig,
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
    /// Dynamic model catalog URL (defaults to https://models.dev/api.json)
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
    pub resolve_latest: bool,
    pub focus: Option<Vec<String>>,
    pub max_suggestions: Option<usize>,
    pub min_human_score: Option<u8>,
    pub min_ai_score: Option<u8>,
    pub include_low: bool,
    pub ci_mode: bool,
    pub max_create: Option<usize>,
    pub repo_slug: Option<String>,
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
            max_tool_turns: 6,
            supports_tools: true,
            supports_tools_explicit: false,
            timeout_secs: 120,
            max_context_chars: 120_000,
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
    github: Option<PartialGitHubConfig>,
    scan: Option<PartialScanConfig>,
    scoring: Option<PartialScoringConfig>,
    ci: Option<PartialCiConfig>,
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

        if let Ok(kind_str) = std::env::var("ISSUEFOX_PROVIDER")
            && let Ok(kind) = ProviderKind::from_str(&kind_str)
        {
            config.provider.kind = kind;
        }
        if let Ok(model) = std::env::var("ISSUEFOX_MODEL")
            && !model.trim().is_empty()
        {
            config.provider.model = Some(model);
        }
        if let Ok(base_url) = std::env::var("ISSUEFOX_BASE_URL")
            && !base_url.trim().is_empty()
        {
            config.provider.base_url = Some(base_url);
        }
        if let Ok(level_str) = std::env::var("ISSUEFOX_THINKING_LEVEL")
            && let Ok(level) = ThinkingLevel::from_str(&level_str)
        {
            config.provider.thinking_level = Some(level);
        }
        if let Ok(level_str) = std::env::var("ISSUEFOX_SCORER_THINKING_LEVEL")
            && let Ok(level) = ThinkingLevel::from_str(&level_str)
        {
            config.provider.scorer_thinking_level = Some(level);
        }

        Ok(config)
    }

    fn merge_file(&mut self, path: &Path) -> Result<()> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file {}", path.display()))?;
        let partial: PartialConfig = toml::from_str(&raw)
            .with_context(|| format!("Failed to parse TOML in {}", path.display()))?;
        self.apply_partial(partial);
        Ok(())
    }

    fn apply_partial(&mut self, partial: PartialConfig) {
        if let Some(p) = partial.provider {
            self.provider.apply_partial(p);
        }
        if let Some(g) = partial.github {
            if let Some(v) = g.repo {
                self.github.repo = Some(v);
            }
            if let Some(v) = g.api_base_url {
                self.github.api_base_url = v;
            }
            if let Some(v) = g.token_env {
                self.github.token_env = v;
            }
            if let Some(v) = g.labels {
                self.github.labels = v;
            }
            if let Some(v) = g.include_closed_days {
                self.github.include_closed_days = v;
            }
            if let Some(v) = g.max_open_issues {
                self.github.max_open_issues = v;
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
        if let Some(max_c) = ov.max_create {
            self.ci.max_create = max_c;
        }
        if let Some(ref slug) = ov.repo_slug {
            self.github.repo = Some(slug.clone());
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
# thinking_level = "high"              # Reasoning effort: off | low | medium | high (omitted when unset)
# scorer_thinking_level = "low"        # Optional Stage 2 Skeptic override (defaults to thinking_level)
# base_url = "http://localhost:11434/v1" # Override for Ollama, LM Studio, llama.cpp, vLLM, etc.
# api_key_env = "GEMINI_API_KEY"       # Optional for local providers
max_tool_turns = 6
# supports_tools = true                # Auto-disabled if catalog reports no tool calling; uncomment to force
timeout_secs = 120
max_context_chars = 120000
resolve_latest = false                 # Set true to dynamically pick the newest model from models.dev

[github]
# repo = "owner/name"                  # Auto-detected from git remote 'origin' if omitted
token_env = "GITHUB_TOKEN"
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
}
