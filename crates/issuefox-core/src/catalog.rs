use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use reqwest::header::HeaderValue;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, warn};

use crate::config::{
    DEFAULT_CATALOG_URL, ProviderConfig, ProviderKind, WireProtocol, user_cache_dir,
};
use crate::git::truncate_str;
use crate::llm::TokenUsage;

const CACHE_TTL_SECS: u64 = 24 * 60 * 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CatalogSource {
    Curated,
    ModelsDev,
    ModelsDevCache,
    ProviderLive,
}

/// Per-million-token pricing in USD (matching `models.dev/api.json` `cost` fields).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ModelPricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_per_million: Option<f64>,
}

impl ModelPricing {
    pub const fn new(
        input_per_million: f64,
        output_per_million: f64,
        cache_read_per_million: Option<f64>,
    ) -> Self {
        Self {
            input_per_million,
            output_per_million,
            cache_read_per_million,
        }
    }

    pub fn estimate_cost(&self, usage: TokenUsage) -> f64 {
        let cached_input = usage.cached_input_tokens.min(usage.input_tokens);
        let uncached_input = usage.input_tokens.saturating_sub(cached_input);
        let cache_rate = self
            .cache_read_per_million
            .unwrap_or(self.input_per_million);
        (uncached_input as f64 * self.input_per_million
            + cached_input as f64 * cache_rate
            + usage.output_tokens as f64 * self.output_per_million)
            / 1_000_000.0
    }
}

const GEMINI_4_NEON_PRICING: ModelPricing = ModelPricing::new(3.0, 15.0, Some(0.15));
const GEMINI_4_CARBON_PRICING: ModelPricing = ModelPricing::new(4.0, 20.0, Some(0.20));
const GEMINI_4_HYDROGEN_PRICING: ModelPricing = ModelPricing::new(1.5, 7.5, Some(0.075));
const GEMINI_3_8_FLASH_PRICING: ModelPricing = ModelPricing::new(1.5, 7.5, Some(0.075));

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub provider: String,
    pub context_window: Option<u64>,
    pub max_output: Option<u64>,
    pub tool_call: Option<bool>,
    pub reasoning: Option<bool>,
    pub release_date: Option<String>,
    pub recommended_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<ModelPricing>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogListing {
    pub source: CatalogSource,
    pub provider: ProviderKind,
    pub models: Vec<ModelInfo>,
}

/// Curated baseline models (verified Dec 2026) used as instant offline defaults and fallback.
pub fn curated_models(kind: ProviderKind) -> Vec<ModelInfo> {
    match kind {
        ProviderKind::Antigravity => vec![
            ModelInfo {
                id: "gemini-4-neon".into(),
                name: "Gemini 4 Neon (Antigravity Flagship)".into(),
                provider: "antigravity".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scout (default)".into()),
                pricing: Some(GEMINI_4_NEON_PRICING),
            },
            ModelInfo {
                id: "gemini-4-carbon".into(),
                name: "Gemini 4 Carbon (Antigravity Frontier Coding)".into(),
                provider: "antigravity".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scout".into()),
                pricing: Some(GEMINI_4_CARBON_PRICING),
            },
            ModelInfo {
                id: "gemini-4-hydrogen".into(),
                name: "Gemini 4 Hydrogen (Antigravity Balanced)".into(),
                provider: "antigravity".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scorer (default)".into()),
                pricing: Some(GEMINI_4_HYDROGEN_PRICING),
            },
            ModelInfo {
                id: "gemini-pro-orchestrator".into(),
                name: "Gemini Pro Orchestrator (Multi-model Router)".into(),
                provider: "antigravity".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scout".into()),
                pricing: None,
            },
        ],
        ProviderKind::Gemini => vec![
            ModelInfo {
                id: "gemini-4-hydrogen".into(),
                name: "Gemini 4 Hydrogen".into(),
                provider: "gemini".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scout (default)".into()),
                pricing: Some(GEMINI_4_HYDROGEN_PRICING),
            },
            ModelInfo {
                id: "gemini-4-neon".into(),
                name: "Gemini 4 Neon".into(),
                provider: "gemini".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("deep scout".into()),
                pricing: Some(GEMINI_4_NEON_PRICING),
            },
            ModelInfo {
                id: "gemini-4-carbon".into(),
                name: "Gemini 4 Carbon".into(),
                provider: "gemini".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("deep scout".into()),
                pricing: Some(GEMINI_4_CARBON_PRICING),
            },
            ModelInfo {
                id: "gemini-3.8-flash".into(),
                name: "Gemini 3.8 Flash".into(),
                provider: "gemini".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(false),
                release_date: Some("2026-09".into()),
                recommended_role: Some("scorer (default)".into()),
                pricing: Some(GEMINI_3_8_FLASH_PRICING),
            },
        ],
        ProviderKind::Anthropic => vec![
            ModelInfo {
                id: "claude-sonnet-5-6".into(),
                name: "Claude Sonnet 5.6".into(),
                provider: "anthropic".into(),
                context_window: Some(200_000),
                max_output: Some(64_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-10".into()),
                recommended_role: Some("scout (default)".into()),
                pricing: None,
            },
            ModelInfo {
                id: "claude-opus-5-6".into(),
                name: "Claude Opus 5.6".into(),
                provider: "anthropic".into(),
                context_window: Some(200_000),
                max_output: Some(64_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-10".into()),
                recommended_role: Some("deep scout".into()),
                pricing: None,
            },
            ModelInfo {
                id: "claude-fable-5-2".into(),
                name: "Claude Fable 5.2".into(),
                provider: "anthropic".into(),
                context_window: Some(200_000),
                max_output: Some(64_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-09".into()),
                recommended_role: Some("deep scout".into()),
                pricing: None,
            },
            ModelInfo {
                id: "claude-haiku-5-5".into(),
                name: "Claude Haiku 5.5".into(),
                provider: "anthropic".into(),
                context_window: Some(200_000),
                max_output: Some(32_000),
                tool_call: Some(true),
                reasoning: Some(false),
                release_date: Some("2026-09".into()),
                recommended_role: Some("scorer (default)".into()),
                pricing: None,
            },
        ],
        ProviderKind::Openai => vec![
            ModelInfo {
                id: "gpt-6.2-sol".into(),
                name: "GPT-6.2 Sol (Everyday Coding Workhorse)".into(),
                provider: "openai".into(),
                context_window: Some(1_050_000),
                max_output: Some(128_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scout & scorer (default)".into()),
                pricing: None,
            },
            ModelInfo {
                id: "gpt-6.3-astra".into(),
                name: "GPT-6.3 Astra (Frontier Coding)".into(),
                provider: "openai".into(),
                context_window: Some(1_050_000),
                max_output: Some(128_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-12".into()),
                recommended_role: Some("deep scout".into()),
                pricing: None,
            },
        ],
        ProviderKind::Openrouter => vec![
            ModelInfo {
                id: "anthropic/claude-sonnet-5-6".into(),
                name: "Claude Sonnet 5.6 (via OpenRouter)".into(),
                provider: "openrouter".into(),
                context_window: Some(200_000),
                max_output: Some(64_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-10".into()),
                recommended_role: Some("scout (default)".into()),
                pricing: None,
            },
            ModelInfo {
                id: "google/gemini-4-neon".into(),
                name: "Gemini 4 Neon (via OpenRouter)".into(),
                provider: "openrouter".into(),
                context_window: Some(1_048_576),
                max_output: Some(65_536),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("deep scout".into()),
                pricing: Some(GEMINI_4_NEON_PRICING),
            },
            ModelInfo {
                id: "openai/gpt-6.2-sol".into(),
                name: "GPT-6.2 Sol (via OpenRouter)".into(),
                provider: "openrouter".into(),
                context_window: Some(1_050_000),
                max_output: Some(128_000),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026-11".into()),
                recommended_role: Some("scout".into()),
                pricing: None,
            },
            ModelInfo {
                id: "anthropic/claude-haiku-5-5".into(),
                name: "Claude Haiku 5.5 (via OpenRouter)".into(),
                provider: "openrouter".into(),
                context_window: Some(200_000),
                max_output: Some(32_000),
                tool_call: Some(true),
                reasoning: Some(false),
                release_date: Some("2026-09".into()),
                recommended_role: Some("scorer (default)".into()),
                pricing: None,
            },
        ],
        ProviderKind::Ollama => vec![
            ModelInfo {
                id: "qwen2.5-coder:14b".into(),
                name: "Qwen 2.5 Coder 14B (Local)".into(),
                provider: "ollama".into(),
                context_window: Some(32_768),
                max_output: Some(8_192),
                tool_call: Some(true),
                reasoning: Some(false),
                release_date: None,
                recommended_role: Some("default local".into()),
                pricing: None,
            },
            ModelInfo {
                id: "gemma4:26b".into(),
                name: "Gemma 4 26B (Local)".into(),
                provider: "ollama".into(),
                context_window: Some(128_000),
                max_output: Some(8_192),
                tool_call: Some(true),
                reasoning: Some(true),
                release_date: Some("2026".into()),
                recommended_role: Some("local reasoning".into()),
                pricing: None,
            },
        ],
        ProviderKind::Lmstudio | ProviderKind::OpenaiCompat => vec![ModelInfo {
            id: "local-model".into(),
            name: "Active model loaded in local OpenAI-compatible server".into(),
            provider: kind.as_str().into(),
            context_window: None,
            max_output: None,
            tool_call: None,
            reasoning: None,
            release_date: None,
            recommended_role: Some("run `issuefox models --live` to inspect loaded models".into()),
            pricing: None,
        }],
    }
}

/// Fetches models dynamically from `models.dev/api.json` (with 24h disk cache) or falls back to curated models.
pub async fn list_models_from_catalog(
    kind: ProviderKind,
    catalog_url: &str,
    cache_dir: Option<&Path>,
    force_refresh: bool,
) -> CatalogListing {
    let Some(provider_key) = kind.models_dev_provider_id() else {
        return CatalogListing {
            source: CatalogSource::Curated,
            provider: kind,
            models: curated_models(kind),
        };
    };

    let cache_file = resolve_cache_file(catalog_url, cache_dir);

    // 1. Try fresh cache unless force_refresh
    if !force_refresh
        && let Some(ref path) = cache_file
        && is_cache_fresh(path, Duration::from_secs(CACHE_TTL_SECS))
        && let Ok(raw) = std::fs::read_to_string(path)
        && let Ok(parsed) = parse_models_dev_json(&raw, kind, provider_key)
        && !parsed.is_empty()
    {
        return CatalogListing {
            source: CatalogSource::ModelsDevCache,
            provider: kind,
            models: parsed,
        };
    }

    // 2. Fetch live models.dev/api.json
    match fetch_raw_catalog(catalog_url).await {
        Ok(raw) => {
            if let Some(ref path) = cache_file {
                save_cache(path, &raw);
            }
            match parse_models_dev_json(&raw, kind, provider_key) {
                Ok(parsed) if !parsed.is_empty() => {
                    return CatalogListing {
                        source: CatalogSource::ModelsDev,
                        provider: kind,
                        models: parsed,
                    };
                }
                Ok(_) => {
                    debug!(
                        provider = provider_key,
                        "No matching models in catalog; using curated list"
                    );
                }
                Err(err) => {
                    warn!("Failed to parse catalog JSON ({err}); falling back to curated models");
                }
            }
        }
        Err(err) => {
            debug!(
                "Dynamic catalog fetch unavailable ({err}); checking stale cache or curated list"
            );
            // 3. Fall back to stale cache if present
            if let Some(ref path) = cache_file
                && let Ok(raw) = std::fs::read_to_string(path)
                && let Ok(parsed) = parse_models_dev_json(&raw, kind, provider_key)
                && !parsed.is_empty()
            {
                return CatalogListing {
                    source: CatalogSource::ModelsDevCache,
                    provider: kind,
                    models: parsed,
                };
            }
        }
    }

    CatalogListing {
        source: CatalogSource::Curated,
        provider: kind,
        models: curated_models(kind),
    }
}

/// Queries the provider's own live `/models` endpoint (great for Ollama, LM Studio, or verifying API-key access).
pub async fn list_models_live(cfg: &ProviderConfig) -> Result<CatalogListing> {
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(15))
        .build()?;
    let base = cfg.resolved_base_url();
    let base = base.trim_end_matches('/');
    let api_key = cfg.resolve_api_key().ok().flatten();

    let models = match cfg.kind.wire_protocol() {
        WireProtocol::OpenAiCompat => {
            let url = format!("{base}/models");
            let mut req = client.get(&url);
            if let Some(key) = api_key {
                req = req.bearer_auth(key.trim());
            }
            let resp = req
                .send()
                .await
                .with_context(|| format!("Failed to query live models at {url}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                anyhow::bail!("{}", format_live_models_http_error(&url, status, &body));
            }
            let body: Value = resp.json().await?;
            parse_openai_models_list(&body, cfg.kind)
        }
        WireProtocol::Anthropic => {
            let url = format!("{base}/v1/models");
            let key_env = cfg.resolved_api_key_env();
            let key =
                api_key.ok_or_else(|| anyhow::anyhow!("{key_env} is required to query {url}"))?;
            let mut key_header =
                HeaderValue::from_str(key.trim()).context("Invalid Anthropic API key")?;
            key_header.set_sensitive(true);
            let resp = client
                .get(&url)
                .header("x-api-key", key_header)
                .header("anthropic-version", "2023-06-01")
                .send()
                .await
                .with_context(|| format!("Failed to query live models at {url}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                anyhow::bail!("{}", format_live_models_http_error(&url, status, &body));
            }
            let body: Value = resp.json().await?;
            parse_openai_models_list(&body, cfg.kind)
        }
        WireProtocol::Gemini => {
            let key_env = cfg.resolved_api_key_env();
            let key = api_key.ok_or_else(|| {
                anyhow::anyhow!("{key_env} is required to query live Gemini/Antigravity models")
            })?;
            let url = format!("{base}/v1beta/models");
            let mut key_header =
                HeaderValue::from_str(key.trim()).context("Invalid Gemini API key")?;
            key_header.set_sensitive(true);
            let resp = client
                .get(&url)
                .header("x-goog-api-key", key_header)
                .send()
                .await
                .with_context(|| format!("Failed to query live Gemini models at {url}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                anyhow::bail!("{}", format_live_models_http_error(&url, status, &body));
            }
            let body: Value = resp.json().await?;
            parse_gemini_models_list(&body, cfg.kind)
        }
    };

    Ok(CatalogListing {
        source: CatalogSource::ProviderLive,
        provider: cfg.kind,
        models,
    })
}

fn format_live_models_http_error(url: &str, status: StatusCode, body: &str) -> String {
    let detail = extract_api_error_detail(body);
    if detail.is_empty() {
        format!("GET {url} returned {status}")
    } else {
        format!("GET {url} returned {status}: {detail}")
    }
}

fn extract_api_error_detail(body: &str) -> String {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(json) = serde_json::from_str::<Value>(trimmed)
        && let Some(err) = json.get("error")
    {
        let code_or_status = err
            .get("status")
            .or_else(|| err.get("type"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match (code_or_status, message) {
            (Some(status), Some(msg)) => return truncate_str(&format!("{status}: {msg}"), 400),
            (None, Some(msg)) => return truncate_str(msg, 400),
            (Some(status), None) => return truncate_str(status, 400),
            (None, None) => {}
        }
    }
    let collapsed = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_str(&collapsed, 400)
}

/// Resolves `(scout_model, scorer_model)` — dynamically from `models.dev` or live local server if requested.
pub async fn resolve_runtime_models(cfg: &ProviderConfig) -> (String, String) {
    if !cfg.wants_dynamic_latest() {
        return (cfg.resolved_model(), cfg.resolved_scorer_model());
    }

    // For local servers, try live /v1/models first to pick the loaded model.
    if cfg.kind.is_local() {
        if let Ok(live) = list_models_live(cfg).await
            && let Some(first) = live.models.first()
        {
            return (first.id.clone(), first.id.clone());
        }
        return (cfg.resolved_model(), cfg.resolved_scorer_model());
    }

    let listing = list_models_from_catalog(
        cfg.kind,
        &cfg.catalog_url,
        cfg.catalog_cache_dir.as_deref(),
        false,
    )
    .await;
    let scout =
        pick_best_dynamic_model(cfg.kind, &listing.models).unwrap_or_else(|| cfg.resolved_model());

    let scorer = if let Some(ref explicit_scorer) = cfg.scorer_model
        && !explicit_scorer.eq_ignore_ascii_case("latest")
    {
        explicit_scorer.clone()
    } else {
        cfg.resolved_scorer_model()
    };

    (scout, scorer)
}

/// Resolves `(scout_model, scorer_model, catalog_models)` so callers can also look up
/// per-token pricing from the resolved catalog without fetching twice.
pub async fn resolve_runtime_models_with_catalog(
    cfg: &ProviderConfig,
) -> (String, String, Vec<ModelInfo>) {
    if cfg.kind.is_local() {
        if cfg.wants_dynamic_latest()
            && let Ok(live) = list_models_live(cfg).await
            && let Some(first) = live.models.first()
        {
            return (first.id.clone(), first.id.clone(), live.models);
        }
        return (
            cfg.resolved_model(),
            cfg.resolved_scorer_model(),
            curated_models(cfg.kind),
        );
    }

    let listing = list_models_from_catalog(
        cfg.kind,
        &cfg.catalog_url,
        cfg.catalog_cache_dir.as_deref(),
        false,
    )
    .await;

    if !cfg.wants_dynamic_latest() {
        return (
            cfg.resolved_model(),
            cfg.resolved_scorer_model(),
            listing.models,
        );
    }

    let scout =
        pick_best_dynamic_model(cfg.kind, &listing.models).unwrap_or_else(|| cfg.resolved_model());

    let scorer = if let Some(ref explicit_scorer) = cfg.scorer_model
        && !explicit_scorer.eq_ignore_ascii_case("latest")
    {
        explicit_scorer.clone()
    } else {
        cfg.resolved_scorer_model()
    };

    (scout, scorer, listing.models)
}

pub struct CachedCatalog {
    pub models: Vec<ModelInfo>,
    pub fresh: bool,
}

fn strip_models_prefix(id: &str) -> &str {
    if id.len() >= 7 && id[..7].eq_ignore_ascii_case("models/") {
        &id[7..]
    } else {
        id
    }
}

fn strip_provider_prefix(id: &str) -> Option<&str> {
    let stripped = strip_models_prefix(id);
    stripped.split_once('/').map(|(_, bare)| bare)
}

fn normalize_catalog_model_id(kind: ProviderKind, provider_key: &str, raw_id: &str) -> String {
    let stripped = strip_models_prefix(raw_id);
    if matches!(kind, ProviderKind::Antigravity | ProviderKind::Gemini) {
        let prefix = format!("{provider_key}/");
        if stripped.len() >= prefix.len() && stripped[..prefix.len()].eq_ignore_ascii_case(&prefix)
        {
            return stripped[prefix.len()..].to_string();
        }
    }
    stripped.to_string()
}

pub fn find_model_info<'a>(models: &'a [ModelInfo], model_id: &str) -> Option<&'a ModelInfo> {
    if let Some(exact) = models.iter().find(|m| m.id == model_id) {
        return Some(exact);
    }
    if let Some(ci) = models.iter().find(|m| m.id.eq_ignore_ascii_case(model_id)) {
        return Some(ci);
    }

    let target = strip_models_prefix(model_id);
    if let Some(found) = models
        .iter()
        .find(|m| strip_models_prefix(&m.id).eq_ignore_ascii_case(target))
    {
        return Some(found);
    }

    // Match provider-prefixed IDs (e.g. "google/gemini-4-neon" <-> "gemini-4-neon") without
    // cross-matching two different explicit provider prefixes (e.g. "openai/x" vs "anthropic/x").
    let target_bare = strip_provider_prefix(target);
    models.iter().find(|m| {
        let candidate = strip_models_prefix(&m.id);
        let candidate_bare = strip_provider_prefix(candidate);
        match (target_bare, candidate_bare) {
            (None, Some(cb)) => cb.eq_ignore_ascii_case(target),
            (Some(tb), None) => candidate.eq_ignore_ascii_case(tb),
            _ => false,
        }
    })
}

/// Loads parsed `models.dev.json` entries from the local disk cache (fresh or stale) without
/// performing any network I/O. Returns `None` if this provider does not use `models.dev` or no
/// valid non-empty cache file exists.
pub fn load_cached_catalog(
    kind: ProviderKind,
    catalog_url: &str,
    cache_dir: Option<&Path>,
) -> Option<CachedCatalog> {
    let provider_key = kind.models_dev_provider_id()?;
    let cache_file = resolve_cache_file(catalog_url, cache_dir)?;
    let fresh = is_cache_fresh(&cache_file, Duration::from_secs(CACHE_TTL_SECS));
    let raw = std::fs::read_to_string(&cache_file).ok()?;
    let models = parse_models_dev_json(&raw, kind, provider_key).ok()?;
    if models.is_empty() {
        return None;
    }
    Some(CachedCatalog { models, fresh })
}

/// Offline-safe lookup of model metadata from the local `models.dev.json` cache (fresh or stale)
/// with fallback to curated baseline entries. Never performs network I/O.
pub fn lookup_cached_model_info(
    kind: ProviderKind,
    catalog_url: &str,
    cache_dir: Option<&Path>,
    model_id: &str,
) -> Option<ModelInfo> {
    if let Some(cached) = load_cached_catalog(kind, catalog_url, cache_dir)
        && let Some(found) = find_model_info(&cached.models, model_id)
    {
        return Some(found.clone());
    }

    let curated = curated_models(kind);
    find_model_info(&curated, model_id).cloned()
}

pub fn find_model_pricing(models: &[ModelInfo], model_id: &str) -> Option<ModelPricing> {
    find_model_info(models, model_id).and_then(|m| m.pricing)
}

/// Looks up pricing from `models` first, falling back to curated baseline pricing for `kind`
/// whenever the catalog is empty, offline/cache-cold, or omits pricing for `model_id`.
pub fn find_model_pricing_with_fallback(
    models: &[ModelInfo],
    kind: ProviderKind,
    model_id: &str,
) -> Option<ModelPricing> {
    find_model_pricing(models, model_id).or_else(|| {
        let curated = curated_models(kind);
        find_model_pricing(&curated, model_id)
    })
}

/// Estimates total USD cost across Scout and Skeptic stages using per-model catalog pricing.
/// Returns `None` if no tokens were reported or pricing is missing for a stage with non-zero usage.
pub fn estimate_run_cost(
    models: &[ModelInfo],
    scout_model: &str,
    scout_usage: TokenUsage,
    scorer_model: &str,
    skeptic_usage: TokenUsage,
) -> Option<f64> {
    if scout_usage.is_empty() && skeptic_usage.is_empty() {
        return None;
    }

    let mut total = 0.0;
    if !scout_usage.is_empty() {
        let pricing = find_model_pricing(models, scout_model)?;
        total += pricing.estimate_cost(scout_usage);
    }
    if !skeptic_usage.is_empty() {
        let pricing = find_model_pricing(models, scorer_model)?;
        total += pricing.estimate_cost(skeptic_usage);
    }

    Some(total)
}

/// Estimates total USD cost across Scout and Skeptic stages, falling back to curated
/// baseline pricing for `kind` whenever `models` lacks an entry or `cost` block for a model.
pub fn estimate_run_cost_with_fallback(
    models: &[ModelInfo],
    kind: ProviderKind,
    scout_model: &str,
    scout_usage: TokenUsage,
    scorer_model: &str,
    skeptic_usage: TokenUsage,
) -> Option<f64> {
    if scout_usage.is_empty() && skeptic_usage.is_empty() {
        return None;
    }

    let mut total = 0.0;
    if !scout_usage.is_empty() {
        let pricing = find_model_pricing_with_fallback(models, kind, scout_model)?;
        total += pricing.estimate_cost(scout_usage);
    }
    if !skeptic_usage.is_empty() {
        let pricing = find_model_pricing_with_fallback(models, kind, scorer_model)?;
        total += pricing.estimate_cost(skeptic_usage);
    }

    Some(total)
}

pub fn pick_best_dynamic_model(kind: ProviderKind, models: &[ModelInfo]) -> Option<String> {
    let mut candidates: Vec<&ModelInfo> = models
        .iter()
        .filter(|m| {
            let lower = m.id.to_ascii_lowercase();
            // Exclude non-chat models (embeddings, image/audio/tts/live-only)
            !lower.contains("embed")
                && !lower.contains("whisper")
                && !lower.contains("tts")
                && !lower.contains("dall-e")
                && !lower.contains("imagen")
                && !lower.contains("moderation")
                && !lower.contains("nano-banana")
                && m.tool_call.unwrap_or(true)
        })
        .collect();

    if kind == ProviderKind::Antigravity {
        // Prefer Gemini 4 Neon/Carbon/Hydrogen models when using the Antigravity preset
        let agy: Vec<&ModelInfo> = candidates
            .iter()
            .copied()
            .filter(|m| {
                let id = m.id.to_ascii_lowercase();
                id.contains("neon") || id.contains("carbon") || id.contains("hydrogen")
            })
            .collect();
        if !agy.is_empty() {
            candidates = agy;
        }
    }

    candidates.sort_by(|a, b| {
        b.release_date
            .as_deref()
            .unwrap_or("")
            .cmp(a.release_date.as_deref().unwrap_or(""))
            .then_with(|| {
                b.reasoning
                    .unwrap_or(false)
                    .cmp(&a.reasoning.unwrap_or(false))
            })
            .then_with(|| {
                b.context_window
                    .unwrap_or(0)
                    .cmp(&a.context_window.unwrap_or(0))
            })
    });

    candidates.first().map(|m| m.id.clone())
}

async fn fetch_raw_catalog(url: &str) -> Result<String> {
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(8))
        .build()?;
    let resp = client.get(url).send().await?;
    if !resp.status().is_success() {
        anyhow::bail!("Catalog endpoint {} returned {}", url, resp.status());
    }
    Ok(resp.text().await?)
}

pub fn parse_models_dev_json(
    raw: &str,
    kind: ProviderKind,
    provider_key: &str,
) -> Result<Vec<ModelInfo>> {
    let root: HashMap<String, Value> = serde_json::from_str(raw)?;
    let Some(provider_obj) = root.get(provider_key) else {
        return Ok(Vec::new());
    };
    let Some(models_map) = provider_obj.get("models").and_then(Value::as_object) else {
        return Ok(Vec::new());
    };

    let mut out = Vec::new();
    for (id_key, val) in models_map {
        let raw_id = val.get("id").and_then(Value::as_str).unwrap_or(id_key);
        let id = normalize_catalog_model_id(kind, provider_key, raw_id);
        let name = val
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or(&id)
            .to_string();
        let context_window = val.pointer("/limit/context").and_then(Value::as_u64);
        let max_output = val.pointer("/limit/output").and_then(Value::as_u64);
        let tool_call = val.get("tool_call").and_then(Value::as_bool).or_else(|| {
            val.pointer("/capabilities/tools/supported")
                .and_then(Value::as_bool)
        });
        let reasoning = val.get("reasoning").and_then(Value::as_bool).or_else(|| {
            val.pointer("/capabilities/reasoning/supported")
                .and_then(Value::as_bool)
        });
        let release_date = val
            .get("release_date")
            .and_then(Value::as_str)
            .map(String::from);
        let pricing = parse_model_pricing(val);

        out.push(ModelInfo {
            id,
            name,
            provider: kind.as_str().to_string(),
            context_window,
            max_output,
            tool_call,
            reasoning,
            release_date,
            recommended_role: None,
            pricing,
        });
    }

    // For Antigravity preset, prioritize Gemini 4 / Antigravity models at the top
    out.sort_by(|a, b| {
        let a_prio = antigravity_rank(kind, &a.id);
        let b_prio = antigravity_rank(kind, &b.id);
        a_prio
            .cmp(&b_prio)
            .then_with(|| {
                b.release_date
                    .as_deref()
                    .unwrap_or("")
                    .cmp(a.release_date.as_deref().unwrap_or(""))
            })
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(out)
}

fn parse_model_pricing(val: &Value) -> Option<ModelPricing> {
    let input = val.pointer("/cost/input").and_then(Value::as_f64)?;
    let output = val.pointer("/cost/output").and_then(Value::as_f64)?;
    if !input.is_finite() || !output.is_finite() || input < 0.0 || output < 0.0 {
        return None;
    }
    let cache_read = val
        .pointer("/cost/cache_read")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    Some(ModelPricing {
        input_per_million: input,
        output_per_million: output,
        cache_read_per_million: cache_read,
    })
}

fn antigravity_rank(kind: ProviderKind, id: &str) -> u8 {
    if kind != ProviderKind::Antigravity {
        return 1;
    }
    let lower = id.to_ascii_lowercase();
    if lower.contains("neon")
        || lower.contains("carbon")
        || lower.contains("hydrogen")
        || lower.contains("orchestrator")
    {
        0
    } else {
        1
    }
}

fn parse_openai_models_list(body: &Value, kind: ProviderKind) -> Vec<ModelInfo> {
    let mut out = Vec::new();
    if let Some(arr) = body.get("data").and_then(Value::as_array) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                let name = item
                    .get("display_name")
                    .or_else(|| item.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or(id)
                    .to_string();
                let context_window = item.get("context_length").and_then(Value::as_u64);
                out.push(ModelInfo {
                    id: id.to_string(),
                    name,
                    provider: kind.as_str().to_string(),
                    context_window,
                    max_output: None,
                    tool_call: None,
                    reasoning: None,
                    release_date: None,
                    recommended_role: None,
                    pricing: None,
                });
            }
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

fn parse_gemini_models_list(body: &Value, kind: ProviderKind) -> Vec<ModelInfo> {
    let mut out = Vec::new();
    if let Some(arr) = body.get("models").and_then(Value::as_array) {
        for item in arr {
            let Some(raw_name) = item.get("name").and_then(Value::as_str) else {
                continue;
            };
            let id = raw_name.strip_prefix("models/").unwrap_or(raw_name);
            let display_name = item
                .get("displayName")
                .and_then(Value::as_str)
                .unwrap_or(id)
                .to_string();
            let context_window = item.get("inputTokenLimit").and_then(Value::as_u64);
            let max_output = item.get("outputTokenLimit").and_then(Value::as_u64);
            out.push(ModelInfo {
                id: id.to_string(),
                name: display_name,
                provider: kind.as_str().to_string(),
                context_window,
                max_output,
                tool_call: Some(true),
                reasoning: None,
                release_date: None,
                recommended_role: None,
                pricing: None,
            });
        }
    }
    out.sort_by(|a, b| {
        antigravity_rank(kind, &a.id)
            .cmp(&antigravity_rank(kind, &b.id))
            .then_with(|| a.id.cmp(&b.id))
    });
    out
}

fn resolve_cache_file(catalog_url: &str, cache_dir: Option<&Path>) -> Option<PathBuf> {
    let default_cache = if catalog_url == DEFAULT_CATALOG_URL {
        user_cache_dir()
    } else {
        None
    };
    cache_dir
        .map(|d| d.join("models.dev.json"))
        .or_else(|| default_cache.map(|d| d.join("models.dev.json")))
}

fn is_cache_fresh(path: &Path, ttl: Duration) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(modified)
        .map(|age| age < ttl)
        .unwrap_or(false)
}

fn save_cache(path: &PathBuf, content: &str) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, content);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn fetches_and_caches_models_dev_catalog_and_picks_latest() {
        let server = MockServer::start().await;
        let cache_dir = tempdir().unwrap();

        Mock::given(method("GET"))
            .and(path("/api.json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "google": {
                    "id": "google",
                    "name": "Google",
                    "models": {
                        "gemini-4-neon": {
                            "id": "gemini-4-neon",
                            "name": "Gemini 4 Neon",
                            "tool_call": true,
                            "reasoning": true,
                            "release_date": "2026-11-15",
                            "limit": { "context": 1048576, "output": 65536 }
                        },
                        "gemini-embedding-2": {
                            "id": "gemini-embedding-2",
                            "name": "Gemini Embedding 2",
                            "tool_call": false,
                            "release_date": "2026-12-01",
                            "limit": { "context": 8192, "output": 0 }
                        }
                    }
                },
                "anthropic": {
                    "id": "anthropic",
                    "name": "Anthropic",
                    "models": {
                        "claude-sonnet-5-6": {
                            "id": "claude-sonnet-5-6",
                            "name": "Claude Sonnet 5.6",
                            "capabilities": {
                                "tools": { "supported": true },
                                "reasoning": { "supported": true }
                            },
                            "cost": { "input": 3.0, "output": 15.0 },
                            "release_date": "2026-10-20",
                            "limit": { "context": 200000, "output": 64000 }
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let url = format!("{}/api.json", server.uri());

        // First call hits HTTP and populates cache
        let first = list_models_from_catalog(
            ProviderKind::Antigravity,
            &url,
            Some(cache_dir.path()),
            false,
        )
        .await;
        assert_eq!(first.source, CatalogSource::ModelsDev);
        assert_eq!(
            pick_best_dynamic_model(ProviderKind::Antigravity, &first.models).as_deref(),
            Some("gemini-4-neon")
        );

        // Second call serves from local cache (wiremock expect(1) verifies zero extra HTTP calls)
        let second =
            list_models_from_catalog(ProviderKind::Anthropic, &url, Some(cache_dir.path()), false)
                .await;
        assert_eq!(second.source, CatalogSource::ModelsDevCache);
        assert_eq!(second.models[0].id, "claude-sonnet-5-6");
        assert_eq!(second.models[0].tool_call, Some(true));
        assert_eq!(
            second.models[0].pricing,
            Some(ModelPricing {
                input_per_million: 3.0,
                output_per_million: 15.0,
                cache_read_per_million: None,
            })
        );
    }

    #[test]
    fn parses_pricing_and_estimates_multi_model_run_cost() {
        let raw = json!({
            "anthropic": {
                "models": {
                    "claude-sonnet-5-6": {
                        "id": "claude-sonnet-5-6",
                        "name": "Claude Sonnet 5.6",
                        "cost": { "input": 3.0, "output": 15.0, "cache_read": 0.3 }
                    },
                    "claude-haiku-5-5": {
                        "id": "claude-haiku-5-5",
                        "name": "Claude Haiku 5.5",
                        "cost": { "input": 0.8, "output": 4.0 }
                    },
                    "unpriced-model": {
                        "id": "unpriced-model",
                        "name": "Unpriced"
                    }
                }
            }
        })
        .to_string();

        let models = parse_models_dev_json(&raw, ProviderKind::Anthropic, "anthropic").unwrap();
        let scout_usage = TokenUsage {
            input_tokens: 10_000,
            output_tokens: 2_000,
            thoughts_tokens: 500,
            cached_input_tokens: 0,
        };
        let skeptic_usage = TokenUsage {
            input_tokens: 5_000,
            output_tokens: 1_000,
            thoughts_tokens: 0,
            cached_input_tokens: 0,
        };

        // Scout: (10_000 * 3 + 2_000 * 15) / 1e6 = 0.06
        // Skeptic: (5_000 * 0.8 + 1_000 * 4) / 1e6 = 0.008
        let cost = estimate_run_cost(
            &models,
            "claude-sonnet-5-6",
            scout_usage,
            "claude-haiku-5-5",
            skeptic_usage,
        )
        .unwrap();
        assert!((cost - 0.068).abs() < 1e-9);

        // Cached input tokens apply cache_read pricing when available.
        let cached_scout_usage = TokenUsage {
            input_tokens: 10_000,
            output_tokens: 2_000,
            thoughts_tokens: 500,
            cached_input_tokens: 8_000,
        };
        // Uncached 2,000 * 3.0 + Cached 8,000 * 0.3 + Output 2,000 * 15.0 = 6,000 + 2,400 + 30,000 = 38,400 / 1e6 = 0.0384
        let cached_cost = estimate_run_cost(
            &models,
            "claude-sonnet-5-6",
            cached_scout_usage,
            "unpriced-model",
            TokenUsage::default(),
        )
        .unwrap();
        assert!((cached_cost - 0.0384).abs() < 1e-9);

        // Unused skeptic stage does not require scorer pricing
        let scout_only = estimate_run_cost(
            &models,
            "claude-sonnet-5-6",
            scout_usage,
            "unpriced-model",
            TokenUsage::default(),
        )
        .unwrap();
        assert!((scout_only - 0.06).abs() < 1e-9);

        // Missing pricing for a used stage returns None
        assert!(
            estimate_run_cost(
                &models,
                "unpriced-model",
                scout_usage,
                "claude-haiku-5-5",
                skeptic_usage,
            )
            .is_none()
        );

        // Zero total tokens returns None
        assert!(
            estimate_run_cost(
                &models,
                "claude-sonnet-5-6",
                TokenUsage::default(),
                "claude-haiku-5-5",
                TokenUsage::default(),
            )
            .is_none()
        );
    }

    #[test]
    fn curated_gemini_models_provide_offline_fallback_pricing() {
        for (kind, id, expected_in, expected_out) in [
            (ProviderKind::Antigravity, "gemini-4-neon", 3.0, 15.0),
            (ProviderKind::Antigravity, "gemini-4-carbon", 4.0, 20.0),
            (ProviderKind::Antigravity, "gemini-4-hydrogen", 1.5, 7.5),
            (ProviderKind::Gemini, "gemini-4-neon", 3.0, 15.0),
            (ProviderKind::Gemini, "gemini-4-carbon", 4.0, 20.0),
            (ProviderKind::Gemini, "gemini-4-hydrogen", 1.5, 7.5),
            (ProviderKind::Gemini, "gemini-3.8-flash", 1.5, 7.5),
        ] {
            let pricing = find_model_pricing_with_fallback(&[], kind, id)
                .unwrap_or_else(|| panic!("expected curated fallback pricing for {id}"));
            assert_eq!(pricing.input_per_million, expected_in);
            assert_eq!(pricing.output_per_million, expected_out);
            assert!(pricing.cache_read_per_million.is_some());
        }

        // Fallback cost estimation works offline (empty live catalog) using curated Gemini rates.
        let cost = estimate_run_cost_with_fallback(
            &[],
            ProviderKind::Antigravity,
            "gemini-4-neon",
            TokenUsage {
                input_tokens: 100_000,
                output_tokens: 10_000,
                thoughts_tokens: 8_000,
                cached_input_tokens: 50_000,
            },
            "gemini-4-hydrogen",
            TokenUsage {
                input_tokens: 10_000,
                output_tokens: 2_000,
                thoughts_tokens: 500,
                cached_input_tokens: 0,
            },
        )
        .unwrap();
        // Scout: (50k * 3.0 + 50k * 0.15 + 10k * 15.0) / 1e6 = 0.15 + 0.0075 + 0.15 = 0.3075
        // Skeptic: (10k * 1.5 + 2k * 7.5) / 1e6 = 0.015 + 0.015 = 0.0300
        assert!((cost - 0.3375).abs() < 1e-9, "unexpected cost: {cost}");
    }

    #[test]
    fn matches_provider_prefixed_model_ids_without_cross_matching_providers() {
        let prefixed_raw = json!({
            "google": {
                "models": {
                    "google/gemini-4-neon": {
                        "id": "google/gemini-4-neon",
                        "name": "Gemini 4 Neon",
                        "cost": { "input": 3.5, "output": 16.0, "cache_read": 0.2 }
                    }
                }
            }
        })
        .to_string();
        let parsed =
            parse_models_dev_json(&prefixed_raw, ProviderKind::Antigravity, "google").unwrap();
        assert_eq!(parsed[0].id, "gemini-4-neon");
        for query in [
            "gemini-4-neon",
            "google/gemini-4-neon",
            "models/gemini-4-neon",
        ] {
            assert_eq!(
                find_model_pricing(&parsed, query)
                    .unwrap()
                    .input_per_million,
                3.5
            );
        }

        let openrouter_models = curated_models(ProviderKind::Openrouter);
        assert!(find_model_info(&openrouter_models, "google/gemini-4-neon").is_some());
        assert!(find_model_info(&openrouter_models, "gemini-4-neon").is_some());
        assert!(find_model_info(&openrouter_models, "openai/gemini-4-neon").is_none());
    }

    #[tokio::test]
    async fn lists_live_local_ollama_models() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    { "id": "qwen2.5-coder:32b" },
                    { "id": "gemma4:26b" }
                ]
            })))
            .mount(&server)
            .await;

        let cfg = ProviderConfig {
            kind: ProviderKind::Ollama,
            base_url: Some(format!("{}/v1", server.uri())),
            ..ProviderConfig::default()
        };

        let live = list_models_live(&cfg).await.unwrap();
        assert_eq!(live.source, CatalogSource::ProviderLive);
        assert_eq!(live.models.len(), 2);
        assert_eq!(live.models[0].id, "gemma4:26b");
    }

    #[tokio::test]
    async fn lists_live_gemini_models_with_header_auth_and_includes_api_error_details() {
        use wiremock::matchers::header;

        let server = MockServer::start().await;
        let expected_key = env!("CARGO_PKG_NAME");

        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(header("x-goog-api-key", expected_key))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    {
                        "name": "models/gemini-4-neon",
                        "displayName": "Gemini 4 Neon",
                        "inputTokenLimit": 1048576,
                        "outputTokenLimit": 65536
                    }
                ]
            })))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        let cfg = ProviderConfig {
            kind: ProviderKind::Antigravity,
            base_url: Some(server.uri()),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            ..ProviderConfig::default()
        };

        let live = list_models_live(&cfg).await.unwrap();
        assert_eq!(live.source, CatalogSource::ProviderLive);
        assert_eq!(live.models.len(), 1);
        assert_eq!(live.models[0].id, "gemini-4-neon");

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert!(
            received[0].url.query().is_none(),
            "unexpected query string on Gemini live models URL: {:?}",
            received[0].url.query()
        );

        // Verify 4xx JSON error details are surfaced in the returned error.
        let err_server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(header("x-goog-api-key", expected_key))
            .respond_with(ResponseTemplate::new(403).set_body_json(json!({
                "error": {
                    "code": 403,
                    "message": "API key not valid. Please pass a valid API key.",
                    "status": "PERMISSION_DENIED"
                }
            })))
            .expect(1)
            .mount(&err_server)
            .await;

        let err_cfg = ProviderConfig {
            kind: ProviderKind::Gemini,
            base_url: Some(err_server.uri()),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            ..ProviderConfig::default()
        };
        let err = list_models_live(&err_cfg).await.unwrap_err().to_string();
        assert!(err.contains("403"), "{err}");
        assert!(err.contains("PERMISSION_DENIED"), "{err}");
        assert!(err.contains("API key not valid"), "{err}");
    }

    #[test]
    fn lookup_cached_model_info_is_offline_safe_and_falls_back_to_curated() {
        let cache_dir = tempdir().unwrap();
        let cache_file = cache_dir.path().join("models.dev.json");
        std::fs::write(
            &cache_file,
            json!({
                "openai": {
                    "id": "openai",
                    "name": "OpenAI",
                    "models": {
                        "o1-mini": {
                            "id": "o1-mini",
                            "name": "o1-mini",
                            "tool_call": false,
                            "limit": { "context": 8192, "output": 4096 }
                        }
                    }
                }
            })
            .to_string(),
        )
        .unwrap();

        // Uses local cache immediately without touching the unreachable URL
        let found = lookup_cached_model_info(
            ProviderKind::Openai,
            "http://127.0.0.1:1/unreachable.json",
            Some(cache_dir.path()),
            "O1-MINI",
        )
        .expect("should find model in cache");
        assert_eq!(found.id, "o1-mini");
        assert_eq!(found.tool_call, Some(false));
        assert_eq!(found.context_window, Some(8_192));

        // Falls back to curated baseline when model is not present in cached models.dev.json
        let curated = lookup_cached_model_info(
            ProviderKind::Openai,
            "http://127.0.0.1:1/unreachable.json",
            Some(cache_dir.path()),
            "gpt-6.2-sol",
        )
        .expect("should fall back to curated model");
        assert_eq!(curated.id, "gpt-6.2-sol");
        assert_eq!(curated.tool_call, Some(true));

        // Returns None cleanly when offline, cache is absent, and model is unknown
        let empty_dir = tempdir().unwrap();
        assert!(
            lookup_cached_model_info(
                ProviderKind::Openai,
                "http://127.0.0.1:1/unreachable.json",
                Some(empty_dir.path()),
                "nonexistent-model",
            )
            .is_none()
        );
    }
}
