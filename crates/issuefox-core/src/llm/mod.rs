pub mod anthropic;
pub mod gemini;
pub mod openai;

use std::ops::{Add, AddAssign};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::warn;

use crate::config::{ProviderConfig, ProviderKind, ThinkingLevel, WireProtocol};
use crate::retry::retry_delay;

pub(crate) const LLM_MAX_RETRIES: u32 = 3;
pub(crate) const LLM_BASE_BACKOFF: Duration = Duration::from_secs(1);
pub(crate) const LLM_MAX_BACKOFF: Duration = Duration::from_secs(10);
pub(crate) const LLM_MAX_RETRY_AFTER: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    /// Provider-opaque signature attached to a tool call (e.g., Gemini `thoughtSignature`)
    /// that must be echoed back verbatim on subsequent turns.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Provider-opaque thinking/reasoning blocks (e.g., Anthropic `thinking` /
    /// `redacted_thinking` blocks with signatures) to replay unmodified on assistant turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub thinking_blocks: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            tool_calls: Vec::new(),
            thinking_blocks: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_calls: Vec::new(),
            thinking_blocks: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_calls,
            thinking_blocks: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn with_thinking_blocks(mut self, thinking_blocks: Vec<Value>) -> Self {
        self.thinking_blocks = thinking_blocks;
        self
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            tool_calls: Vec::new(),
            thinking_blocks: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            tool_name: Some(tool_name.into()),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ToolChoice,
    pub temperature: f32,
    pub max_tokens: u32,
    pub json_mode: bool,
    pub thinking_level: Option<ThinkingLevel>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Subset of `output_tokens` spent on internal reasoning/thinking.
    #[serde(default)]
    pub thoughts_tokens: u64,
    /// Subset of `input_tokens` served from provider prompt/context cache.
    #[serde(default)]
    pub cached_input_tokens: u64,
}

impl TokenUsage {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    pub fn is_empty(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.thoughts_tokens == 0
            && self.cached_input_tokens == 0
    }
}

impl Add for TokenUsage {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            input_tokens: self.input_tokens.saturating_add(rhs.input_tokens),
            output_tokens: self.output_tokens.saturating_add(rhs.output_tokens),
            thoughts_tokens: self.thoughts_tokens.saturating_add(rhs.thoughts_tokens),
            cached_input_tokens: self
                .cached_input_tokens
                .saturating_add(rhs.cached_input_tokens),
        }
    }
}

impl AddAssign for TokenUsage {
    fn add_assign(&mut self, rhs: Self) {
        self.input_tokens = self.input_tokens.saturating_add(rhs.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(rhs.output_tokens);
        self.thoughts_tokens = self.thoughts_tokens.saturating_add(rhs.thoughts_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(rhs.cached_input_tokens);
    }
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub thinking_blocks: Vec<Value>,
    pub usage: Option<TokenUsage>,
    pub finish_reason: Option<String>,
}

pub(crate) async fn send_with_retry<F>(
    provider_name: &str,
    build_req: F,
) -> std::result::Result<reqwest::Response, reqwest::Error>
where
    F: Fn() -> reqwest::RequestBuilder,
{
    let mut attempt = 0u32;
    loop {
        let resp = build_req().send().await?;
        let status = resp.status();
        let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();

        if !retryable || attempt >= LLM_MAX_RETRIES {
            return Ok(resp);
        }

        let delay = retry_delay(
            resp.headers(),
            attempt,
            LLM_BASE_BACKOFF,
            LLM_MAX_BACKOFF,
            LLM_MAX_RETRY_AFTER,
        );
        drop(resp);
        attempt += 1;
        warn!(
            provider = provider_name,
            status = %status,
            attempt,
            max_retries = LLM_MAX_RETRIES,
            delay_ms = delay.as_millis() as u64,
            "Transient LLM HTTP error; retrying after backoff"
        );
        tokio::time::sleep(delay).await;
    }
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse>;
    fn name(&self) -> &'static str;
}

pub fn build_provider(cfg: &ProviderConfig) -> Result<Arc<dyn LlmProvider>> {
    let api_key = cfg.resolve_api_key()?;
    let base_url = cfg.resolved_base_url();

    match cfg.kind.wire_protocol() {
        WireProtocol::OpenAiCompat => {
            let is_openrouter = cfg.kind == ProviderKind::Openrouter;
            let provider = openai::OpenAiCompatProvider::new(
                cfg.kind.as_str(),
                base_url,
                api_key,
                cfg.timeout_secs,
                is_openrouter,
            )?;
            Ok(Arc::new(provider))
        }
        WireProtocol::Anthropic => {
            let key = api_key.ok_or_else(|| anyhow::anyhow!("Missing Anthropic API key"))?;
            let provider = anthropic::AnthropicProvider::new(base_url, key, cfg.timeout_secs)?;
            Ok(Arc::new(provider))
        }
        WireProtocol::Gemini => {
            let key = api_key.ok_or_else(|| anyhow::anyhow!("Missing Gemini API key"))?;
            let provider = gemini::GeminiProvider::new(base_url, key, cfg.timeout_secs)?;
            Ok(Arc::new(provider))
        }
    }
}

/// Extracts a JSON object or array from model output, stripping markdown code fences or stray prose.
pub fn extract_json_payload(raw: &str) -> &str {
    let trimmed = raw.trim();

    if let Some(start) = trimmed.find("```json") {
        let rest = &trimmed[start + 7..];
        if let Some(end) = rest.find("```") {
            return rest[..end].trim();
        }
    }
    if let Some(start) = trimmed.find("```") {
        let rest = &trimmed[start + 3..];
        if let Some(end) = rest.find("```") {
            let candidate = rest[..end].trim();
            if candidate.starts_with('{') || candidate.starts_with('[') {
                return candidate;
            }
        }
    }

    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && end >= start
    {
        return &trimmed[start..=end];
    }

    if let (Some(start), Some(end)) = (trimmed.find('['), trimmed.rfind(']'))
        && end >= start
    {
        return &trimmed[start..=end];
    }

    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_json_from_fenced_and_prose_responses() {
        let fenced = "Here you go:\n```json\n{\"candidates\": []}\n```\nHope that helps!";
        assert_eq!(extract_json_payload(fenced), "{\"candidates\": []}");

        let prose = "Sure! {\"ok\": true} done.";
        assert_eq!(extract_json_payload(prose), "{\"ok\": true}");
    }

    #[test]
    fn token_usage_aggregates_and_reports_totals() {
        let mut total = TokenUsage::default();
        assert!(total.is_empty());

        total += TokenUsage {
            input_tokens: 120,
            output_tokens: 30,
            thoughts_tokens: 18,
            cached_input_tokens: 50,
        };
        total += TokenUsage {
            input_tokens: 80,
            output_tokens: 20,
            thoughts_tokens: 12,
            cached_input_tokens: 40,
        };

        assert!(!total.is_empty());
        assert_eq!(total.input_tokens, 200);
        assert_eq!(total.output_tokens, 50);
        assert_eq!(total.thoughts_tokens, 30);
        assert_eq!(total.cached_input_tokens, 90);
        // thoughts_tokens is a subset of output_tokens and cached_input_tokens is a subset of
        // input_tokens, so total_tokens does not double-count them.
        assert_eq!(total.total_tokens(), 250);

        // Legacy JSON without thoughts/cached fields deserializes with 0 defaults.
        let legacy: TokenUsage =
            serde_json::from_str(r#"{"input_tokens": 10, "output_tokens": 5}"#).unwrap();
        assert_eq!(legacy.thoughts_tokens, 0);
        assert_eq!(legacy.cached_input_tokens, 0);
    }

    #[test]
    fn retry_delay_respects_retry_after_and_exponential_backoff() {
        use reqwest::header::{HeaderMap, RETRY_AFTER};

        let headers_with_retry_after = |value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(RETRY_AFTER, value.parse().unwrap());
            headers
        };
        let llm_retry_delay = |headers: &HeaderMap, attempt: u32| {
            retry_delay(
                headers,
                attempt,
                LLM_BASE_BACKOFF,
                LLM_MAX_BACKOFF,
                LLM_MAX_RETRY_AFTER,
            )
        };

        let empty = HeaderMap::new();
        assert_eq!(llm_retry_delay(&empty, 0), Duration::from_secs(1));
        assert_eq!(llm_retry_delay(&empty, 1), Duration::from_secs(2));
        assert_eq!(llm_retry_delay(&empty, 2), Duration::from_secs(4));
        assert_eq!(llm_retry_delay(&empty, 5), LLM_MAX_BACKOFF);
        assert_eq!(llm_retry_delay(&empty, u32::MAX), LLM_MAX_BACKOFF);

        assert_eq!(
            llm_retry_delay(&headers_with_retry_after("3"), 0),
            Duration::from_secs(3)
        );
        assert_eq!(
            llm_retry_delay(&headers_with_retry_after("30"), 0),
            Duration::from_secs(30)
        );
        assert_eq!(
            llm_retry_delay(&headers_with_retry_after("60"), 0),
            Duration::from_secs(60)
        );
        assert_eq!(
            llm_retry_delay(&headers_with_retry_after("120"), 0),
            LLM_MAX_RETRY_AFTER
        );
        assert_eq!(
            llm_retry_delay(&headers_with_retry_after("300"), 0),
            LLM_MAX_RETRY_AFTER
        );
        assert_eq!(
            llm_retry_delay(&headers_with_retry_after("not-a-number"), 1),
            Duration::from_secs(2)
        );
    }
}
