pub mod anthropic;
pub mod gemini;
pub mod openai;

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::{ProviderConfig, ProviderKind, WireProtocol};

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
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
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
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }

    pub fn assistant(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            tool_calls,
            tool_call_id: None,
            tool_name: None,
        }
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
            tool_call_id: Some(tool_call_id.into()),
            tool_name: Some(tool_name.into()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompletionRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub temperature: f32,
    pub max_tokens: u32,
    pub json_mode: bool,
}

#[derive(Debug, Clone)]
pub struct CompletionResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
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
}
