use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};
use tracing::warn;

use crate::config::ThinkingLevel;
use crate::llm::{
    CompletionRequest, CompletionResponse, LlmProvider, Role, TokenUsage, ToolCall, ToolChoice,
    send_with_retry,
};

const GEMINI_REASONING_MAX_OUTPUT_CAP: u32 = 65_536;

pub struct GeminiProvider {
    client: Client,
    base_url: String,
    thinking_fallbacks: Mutex<HashMap<(String, ThinkingLevel), ThinkingConfigMode>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingConfigMode {
    /// Use the caller's requested `req.thinking_level` (if any).
    Requested,
    /// Fallback when `ThinkingLevel::Off` (`MINIMAL` / `thinkingBudget: 0`) is rejected by a
    /// model that requires thinking: retry with `ThinkingLevel::Low` and matching headroom.
    FallbackLow,
    /// Strip `thinkingConfig` completely when the model rejects the configured thinking parameter.
    Omit,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    prompt_feedback: Option<GeminiPromptFeedback>,
    #[serde(default)]
    usage_metadata: Option<GeminiUsageMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPromptFeedback {
    #[serde(default)]
    block_reason: Option<String>,
    #[serde(default)]
    block_reason_message: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiUsageMetadata {
    prompt_token_count: Option<u64>,
    candidates_token_count: Option<u64>,
    thoughts_token_count: Option<u64>,
    cached_content_token_count: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiCandidate {
    content: Option<GeminiContent>,
    #[serde(default)]
    finish_reason: Option<String>,
    #[serde(default)]
    finish_message: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiContent {
    #[serde(default)]
    parts: Vec<GeminiPart>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiPart {
    text: Option<String>,
    function_call: Option<GeminiFunctionCall>,
    #[serde(default)]
    thought: Option<bool>,
    #[serde(default)]
    thought_signature: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiFunctionCall {
    name: String,
    #[serde(default)]
    args: Value,
}

pub(crate) fn is_default_thinking_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    let lower = lower.strip_prefix("models/").unwrap_or(&lower);
    // Gemini 2.5+/3+/4+ and explicit reasoning models think by default (and support up to
    // 65,536 output tokens). Other models on the Gemini API (e.g., gemini-1.x, non-thinking
    // gemini-2.0, gemma-*) cap maxOutputTokens at 8,192 and must keep base_max_tokens.
    lower.starts_with("gemini-2.5")
        || lower.starts_with("gemini-3")
        || lower.starts_with("gemini-4")
        || lower.contains("thinking")
        || lower.contains("neon")
        || lower.contains("carbon")
        || lower.contains("hydrogen")
        || lower.contains("orchestrator")
}

fn effective_thinking_level(
    model: &str,
    requested_level: Option<ThinkingLevel>,
    mode: ThinkingConfigMode,
) -> Option<ThinkingLevel> {
    match mode {
        ThinkingConfigMode::Requested => requested_level
            .or_else(|| is_default_thinking_model(model).then_some(ThinkingLevel::Medium)),
        ThinkingConfigMode::FallbackLow => Some(ThinkingLevel::Low),
        ThinkingConfigMode::Omit => None,
    }
}

fn effective_max_output_tokens(
    model: &str,
    base_max_tokens: u32,
    requested_level: Option<ThinkingLevel>,
    mode: ThinkingConfigMode,
) -> u32 {
    match mode {
        ThinkingConfigMode::Requested => {
            if requested_level.is_none() && is_default_thinking_model(model) {
                ThinkingLevel::output_token_budget(Some(ThinkingLevel::Medium), base_max_tokens)
                    .min(GEMINI_REASONING_MAX_OUTPUT_CAP)
                    .max(base_max_tokens)
            } else {
                base_max_tokens
            }
        }
        ThinkingConfigMode::FallbackLow => {
            // Caller requested ThinkingLevel::Off (no headroom added yet), but the model
            // requires at least LOW thinking.
            ThinkingLevel::output_token_budget(Some(ThinkingLevel::Low), base_max_tokens)
                .min(GEMINI_REASONING_MAX_OUTPUT_CAP)
                .max(base_max_tokens)
        }
        ThinkingConfigMode::Omit => {
            if matches!(requested_level, None | Some(ThinkingLevel::Off))
                && is_default_thinking_model(model)
            {
                ThinkingLevel::output_token_budget(Some(ThinkingLevel::Medium), base_max_tokens)
                    .min(GEMINI_REASONING_MAX_OUTPUT_CAP)
                    .max(base_max_tokens)
            } else {
                base_max_tokens
            }
        }
    }
}

fn is_thinking_config_error(err_body: &str) -> bool {
    let lower = err_body.to_ascii_lowercase();
    lower.contains("thinking level")
        || lower.contains("thinkinglevel")
        || lower.contains("thinking budget")
        || lower.contains("thinkingbudget")
        || lower.contains("thinkingconfig")
        || lower.contains("thinking_config")
        || (lower.contains("thinking")
            && (lower.contains("not supported")
                || lower.contains("invalid")
                || lower.contains("mode")))
}

fn next_thinking_fallback(
    mode: ThinkingConfigMode,
    requested: Option<ThinkingLevel>,
    err_body: &str,
) -> Option<ThinkingConfigMode> {
    if requested.is_none() || !is_thinking_config_error(err_body) {
        return None;
    }
    let lower = err_body.to_ascii_lowercase();
    let unknown_field = lower.contains("unknown name") || lower.contains("unknown field");
    match mode {
        ThinkingConfigMode::Requested => {
            if !unknown_field && requested == Some(ThinkingLevel::Off) {
                Some(ThinkingConfigMode::FallbackLow)
            } else {
                Some(ThinkingConfigMode::Omit)
            }
        }
        ThinkingConfigMode::FallbackLow => Some(ThinkingConfigMode::Omit),
        ThinkingConfigMode::Omit => None,
    }
}

fn push_user_part(contents: &mut Vec<Value>, part: Value) {
    if let Some(last) = contents.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
    {
        arr.push(part);
    } else {
        contents.push(json!({
            "role": "user",
            "parts": [part],
        }));
    }
}

impl GeminiProvider {
    pub fn new(base_url: impl Into<String>, api_key: String, timeout_secs: u64) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let mut key_header =
            HeaderValue::from_str(api_key.trim()).context("Invalid Gemini API key")?;
        key_header.set_sensitive(true);
        headers.insert("x-goog-api-key", key_header);

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to initialize Gemini HTTP client")?;

        Ok(Self {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            thinking_fallbacks: Mutex::new(HashMap::new()),
        })
    }

    #[cfg(test)]
    pub(crate) fn build_payload(&self, req: &CompletionRequest) -> Value {
        self.build_payload_with_mode(req, ThinkingConfigMode::Requested)
    }

    pub(crate) fn build_payload_with_mode(
        &self,
        req: &CompletionRequest,
        mode: ThinkingConfigMode,
    ) -> Value {
        let mut system_parts = Vec::new();
        let mut contents: Vec<Value> = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System => system_parts.push(msg.content.clone()),
                Role::User => push_user_part(&mut contents, json!({ "text": msg.content })),
                Role::Assistant => {
                    let mut parts = Vec::new();
                    if !msg.content.is_empty() {
                        parts.push(json!({ "text": msg.content }));
                    }
                    for tc in &msg.tool_calls {
                        let mut part = json!({
                            "functionCall": {
                                "name": tc.name,
                                "args": tc.arguments,
                            }
                        });
                        if let Some(ref sig) = tc.thought_signature {
                            part["thoughtSignature"] = json!(sig);
                        }
                        parts.push(part);
                    }
                    contents.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }
                Role::Tool => {
                    let fn_part = json!({
                        "functionResponse": {
                            "name": msg.tool_name.as_deref().unwrap_or("tool"),
                            "response": { "result": msg.content },
                        }
                    });
                    push_user_part(&mut contents, fn_part);
                }
            }
        }

        let effective_level = effective_thinking_level(&req.model, req.thinking_level, mode);
        let max_output_tokens =
            effective_max_output_tokens(&req.model, req.max_tokens, req.thinking_level, mode);

        let mut gen_config = json!({
            "temperature": req.temperature,
            "maxOutputTokens": max_output_tokens,
        });
        // Gemini rejects `responseMimeType: "application/json"` whenever `tools` are present
        // (even with `functionCallingConfig.mode = "NONE"`), so only set JSON MIME mode when
        // no tools are attached.
        if req.json_mode && req.tools.is_empty() {
            gen_config["responseMimeType"] = json!("application/json");
        }
        if let Some(level) = effective_level {
            let uses_budget = req.model.to_ascii_lowercase().starts_with("gemini-2.5");
            gen_config["thinkingConfig"] = if uses_budget {
                let budget = match level {
                    ThinkingLevel::Off => 0,
                    ThinkingLevel::Low => 1_024,
                    ThinkingLevel::Medium => 8_192,
                    ThinkingLevel::High => 24_576,
                };
                json!({ "thinkingBudget": budget })
            } else {
                // Gemini 3 / Gemini 4 models use qualitative thinkingLevel tiers.
                let tier = match level {
                    ThinkingLevel::Off => "MINIMAL",
                    ThinkingLevel::Low => "LOW",
                    ThinkingLevel::Medium => "MEDIUM",
                    ThinkingLevel::High => "HIGH",
                };
                json!({ "thinkingLevel": tier })
            };
        }

        let mut payload = json!({
            "contents": contents,
            "generationConfig": gen_config,
        });

        if !system_parts.is_empty() {
            payload["systemInstruction"] = json!({
                "parts": [{ "text": system_parts.join("\n\n") }]
            });
        }

        if !req.tools.is_empty() {
            let decls: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    })
                })
                .collect();
            payload["tools"] = json!([{ "functionDeclarations": decls }]);
            if req.tool_choice == ToolChoice::None {
                payload["toolConfig"] = json!({
                    "functionCallingConfig": {
                        "mode": "NONE",
                    }
                });
            }
        }

        payload
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.base_url, req.model
        );

        let effective_requested = effective_thinking_level(
            &req.model,
            req.thinking_level,
            ThinkingConfigMode::Requested,
        );
        let cache_key = effective_requested.map(|level| (req.model.to_ascii_lowercase(), level));
        let mut mode = cache_key
            .as_ref()
            .and_then(|key| {
                self.thinking_fallbacks
                    .lock()
                    .ok()
                    .and_then(|map| map.get(key).copied())
            })
            .unwrap_or(ThinkingConfigMode::Requested);

        let resp = loop {
            let payload = self.build_payload_with_mode(req, mode);
            let resp = send_with_retry(self.name(), || self.client.post(&url).json(&payload))
                .await
                .context("Gemini HTTP request failed")?;

            if resp.status() == StatusCode::BAD_REQUEST {
                let err_body = resp.text().await.unwrap_or_default();
                if let Some(next_mode) =
                    next_thinking_fallback(mode, effective_requested, &err_body)
                {
                    warn!(
                        model = %req.model,
                        ?mode,
                        ?next_mode,
                        error = %err_body,
                        "Gemini rejected thinkingConfig; retrying with fallback"
                    );
                    if let Some(ref key) = cache_key
                        && let Ok(mut map) = self.thinking_fallbacks.lock()
                    {
                        map.insert(key.clone(), next_mode);
                    }
                    mode = next_mode;
                    continue;
                }
                anyhow::bail!("Gemini API returned 400 Bad Request: {}", err_body);
            }

            break resp;
        };

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Gemini API returned {}: {}", status, text);
        }

        let parsed: GeminiResponse = resp
            .json()
            .await
            .context("Failed to parse Gemini generateContent JSON")?;

        let block_reason = parsed
            .prompt_feedback
            .as_ref()
            .and_then(|pf| pf.block_reason.clone());
        let block_reason_message = parsed
            .prompt_feedback
            .as_ref()
            .and_then(|pf| pf.block_reason_message.clone());

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = None;
        let mut finish_message = None;
        let mut has_candidate = false;

        if let Some(candidate) = parsed.candidates.into_iter().next() {
            has_candidate = true;
            finish_reason = candidate.finish_reason;
            finish_message = candidate.finish_message;
            if let Some(content) = candidate.content {
                for (idx, part) in content.parts.into_iter().enumerate() {
                    if part.thought == Some(true) {
                        continue;
                    }
                    if let Some(t) = part.text {
                        text_parts.push(t);
                    }
                    if let Some(fc) = part.function_call {
                        tool_calls.push(ToolCall {
                            id: format!("gemini_call_{idx}"),
                            name: fc.name,
                            arguments: fc.args,
                            thought_signature: part.thought_signature,
                        });
                    }
                }
            }
        }

        let prompt_tokens = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.prompt_token_count);
        let thoughts_tokens = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.thoughts_token_count);
        let candidates_tokens = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.candidates_token_count);
        let cached_input_tokens = parsed
            .usage_metadata
            .as_ref()
            .and_then(|u| u.cached_content_token_count);

        let usage = parsed.usage_metadata.and_then(|u| {
            if u.prompt_token_count.is_none()
                && u.candidates_token_count.is_none()
                && u.thoughts_token_count.is_none()
                && u.cached_content_token_count.is_none()
            {
                None
            } else {
                let thoughts = u.thoughts_token_count.unwrap_or(0);
                let output_tokens = u
                    .candidates_token_count
                    .unwrap_or(0)
                    .saturating_add(thoughts);
                Some(TokenUsage {
                    input_tokens: u.prompt_token_count.unwrap_or(0),
                    output_tokens,
                    thoughts_tokens: thoughts,
                    cached_input_tokens: u.cached_content_token_count.unwrap_or(0),
                })
            }
        });

        let content = text_parts.join("\n");
        let effective_max_tokens =
            effective_max_output_tokens(&req.model, req.max_tokens, req.thinking_level, mode);

        if content.trim().is_empty() && tool_calls.is_empty() {
            warn!(
                model = %req.model,
                finish_reason = finish_reason.as_deref().unwrap_or("none"),
                finish_message = finish_message.as_deref().unwrap_or(""),
                block_reason = block_reason.as_deref().unwrap_or("none"),
                prompt_tokens = prompt_tokens.unwrap_or(0),
                cached_input_tokens = cached_input_tokens.unwrap_or(0),
                thoughts_tokens = thoughts_tokens.unwrap_or(0),
                candidates_tokens = candidates_tokens.unwrap_or(0),
                max_output_tokens = effective_max_tokens,
                "Gemini returned empty response"
            );

            if let Some(reason) = block_reason {
                let detail = block_reason_message
                    .as_deref()
                    .map(str::trim)
                    .filter(|m| !m.is_empty())
                    .map(|m| format!(": {m}"))
                    .unwrap_or_default();
                anyhow::bail!(
                    "Gemini blocked prompt for model '{}' (promptFeedback.blockReason={}{})",
                    req.model,
                    reason,
                    detail
                );
            }

            if !has_candidate {
                anyhow::bail!(
                    "Gemini returned empty response for model '{}' (no candidates returned)",
                    req.model
                );
            }

            let reason = finish_reason.as_deref().unwrap_or("unknown");
            let msg_detail = finish_message
                .as_deref()
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(|m| format!(": {m}"))
                .unwrap_or_default();
            if reason == "MAX_TOKENS" {
                if let Some(thoughts) = thoughts_tokens
                    && thoughts > 0
                {
                    anyhow::bail!(
                        "Gemini returned empty response for model '{}' (finishReason=MAX_TOKENS, thoughts_tokens={}, maxOutputTokens={}{}): reasoning tokens exhausted the output budget before producing visible content",
                        req.model,
                        thoughts,
                        effective_max_tokens,
                        msg_detail
                    );
                }
                anyhow::bail!(
                    "Gemini returned empty response for model '{}' (finishReason=MAX_TOKENS, maxOutputTokens={}{})",
                    req.model,
                    effective_max_tokens,
                    msg_detail
                );
            }
            anyhow::bail!(
                "Gemini returned empty response for model '{}' (finishReason={}{})",
                req.model,
                reason,
                msg_detail
            );
        }

        if let Some(ref reason) = finish_reason
            && reason != "STOP"
        {
            warn!(
                model = %req.model,
                finish_reason = %reason,
                thoughts_tokens = thoughts_tokens.unwrap_or(0),
                candidates_tokens = candidates_tokens.unwrap_or(0),
                max_output_tokens = effective_max_tokens,
                "Gemini response finished with non-STOP finishReason"
            );
        }

        Ok(CompletionResponse {
            content,
            tool_calls,
            thinking_blocks: Vec::new(),
            usage,
            finish_reason,
        })
    }

    fn name(&self) -> &'static str {
        "gemini"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Message;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn parses_gemini_text_and_function_call_with_header_auth() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            { "functionCall": { "name": "list_files", "args": { "path": "src" } } }
                        ]
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 410,
                    "cachedContentTokenCount": 160,
                    "candidatesTokenCount": 62,
                    "thoughtsTokenCount": 128,
                    "totalTokenCount": 600
                }
            })))
            .mount(&server)
            .await;

        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "gemini-4-neon".into(),
                messages: vec![Message::user("list src")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 1024,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "list_files");
        assert_eq!(resp.tool_calls[0].arguments["path"], "src");
        assert_eq!(resp.finish_reason.as_deref(), Some("STOP"));
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 410,
                output_tokens: 190,
                thoughts_tokens: 128,
                cached_input_tokens: 160,
            })
        );

        // Verify API key is never leaked in the URL query string.
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 1);
        assert!(
            received[0].url.query().is_none(),
            "unexpected query string on Gemini request URL: {:?}",
            received[0].url.query()
        );
    }

    #[tokio::test]
    async fn retries_on_429_and_parses_usage_metadata() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "0")
                    .set_body_string("resource exhausted"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{ "text": "done" }]
                    },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 150,
                    "candidatesTokenCount": 30
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "gemini-4-neon".into(),
                messages: vec![Message::user("hello")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "done");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 150,
                output_tokens: 30,
                thoughts_tokens: 0,
                cached_input_tokens: 0,
            })
        );
    }

    #[test]
    fn serializes_thinking_config_for_gemini_4_and_legacy_2_5_models() {
        let provider = GeminiProvider::new("https://example.test", "gkey".into(), 30).unwrap();
        let make_req = |model: &str, thinking_level| CompletionRequest {
            model: model.into(),
            messages: vec![Message::user("inspect")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.2,
            max_tokens: 2048,
            json_mode: false,
            thinking_level,
        };

        // Unset thinking on default-thinking Gemini 4 models bounds thinking to MEDIUM.
        let unset_reasoning = provider.build_payload(&make_req("gemini-4-neon", None));
        assert_eq!(
            unset_reasoning["generationConfig"]["thinkingConfig"],
            json!({ "thinkingLevel": "MEDIUM" })
        );
        assert_eq!(
            unset_reasoning["generationConfig"]["maxOutputTokens"],
            json!(2048 + 8192)
        );

        // Non-thinking Gemini models omit thinkingConfig and keep base maxOutputTokens.
        let unset_non_thinking = provider.build_payload(&make_req("gemini-2.0-flash", None));
        assert!(
            unset_non_thinking["generationConfig"]
                .get("thinkingConfig")
                .is_none()
        );
        assert_eq!(
            unset_non_thinking["generationConfig"]["maxOutputTokens"],
            json!(2048)
        );

        for (level, expected) in [
            (ThinkingLevel::Off, "MINIMAL"),
            (ThinkingLevel::Low, "LOW"),
            (ThinkingLevel::Medium, "MEDIUM"),
            (ThinkingLevel::High, "HIGH"),
        ] {
            let payload = provider.build_payload(&make_req("gemini-4-neon", Some(level)));
            assert_eq!(
                payload["generationConfig"]["thinkingConfig"],
                json!({ "thinkingLevel": expected })
            );
        }

        // Legacy Gemini 2.5 models use thinkingBudget instead of thinkingLevel.
        for (level, expected_budget) in [
            (ThinkingLevel::Off, 0),
            (ThinkingLevel::Low, 1_024),
            (ThinkingLevel::Medium, 8_192),
            (ThinkingLevel::High, 24_576),
        ] {
            let payload = provider.build_payload(&make_req("gemini-2.5-pro", Some(level)));
            assert_eq!(
                payload["generationConfig"]["thinkingConfig"],
                json!({ "thinkingBudget": expected_budget })
            );
        }
    }

    #[tokio::test]
    async fn sends_thinking_level_skips_thoughts_and_replays_thought_signature() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .and(body_partial_json(json!({
                "generationConfig": {
                    "thinkingConfig": {
                        "thinkingLevel": "HIGH"
                    }
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            { "text": "internal scratchpad", "thought": true },
                            {
                                "functionCall": { "name": "read_file", "args": { "path": "src/lib.rs" } },
                                "thoughtSignature": "gemini_sig_xyz"
                            }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "gemini-4-neon".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.25,
                max_tokens: 4096,
                json_mode: false,
                thinking_level: Some(ThinkingLevel::High),
            })
            .await
            .unwrap();

        assert!(resp.content.is_empty());
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(
            resp.tool_calls[0].thought_signature.as_deref(),
            Some("gemini_sig_xyz")
        );

        // Follow-up turn must replay thoughtSignature on the model's functionCall part.
        let next_payload = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![
                Message::user("scout"),
                Message::assistant(resp.content, resp.tool_calls),
                Message::tool_result("gemini_call_1", "read_file", "pub fn ok() {}"),
            ],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: false,
            thinking_level: Some(ThinkingLevel::High),
        });
        assert_eq!(
            next_payload["contents"][1]["parts"][0]["thoughtSignature"],
            json!("gemini_sig_xyz")
        );
    }

    #[tokio::test]
    async fn adds_bounded_default_thinking_and_headroom_for_reasoning_models_when_unset() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .and(body_partial_json(json!({
                "generationConfig": {
                    "maxOutputTokens": 12288,
                    "thinkingConfig": { "thinkingLevel": "MEDIUM" }
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "{\"candidates\": []}" }] },
                    "finishReason": "STOP"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .and(body_partial_json(json!({
                "generationConfig": {
                    "maxOutputTokens": 4096
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "{\"candidates\": []}" }] },
                    "finishReason": "STOP"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();

        let neon = provider
            .complete(&CompletionRequest {
                model: "gemini-4-neon".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.25,
                max_tokens: 4096,
                json_mode: true,
                thinking_level: None,
            })
            .await
            .unwrap();
        assert_eq!(neon.content, "{\"candidates\": []}");

        let legacy = provider
            .complete(&CompletionRequest {
                model: "gemini-2.0-flash".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.25,
                max_tokens: 4096,
                json_mode: true,
                thinking_level: None,
            })
            .await
            .unwrap();
        assert_eq!(legacy.content, "{\"candidates\": []}");

        // Verify non-thinking Gemma models also keep base maxOutputTokens (no 20480 overshoot).
        let gemma = provider.build_payload(&CompletionRequest {
            model: "gemma-3-27b-it".into(),
            messages: vec![Message::user("scout")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: false,
            thinking_level: None,
        });
        assert_eq!(gemma["generationConfig"]["maxOutputTokens"], json!(4096));

        // Verify cap prevents exceeding Gemini's 65,536 output limit.
        let capped = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![Message::user("scout")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 65_536,
            json_mode: false,
            thinking_level: None,
        });
        assert_eq!(capped["generationConfig"]["maxOutputTokens"], json!(65_536));
    }

    #[tokio::test]
    async fn falls_back_from_minimal_400_to_low_with_thinking_headroom() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .and(body_partial_json(json!({
                "generationConfig": {
                    "maxOutputTokens": 4096,
                    "thinkingConfig": { "thinkingLevel": "MINIMAL" }
                }
            })))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {
                    "code": 400,
                    "message": "Thinking level MINIMAL is not supported for this model. Please retry with other thinking level.",
                    "status": "INVALID_ARGUMENT"
                }
            })))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .and(body_partial_json(json!({
                "generationConfig": {
                    "maxOutputTokens": 8192,
                    "thinkingConfig": { "thinkingLevel": "LOW" }
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "fallback-low-ok" }] },
                    "finishReason": "STOP"
                }]
            })))
            .expect(2)
            .mount(&server)
            .await;

        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();
        let req = CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![Message::user("scout")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: false,
            thinking_level: Some(ThinkingLevel::Off),
        };
        let resp = provider.complete(&req).await.unwrap();
        assert_eq!(resp.content, "fallback-low-ok");

        // Second turn for the same (model, Off) reuses the cached LOW fallback without another 400.
        let resp2 = provider.complete(&req).await.unwrap();
        assert_eq!(resp2.content, "fallback-low-ok");
    }

    #[tokio::test]
    async fn omits_thinking_config_when_model_rejects_unknown_field() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({
                "error": {
                    "code": 400,
                    "message": "Invalid JSON payload received. Unknown name \"thinkingConfig\" at 'generation_config': Cannot find field.",
                    "status": "INVALID_ARGUMENT"
                }
            })))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "omitted-ok" }] },
                    "finishReason": "STOP"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "gemini-2.0-flash".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.2,
                max_tokens: 4096,
                json_mode: false,
                thinking_level: Some(ThinkingLevel::Off),
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "omitted-ok");
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        let second_body: Value = serde_json::from_slice(&received[1].body).unwrap();
        assert!(
            second_body["generationConfig"]
                .get("thinkingConfig")
                .is_none()
        );
    }

    #[tokio::test]
    async fn reports_finish_reason_and_block_reason_on_empty_or_truncated_responses() {
        let server = MockServer::start().await;
        let provider = GeminiProvider::new(server.uri(), "gkey".into(), 30).unwrap();

        let make_req = |model: &str| CompletionRequest {
            model: model.into(),
            messages: vec![Message::user("scout")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: Some(ThinkingLevel::High),
        };

        // 1. Empty visible content after MAX_TOKENS exhausted by thoughts.
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-max-tokens:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{ "text": "long internal reasoning...", "thought": true }]
                    },
                    "finishReason": "MAX_TOKENS"
                }],
                "usageMetadata": {
                    "promptTokenCount": 900,
                    "candidatesTokenCount": 0,
                    "thoughtsTokenCount": 4096
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let max_tokens_err = provider
            .complete(&make_req("gemini-max-tokens"))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            max_tokens_err.contains("finishReason=MAX_TOKENS"),
            "{max_tokens_err}"
        );
        assert!(
            max_tokens_err.contains("thoughts_tokens=4096"),
            "{max_tokens_err}"
        );

        // 1b. Empty MAX_TOKENS without thoughts does not falsely blame reasoning tokens.
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "finishReason": "MAX_TOKENS"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let non_thinking_max_err = provider
            .complete(&make_req("gemini-2.0-flash"))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            non_thinking_max_err.contains("finishReason=MAX_TOKENS"),
            "{non_thinking_max_err}"
        );
        assert!(
            !non_thinking_max_err.contains("reasoning tokens"),
            "{non_thinking_max_err}"
        );

        // 2. Empty candidate with MALFORMED_FUNCTION_CALL finishReason.
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-malformed:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "finishReason": "MALFORMED_FUNCTION_CALL",
                    "finishMessage": "Malformed function call arguments"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let malformed_err = provider
            .complete(&make_req("gemini-malformed"))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            malformed_err.contains("finishReason=MALFORMED_FUNCTION_CALL"),
            "{malformed_err}"
        );
        assert!(
            malformed_err.contains("Malformed function call arguments"),
            "{malformed_err}"
        );

        // 3. Prompt blocked via promptFeedback.blockReason with no candidates.
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-blocked:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "promptFeedback": {
                    "blockReason": "SAFETY",
                    "blockReasonMessage": "Blocked by safety policy"
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let blocked_err = provider
            .complete(&make_req("gemini-blocked"))
            .await
            .unwrap_err()
            .to_string();
        assert!(
            blocked_err.contains("promptFeedback.blockReason=SAFETY"),
            "{blocked_err}"
        );
        assert!(
            blocked_err.contains("Blocked by safety policy"),
            "{blocked_err}"
        );

        // 4. Truncated non-empty response preserves finish_reason on CompletionResponse.
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-truncated:generateContent"))
            .and(header("x-goog-api-key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": { "parts": [{ "text": "{\"candidates\": [{\"id\": \"c1\"" }] },
                    "finishReason": "MAX_TOKENS"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let truncated = provider
            .complete(&make_req("gemini-truncated"))
            .await
            .unwrap();
        assert_eq!(truncated.finish_reason.as_deref(), Some("MAX_TOKENS"));
        assert!(truncated.content.contains("\"candidates\""));
    }

    #[test]
    fn merges_user_turn_following_tool_results_into_single_user_turn() {
        let provider = GeminiProvider::new("https://example.test", "gkey".into(), 30).unwrap();

        let payload = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![
                Message::system("system instructions"),
                Message::user("initial scout prompt"),
                Message::assistant(
                    "",
                    vec![
                        ToolCall {
                            id: "gemini_call_0".into(),
                            name: "read_file".into(),
                            arguments: json!({ "path": "Cargo.toml" }),
                            thought_signature: None,
                        },
                        ToolCall {
                            id: "gemini_call_1".into(),
                            name: "list_files".into(),
                            arguments: json!({ "path": "src" }),
                            thought_signature: None,
                        },
                    ],
                ),
                Message::tool_result(
                    "gemini_call_0",
                    "read_file",
                    "[package]\nname = \"issuefox\"",
                ),
                Message::tool_result("gemini_call_1", "list_files", "lib.rs\nmain.rs"),
                Message::user("Tool budget reached. Now return ONLY the final JSON object."),
            ],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        });

        let contents = payload["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(
            contents[0]["parts"],
            json!([{ "text": "initial scout prompt" }])
        );
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[2]["role"], "user");
        assert_eq!(
            contents[2]["parts"],
            json!([
                {
                    "functionResponse": {
                        "name": "read_file",
                        "response": { "result": "[package]\nname = \"issuefox\"" },
                    }
                },
                {
                    "functionResponse": {
                        "name": "list_files",
                        "response": { "result": "lib.rs\nmain.rs" },
                    }
                },
                {
                    "text": "Tool budget reached. Now return ONLY the final JSON object.",
                },
            ])
        );
    }

    #[test]
    fn merges_consecutive_user_messages_into_single_user_turn() {
        let provider = GeminiProvider::new("https://example.test", "gkey".into(), 30).unwrap();

        let payload = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![Message::user("first part"), Message::user("second part")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.2,
            max_tokens: 1024,
            json_mode: false,
            thinking_level: None,
        });

        let contents = payload["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["role"], "user");
        assert_eq!(
            contents[0]["parts"],
            json!([
                { "text": "first part" },
                { "text": "second part" },
            ])
        );
    }

    #[test]
    fn emits_tool_config_none_with_tools_and_preserves_json_mode_appropriately() {
        use crate::llm::ToolSpec;

        let provider = GeminiProvider::new("https://example.test", "gkey".into(), 30).unwrap();
        let tool = ToolSpec {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
        };

        // ToolChoice::None with non-empty tools emits tools + toolConfig NONE and omits responseMimeType
        let none_payload = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![Message::user("final turn")],
            tools: vec![tool.clone()],
            tool_choice: ToolChoice::None,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        });
        assert_eq!(
            none_payload["tools"][0]["functionDeclarations"][0]["name"],
            "read_file"
        );
        assert_eq!(
            none_payload["toolConfig"],
            json!({
                "functionCallingConfig": {
                    "mode": "NONE",
                }
            })
        );
        assert!(
            none_payload["generationConfig"]
                .get("responseMimeType")
                .is_none()
        );

        // ToolChoice::Auto with non-empty tools emits tools without toolConfig or responseMimeType
        let auto_payload = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![Message::user("first turn")],
            tools: vec![tool],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: false,
            thinking_level: None,
        });
        assert_eq!(
            auto_payload["tools"][0]["functionDeclarations"][0]["name"],
            "read_file"
        );
        assert!(auto_payload.get("toolConfig").is_none());
        assert!(
            auto_payload["generationConfig"]
                .get("responseMimeType")
                .is_none()
        );

        // Empty tools with json_mode preserves responseMimeType and omits tools/toolConfig
        let empty_payload = provider.build_payload(&CompletionRequest {
            model: "gemini-4-neon".into(),
            messages: vec![Message::user("json only")],
            tools: vec![],
            tool_choice: ToolChoice::None,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        });
        assert!(empty_payload.get("tools").is_none());
        assert!(empty_payload.get("toolConfig").is_none());
        assert_eq!(
            empty_payload["generationConfig"]["responseMimeType"],
            json!("application/json")
        );
    }
}
