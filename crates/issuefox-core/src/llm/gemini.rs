use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::ThinkingLevel;
use crate::llm::{
    CompletionRequest, CompletionResponse, LlmProvider, Role, TokenUsage, ToolCall, send_with_retry,
};

pub struct GeminiProvider {
    client: Client,
    base_url: String,
    api_key: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiResponse {
    #[serde(default)]
    candidates: Vec<GeminiCandidate>,
    #[serde(default)]
    usage_metadata: Option<GeminiUsageMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiUsageMetadata {
    prompt_token_count: Option<u64>,
    candidates_token_count: Option<u64>,
    thoughts_token_count: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiContent>,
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

impl GeminiProvider {
    pub fn new(base_url: impl Into<String>, api_key: String, timeout_secs: u64) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to initialize Gemini HTTP client")?;

        Ok(Self {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.trim().to_string(),
        })
    }

    pub(crate) fn build_payload(&self, req: &CompletionRequest) -> Value {
        let mut system_parts = Vec::new();
        let mut contents: Vec<Value> = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System => system_parts.push(msg.content.clone()),
                Role::User => contents.push(json!({
                    "role": "user",
                    "parts": [{ "text": msg.content }],
                })),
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
                    if let Some(last) = contents.last_mut()
                        && last.get("role").and_then(Value::as_str) == Some("user")
                        && let Some(arr) = last.get_mut("parts").and_then(Value::as_array_mut)
                    {
                        arr.push(fn_part);
                    } else {
                        contents.push(json!({
                            "role": "user",
                            "parts": [fn_part],
                        }));
                    }
                }
            }
        }

        let mut gen_config = json!({
            "temperature": req.temperature,
            "maxOutputTokens": req.max_tokens,
        });
        if req.json_mode && req.tools.is_empty() {
            gen_config["responseMimeType"] = json!("application/json");
        }
        if let Some(level) = req.thinking_level {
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
        }

        payload
    }
}

#[async_trait]
impl LlmProvider for GeminiProvider {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let url = format!(
            "{}/v1beta/models/{}:generateContent?key={}",
            self.base_url, req.model, self.api_key
        );

        let payload = self.build_payload(req);

        let resp = send_with_retry(self.name(), || self.client.post(&url).json(&payload))
            .await
            .context("Gemini HTTP request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Gemini API returned {}: {}", status, text);
        }

        let parsed: GeminiResponse = resp
            .json()
            .await
            .context("Failed to parse Gemini generateContent JSON")?;

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        if let Some(candidate) = parsed.candidates.into_iter().next()
            && let Some(content) = candidate.content
        {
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

        let usage = parsed.usage_metadata.and_then(|u| {
            if u.prompt_token_count.is_none()
                && u.candidates_token_count.is_none()
                && u.thoughts_token_count.is_none()
            {
                None
            } else {
                let output_tokens = u
                    .candidates_token_count
                    .unwrap_or(0)
                    .saturating_add(u.thoughts_token_count.unwrap_or(0));
                Some(TokenUsage {
                    input_tokens: u.prompt_token_count.unwrap_or(0),
                    output_tokens,
                })
            }
        });

        Ok(CompletionResponse {
            content: text_parts.join("\n"),
            tool_calls,
            thinking_blocks: Vec::new(),
            usage,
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
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn parses_gemini_text_and_function_call() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(query_param("key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [
                            { "functionCall": { "name": "list_files", "args": { "path": "src" } } }
                        ]
                    }
                }],
                "usageMetadata": {
                    "promptTokenCount": 410,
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
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 410,
                output_tokens: 190,
            })
        );
    }

    #[tokio::test]
    async fn retries_on_429_and_parses_usage_metadata() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(query_param("key", "gkey"))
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
            .and(query_param("key", "gkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "candidates": [{
                    "content": {
                        "parts": [{ "text": "done" }]
                    }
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
            temperature: 0.2,
            max_tokens: 2048,
            json_mode: false,
            thinking_level,
        };

        let unset = provider.build_payload(&make_req("gemini-4-neon", None));
        assert!(unset["generationConfig"].get("thinkingConfig").is_none());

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
        use wiremock::matchers::body_partial_json;

        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-4-neon:generateContent"))
            .and(query_param("key", "gkey"))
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
                    }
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
}
