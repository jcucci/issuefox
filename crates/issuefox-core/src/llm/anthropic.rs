use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::ThinkingLevel;
use crate::llm::{
    CompletionRequest, CompletionResponse, LlmProvider, Role, TokenUsage, ToolCall, ToolChoice,
    send_with_retry,
};

pub struct AnthropicProvider {
    client: Client,
    base_url: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<Value>,
    #[serde(default)]
    stop_reason: Option<String>,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u64>,
    #[serde(default)]
    cache_read_input_tokens: Option<u64>,
}

fn push_user_turn_block(encoded_messages: &mut Vec<Value>, block: Value) {
    if let Some(last) = encoded_messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
    {
        if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut) {
            arr.push(block);
            return;
        }
        if let Some(prev_text) = last.get("content").and_then(Value::as_str) {
            let prev_block = json!({ "type": "text", "text": prev_text });
            last["content"] = json!([prev_block, block]);
            return;
        }
    }
    encoded_messages.push(json!({
        "role": "user",
        "content": [block],
    }));
}

impl AnthropicProvider {
    pub fn new(base_url: impl Into<String>, api_key: String, timeout_secs: u64) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        headers.insert(
            "x-api-key",
            HeaderValue::from_str(api_key.trim()).context("Invalid Anthropic API key")?,
        );

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to initialize Anthropic HTTP client")?;

        Ok(Self {
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
        })
    }

    pub(crate) fn build_payload(&self, req: &CompletionRequest) -> Value {
        let mut system_parts = Vec::new();
        let mut encoded_messages: Vec<Value> = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System => system_parts.push(msg.content.clone()),
                Role::User => {
                    // Merge into a preceding encoded "user" turn (e.g., tool_result blocks or
                    // another user message) to avoid consecutive "user" turns rejected by Anthropic.
                    if encoded_messages
                        .last()
                        .and_then(|m| m.get("role"))
                        .and_then(Value::as_str)
                        == Some("user")
                    {
                        push_user_turn_block(
                            &mut encoded_messages,
                            json!({ "type": "text", "text": msg.content }),
                        );
                    } else {
                        encoded_messages.push(json!({
                            "role": "user",
                            "content": msg.content,
                        }));
                    }
                }
                Role::Assistant => {
                    let mut blocks = Vec::new();
                    // Anthropic requires thinking / redacted_thinking blocks to precede text and
                    // tool_use blocks verbatim when continuing a tool-calling turn.
                    blocks.extend(msg.thinking_blocks.iter().cloned());
                    if !msg.content.is_empty() {
                        blocks.push(json!({ "type": "text", "text": msg.content }));
                    }
                    for tc in &msg.tool_calls {
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }));
                    }
                    encoded_messages.push(json!({
                        "role": "assistant",
                        "content": blocks,
                    }));
                }
                Role::Tool => {
                    let result_block = json!({
                        "type": "tool_result",
                        "tool_use_id": msg.tool_call_id.as_deref().unwrap_or("tool_0"),
                        "content": msg.content,
                    });
                    // Group consecutive tool_result blocks into a single user turn as required by Anthropic API
                    push_user_turn_block(&mut encoded_messages, result_block);
                }
            }
        }

        let mut payload = json!({
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": encoded_messages,
        });

        match req.thinking_level {
            None => {
                payload["temperature"] = json!(req.temperature);
            }
            Some(ThinkingLevel::Off) => {
                payload["temperature"] = json!(req.temperature);
                payload["thinking"] = json!({ "type": "disabled" });
            }
            Some(level @ (ThinkingLevel::Low | ThinkingLevel::Medium | ThinkingLevel::High)) => {
                // Anthropic rejects non-default temperature when adaptive thinking is enabled.
                payload["thinking"] = json!({ "type": "adaptive" });
                payload["output_config"] = json!({ "effort": level.as_str() });
            }
        }

        if !system_parts.is_empty() {
            payload["system"] = Value::String(system_parts.join("\n\n"));
        }

        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.parameters,
                    })
                })
                .collect();
            payload["tools"] = Value::Array(tools);
            if req.tool_choice == ToolChoice::None {
                payload["tool_choice"] = json!({ "type": "none" });
            }
        }

        payload
    }
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let url = format!("{}/v1/messages", self.base_url);
        let payload = self.build_payload(req);

        let resp = send_with_retry(self.name(), || self.client.post(&url).json(&payload))
            .await
            .context("Anthropic HTTP request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("Anthropic API returned {}: {}", status, text);
        }

        let parsed: AnthropicResponse = resp
            .json()
            .await
            .context("Failed to parse Anthropic Messages JSON")?;

        let mut text_parts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut thinking_blocks = Vec::new();
        for block in parsed.content {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        text_parts.push(text.to_string());
                    }
                }
                Some("tool_use") => {
                    if let (Some(id), Some(name)) = (
                        block.get("id").and_then(Value::as_str),
                        block.get("name").and_then(Value::as_str),
                    ) {
                        let arguments = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        tool_calls.push(ToolCall {
                            id: id.to_string(),
                            name: name.to_string(),
                            arguments,
                            thought_signature: None,
                        });
                    }
                }
                Some("thinking" | "redacted_thinking") => {
                    thinking_blocks.push(block);
                }
                _ => {}
            }
        }

        let usage = parsed.usage.and_then(|u| {
            if u.input_tokens.is_none()
                && u.output_tokens.is_none()
                && u.cache_creation_input_tokens.is_none()
                && u.cache_read_input_tokens.is_none()
            {
                None
            } else {
                let cached_input_tokens = u.cache_read_input_tokens.unwrap_or(0);
                // Anthropic reports non-cached input_tokens separately from cache_creation and
                // cache_read tokens; sum them so `input_tokens` consistently represents total
                // input tokens (with `cached_input_tokens` as the cached subset).
                let input_tokens = u
                    .input_tokens
                    .unwrap_or(0)
                    .saturating_add(u.cache_creation_input_tokens.unwrap_or(0))
                    .saturating_add(cached_input_tokens);
                Some(TokenUsage {
                    input_tokens,
                    output_tokens: u.output_tokens.unwrap_or(0),
                    thoughts_tokens: 0,
                    cached_input_tokens,
                })
            }
        });

        Ok(CompletionResponse {
            content: text_parts.join("\n"),
            tool_calls,
            thinking_blocks,
            usage,
            finish_reason: parsed.stop_reason,
        })
    }

    fn name(&self) -> &'static str {
        "anthropic"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Message;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn parses_anthropic_text_and_tool_use() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [
                    { "type": "text", "text": "Checking file..." },
                    { "type": "tool_use", "id": "tu_1", "name": "read_file", "input": { "path": "Cargo.toml" } }
                ],
                "usage": {
                    "input_tokens": 512,
                    "output_tokens": 88
                }
            })))
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(server.uri(), "test-key".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "claude-sonnet-5-6".into(),
                messages: vec![Message::system("sys"), Message::user("hi")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 1024,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "Checking file...");
        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].id, "tu_1");
        assert_eq!(resp.tool_calls[0].arguments["path"], "Cargo.toml");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 512,
                output_tokens: 88,
                thoughts_tokens: 0,
                cached_input_tokens: 0,
            })
        );
    }

    #[tokio::test]
    async fn retries_on_429_and_parses_usage() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "0")
                    .set_body_string("rate limited"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{ "type": "text", "text": "ok" }],
                "usage": { "input_tokens": 200, "output_tokens": 40 }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(server.uri(), "test-key".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "claude-sonnet-5-6".into(),
                messages: vec![Message::user("hi")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "ok");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 200,
                output_tokens: 40,
                thoughts_tokens: 0,
                cached_input_tokens: 0,
            })
        );
    }

    #[tokio::test]
    async fn accounts_for_anthropic_cached_input_tokens() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{ "type": "text", "text": "cached-ok" }],
                "usage": {
                    "input_tokens": 100,
                    "cache_creation_input_tokens": 50,
                    "cache_read_input_tokens": 850,
                    "output_tokens": 120
                }
            })))
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(server.uri(), "test-key".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "claude-sonnet-5-6".into(),
                messages: vec![Message::user("hi")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 1_000,
                output_tokens: 120,
                thoughts_tokens: 0,
                cached_input_tokens: 850,
            })
        );
    }

    #[test]
    fn serializes_thinking_and_effort_for_all_levels() {
        let provider =
            AnthropicProvider::new("https://example.test", "test-key".into(), 30).unwrap();
        let make_req = |thinking_level| CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![Message::user("inspect")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.2,
            max_tokens: 4096,
            json_mode: false,
            thinking_level,
        };

        let unset = provider.build_payload(&make_req(None));
        assert!(unset.get("thinking").is_none());
        assert!(unset.get("output_config").is_none());
        assert!(unset.get("temperature").is_some());

        let off = provider.build_payload(&make_req(Some(ThinkingLevel::Off)));
        assert_eq!(off["thinking"], json!({ "type": "disabled" }));
        assert!(off.get("output_config").is_none());
        assert!(off.get("temperature").is_some());

        for (level, expected) in [
            (ThinkingLevel::Low, "low"),
            (ThinkingLevel::Medium, "medium"),
            (ThinkingLevel::High, "high"),
        ] {
            let payload = provider.build_payload(&make_req(Some(level)));
            assert_eq!(payload["thinking"], json!({ "type": "adaptive" }));
            assert_eq!(payload["output_config"], json!({ "effort": expected }));
            assert!(
                payload.get("temperature").is_none(),
                "temperature must be omitted when Anthropic adaptive thinking is active"
            );
        }
    }

    #[tokio::test]
    async fn sends_adaptive_thinking_effort_on_wire_and_ignores_thinking_blocks() {
        use wiremock::matchers::body_partial_json;

        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(body_partial_json(json!({
                "thinking": { "type": "adaptive" },
                "output_config": { "effort": "high" }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [
                    { "type": "thinking", "thinking": "deep reasoning...", "signature": "sig_abc123" },
                    { "type": "redacted_thinking", "data": "opaque_blob" },
                    { "type": "text", "text": "{\"candidates\": []}" }
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = AnthropicProvider::new(server.uri(), "test-key".into(), 30).unwrap();
        let resp = provider
            .complete(&CompletionRequest {
                model: "claude-sonnet-5-6".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.25,
                max_tokens: 4096,
                json_mode: true,
                thinking_level: Some(ThinkingLevel::High),
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "{\"candidates\": []}");
        assert_eq!(resp.thinking_blocks.len(), 2);
        assert_eq!(resp.thinking_blocks[0]["signature"], "sig_abc123");
        assert_eq!(resp.thinking_blocks[1]["type"], "redacted_thinking");

        // Verify thinking blocks are echoed verbatim before tool_use on follow-up turns.
        let follow_up_msg = Message::assistant(
            "Checking file...",
            vec![ToolCall {
                id: "tu_1".into(),
                name: "read_file".into(),
                arguments: json!({ "path": "src/lib.rs" }),
                thought_signature: None,
            }],
        )
        .with_thinking_blocks(resp.thinking_blocks);

        let next_payload = provider.build_payload(&CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![
                Message::user("scout"),
                follow_up_msg,
                Message::tool_result("tu_1", "read_file", "fn main() {}"),
            ],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: false,
            thinking_level: Some(ThinkingLevel::High),
        });
        let assistant_blocks = next_payload["messages"][1]["content"].as_array().unwrap();
        assert_eq!(assistant_blocks[0]["type"], "thinking");
        assert_eq!(assistant_blocks[0]["signature"], "sig_abc123");
        assert_eq!(assistant_blocks[1]["type"], "redacted_thinking");
        assert_eq!(assistant_blocks[2]["type"], "text");
        assert_eq!(assistant_blocks[3]["type"], "tool_use");
    }

    #[test]
    fn merges_user_turn_following_tool_results_into_single_user_message() {
        let provider =
            AnthropicProvider::new("https://example.test", "test-key".into(), 30).unwrap();

        let payload = provider.build_payload(&CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![
                Message::system("system instructions"),
                Message::user("initial scout prompt"),
                Message::assistant(
                    "",
                    vec![
                        ToolCall {
                            id: "tu_1".into(),
                            name: "read_file".into(),
                            arguments: json!({ "path": "Cargo.toml" }),
                            thought_signature: None,
                        },
                        ToolCall {
                            id: "tu_2".into(),
                            name: "list_files".into(),
                            arguments: json!({ "path": "src" }),
                            thought_signature: None,
                        },
                    ],
                ),
                Message::tool_result("tu_1", "read_file", "[package]\nname = \"issuefox\""),
                Message::tool_result("tu_2", "list_files", "lib.rs\nmain.rs"),
                Message::user("Tool budget reached. Now return ONLY the final JSON object."),
            ],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        });

        let messages = payload["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(messages[0]["content"], "initial scout prompt");
        assert_eq!(messages[1]["role"], "assistant");
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(
            messages[2]["content"],
            json!([
                {
                    "type": "tool_result",
                    "tool_use_id": "tu_1",
                    "content": "[package]\nname = \"issuefox\"",
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "tu_2",
                    "content": "lib.rs\nmain.rs",
                },
                {
                    "type": "text",
                    "text": "Tool budget reached. Now return ONLY the final JSON object.",
                },
            ])
        );
    }

    #[test]
    fn merges_consecutive_user_messages_into_single_user_message() {
        let provider =
            AnthropicProvider::new("https://example.test", "test-key".into(), 30).unwrap();

        let payload = provider.build_payload(&CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![
                Message::user("first part"),
                Message::user("second part"),
                Message::user("third part"),
            ],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.2,
            max_tokens: 1024,
            json_mode: false,
            thinking_level: None,
        });

        let messages = payload["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0]["role"], "user");
        assert_eq!(
            messages[0]["content"],
            json!([
                { "type": "text", "text": "first part" },
                { "type": "text", "text": "second part" },
                { "type": "text", "text": "third part" },
            ])
        );
    }

    #[test]
    fn emits_tool_choice_none_with_tools_and_omits_for_auto_or_empty() {
        use crate::llm::ToolSpec;

        let provider =
            AnthropicProvider::new("https://example.test", "test-key".into(), 30).unwrap();
        let tool = ToolSpec {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
        };

        // ToolChoice::None with non-empty tools emits both "tools" and "tool_choice": {"type": "none"}
        let none_payload = provider.build_payload(&CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![
                Message::user("initial scout prompt"),
                Message::assistant(
                    "",
                    vec![ToolCall {
                        id: "tu_1".into(),
                        name: "read_file".into(),
                        arguments: json!({ "path": "Cargo.toml" }),
                        thought_signature: None,
                    }],
                ),
                Message::tool_result("tu_1", "read_file", "[package]"),
                Message::user("Tool budget reached. Return JSON only."),
            ],
            tools: vec![tool.clone()],
            tool_choice: ToolChoice::None,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        });
        assert_eq!(none_payload["tools"].as_array().unwrap().len(), 1);
        assert_eq!(none_payload["tools"][0]["name"], "read_file");
        assert_eq!(none_payload["tool_choice"], json!({ "type": "none" }));

        // ToolChoice::Auto with non-empty tools emits "tools" and omits "tool_choice"
        let auto_payload = provider.build_payload(&CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![Message::user("inspect")],
            tools: vec![tool],
            tool_choice: ToolChoice::Auto,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: false,
            thinking_level: None,
        });
        assert_eq!(auto_payload["tools"].as_array().unwrap().len(), 1);
        assert!(auto_payload.get("tool_choice").is_none());

        // Empty tools never emits "tools" or "tool_choice", even if ToolChoice::None is set
        let empty_payload = provider.build_payload(&CompletionRequest {
            model: "claude-sonnet-5-6".into(),
            messages: vec![Message::user("inspect")],
            tools: vec![],
            tool_choice: ToolChoice::None,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        });
        assert!(empty_payload.get("tools").is_none());
        assert!(empty_payload.get("tool_choice").is_none());
    }
}
