use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::llm::{
    CompletionRequest, CompletionResponse, LlmProvider, Role, TokenUsage, ToolCall, send_with_retry,
};

pub struct AnthropicProvider {
    client: Client,
    base_url: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<AnthropicBlock>,
    #[serde(default)]
    usage: Option<AnthropicUsage>,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
enum AnthropicBlock {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "tool_use")]
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    #[serde(other)]
    Other,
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
}

#[async_trait]
impl LlmProvider for AnthropicProvider {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let url = format!("{}/v1/messages", self.base_url);

        let mut system_parts = Vec::new();
        let mut encoded_messages: Vec<Value> = Vec::new();

        for msg in &req.messages {
            match msg.role {
                Role::System => system_parts.push(msg.content.clone()),
                Role::User => encoded_messages.push(json!({
                    "role": "user",
                    "content": msg.content,
                })),
                Role::Assistant => {
                    let mut blocks = Vec::new();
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
                    if let Some(last) = encoded_messages.last_mut()
                        && last.get("role").and_then(Value::as_str) == Some("user")
                        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
                    {
                        arr.push(result_block);
                    } else {
                        encoded_messages.push(json!({
                            "role": "user",
                            "content": [result_block],
                        }));
                    }
                }
            }
        }

        let mut payload = json!({
            "model": req.model,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "messages": encoded_messages,
        });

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
        }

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
        for block in parsed.content {
            match block {
                AnthropicBlock::Text { text } => text_parts.push(text),
                AnthropicBlock::ToolUse { id, name, input } => {
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments: input,
                    });
                }
                AnthropicBlock::Other => {}
            }
        }

        let usage = parsed.usage.and_then(|u| {
            if u.input_tokens.is_none() && u.output_tokens.is_none() {
                None
            } else {
                Some(TokenUsage {
                    input_tokens: u.input_tokens.unwrap_or(0),
                    output_tokens: u.output_tokens.unwrap_or(0),
                })
            }
        });

        Ok(CompletionResponse {
            content: text_parts.join("\n"),
            tool_calls,
            usage,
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
                temperature: 0.1,
                max_tokens: 1024,
                json_mode: false,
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
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "ok");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 200,
                output_tokens: 40,
            })
        );
    }
}
