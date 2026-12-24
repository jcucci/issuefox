use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::llm::{
    CompletionRequest, CompletionResponse, LlmProvider, Message, Role, TokenUsage, ToolCall,
    send_with_retry,
};

pub struct OpenAiCompatProvider {
    label: &'static str,
    client: Client,
    base_url: String,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: Option<u64>,
    #[serde(default)]
    completion_tokens: Option<u64>,
    #[serde(default)]
    input_tokens: Option<u64>,
    #[serde(default)]
    output_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessageResponse,
}

#[derive(Debug, Deserialize)]
struct ChatMessageResponse {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<RawToolCall>,
}

#[derive(Debug, Deserialize)]
struct RawToolCall {
    id: Option<String>,
    function: RawFunctionCall,
}

#[derive(Debug, Deserialize)]
struct RawFunctionCall {
    name: String,
    arguments: Value,
}

impl OpenAiCompatProvider {
    pub fn new(
        label: &'static str,
        base_url: impl Into<String>,
        api_key: Option<String>,
        timeout_secs: u64,
        openrouter_headers: bool,
    ) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        if let Some(key) = api_key
            && !key.trim().is_empty()
        {
            let val = HeaderValue::from_str(&format!("Bearer {}", key.trim()))
                .context("Invalid Authorization header value")?;
            headers.insert(AUTHORIZATION, val);
        }

        if openrouter_headers {
            headers.insert(
                "HTTP-Referer",
                HeaderValue::from_static("https://github.com/issuefox/issuefox"),
            );
            headers.insert("X-Title", HeaderValue::from_static("issuefox"));
        }

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .context("Failed to initialize OpenAI-compatible HTTP client")?;

        Ok(Self {
            label,
            client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
        })
    }

    fn build_payload(&self, req: &CompletionRequest, use_json_format: bool) -> Value {
        let messages: Vec<Value> = req.messages.iter().map(encode_message).collect();

        let mut payload = json!({
            "model": req.model,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        });

        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                    })
                })
                .collect();
            payload["tools"] = Value::Array(tools);
            payload["tool_choice"] = json!("auto");
        } else if use_json_format && req.json_mode {
            payload["response_format"] = json!({ "type": "json_object" });
        }

        payload
    }
}

fn encode_message(m: &Message) -> Value {
    match m.role {
        Role::System => json!({ "role": "system", "content": m.content }),
        Role::User => json!({ "role": "user", "content": m.content }),
        Role::Tool => json!({
            "role": "tool",
            "tool_call_id": m.tool_call_id.as_deref().unwrap_or("call_0"),
            "content": m.content,
        }),
        Role::Assistant => {
            if m.tool_calls.is_empty() {
                json!({ "role": "assistant", "content": m.content })
            } else {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": c.arguments.to_string(),
                            }
                        })
                    })
                    .collect();
                json!({
                    "role": "assistant",
                    "content": if m.content.is_empty() { Value::Null } else { Value::String(m.content.clone()) },
                    "tool_calls": calls,
                })
            }
        }
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatProvider {
    async fn complete(&self, req: &CompletionRequest) -> Result<CompletionResponse> {
        let url = format!("{}/chat/completions", self.base_url);
        let payload = self.build_payload(req, true);

        let resp = send_with_retry(self.label, || self.client.post(&url).json(&payload))
            .await
            .with_context(|| {
                if self.base_url.contains("localhost") || self.base_url.contains("127.0.0.1") {
                    format!(
                        "Failed to connect to local LLM server at {}. Make sure Ollama, LM Studio, or your local OpenAI-compatible server is running.",
                        self.base_url
                    )
                } else {
                    format!("HTTP request to {} failed", url)
                }
            })?;

        // Some local servers reject response_format: json_object; retry cleanly without it.
        let resp =
            if resp.status() == StatusCode::BAD_REQUEST && req.json_mode && req.tools.is_empty() {
                let err_body = resp.text().await.unwrap_or_default();
                if err_body.to_ascii_lowercase().contains("response_format") {
                    let fallback_payload = self.build_payload(req, false);
                    send_with_retry(self.label, || {
                        self.client.post(&url).json(&fallback_payload)
                    })
                    .await
                    .with_context(|| format!("Fallback HTTP request to {} failed", url))?
                } else {
                    anyhow::bail!("{} API returned 400 Bad Request: {}", self.label, err_body);
                }
            } else {
                resp
            };

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!("{} API returned {}: {}", self.label, status, text);
        }

        let parsed: ChatCompletionResponse = resp
            .json()
            .await
            .with_context(|| format!("Failed to parse {} chat completion JSON", self.label))?;

        let choice = parsed
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| anyhow::anyhow!("{} returned empty choices array", self.label))?;

        let tool_calls = choice
            .message
            .tool_calls
            .into_iter()
            .enumerate()
            .map(|(i, tc)| {
                let arguments = match tc.function.arguments {
                    Value::String(s) => serde_json::from_str(&s).unwrap_or_else(|_| json!({})),
                    other => other,
                };
                ToolCall {
                    id: tc.id.unwrap_or_else(|| format!("call_{i}")),
                    name: tc.function.name,
                    arguments,
                }
            })
            .collect();

        let usage = parsed.usage.and_then(|u| {
            let input = u.prompt_tokens.or(u.input_tokens);
            let output = u.completion_tokens.or(u.output_tokens);
            if input.is_none() && output.is_none() {
                None
            } else {
                Some(TokenUsage {
                    input_tokens: input.unwrap_or(0),
                    output_tokens: output.unwrap_or(0),
                })
            }
        });

        Ok(CompletionResponse {
            content: choice.message.content.unwrap_or_default(),
            tool_calls,
            usage,
        })
    }

    fn name(&self) -> &'static str {
        self.label
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn handles_local_ollama_without_api_key_and_parses_tool_calls() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{\"path\":\"src/main.rs\"}"
                            }
                        }]
                    }
                }],
                "usage": {
                    "prompt_tokens": 321,
                    "completion_tokens": 45
                }
            })))
            .mount(&server)
            .await;

        let provider =
            OpenAiCompatProvider::new("ollama", format!("{}/v1", server.uri()), None, 30, false)
                .unwrap();

        let resp = provider
            .complete(&CompletionRequest {
                model: "qwen2.5-coder:14b".into(),
                messages: vec![Message::user("inspect")],
                tools: vec![],
                temperature: 0.2,
                max_tokens: 1024,
                json_mode: false,
            })
            .await
            .unwrap();

        assert_eq!(resp.tool_calls.len(), 1);
        assert_eq!(resp.tool_calls[0].name, "read_file");
        assert_eq!(resp.tool_calls[0].arguments["path"], "src/main.rs");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 321,
                output_tokens: 45,
            })
        );
    }

    #[tokio::test]
    async fn retries_on_429_and_503_before_succeeding() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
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
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("retry-after", "0")
                    .set_body_string("temporarily unavailable"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": { "content": "recovered" }
                }],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 25
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let provider = OpenAiCompatProvider::new(
            "openai",
            format!("{}/v1", server.uri()),
            Some("test-key".into()),
            30,
            false,
        )
        .unwrap();

        let resp = provider
            .complete(&CompletionRequest {
                model: "gpt-6.2-sol".into(),
                messages: vec![Message::user("hi")],
                tools: vec![],
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "recovered");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 100,
                output_tokens: 25,
            })
        );
    }

    #[tokio::test]
    async fn stops_after_max_retries_on_persistent_503() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("retry-after", "0")
                    .set_body_string("still down"),
            )
            .expect(4)
            .mount(&server)
            .await;

        let provider = OpenAiCompatProvider::new(
            "openai",
            format!("{}/v1", server.uri()),
            Some("test-key".into()),
            30,
            false,
        )
        .unwrap();

        let err = provider
            .complete(&CompletionRequest {
                model: "gpt-6.2-sol".into(),
                messages: vec![Message::user("hi")],
                tools: vec![],
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
            })
            .await
            .unwrap_err();

        assert!(err.to_string().contains("503"));
    }

    #[tokio::test]
    async fn parses_usage_when_both_prompt_and_input_tokens_are_present() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": { "content": "ok" }
                }],
                "usage": {
                    "prompt_tokens": 250,
                    "completion_tokens": 75,
                    "input_tokens": 250,
                    "output_tokens": 75
                }
            })))
            .mount(&server)
            .await;

        let provider = OpenAiCompatProvider::new(
            "openrouter",
            format!("{}/v1", server.uri()),
            Some("test-key".into()),
            30,
            true,
        )
        .unwrap();

        let resp = provider
            .complete(&CompletionRequest {
                model: "openai/gpt-6.2-sol".into(),
                messages: vec![Message::user("hi")],
                tools: vec![],
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
            })
            .await
            .unwrap();

        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 250,
                output_tokens: 75,
            })
        );
    }
}
