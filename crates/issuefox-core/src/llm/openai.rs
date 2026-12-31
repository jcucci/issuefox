use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::config::ThinkingLevel;
use crate::llm::{
    CompletionRequest, CompletionResponse, LlmProvider, Message, Role, TokenUsage, ToolCall,
    ToolChoice, send_with_retry,
};

pub struct OpenAiCompatProvider {
    label: &'static str,
    client: Client,
    base_url: String,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PayloadOptions {
    pub use_json_format: bool,
    pub include_thinking: bool,
    pub use_max_completion_tokens: bool,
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
    #[serde(default)]
    prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    input_tokens_details: Option<PromptTokensDetails>,
    #[serde(default)]
    completion_tokens_details: Option<CompletionTokensDetails>,
    #[serde(default)]
    output_tokens_details: Option<CompletionTokensDetails>,
}

#[derive(Debug, Deserialize)]
struct PromptTokensDetails {
    #[serde(default)]
    cached_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct CompletionTokensDetails {
    #[serde(default)]
    reasoning_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessageResponse,
    #[serde(default)]
    finish_reason: Option<String>,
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

    pub(crate) fn build_payload(&self, req: &CompletionRequest, opts: PayloadOptions) -> Value {
        let messages: Vec<Value> = req.messages.iter().map(encode_message).collect();
        let active_thinking = if opts.include_thinking {
            req.thinking_level
        } else {
            None
        };

        let mut payload = json!({
            "model": req.model,
            "messages": messages,
        });

        // OpenAI reasoning models reject `max_tokens` and require `max_completion_tokens`.
        if opts.use_max_completion_tokens {
            payload["max_completion_tokens"] = json!(req.max_tokens);
        } else {
            payload["max_tokens"] = json!(req.max_tokens);
        }

        match active_thinking {
            None => {
                payload["temperature"] = json!(req.temperature);
            }
            Some(ThinkingLevel::Off) => {
                payload["temperature"] = json!(req.temperature);
                payload["reasoning_effort"] = json!("none");
            }
            Some(level @ (ThinkingLevel::Low | ThinkingLevel::Medium | ThinkingLevel::High)) => {
                // OpenAI reasoning models reject custom temperature alongside active reasoning_effort.
                payload["reasoning_effort"] = json!(level.as_str());
            }
        }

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
            payload["tool_choice"] = match req.tool_choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
            };
        }

        if opts.use_json_format && allows_json_format(req) {
            payload["response_format"] = json!({ "type": "json_object" });
        }

        payload
    }
}

fn allows_json_format(req: &CompletionRequest) -> bool {
    req.json_mode && (req.tools.is_empty() || req.tool_choice == ToolChoice::None)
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
        let mut opts = PayloadOptions {
            use_json_format: true,
            include_thinking: true,
            use_max_completion_tokens: self.label == "openai" && req.thinking_level.is_some(),
        };

        let resp = loop {
            let payload = self.build_payload(req, opts);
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

            // Some local or non-reasoning endpoints reject response_format, reasoning_effort,
            // or max_completion_tokens; strip the unsupported parameter and retry cleanly.
            if resp.status() == StatusCode::BAD_REQUEST {
                let err_body = resp.text().await.unwrap_or_default();
                let err_lower = err_body.to_ascii_lowercase();

                if opts.use_json_format
                    && allows_json_format(req)
                    && err_lower.contains("response_format")
                {
                    opts.use_json_format = false;
                    continue;
                }

                if opts.include_thinking
                    && req.thinking_level.is_some()
                    && err_lower.contains("reasoning_effort")
                {
                    opts.include_thinking = false;
                    continue;
                }

                if opts.use_max_completion_tokens && err_lower.contains("max_completion_tokens") {
                    opts.use_max_completion_tokens = false;
                    continue;
                }

                anyhow::bail!("{} API returned 400 Bad Request: {}", self.label, err_body);
            }

            break resp;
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
                    thought_signature: None,
                }
            })
            .collect();

        let usage = parsed.usage.and_then(|u| {
            let input = u.prompt_tokens.or(u.input_tokens);
            let output = u.completion_tokens.or(u.output_tokens);
            let cached = u
                .prompt_tokens_details
                .as_ref()
                .and_then(|d| d.cached_tokens)
                .or_else(|| {
                    u.input_tokens_details
                        .as_ref()
                        .and_then(|d| d.cached_tokens)
                });
            let reasoning = u
                .completion_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
                .or_else(|| {
                    u.output_tokens_details
                        .as_ref()
                        .and_then(|d| d.reasoning_tokens)
                });
            if input.is_none() && output.is_none() && cached.is_none() && reasoning.is_none() {
                None
            } else {
                Some(TokenUsage {
                    input_tokens: input.unwrap_or(0),
                    output_tokens: output.unwrap_or(0),
                    thoughts_tokens: reasoning.unwrap_or(0),
                    cached_input_tokens: cached.unwrap_or(0),
                })
            }
        });

        Ok(CompletionResponse {
            content: choice.message.content.unwrap_or_default(),
            tool_calls,
            thinking_blocks: Vec::new(),
            usage,
            finish_reason: choice.finish_reason,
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
                tool_choice: ToolChoice::Auto,
                temperature: 0.2,
                max_tokens: 1024,
                json_mode: false,
                thinking_level: None,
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
                thoughts_tokens: 0,
                cached_input_tokens: 0,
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
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "recovered");
        assert_eq!(
            resp.usage,
            Some(TokenUsage {
                input_tokens: 100,
                output_tokens: 25,
                thoughts_tokens: 0,
                cached_input_tokens: 0,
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
                tool_choice: ToolChoice::Auto,
                temperature: 0.1,
                max_tokens: 256,
                json_mode: false,
                thinking_level: None,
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
                    "output_tokens": 75,
                    "prompt_tokens_details": {
                        "cached_tokens": 120
                    },
                    "completion_tokens_details": {
                        "reasoning_tokens": 40
                    }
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
                input_tokens: 250,
                output_tokens: 75,
                thoughts_tokens: 40,
                cached_input_tokens: 120,
            })
        );
    }

    #[test]
    fn serializes_reasoning_effort_and_omits_when_unset() {
        let cloud = OpenAiCompatProvider::new(
            "openai",
            "https://api.openai.com/v1",
            Some("sk-test".into()),
            30,
            false,
        )
        .unwrap();
        let local =
            OpenAiCompatProvider::new("ollama", "http://localhost:11434/v1", None, 30, false)
                .unwrap();

        let make_req = |thinking_level| CompletionRequest {
            model: "gpt-6.2-sol".into(),
            messages: vec![Message::user("inspect")],
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            temperature: 0.2,
            max_tokens: 2048,
            json_mode: false,
            thinking_level,
        };

        let default_opts = |use_max_completion_tokens| PayloadOptions {
            use_json_format: true,
            include_thinking: true,
            use_max_completion_tokens,
        };

        // Omitted cleanly when unset for both cloud and local servers.
        let cloud_unset = cloud.build_payload(&make_req(None), default_opts(false));
        assert!(cloud_unset.get("reasoning_effort").is_none());
        assert!(cloud_unset.get("temperature").is_some());
        assert_eq!(cloud_unset["max_tokens"], json!(2048));
        assert!(cloud_unset.get("max_completion_tokens").is_none());

        let local_unset = local.build_payload(&make_req(None), default_opts(false));
        assert!(local_unset.get("reasoning_effort").is_none());
        assert!(local_unset.get("temperature").is_some());
        assert_eq!(local_unset["max_tokens"], json!(2048));

        let off = cloud.build_payload(&make_req(Some(ThinkingLevel::Off)), default_opts(true));
        assert_eq!(off["reasoning_effort"], json!("none"));
        assert!(off.get("temperature").is_some());
        assert_eq!(off["max_completion_tokens"], json!(2048));
        assert!(off.get("max_tokens").is_none());

        for (level, expected) in [
            (ThinkingLevel::Low, "low"),
            (ThinkingLevel::Medium, "medium"),
            (ThinkingLevel::High, "high"),
        ] {
            let payload = cloud.build_payload(&make_req(Some(level)), default_opts(true));
            assert_eq!(payload["reasoning_effort"], json!(expected));
            assert_eq!(payload["max_completion_tokens"], json!(2048));
            assert!(payload.get("max_tokens").is_none());
            assert!(
                payload.get("temperature").is_none(),
                "temperature must be omitted when OpenAI reasoning_effort is active"
            );
        }

        // Local servers keep max_tokens even if thinking_level is explicitly set.
        let local_high =
            local.build_payload(&make_req(Some(ThinkingLevel::High)), default_opts(false));
        assert_eq!(local_high["max_tokens"], json!(2048));
        assert!(local_high.get("max_completion_tokens").is_none());
    }

    #[tokio::test]
    async fn sends_reasoning_effort_on_wire_for_openai_and_omits_for_local_when_unset() {
        use wiremock::matchers::body_partial_json;

        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({
                "model": "gpt-6.2-sol",
                "reasoning_effort": "high",
                "max_completion_tokens": 4096
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "content": "ok-cloud" } }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let cloud = OpenAiCompatProvider::new(
            "openai",
            format!("{}/v1", server.uri()),
            Some("test-key".into()),
            30,
            false,
        )
        .unwrap();

        let resp = cloud
            .complete(&CompletionRequest {
                model: "gpt-6.2-sol".into(),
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
        assert_eq!(resp.content, "ok-cloud");

        let local_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "content": "ok-local" } }]
            })))
            .expect(1)
            .mount(&local_server)
            .await;

        let local = OpenAiCompatProvider::new(
            "ollama",
            format!("{}/v1", local_server.uri()),
            None,
            30,
            false,
        )
        .unwrap();

        let resp = local
            .complete(&CompletionRequest {
                model: "qwen2.5-coder:14b".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.2,
                max_tokens: 1024,
                json_mode: false,
                thinking_level: None,
            })
            .await
            .unwrap();
        assert_eq!(resp.content, "ok-local");

        let received = local_server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert!(body.get("reasoning_effort").is_none());
    }

    #[tokio::test]
    async fn retries_without_reasoning_effort_when_local_server_rejects_it() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_string("unknown field `reasoning_effort` in request"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "content": "fallback-ok" } }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let local =
            OpenAiCompatProvider::new("ollama", format!("{}/v1", server.uri()), None, 30, false)
                .unwrap();

        let resp = local
            .complete(&CompletionRequest {
                model: "qwen2.5-coder:14b".into(),
                messages: vec![Message::user("scout")],
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                temperature: 0.2,
                max_tokens: 1024,
                json_mode: false,
                thinking_level: Some(ThinkingLevel::High),
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "fallback-ok");
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        let second_body: Value = serde_json::from_slice(&received[1].body).unwrap();
        assert!(second_body.get("reasoning_effort").is_none());
        assert!(second_body.get("temperature").is_some());
    }

    #[tokio::test]
    async fn keeps_max_completion_tokens_when_openai_rejects_reasoning_effort_value() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(400).set_body_string(
                    "Unsupported value: 'reasoning_effort' does not support 'none'",
                ),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "content": "openai-fallback-ok" } }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let openai = OpenAiCompatProvider::new(
            "openai",
            format!("{}/v1", server.uri()),
            Some("test-key".into()),
            30,
            false,
        )
        .unwrap();

        let resp = openai
            .complete(&CompletionRequest {
                model: "gpt-6.3-astra".into(),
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

        assert_eq!(resp.content, "openai-fallback-ok");
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        let second_body: Value = serde_json::from_slice(&received[1].body).unwrap();
        assert!(second_body.get("reasoning_effort").is_none());
        assert_eq!(second_body["max_completion_tokens"], json!(4096));
        assert!(second_body.get("max_tokens").is_none());
    }

    #[test]
    fn serializes_tool_choice_none_with_tools_and_json_mode() {
        use crate::llm::ToolSpec;

        let provider = OpenAiCompatProvider::new(
            "openrouter",
            "https://openrouter.ai/api/v1",
            Some("sk-test".into()),
            30,
            true,
        )
        .unwrap();
        let tool = ToolSpec {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters: json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
        };
        let opts = PayloadOptions {
            use_json_format: true,
            include_thinking: true,
            use_max_completion_tokens: false,
        };
        let make_req = |tools, tool_choice| CompletionRequest {
            model: "anthropic/claude-sonnet-5".into(),
            messages: vec![Message::user("turn")],
            tools,
            tool_choice,
            temperature: 0.25,
            max_tokens: 4096,
            json_mode: true,
            thinking_level: None,
        };

        // ToolChoice::None with non-empty tools emits tools, tool_choice="none", and response_format
        let none_payload =
            provider.build_payload(&make_req(vec![tool.clone()], ToolChoice::None), opts);
        assert_eq!(none_payload["tools"].as_array().unwrap().len(), 1);
        assert_eq!(none_payload["tools"][0]["function"]["name"], "read_file");
        assert_eq!(none_payload["tool_choice"], json!("none"));
        assert_eq!(
            none_payload["response_format"],
            json!({ "type": "json_object" })
        );

        // ToolChoice::Auto with non-empty tools emits tool_choice="auto" and omits response_format
        let auto_payload = provider.build_payload(&make_req(vec![tool], ToolChoice::Auto), opts);
        assert_eq!(auto_payload["tools"].as_array().unwrap().len(), 1);
        assert_eq!(auto_payload["tool_choice"], json!("auto"));
        assert!(auto_payload.get("response_format").is_none());

        // Empty tools omits tools/tool_choice and preserves response_format when json_mode=true
        let empty_payload = provider.build_payload(&make_req(vec![], ToolChoice::None), opts);
        assert!(empty_payload.get("tools").is_none());
        assert!(empty_payload.get("tool_choice").is_none());
        assert_eq!(
            empty_payload["response_format"],
            json!({ "type": "json_object" })
        );
    }

    #[tokio::test]
    async fn retries_without_response_format_when_tool_choice_none_is_rejected() {
        use crate::llm::ToolSpec;

        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_string("response_format is not supported with tools on this model"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "content": "{\"candidates\": []}" } }]
            })))
            .expect(1)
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
                model: "anthropic/claude-sonnet-5".into(),
                messages: vec![Message::user("final turn")],
                tools: vec![ToolSpec {
                    name: "read_file".into(),
                    description: "Read a file".into(),
                    parameters: json!({ "type": "object" }),
                }],
                tool_choice: ToolChoice::None,
                temperature: 0.25,
                max_tokens: 4096,
                json_mode: true,
                thinking_level: None,
            })
            .await
            .unwrap();

        assert_eq!(resp.content, "{\"candidates\": []}");
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);

        let first_body: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(first_body["tool_choice"], json!("none"));
        assert_eq!(
            first_body["response_format"],
            json!({ "type": "json_object" })
        );

        let second_body: Value = serde_json::from_slice(&received[1].body).unwrap();
        assert_eq!(second_body["tools"].as_array().unwrap().len(), 1);
        assert_eq!(second_body["tool_choice"], json!("none"));
        assert!(second_body.get("response_format").is_none());
    }
}
