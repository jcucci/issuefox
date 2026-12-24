use std::process::Command;

use serde_json::json;
use tempfile::tempdir;
use wiremock::matchers::{body_string_contains, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use issuefox_core::ci::{CiCreationParams, ScanReport, render_markdown, run_ci_creation};
use issuefox_core::config::{Config, ProviderConfig, ProviderKind};
use issuefox_core::git::ScopeSelection;
use issuefox_core::llm::TokenUsage;
use issuefox_core::pipeline::{ProgressEvent, ScanPipelineOptions, run_scan_pipeline};
use issuefox_core::scoring::Quadrant;
use issuefox_core::tracker::github::GitHubTracker;

fn git(dir: &std::path::Path, args: &[&str]) {
    let out = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .expect("git failed");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[tokio::test]
async fn end_to_end_pipeline_with_tool_call_scoring_and_ci_creation() {
    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("README.md"), "# Sample Service\n").unwrap();
    std::fs::write(
        dir.path().join("parser.rs"),
        "pub fn parse_port(s: &str) -> u16 { s.parse().unwrap() }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("parser.rs"),
        "pub fn parse_port(s: &str) -> u16 { s.parse().unwrap() }\npub fn parse_timeout(s: &str) -> u64 { s.parse().unwrap() }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add timeout parser"]);

    let llm_server = MockServer::start().await;

    // Scout Turn 1: read_file tool call
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": null,
                    "tool_calls": [{
                        "id": "call_read_1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": "{\"path\":\"parser.rs\"}"
                        }
                    }]
                }
            }],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 50
            }
        })))
        .up_to_n_times(1)
        .mount(&llm_server)
        .await;

    // Scout Turn 2: 2 candidates
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .and(body_string_contains("parse_timeout"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "candidates": [
                            {
                                "id": "c1",
                                "title": "Replace panicking unwrap() in parse_timeout with Result",
                                "category": "bugs",
                                "summary": "parse_timeout panics on invalid user input instead of returning a typed error.",
                                "why_it_matters": "Invalid env or config values crash the CLI at startup.",
                                "evidence": ["parser.rs:2 (parse_timeout)"],
                                "acceptance_criteria": [
                                    "Return Result<u64, ParseIntError> from parse_timeout",
                                    "Add unit tests for non-numeric and empty input"
                                ],
                                "related_issue": null
                            },
                            {
                                "id": "c2",
                                "title": "Rewrite parser into a generic trait hierarchy",
                                "category": "tech-debt",
                                "summary": "Introduce a generic Parser<T> abstraction.",
                                "why_it_matters": "Theoretical extensibility.",
                                "evidence": ["parser.rs:1-2"],
                                "acceptance_criteria": ["Define Parser trait"],
                                "related_issue": null
                            }
                        ]
                    })).unwrap()
                }
            }],
            "usage": {
                "prompt_tokens": 700,
                "completion_tokens": 150
            }
        })))
        .up_to_n_times(1)
        .mount(&llm_server)
        .await;

    // Skeptic pass
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Skeptic"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "ratings": [
                            {
                                "candidate_id": "c1",
                                "keep": true,
                                "human_value": 9,
                                "ai_readiness": 9,
                                "duplicate_of": null,
                                "witty_rationale": "One bad env var away from a Friday pager alert.",
                                "critique_notes": "Concrete crash risk with tiny, testable fix."
                            },
                            {
                                "candidate_id": "c2",
                                "keep": true,
                                "human_value": 3,
                                "ai_readiness": 5,
                                "duplicate_of": null,
                                "witty_rationale": "Classic premature abstraction for two one-liners.",
                                "critique_notes": "Unnecessary complexity."
                            }
                        ]
                    })).unwrap()
                }
            }],
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 100
            }
        })))
        .mount(&llm_server)
        .await;

    let gh_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues"))
        .and(query_param("state", "open"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&gh_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues"))
        .and(query_param("state", "closed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .mount(&gh_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "number": 101,
            "html_url": "https://github.com/octo/sample/issues/101",
            "title": "Replace panicking unwrap() in parse_timeout with Result"
        })))
        .expect(1)
        .mount(&gh_server)
        .await;

    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Ollama,
            model: Some("qwen2.5-coder:14b".into()),
            base_url: Some(format!("{}/v1", llm_server.uri())),
            max_tool_turns: 4,
            timeout_secs: 30,
            ..ProviderConfig::default()
        },
        ..Config::default()
    };

    let tracker =
        GitHubTracker::new(gh_server.uri(), "octo/sample", Some("ghp_test".into())).unwrap();

    let mut events = Vec::new();
    let out = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: true,
            tracker: Some(&tracker),
        },
        |ev| events.push(ev),
    )
    .await
    .unwrap();

    assert!(!out.empty_scope);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, ProgressEvent::RunningScout { .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::Completed {
            suggestion_count: 1,
            token_usage: TokenUsage {
                input_tokens: 1500,
                output_tokens: 300,
            },
            estimated_cost_usd: None,
        }
    )));
    assert_eq!(
        out.scout_usage,
        TokenUsage {
            input_tokens: 1200,
            output_tokens: 200,
        }
    );
    assert_eq!(
        out.skeptic_usage,
        TokenUsage {
            input_tokens: 300,
            output_tokens: 100,
        }
    );
    assert_eq!(
        out.token_usage,
        TokenUsage {
            input_tokens: 1500,
            output_tokens: 300,
        }
    );
    assert_eq!(out.estimated_cost_usd, None);
    assert_eq!(out.suggestions.len(), 1);
    assert_eq!(out.suggestions[0].quadrant, Quadrant::PrimeBotSnack);

    let base_labels = vec!["issuefox".to_string()];
    let (created, below, capped) = run_ci_creation(&CiCreationParams {
        suggestions: &out.suggestions,
        existing_issues: &out.existing_issues,
        ci: &config.ci,
        base_labels: &base_labels,
        head_sha: &out.scope.head_sha,
        scope_label: &out.scope.label,
        dry_run: false,
        tracker: Some(&tracker),
    })
    .await
    .unwrap();

    assert_eq!(created.len(), 1);
    assert_eq!(created[0].number, 101);

    let report = ScanReport {
        scope: out.scope.label,
        head_sha: out.scope.head_sha,
        provider: "ollama".into(),
        model: out.scout_model,
        scorer_model: out.scorer_model,
        dry_run: false,
        suggestions: out.suggestions,
        created,
        below_ci_threshold: below,
        capped_by_max_create: capped,
        token_usage: out.token_usage,
        estimated_cost_usd: out.estimated_cost_usd,
    };
    let md = render_markdown(&report);
    assert!(md.contains("Prime Bot Snack"));
    assert!(md.contains("#101"));
    assert!(md.contains("**Token usage:** 1,500 input / 300 output (1,800 total)"));
}

#[tokio::test]
async fn pipeline_recovers_from_429_and_computes_models_dev_cost_estimate() {
    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("lib.rs"), "pub fn init() {}\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("lib.rs"),
        "pub fn init() {}\npub fn parse(v: &str) -> i32 { v.parse().unwrap() }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add parse"]);

    let llm_server = MockServer::start().await;
    let catalog_server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/api.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "openai": {
                "id": "openai",
                "name": "OpenAI",
                "models": {
                    "gpt-scout": {
                        "id": "gpt-scout",
                        "name": "GPT Scout",
                        "cost": { "input": 4.0, "output": 16.0 }
                    },
                    "gpt-scorer": {
                        "id": "gpt-scorer",
                        "name": "GPT Scorer",
                        "cost": { "input": 1.0, "output": 4.0 }
                    }
                }
            }
        })))
        .expect(1)
        .mount(&catalog_server)
        .await;

    // Scout first attempt hits 429, second attempt succeeds
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "0")
                .set_body_string("rate limited"),
        )
        .up_to_n_times(1)
        .expect(1)
        .mount(&llm_server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "candidates": [{
                            "id": "c1",
                            "title": "Handle parse error in parse()",
                            "category": "bugs",
                            "summary": "parse() calls unwrap() on user input.",
                            "why_it_matters": "Panics on malformed input.",
                            "evidence": ["lib.rs:2 (parse)"],
                            "acceptance_criteria": ["Return Result<i32, ParseIntError>"],
                            "related_issue": null
                        }]
                    })).unwrap()
                }
            }],
            "usage": {
                "prompt_tokens": 10_000,
                "completion_tokens": 1_000
            }
        })))
        .expect(1)
        .mount(&llm_server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Skeptic"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "ratings": [{
                            "candidate_id": "c1",
                            "keep": true,
                            "human_value": 8,
                            "ai_readiness": 9,
                            "duplicate_of": null,
                            "witty_rationale": "Unwrap today, panic tomorrow.",
                            "critique_notes": "Clear bug fix."
                        }]
                    })).unwrap()
                }
            }],
            "usage": {
                "prompt_tokens": 2_000,
                "completion_tokens": 500
            }
        })))
        .expect(1)
        .mount(&llm_server)
        .await;

    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Openai,
            model: Some("gpt-scout".into()),
            scorer_model: Some("gpt-scorer".into()),
            base_url: Some(format!("{}/v1", llm_server.uri())),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            supports_tools: false,
            timeout_secs: 30,
            catalog_url: format!("{}/api.json", catalog_server.uri()),
            ..ProviderConfig::default()
        },
        ..Config::default()
    };

    let out = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: false,
            tracker: None,
        },
        |_| {},
    )
    .await
    .unwrap();

    assert_eq!(
        out.token_usage,
        TokenUsage {
            input_tokens: 12_000,
            output_tokens: 1_500,
        }
    );
    // Scout: (10_000 * 4 + 1_000 * 16) / 1e6 = 0.056
    // Skeptic: (2_000 * 1 + 500 * 4) / 1e6 = 0.004
    // Total: 0.060
    let cost = out.estimated_cost_usd.expect("expected estimated cost");
    assert!((cost - 0.060).abs() < 1e-9, "unexpected cost: {cost}");

    let report = ScanReport {
        scope: out.scope.label,
        head_sha: out.scope.head_sha,
        provider: "openai".into(),
        model: out.scout_model,
        scorer_model: out.scorer_model,
        dry_run: true,
        suggestions: out.suggestions,
        created: vec![],
        below_ci_threshold: 0,
        capped_by_max_create: 0,
        token_usage: out.token_usage,
        estimated_cost_usd: out.estimated_cost_usd,
    };
    let md = render_markdown(&report);
    assert!(md.contains("**Token usage:** 12,000 input / 1,500 output (13,500 total)"));
    assert!(md.contains("**Estimated cost:** $0.0600"));
}
