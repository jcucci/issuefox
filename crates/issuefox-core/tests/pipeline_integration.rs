use std::process::Command;

use serde_json::json;
use tempfile::tempdir;
use wiremock::matchers::{body_string_contains, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use issuefox_core::ci::{
    CiCreationParams, ScanReport, post_pr_comment, render_markdown, run_ci_creation,
};
use issuefox_core::config::{Config, ProviderConfig, ProviderKind, ThinkingLevel};
use issuefox_core::git::ScopeSelection;
use issuefox_core::llm::TokenUsage;
use issuefox_core::pipeline::{ProgressEvent, ScanPipelineOptions, run_scan_pipeline};
use issuefox_core::scoring::{
    Quadrant, ScoredSuggestion, format_fingerprint_marker, render_issue_comment_body,
};
use issuefox_core::tracker::github::GitHubTracker;
use issuefox_core::tracker::gitlab::GitLabTracker;
use issuefox_core::tracker::linear::LinearTracker;
use issuefox_core::tracker::{IssueTracker, PR_COMMENT_MARKER, build_tracker};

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
                thoughts_tokens: 0,
                cached_input_tokens: 0,
            },
            estimated_cost_usd: None,
        }
    )));
    assert_eq!(
        out.scout_usage,
        TokenUsage {
            input_tokens: 1200,
            output_tokens: 200,
            thoughts_tokens: 0,
            cached_input_tokens: 0,
        }
    );
    assert_eq!(
        out.skeptic_usage,
        TokenUsage {
            input_tokens: 300,
            output_tokens: 100,
            thoughts_tokens: 0,
            cached_input_tokens: 0,
        }
    );
    assert_eq!(
        out.token_usage,
        TokenUsage {
            input_tokens: 1500,
            output_tokens: 300,
            thoughts_tokens: 0,
            cached_input_tokens: 0,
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
        budget_guard_note: out.budget_guard_note,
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
            thoughts_tokens: 0,
            cached_input_tokens: 0,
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
        budget_guard_note: out.budget_guard_note,
    };
    let md = render_markdown(&report);
    assert!(md.contains("**Token usage:** 12,000 input / 1,500 output (13,500 total)"));
    assert!(md.contains("**Estimated cost:** $0.0600"));
}

#[tokio::test]
async fn sticky_pr_comment_create_then_update_in_ci_mode() {
    let gh_server = MockServer::start().await;

    // CI auto-creation posts only the 9/10 issue, leaving the 7/10 mid-tier suggestion for PR review.
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "number": 101,
            "html_url": "https://github.com/octo/sample/issues/101",
            "title": "Fix crash on empty config"
        })))
        .expect(1)
        .mount(&gh_server)
        .await;

    // Pass 1 (initial push): no existing sticky comment -> POST creates comment #9001.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&gh_server)
        .await;

    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .and(body_string_contains(PR_COMMENT_MARKER))
        .and(body_string_contains("<details>"))
        .and(body_string_contains("Fix crash on empty config"))
        .and(body_string_contains("Add edge-case test for empty header"))
        .and(body_string_contains("Suggested only"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "id": 9001,
            "html_url": "https://github.com/octo/sample/pull/42#issuecomment-9001"
        })))
        .expect(1)
        .mount(&gh_server)
        .await;

    // Pass 2 (force-push): sticky comment #9001 exists -> PATCH updates in place without spamming.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {
                "id": 9001,
                "body": format!("{PR_COMMENT_MARKER}\n## IssueFox Follow-Up Suggestions\n")
            }
        ])))
        .expect(1)
        .mount(&gh_server)
        .await;

    Mock::given(method("PATCH"))
        .and(path("/repos/octo/sample/issues/comments/9001"))
        .and(body_string_contains(PR_COMMENT_MARKER))
        .and(body_string_contains("def5678"))
        .and(body_string_contains(
            "No high-signal follow-up issues found",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": 9001,
            "html_url": "https://github.com/octo/sample/pull/42#issuecomment-9001"
        })))
        .expect(1)
        .mount(&gh_server)
        .await;

    let tracker =
        GitHubTracker::new(gh_server.uri(), "octo/sample", Some("ghp_test".into())).unwrap();

    let suggestions = vec![
        ScoredSuggestion {
            title: "Fix crash on empty config".into(),
            category: "bug".into(),
            summary: "Panics when config file is empty.".into(),
            why_it_matters: "Crashes CLI on startup.".into(),
            evidence: vec!["src/config.rs:42".into()],
            acceptance_criteria: vec!["Handle empty file gracefully".into()],
            related_issue: None,
            human_value: 9,
            ai_readiness: 8,
            quadrant: Quadrant::PrimeBotSnack,
            witty_rationale: "Empty files shouldn't ruin Friday.".into(),
            critique_notes: "Concrete crash.".into(),
            fingerprint: "fp-high-1".into(),
        },
        ScoredSuggestion {
            title: "Add edge-case test for empty header".into(),
            category: "tests".into(),
            summary: "Header parsing lacks a unit test for blank values.".into(),
            why_it_matters: "Prevents regressions during future refactors.".into(),
            evidence: vec!["src/http.rs:18".into()],
            acceptance_criteria: vec!["Add blank-header unit test".into()],
            related_issue: None,
            human_value: 7,
            ai_readiness: 9,
            quadrant: Quadrant::PrimeBotSnack,
            witty_rationale: "Cheap test, big peace of mind.".into(),
            critique_notes: "Good mid-tier follow-up.".into(),
            fingerprint: "fp-mid-1".into(),
        },
    ];

    let config = Config::default();
    let base_labels = vec!["issuefox".to_string()];
    let (created, below, capped) = run_ci_creation(&CiCreationParams {
        suggestions: &suggestions,
        existing_issues: &[],
        ci: &config.ci,
        base_labels: &base_labels,
        head_sha: "abc1234",
        scope_label: "range main..HEAD",
        dry_run: false,
        tracker: Some(&tracker),
    })
    .await
    .unwrap();

    assert_eq!(created.len(), 1);
    assert_eq!(below, 1);
    assert_eq!(capped, 0);

    let report_v1 = ScanReport {
        scope: "range main..HEAD".into(),
        head_sha: "abc1234".into(),
        provider: "antigravity".into(),
        model: "gemini-4-neon".into(),
        scorer_model: "gemini-4-hydrogen".into(),
        dry_run: false,
        suggestions,
        created,
        below_ci_threshold: below,
        capped_by_max_create: capped,
        token_usage: TokenUsage::default(),
        estimated_cost_usd: None,
        budget_guard_note: None,
    };

    let comment_v1 = post_pr_comment(&report_v1, 42, Some(&tracker))
        .await
        .unwrap()
        .expect("should post comment");
    assert_eq!(comment_v1.id, 9001);
    assert!(!comment_v1.updated);

    // Force-push pass: all findings resolved -> updates sticky comment in place.
    let report_v2 = ScanReport {
        scope: "range main..HEAD".into(),
        head_sha: "def5678".into(),
        provider: "antigravity".into(),
        model: "gemini-4-neon".into(),
        scorer_model: "gemini-4-hydrogen".into(),
        dry_run: false,
        suggestions: vec![],
        created: vec![],
        below_ci_threshold: 0,
        capped_by_max_create: 0,
        token_usage: TokenUsage::default(),
        estimated_cost_usd: None,
        budget_guard_note: None,
    };

    let comment_v2 = post_pr_comment(&report_v2, 42, Some(&tracker))
        .await
        .unwrap()
        .expect("should update comment");
    assert_eq!(comment_v2.id, 9001);
    assert!(comment_v2.updated);
}

#[tokio::test]
async fn pipeline_passes_distinct_thinking_levels_to_scout_and_skeptic_on_gemini() {
    use wiremock::matchers::body_partial_json;

    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("app.rs"), "pub fn run() {}\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("app.rs"),
        "pub fn run() { let _ = \"x\".parse::<u32>().unwrap(); }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add unwrap"]);

    let gemini_server = MockServer::start().await;

    // Keep background pricing catalog fetches isolated to localhost during tests.
    Mock::given(method("GET"))
        .and(path("/api.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&gemini_server)
        .await;

    // Stage 1 (Scout): gemini-4-neon with thinkingLevel = HIGH and scaled maxOutputTokens
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-4-neon:generateContent"))
        .and(wiremock::matchers::header(
            "x-goog-api-key",
            env!("CARGO_PKG_NAME"),
        ))
        .and(body_partial_json(json!({
            "generationConfig": {
                "maxOutputTokens": 20480,
                "thinkingConfig": { "thinkingLevel": "HIGH" }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": serde_json::to_string(&json!({
                            "candidates": [{
                                "id": "c1",
                                "title": "Avoid unwrap in run()",
                                "category": "bugs",
                                "summary": "run() panics via unwrap().",
                                "why_it_matters": "Avoid unexpected panics.",
                                "evidence": ["app.rs:1 (run)"],
                                "acceptance_criteria": ["Propagate parse error"],
                                "related_issue": null
                            }]
                        })).unwrap()
                    }]
                }
            }]
        })))
        .expect(1)
        .mount(&gemini_server)
        .await;

    // Stage 2 (Skeptic): gemini-4-hydrogen with thinkingLevel = LOW and scaled maxOutputTokens
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-4-hydrogen:generateContent"))
        .and(wiremock::matchers::header(
            "x-goog-api-key",
            env!("CARGO_PKG_NAME"),
        ))
        .and(body_partial_json(json!({
            "generationConfig": {
                "maxOutputTokens": 7168,
                "thinkingConfig": { "thinkingLevel": "LOW" }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": serde_json::to_string(&json!({
                            "ratings": [{
                                "candidate_id": "c1",
                                "keep": true,
                                "human_value": 8,
                                "ai_readiness": 9,
                                "duplicate_of": null,
                                "witty_rationale": "Unwrap is a ticking clock.",
                                "critique_notes": "Clean bug fix."
                            }]
                        })).unwrap()
                    }]
                }
            }]
        })))
        .expect(1)
        .mount(&gemini_server)
        .await;

    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Antigravity,
            model: Some("gemini-4-neon".into()),
            scorer_model: Some("gemini-4-hydrogen".into()),
            thinking_level: Some(ThinkingLevel::High),
            scorer_thinking_level: Some(ThinkingLevel::Low),
            base_url: Some(gemini_server.uri()),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            supports_tools: false,
            timeout_secs: 30,
            catalog_url: format!("{}/api.json", gemini_server.uri()),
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

    assert_eq!(out.suggestions.len(), 1);
    assert_eq!(out.suggestions[0].title, "Avoid unwrap in run()");
}

#[tokio::test]
async fn pipeline_applies_default_gemini_headroom_and_reports_truncated_finish_reason() {
    use wiremock::matchers::{body_partial_json, header};

    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("app.rs"), "pub fn run() {}\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("app.rs"),
        "pub fn run() { let _ = \"x\".parse::<u32>().unwrap(); }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add unwrap"]);

    let gemini_server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/api.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&gemini_server)
        .await;

    // Default thinking_level = None on gemini-4-neon bounds thinking to MEDIUM (12288)
    // and surfaces finish_reason + StageFailed telemetry when JSON is truncated.
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-4-neon:generateContent"))
        .and(header("x-goog-api-key", env!("CARGO_PKG_NAME")))
        .and(body_partial_json(json!({
            "generationConfig": {
                "maxOutputTokens": 12288,
                "thinkingConfig": { "thinkingLevel": "MEDIUM" }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [{ "text": "{\"candidates\": [{\"id\": \"c1\"" }]
                },
                "finishReason": "MAX_TOKENS"
            }],
            "usageMetadata": {
                "promptTokenCount": 12000,
                "cachedContentTokenCount": 4000,
                "candidatesTokenCount": 200,
                "thoughtsTokenCount": 8000
            }
        })))
        .expect(1)
        .mount(&gemini_server)
        .await;

    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Antigravity,
            thinking_level: None,
            scorer_thinking_level: None,
            base_url: Some(gemini_server.uri()),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            supports_tools: false,
            timeout_secs: 30,
            catalog_url: format!("{}/api.json", gemini_server.uri()),
            ..ProviderConfig::default()
        },
        ..Config::default()
    };

    let mut events = Vec::new();
    let err = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: false,
            tracker: None,
        },
        |ev| events.push(ev),
    )
    .await
    .err()
    .expect("truncated JSON should fail with finish_reason diagnostic");

    let msg = format!("{err:#}");
    assert!(
        msg.contains("finish_reason: MAX_TOKENS"),
        "expected finish_reason in Scout JSON error, got: {msg}"
    );
    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::StageFailed {
            stage,
            turns_completed: 1,
            token_usage: TokenUsage {
                input_tokens: 12_000,
                output_tokens: 8_200,
                thoughts_tokens: 8_000,
                cached_input_tokens: 4_000,
            },
            estimated_cost_usd: Some(_),
            ..
        } if stage == "scout"
    )));
}

#[tokio::test]
async fn pipeline_auto_disables_tools_and_clamps_context_from_cached_catalog_offline() {
    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("big.rs"), "pub fn init() {}\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    // Create a large diff (> 40,000 chars) so context clamping visibly truncates it.
    let mut big_content = String::from("pub fn init() {}\n");
    for i in 0..800 {
        big_content.push_str(&format!(
            "pub fn helper_{i:04}(x: &str) -> u32 {{ x.parse().unwrap() }}\n"
        ));
    }
    std::fs::write(dir.path().join("big.rs"), &big_content).unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add large module"]);

    // Write a cached models.dev.json for a small-context, non-tool-calling model.
    let cache_dir = tempdir().unwrap();
    std::fs::write(
        cache_dir.path().join("models.dev.json"),
        json!({
            "openai": {
                "id": "openai",
                "name": "OpenAI",
                "models": {
                    "o1-mini-test": {
                        "id": "o1-mini-test",
                        "name": "o1-mini test",
                        "tool_call": false,
                        "limit": { "context": 8192, "output": 4096 }
                    }
                }
            }
        })
        .to_string(),
    )
    .unwrap();

    // Catalog server expects ZERO requests (proving cached metadata is used offline without blocking).
    let catalog_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api.json"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(&catalog_server)
        .await;

    let llm_server = MockServer::start().await;

    // Scout returns valid single-shot candidates.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "candidates": [{
                            "id": "c1",
                            "title": "Avoid unwrap in helper_0000",
                            "category": "bugs",
                            "summary": "helper_0000 panics on parse error.",
                            "why_it_matters": "Invalid input crashes at runtime.",
                            "evidence": ["big.rs:2 (helper_0000)"],
                            "acceptance_criteria": ["Return Result instead of unwrap"],
                            "related_issue": null
                        }]
                    })).unwrap()
                }
            }]
        })))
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
                            "witty_rationale": "800 unwraps walk into production.",
                            "critique_notes": "Concrete crash risk."
                        }]
                    })).unwrap()
                }
            }]
        })))
        .mount(&llm_server)
        .await;

    // 1. Default config (supports_tools not forced): tools auto-disabled & context clamped to 24,576.
    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Openai,
            model: Some("o1-mini-test".into()),
            scorer_model: Some("o1-mini-test".into()),
            base_url: Some(format!("{}/v1", llm_server.uri())),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            supports_tools: true,
            supports_tools_explicit: false,
            max_context_chars: 120_000,
            timeout_secs: 30,
            catalog_url: format!("{}/api.json", catalog_server.uri()),
            catalog_cache_dir: Some(cache_dir.path().to_path_buf()),
            ..ProviderConfig::default()
        },
        ..Config::default()
    };

    let mut events = Vec::new();
    let out = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: false,
            tracker: None,
        },
        |ev| events.push(ev),
    )
    .await
    .unwrap();

    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::ToolsAutoDisabled { model, .. } if model == "o1-mini-test"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::ContextBudgetClamped {
            model,
            context_window: 8_192,
            configured_chars: 120_000,
            clamped_chars: 24_576,
        } if model == "o1-mini-test"
    )));
    // Clamped code budget is 80% of 24,576 (~19,661 chars) plus truncation marker.
    assert!(out.scope.diff_text.contains("[truncated]"));
    assert!(out.scope.diff_text.len() <= 24_576);

    let requests = llm_server.received_requests().await.unwrap();
    let scout_req = requests
        .iter()
        .find(|r| String::from_utf8_lossy(&r.body).contains("IssueFox Scout"))
        .expect("expected Scout request");
    let scout_json: serde_json::Value = serde_json::from_slice(&scout_req.body).unwrap();
    assert!(
        scout_json.get("tools").is_none(),
        "expected single-shot Scout request with no tools, got: {scout_json}"
    );

    // 2. Explicitly forced supports_tools = true: keeps tools enabled, still clamps context.
    let mut forced_config = config.clone();
    forced_config.provider.supports_tools_explicit = true;

    let mut forced_events = Vec::new();
    run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &forced_config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: false,
            tracker: None,
        },
        |ev| forced_events.push(ev),
    )
    .await
    .unwrap();

    assert!(
        !forced_events
            .iter()
            .any(|e| matches!(e, ProgressEvent::ToolsAutoDisabled { .. }))
    );
    assert!(
        forced_events
            .iter()
            .any(|e| matches!(e, ProgressEvent::ContextBudgetClamped { .. }))
    );

    let all_requests = llm_server.received_requests().await.unwrap();
    let forced_scout_req = all_requests
        .iter()
        .skip(requests.len())
        .find(|r| String::from_utf8_lossy(&r.body).contains("IssueFox Scout"))
        .expect("expected forced Scout request");
    let forced_scout_json: serde_json::Value =
        serde_json::from_slice(&forced_scout_req.body).unwrap();
    assert!(
        forced_scout_json
            .get("tools")
            .and_then(|t| t.as_array())
            .is_some_and(|arr| !arr.is_empty()),
        "expected tools to remain enabled when explicitly forced"
    );
}

#[tokio::test]
async fn comment_on_related_issue_creates_once_and_deduplicates_on_rerun() {
    let gh_server = MockServer::start().await;

    let suggestion = ScoredSuggestion {
        title: "Tighten retry timeout bounds for slow proxies".into(),
        category: "bug".into(),
        summary: "Retries can exceed the caller deadline under slow upstream responses.".into(),
        why_it_matters: "Directly extends the root cause tracked in #123.".into(),
        evidence: vec![
            "crates/issuefox-core/src/tracker/github.rs:260-290 (send_with_retry)".into(),
        ],
        acceptance_criteria: vec!["Cap total retry wait to request timeout".into()],
        related_issue: Some(123),
        human_value: 8,
        ai_readiness: 8,
        quadrant: Quadrant::PrimeBotSnack,
        witty_rationale: "Retries shouldn't outlive the CI job.".into(),
        critique_notes: "Strong follow-up for #123.".into(),
        fingerprint: "9988776655443322".into(),
    };

    let body = render_issue_comment_body(&suggestion, "abc1234", "range main..HEAD");
    let expected_marker = format_fingerprint_marker(&suggestion.fingerprint);
    assert!(body.contains(&expected_marker));

    // Pass 1: issue #123 has no matching fingerprint comment -> POST creates comment #7001.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/123/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&gh_server)
        .await;

    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues/123/comments"))
        .and(body_string_contains("Tighten retry timeout bounds"))
        .and(body_string_contains(&expected_marker))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "id": 7001,
            "html_url": "https://github.com/octo/sample/issues/123#issuecomment-7001"
        })))
        .expect(1)
        .mount(&gh_server)
        .await;

    // Pass 2 (rerun): issue #123 already contains comment #7001 with the same fingerprint -> skip POST.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/123/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            {
                "id": 7001,
                "body": body,
                "html_url": "https://github.com/octo/sample/issues/123#issuecomment-7001"
            }
        ])))
        .expect(1)
        .mount(&gh_server)
        .await;

    let tracker =
        GitHubTracker::new(gh_server.uri(), "octo/sample", Some("ghp_test".into())).unwrap();

    let first = tracker
        .comment_on_issue(suggestion.related_issue.unwrap(), &body)
        .await
        .unwrap();
    assert_eq!(first.id, 7001);
    assert_eq!(first.issue_number, 123);
    assert!(!first.deduplicated);

    let second = tracker
        .comment_on_issue(suggestion.related_issue.unwrap(), &body)
        .await
        .unwrap();
    assert_eq!(second.id, 7001);
    assert_eq!(second.issue_number, 123);
    assert!(second.deduplicated);
}

#[tokio::test]
async fn end_to_end_pipeline_works_with_gitlab_and_linear_trackers() {
    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("worker.rs"), "pub fn start() {}\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("worker.rs"),
        "pub fn start() {}\npub fn parse_limit(s: &str) -> usize { s.parse().unwrap() }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add parse_limit"]);

    let llm_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{
                "message": {
                    "content": serde_json::to_string(&json!({
                        "candidates": [{
                            "id": "c1",
                            "title": "Handle invalid limit in parse_limit",
                            "category": "bugs",
                            "summary": "parse_limit unwraps user input.",
                            "why_it_matters": "Crashes worker on invalid config.",
                            "evidence": ["worker.rs:2 (parse_limit)"],
                            "acceptance_criteria": ["Return Result<usize, ParseIntError>"],
                            "related_issue": null
                        }]
                    })).unwrap()
                }
            }]
        })))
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
                            "human_value": 9,
                            "ai_readiness": 9,
                            "duplicate_of": null,
                            "witty_rationale": "Unwrap waits for the worst possible input.",
                            "critique_notes": "Concrete crash."
                        }]
                    })).unwrap()
                }
            }]
        })))
        .mount(&llm_server)
        .await;

    // 1. GitLab end-to-end: fetch open/closed issues + create issue in CI mode.
    let gl_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/v4/projects/acme%2Fworker/issues"))
        .and(query_param("state", "opened"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&gl_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/v4/projects/acme%2Fworker/issues"))
        .and(query_param("state", "closed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .expect(1)
        .mount(&gl_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/v4/projects/acme%2Fworker/issues"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "iid": 31,
            "web_url": "https://gitlab.com/acme/worker/-/issues/31",
            "title": "Handle invalid limit in parse_limit"
        })))
        .expect(1)
        .mount(&gl_server)
        .await;

    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Ollama,
            model: Some("qwen2.5-coder:14b".into()),
            base_url: Some(format!("{}/v1", llm_server.uri())),
            supports_tools: false,
            timeout_secs: 30,
            ..ProviderConfig::default()
        },
        ..Config::default()
    };

    let gl_tracker = GitLabTracker::new(
        format!("{}/api/v4", gl_server.uri()),
        "acme/worker",
        Some("glpat-test".into()),
    )
    .unwrap();

    let gl_out = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: true,
            tracker: Some(&gl_tracker),
        },
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(gl_out.suggestions.len(), 1);

    let (gl_created, _, _) = run_ci_creation(&CiCreationParams {
        suggestions: &gl_out.suggestions,
        existing_issues: &gl_out.existing_issues,
        ci: &config.ci,
        base_labels: &config.tracker.labels,
        head_sha: &gl_out.scope.head_sha,
        scope_label: &gl_out.scope.label,
        dry_run: false,
        tracker: Some(&gl_tracker),
    })
    .await
    .unwrap();
    assert_eq!(gl_created.len(), 1);
    assert_eq!(gl_created[0].number, 31);

    // 2. Linear end-to-end: team resolution + open/closed fetch + issue creation.
    let lin_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .and(body_string_contains("ResolveTeam"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": { "teams": { "nodes": [{ "id": "11111111-2222-3333-4444-555555555555", "key": "ENG", "name": "Engineering" }] } }
        })))
        .expect(1)
        .mount(&lin_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .and(body_string_contains("OpenTeamIssues"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": { "issues": { "nodes": [], "pageInfo": { "hasNextPage": false, "endCursor": null } } }
        })))
        .expect(1)
        .mount(&lin_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .and(body_string_contains("ClosedTeamIssues"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": {
                "issues": {
                    "nodes": [{
                        "number": 7,
                        "title": "Prior canceled idea",
                        "description": "Not doing this",
                        "url": "https://linear.app/acme/issue/ENG-7",
                        "updatedAt": "2026-12-20T00:00:00Z",
                        "state": { "name": "Canceled", "type": "canceled" },
                        "labels": { "nodes": [] }
                    }],
                    "pageInfo": { "hasNextPage": false, "endCursor": null }
                }
            }
        })))
        .expect(1)
        .mount(&lin_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .and(body_string_contains("TeamLabels"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": { "issueLabels": { "nodes": [{ "id": "lbl-fox", "name": "issuefox" }] } }
        })))
        .expect(1)
        .mount(&lin_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/graphql"))
        .and(body_string_contains("CreateIssue"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": {
                "issueCreate": {
                    "success": true,
                    "issue": {
                        "number": 88,
                        "title": "Handle invalid limit in parse_limit",
                        "url": "https://linear.app/acme/issue/ENG-88"
                    }
                }
            }
        })))
        .expect(1)
        .mount(&lin_server)
        .await;

    let lin_tracker = LinearTracker::new(
        format!("{}/graphql", lin_server.uri()),
        "ENG",
        Some("lin_api_test".into()),
    )
    .unwrap();

    let lin_out = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: true,
            tracker: Some(&lin_tracker),
        },
        |_| {},
    )
    .await
    .unwrap();
    assert_eq!(lin_out.existing_issues.len(), 1);
    assert_eq!(
        lin_out.existing_issues[0].state_reason.as_deref(),
        Some("not_planned")
    );
    assert_eq!(lin_out.suggestions.len(), 1);

    let (lin_created, _, _) = run_ci_creation(&CiCreationParams {
        suggestions: &lin_out.suggestions,
        existing_issues: &lin_out.existing_issues,
        ci: &config.ci,
        base_labels: &config.tracker.labels,
        head_sha: &lin_out.scope.head_sha,
        scope_label: &lin_out.scope.label,
        dry_run: false,
        tracker: Some(&lin_tracker),
    })
    .await
    .unwrap();
    assert_eq!(lin_created.len(), 1);
    assert_eq!(lin_created[0].number, 88);

    // 3. Verify build_tracker factory handles GitHub, GitLab (auto-detect without stale repo
    // bleed-through), and Linear (requires team and API key).
    let no_remote_dir = tempdir().unwrap();
    git(no_remote_dir.path(), &["init", "-b", "main"]);
    let gl_stale_repo: Config =
        toml::from_str("[tracker]\nkind = \"gitlab\"\nrepo = \"stale/github-repo\"\n").unwrap();
    assert!(
        build_tracker(&gl_stale_repo.tracker, no_remote_dir.path())
            .unwrap()
            .is_none(),
        "GitLab tracker must not fall back to GitHub repo slug"
    );

    git(
        dir.path(),
        &["remote", "add", "origin", "git@gitlab.com:acme/worker.git"],
    );
    assert!(
        build_tracker(&gl_stale_repo.tracker, dir.path())
            .unwrap()
            .is_some()
    );

    let lin_missing_team: Config = toml::from_str("[tracker]\nkind = \"linear\"\n").unwrap();
    assert!(
        build_tracker(&lin_missing_team.tracker, dir.path())
            .unwrap()
            .is_none()
    );

    // Linear requires an API key and surfaces the configured env var name when missing.
    if std::env::var("LINEAR_API_KEY").is_err() && std::env::var("LINEAR_TOKEN").is_err() {
        let lin_missing_key: Config = toml::from_str(
            "[tracker]\nkind = \"linear\"\nteam = \"ENG\"\ntoken_env = \"ISSUEFOX_TEST_UNSET_LINEAR_KEY\"\n",
        )
        .unwrap();
        let err = build_tracker(&lin_missing_key.tracker, dir.path())
            .err()
            .expect("missing Linear API key should return actionable error");
        assert!(
            err.to_string().contains("ISSUEFOX_TEST_UNSET_LINEAR_KEY"),
            "unexpected error: {err}"
        );
    }

    // When a token env var is present, LinearTracker builds cleanly.
    let lin_cfg: Config = toml::from_str(
        "[tracker]\nkind = \"linear\"\nteam = \"ENG\"\ntoken_env = \"CARGO_PKG_NAME\"\n",
    )
    .unwrap();
    assert!(
        build_tracker(&lin_cfg.tracker, dir.path())
            .unwrap()
            .is_some()
    );
}

fn init_unwrap_demo_repo() -> tempfile::TempDir {
    let dir = tempdir().unwrap();
    git(dir.path(), &["init", "-b", "main"]);
    git(dir.path(), &["config", "user.email", "dev@example.com"]);
    git(dir.path(), &["config", "user.name", "Dev"]);

    std::fs::write(dir.path().join("app.rs"), "pub fn run() {}\n").unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("app.rs"),
        "pub fn run() { let _ = \"x\".parse::<u32>().unwrap(); }\n",
    )
    .unwrap();
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "add unwrap"]);
    dir
}

async fn mount_budgeted_gemini_mocks(gemini_server: &MockServer) {
    use wiremock::matchers::{body_partial_json, header};

    Mock::given(method("GET"))
        .and(path("/api.json"))
        .respond_with(ResponseTemplate::new(503))
        .mount(gemini_server)
        .await;

    // Turn 1 of Scout: bounded default MEDIUM thinking, returns a tool call that exceeds $0.10.
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-4-neon:generateContent"))
        .and(header("x-goog-api-key", env!("CARGO_PKG_NAME")))
        .and(body_partial_json(json!({
            "generationConfig": {
                "maxOutputTokens": 12288,
                "thinkingConfig": { "thinkingLevel": "MEDIUM" }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": { "name": "read_file", "args": { "path": "app.rs" } }
                    }]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 30000,
                "cachedContentTokenCount": 10000,
                "candidatesTokenCount": 100,
                "thoughtsTokenCount": 4900
            }
        })))
        .up_to_n_times(1)
        .expect(1)
        .mount(gemini_server)
        .await;

    // Turn 2 of Scout: budget guard stopped further tool turns -> toolConfig NONE forced synthesis.
    let candidate_json = serde_json::to_string(&json!({
        "candidates": [{
            "id": "c1",
            "title": "Avoid unwrap in run()",
            "category": "bugs",
            "summary": "run() panics via unwrap().",
            "why_it_matters": "Avoid panics.",
            "evidence": ["app.rs:1 (run)"],
            "acceptance_criteria": ["Return Result"],
            "related_issue": null
        }]
    }))
    .unwrap();
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-4-neon:generateContent"))
        .and(header("x-goog-api-key", env!("CARGO_PKG_NAME")))
        .and(body_partial_json(json!({
            "toolConfig": { "functionCallingConfig": { "mode": "NONE" } }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": { "parts": [{ "text": candidate_json }] },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 32000,
                "cachedContentTokenCount": 28000,
                "candidatesTokenCount": 300,
                "thoughtsTokenCount": 1700
            }
        })))
        .expect(1)
        .mount(gemini_server)
        .await;

    // Stage 2 (Skeptic): bounded default LOW thinking, returns HTTP 402 Payment Required.
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-4-hydrogen:generateContent"))
        .and(header("x-goog-api-key", env!("CARGO_PKG_NAME")))
        .and(body_partial_json(json!({
            "generationConfig": {
                "maxOutputTokens": 7168,
                "thinkingConfig": { "thinkingLevel": "LOW" }
            }
        })))
        .respond_with(ResponseTemplate::new(402).set_body_string("Payment Required"))
        .expect(1)
        .mount(gemini_server)
        .await;
}

#[tokio::test]
async fn pipeline_bounds_default_gemini_thinking_enforces_budget_and_reports_stage2_failure_cost() {
    let dir = init_unwrap_demo_repo();
    let gemini_server = MockServer::start().await;
    mount_budgeted_gemini_mocks(&gemini_server).await;

    let config = Config {
        provider: ProviderConfig {
            kind: ProviderKind::Antigravity,
            thinking_level: None,
            scorer_thinking_level: None,
            max_tool_turns: 4,
            max_cost_usd: Some(0.10),
            base_url: Some(gemini_server.uri()),
            api_key_env: Some("CARGO_PKG_NAME".into()),
            timeout_secs: 30,
            catalog_url: format!("{}/api.json", gemini_server.uri()),
            ..ProviderConfig::default()
        },
        ..Config::default()
    };

    let mut events = Vec::new();
    let err = run_scan_pipeline(
        &ScanPipelineOptions {
            repo_root: dir.path(),
            config: &config,
            scope: ScopeSelection::Range("HEAD~1..HEAD".into()),
            fetch_existing_issues: false,
            tracker: None,
        },
        |ev| events.push(ev),
    )
    .await
    .err()
    .expect("Stage 2 402 error should fail pipeline");

    assert!(format!("{err:#}").contains("402"), "{err:#}");
    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::ModelsResolved {
            scout_thinking_level: Some(ThinkingLevel::Medium),
            scorer_thinking_level: Some(ThinkingLevel::Low),
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::BudgetReached {
            stage,
            estimated_cost_usd: Some(c),
            ..
        } if stage == "scout" && *c > 0.10
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        ProgressEvent::StageFailed {
            stage,
            token_usage: TokenUsage {
                input_tokens: 62_000,
                output_tokens: 7_000,
                thoughts_tokens: 6_600,
                cached_input_tokens: 38_000,
            },
            estimated_cost_usd: Some(c),
            ..
        } if stage == "skeptic" && *c > 0.15
    )));
}

fn sample_high_value_suggestion() -> ScoredSuggestion {
    ScoredSuggestion {
        title: "Handle invalid port without panicking".into(),
        category: "bugs".into(),
        summary: "parse_port calls unwrap() on user input.".into(),
        why_it_matters: "Crashes startup on invalid config.".into(),
        evidence: vec!["src/net.rs:12".into()],
        acceptance_criteria: vec!["Return Result<u16, ParseIntError>".into()],
        related_issue: None,
        human_value: 9,
        ai_readiness: 9,
        quadrant: Quadrant::PrimeBotSnack,
        witty_rationale: "Unwrap is not an error-handling strategy.".into(),
        critique_notes: "Concrete bug.".into(),
        fingerprint: "fp-port-1".into(),
    }
}

fn build_pr_test_report(
    head_sha: &str,
    dry_run: bool,
    suggestions: Vec<ScoredSuggestion>,
    created: Vec<issuefox_core::tracker::CreatedIssue>,
    below_ci_threshold: usize,
    capped_by_max_create: usize,
) -> ScanReport {
    ScanReport {
        scope: "range main..HEAD".into(),
        head_sha: head_sha.into(),
        provider: "antigravity".into(),
        model: "gemini-4-neon".into(),
        scorer_model: "gemini-4-hydrogen".into(),
        dry_run,
        suggestions,
        created,
        below_ci_threshold,
        capped_by_max_create,
        token_usage: TokenUsage::default(),
        estimated_cost_usd: None,
        budget_guard_note: None,
    }
}

async fn mount_no_create_pr_comment_mocks(gh_server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(201))
        .expect(0)
        .mount(gh_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/77/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .up_to_n_times(1)
        .expect(1)
        .mount(gh_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues/77/comments"))
        .and(body_string_contains(PR_COMMENT_MARKER))
        .and(body_string_contains(
            "Handle invalid port without panicking",
        ))
        .and(body_string_contains("**0** auto-created"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "id": 9101,
            "html_url": "https://github.com/octo/sample/pull/77#issuecomment-9101"
        })))
        .expect(1)
        .mount(gh_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/77/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
            "id": 9101,
            "body": format!("{PR_COMMENT_MARKER}\n## IssueFox Follow-Up Suggestions\n")
        }])))
        .expect(1)
        .mount(gh_server)
        .await;
    Mock::given(method("PATCH"))
        .and(path("/repos/octo/sample/issues/comments/9101"))
        .and(body_string_contains(PR_COMMENT_MARKER))
        .and(body_string_contains("def5678"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": 9101,
            "html_url": "https://github.com/octo/sample/pull/77#issuecomment-9101"
        })))
        .expect(1)
        .mount(gh_server)
        .await;
}

#[tokio::test]
async fn no_create_pr_comment_mode_posts_and_updates_without_creating_issues() {
    use issuefox_core::config::ScanOverrides;

    let suggestions = vec![sample_high_value_suggestion()];
    let gh_server = MockServer::start().await;
    mount_no_create_pr_comment_mocks(&gh_server).await;

    let tracker =
        GitHubTracker::new(gh_server.uri(), "octo/sample", Some("ghp_test".into())).unwrap();

    let mut cfg = Config::default();
    cfg.apply_overrides(&ScanOverrides {
        ci_mode: true,
        no_create: true,
        ..ScanOverrides::default()
    });
    assert!(!cfg.ci.auto_create);

    let base_labels = vec!["issuefox".to_string()];
    let (created, below, capped) = run_ci_creation(&CiCreationParams {
        suggestions: &suggestions,
        existing_issues: &[],
        ci: &cfg.ci,
        base_labels: &base_labels,
        head_sha: "abc1234",
        scope_label: "range main..HEAD",
        dry_run: false,
        tracker: Some(&tracker),
    })
    .await
    .unwrap();
    assert!(created.is_empty());

    let report_v1 = build_pr_test_report("abc1234", false, suggestions, created, below, capped);
    let c1 = post_pr_comment(&report_v1, 77, Some(&tracker))
        .await
        .unwrap()
        .expect("should post sticky PR comment");
    assert_eq!(c1.id, 9101);
    assert!(!c1.updated);

    let mut report_v2 = report_v1;
    report_v2.head_sha = "def5678".into();
    let c2 = post_pr_comment(&report_v2, 77, Some(&tracker))
        .await
        .unwrap()
        .expect("should update sticky PR comment");
    assert_eq!(c2.id, 9101);
    assert!(c2.updated);
}

#[tokio::test]
async fn dry_run_pr_comment_mode_skips_both_issue_creation_and_pr_comment() {
    let suggestions = vec![sample_high_value_suggestion()];
    let gh_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(201))
        .expect(0)
        .mount(&gh_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues/77/comments"))
        .respond_with(ResponseTemplate::new(201))
        .expect(0)
        .mount(&gh_server)
        .await;

    let tracker =
        GitHubTracker::new(gh_server.uri(), "octo/sample", Some("ghp_test".into())).unwrap();
    let default_cfg = Config::default();
    let base_labels = vec!["issuefox".to_string()];

    let (created, below, capped) = run_ci_creation(&CiCreationParams {
        suggestions: &suggestions,
        existing_issues: &[],
        ci: &default_cfg.ci,
        base_labels: &base_labels,
        head_sha: "abc1234",
        scope_label: "range main..HEAD",
        dry_run: true,
        tracker: Some(&tracker),
    })
    .await
    .unwrap();
    assert_eq!(created.len(), 1);
    assert_eq!(created[0].number, 0);

    let report = build_pr_test_report("abc1234", true, suggestions, created, below, capped);
    let skipped = post_pr_comment(&report, 77, Some(&tracker)).await.unwrap();
    assert!(skipped.is_none());
}
