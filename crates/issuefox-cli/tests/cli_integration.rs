use std::path::Path;
use std::process::Command;

use issuefox_core::tracker::PR_COMMENT_MARKER;
use serde_json::json;
use tempfile::{TempDir, tempdir};
use wiremock::matchers::{body_string_contains, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn init_demo_repo(llm_uri: &str, gh_uri: &str) -> TempDir {
    let dir = tempdir().unwrap();
    let run_git = |args: &[&str]| {
        let status = Command::new("git")
            .current_dir(dir.path())
            .args(args)
            .output()
            .expect("git failed");
        assert!(status.status.success(), "git {args:?} failed");
    };

    run_git(&["init", "-b", "main"]);
    run_git(&["config", "user.email", "dev@example.com"]);
    run_git(&["config", "user.name", "Dev"]);

    let config_toml = format!(
        r#"[provider]
kind = "ollama"
model = "qwen2.5-coder:14b"
base_url = "{llm_uri}/v1"
supports_tools = false
timeout_secs = 30

[tracker]
kind = "github"
repo = "octo/sample"
api_base_url = "{gh_uri}"
token_env = "GITHUB_TOKEN"

[ci]
auto_create = true
auto_create_min_human_score = 8
auto_create_min_ai_score = 6
max_create = 3
"#
    );
    std::fs::write(dir.path().join(".issuefox.toml"), config_toml).unwrap();
    std::fs::write(dir.path().join("lib.rs"), "pub fn init() {}\n").unwrap();
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("lib.rs"),
        "pub fn init() {}\npub fn parse_port(s: &str) -> u16 { s.parse().unwrap() }\n",
    )
    .unwrap();
    run_git(&["add", "."]);
    run_git(&["commit", "-m", "add parse_port"]);

    dir
}

async fn mount_llm_mocks(llm_server: &MockServer) {
    let scout_payload = serde_json::to_string(&json!({
        "candidates": [{
            "id": "c1",
            "title": "Replace unwrap() in parse_port with Result",
            "category": "bugs",
            "summary": "parse_port panics on invalid input.",
            "why_it_matters": "Invalid configuration crashes startup.",
            "evidence": ["lib.rs:2 (parse_port)"],
            "acceptance_criteria": ["Return Result<u16, ParseIntError>"],
            "related_issue": null
        }]
    }))
    .unwrap();
    let skeptic_payload = serde_json::to_string(&json!({
        "ratings": [{
            "candidate_id": "c1",
            "keep": true,
            "human_value": 9,
            "ai_readiness": 9,
            "duplicate_of": null,
            "witty_rationale": "One bad port away from a crash.",
            "critique_notes": "Clear, concrete bug."
        }]
    }))
    .unwrap();

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Scout"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "message": { "content": scout_payload } }],
            "usage": { "prompt_tokens": 400, "completion_tokens": 80 }
        })))
        .mount(llm_server)
        .await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("IssueFox Skeptic"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "message": { "content": skeptic_payload } }],
            "usage": { "prompt_tokens": 200, "completion_tokens": 60 }
        })))
        .mount(llm_server)
        .await;
}

async fn mount_empty_issues_fetch(gh_server: &MockServer) {
    for state in ["open", "closed"] {
        Mock::given(method("GET"))
            .and(path("/repos/octo/sample/issues"))
            .and(query_param("state", state))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(gh_server)
            .await;
    }
}

async fn mount_no_create_pr_mocks(gh_server: &MockServer) {
    // Must never create tracker issues when --no-create is passed.
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(201))
        .expect(0)
        .mount(gh_server)
        .await;

    // Pass 1: no existing sticky comment -> POST creates comment #9001.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
        .up_to_n_times(1)
        .expect(1)
        .mount(gh_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .and(body_string_contains(PR_COMMENT_MARKER))
        .and(body_string_contains(
            "Replace unwrap() in parse_port with Result",
        ))
        .and(body_string_contains(
            "**0** auto-created · **1** suggested for review",
        ))
        .and(body_string_contains("Suggested only"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "id": 9001,
            "html_url": "https://github.com/octo/sample/pull/42#issuecomment-9001"
        })))
        .expect(1)
        .mount(gh_server)
        .await;

    // Pass 2: existing sticky comment #9001 -> PATCH updates in place.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .and(query_param("page", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
            "id": 9001,
            "body": format!("{PR_COMMENT_MARKER}\n## IssueFox Follow-Up Suggestions\n")
        }])))
        .expect(1)
        .mount(gh_server)
        .await;
    Mock::given(method("PATCH"))
        .and(path("/repos/octo/sample/issues/comments/9001"))
        .and(body_string_contains(PR_COMMENT_MARKER))
        .and(body_string_contains(
            "Replace unwrap() in parse_port with Result",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": 9001,
            "html_url": "https://github.com/octo/sample/pull/42#issuecomment-9001"
        })))
        .expect(1)
        .mount(gh_server)
        .await;
}

async fn run_issuefox_async(
    repo_dir: &Path,
    args: &[&str],
    extra_env: &[(&str, &str)],
) -> (bool, String, String) {
    let dir = repo_dir.to_path_buf();
    let owned_args: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    let owned_env: Vec<(String, String)> = extra_env
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();

    let output = tokio::task::spawn_blocking(move || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_issuefox"));
        cmd.current_dir(&dir)
            .args(&owned_args)
            .env("GITHUB_TOKEN", "ghp_test_token")
            .env_remove("ISSUEFOX_PR_NUMBER");
        for (k, v) in &owned_env {
            cmd.env(k, v);
        }
        cmd.output().expect("failed to execute issuefox binary")
    })
    .await
    .unwrap();

    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[tokio::test]
async fn ci_no_create_pr_comment_posts_and_updates_without_creating_issues() {
    let llm_server = MockServer::start().await;
    let gh_server = MockServer::start().await;
    mount_llm_mocks(&llm_server).await;
    mount_empty_issues_fetch(&gh_server).await;
    mount_no_create_pr_mocks(&gh_server).await;

    let repo = init_demo_repo(&llm_server.uri(), &gh_server.uri());
    let args = [
        "scan",
        "--ci",
        "--no-create",
        "--range",
        "HEAD~1..HEAD",
        "--pr-comment",
        "42",
    ];

    let (ok1, stdout1, stderr1) = run_issuefox_async(repo.path(), &args, &[]).await;
    assert!(
        ok1,
        "pass 1 failed:\nstdout:\n{stdout1}\nstderr:\n{stderr1}"
    );
    assert!(stdout1.contains("**Issues created:** 0\n"), "{stdout1}");
    assert!(!stdout1.contains("*(dry-run)*"), "{stdout1}");
    assert!(stderr1.contains("Posted PR comment on #42"), "{stderr1}");
    assert!(
        !stderr1.contains("--dry-run is combined with --pr-comment"),
        "{stderr1}"
    );

    let (ok2, stdout2, stderr2) = run_issuefox_async(repo.path(), &args, &[]).await;
    assert!(
        ok2,
        "pass 2 failed:\nstdout:\n{stdout2}\nstderr:\n{stderr2}"
    );
    assert!(stderr2.contains("Updated PR comment on #42"), "{stderr2}");
}

#[tokio::test]
async fn ci_dry_run_pr_comment_skips_both_and_emits_warning() {
    let llm_server = MockServer::start().await;
    let gh_server = MockServer::start().await;
    mount_llm_mocks(&llm_server).await;
    mount_empty_issues_fetch(&gh_server).await;

    // --dry-run must be strictly side-effect-free: zero issues created and zero PR comments posted.
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(201))
        .expect(0)
        .mount(&gh_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/repos/octo/sample/issues/42/comments"))
        .respond_with(ResponseTemplate::new(201))
        .expect(0)
        .mount(&gh_server)
        .await;
    Mock::given(method("PATCH"))
        .and(path("/repos/octo/sample/issues/comments/9001"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&gh_server)
        .await;

    let repo = init_demo_repo(&llm_server.uri(), &gh_server.uri());

    let (ok, stdout, stderr) = run_issuefox_async(
        repo.path(),
        &[
            "scan",
            "--ci",
            "--dry-run",
            "--range",
            "HEAD~1..HEAD",
            "--pr-comment",
            "42",
        ],
        &[],
    )
    .await;
    assert!(ok, "dry-run failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("*(dry-run)*"), "{stdout}");
    assert!(
        stderr.contains("warn: --dry-run is combined with --pr-comment 42"),
        "{stderr}"
    );
    assert!(stderr.contains("--no-create --pr-comment 42"), "{stderr}");
    assert!(stderr.contains("Skipped PR comment on #42"), "{stderr}");

    // ISSUEFOX_PR_NUMBER env fallback + --dry-run also emits the warning and skips both.
    let (env_ok, _, env_stderr) = run_issuefox_async(
        repo.path(),
        &["scan", "--ci", "--dry-run", "--range", "HEAD~1..HEAD"],
        &[("ISSUEFOX_PR_NUMBER", "42")],
    )
    .await;
    assert!(env_ok, "{env_stderr}");
    assert!(
        env_stderr.contains("warn: --dry-run is combined with --pr-comment 42"),
        "{env_stderr}"
    );
}
