use std::path::Path;
use std::process::Command;

use issuefox_core::state::DismissalStore;
use issuefox_core::tracker::PR_COMMENT_MARKER;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use wiremock::matchers::{body_string_contains, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn run_git_in(dir: &Path, args: &[&str]) {
    let output = Command::new("git")
        .current_dir(dir)
        .args(args)
        .output()
        .expect("git failed");
    assert!(
        output.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn init_empty_git_repo() -> TempDir {
    let dir = tempdir().unwrap();
    run_git_in(dir.path(), &["init", "-b", "main"]);
    run_git_in(dir.path(), &["config", "user.email", "dev@example.com"]);
    run_git_in(dir.path(), &["config", "user.name", "Dev"]);
    std::fs::write(dir.path().join("lib.rs"), "pub fn init() {}\n").unwrap();
    run_git_in(dir.path(), &["add", "."]);
    run_git_in(dir.path(), &["commit", "-m", "init"]);
    dir
}

fn init_demo_repo(llm_uri: &str, gh_uri: &str) -> TempDir {
    let dir = tempdir().unwrap();
    run_git_in(dir.path(), &["init", "-b", "main"]);
    run_git_in(dir.path(), &["config", "user.email", "dev@example.com"]);
    run_git_in(dir.path(), &["config", "user.name", "Dev"]);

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
    run_git_in(dir.path(), &["add", "."]);
    run_git_in(dir.path(), &["commit", "-m", "init"]);

    std::fs::write(
        dir.path().join("lib.rs"),
        "pub fn init() {}\npub fn parse_port(s: &str) -> u16 { s.parse().unwrap() }\n",
    )
    .unwrap();
    run_git_in(dir.path(), &["add", "."]);
    run_git_in(dir.path(), &["commit", "-m", "add parse_port"]);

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

#[tokio::test]
async fn init_creates_starter_config_and_requires_force_to_overwrite() {
    let repo = init_empty_git_repo();
    let cfg_path = repo.path().join(".issuefox.toml");
    assert!(!cfg_path.exists());

    let (ok, stdout, stderr) = run_issuefox_async(repo.path(), &["init"], &[]).await;
    assert!(ok, "init failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("Created starter config"), "{stdout}");
    let starter = std::fs::read_to_string(&cfg_path).unwrap();
    assert!(starter.contains("[provider]"));
    assert!(starter.contains("[tracker]"));

    // Without --force, existing config must not be overwritten.
    let sentinel = "# custom user config\n";
    std::fs::write(&cfg_path, sentinel).unwrap();
    let (ok_again, stdout_again, stderr_again) =
        run_issuefox_async(repo.path(), &["init"], &[]).await;
    assert!(
        !ok_again,
        "init without --force should fail:\nstdout:\n{stdout_again}\nstderr:\n{stderr_again}"
    );
    assert!(stderr_again.contains("already exists"), "{stderr_again}");
    assert!(stderr_again.contains("--force"), "{stderr_again}");
    assert_eq!(std::fs::read_to_string(&cfg_path).unwrap(), sentinel);

    // With --force, existing config is overwritten with the starter template.
    let (ok_force, stdout_force, stderr_force) =
        run_issuefox_async(repo.path(), &["init", "--force"], &[]).await;
    assert!(
        ok_force,
        "init --force failed:\nstdout:\n{stdout_force}\nstderr:\n{stderr_force}"
    );
    assert!(
        stdout_force.contains("Created starter config"),
        "{stdout_force}"
    );
    let overwritten = std::fs::read_to_string(&cfg_path).unwrap();
    assert!(!overwritten.contains(sentinel));
    assert!(overwritten.contains("[provider]"));
    assert!(overwritten.contains("[tracker]"));
}

#[tokio::test]
async fn dismissals_list_remove_and_clear_manage_store() {
    let repo = init_empty_git_repo();

    let (ok_empty, stdout_empty, stderr_empty) =
        run_issuefox_async(repo.path(), &["dismissals", "list"], &[]).await;
    assert!(ok_empty, "dismissals list failed:\n{stderr_empty}");
    assert!(
        stdout_empty.contains("No dismissed suggestions recorded."),
        "{stdout_empty}"
    );

    let mut store = DismissalStore::default();
    store.dismiss(
        "aaaa1111bbbb2222".into(),
        "First dismissed".into(),
        "bugs".into(),
    );
    store.dismiss(
        "cccc3333dddd4444".into(),
        "Second dismissed".into(),
        "tech-debt".into(),
    );
    store.save(repo.path()).unwrap();

    let (ok_list, stdout_list, stderr_list) =
        run_issuefox_async(repo.path(), &["dismissals", "list"], &[]).await;
    assert!(ok_list, "dismissals list failed:\n{stderr_list}");
    assert!(stdout_list.contains("aaaa1111"), "{stdout_list}");
    assert!(stdout_list.contains("First dismissed"), "{stdout_list}");
    assert!(stdout_list.contains("cccc3333"), "{stdout_list}");
    assert!(stdout_list.contains("Second dismissed"), "{stdout_list}");

    let (ok_rm, stdout_rm, stderr_rm) =
        run_issuefox_async(repo.path(), &["dismissals", "remove", "aaaa1111"], &[]).await;
    assert!(ok_rm, "dismissals remove failed:\n{stderr_rm}");
    assert!(
        stdout_rm.contains("Removed 1 dismissed suggestion(s) matching 'aaaa1111'."),
        "{stdout_rm}"
    );

    let (ok_after_rm, stdout_after_rm, _) =
        run_issuefox_async(repo.path(), &["dismissals", "list"], &[]).await;
    assert!(ok_after_rm);
    assert!(
        !stdout_after_rm.contains("First dismissed"),
        "{stdout_after_rm}"
    );
    assert!(
        stdout_after_rm.contains("Second dismissed"),
        "{stdout_after_rm}"
    );

    let (ok_clear, stdout_clear, stderr_clear) =
        run_issuefox_async(repo.path(), &["dismissals", "clear"], &[]).await;
    assert!(ok_clear, "dismissals clear failed:\n{stderr_clear}");
    assert!(
        stdout_clear.contains("Cleared 1 dismissed suggestion(s)."),
        "{stdout_clear}"
    );

    let (ok_final, stdout_final, _) =
        run_issuefox_async(repo.path(), &["dismissals", "list"], &[]).await;
    assert!(ok_final);
    assert!(
        stdout_final.contains("No dismissed suggestions recorded."),
        "{stdout_final}"
    );
}

#[tokio::test]
async fn scan_outside_git_repo_exits_with_clear_error() {
    let non_git = tempdir().unwrap();
    let ceiling = non_git
        .path()
        .parent()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let env_vars: Vec<(&str, &str)> = if ceiling.is_empty() {
        vec![]
    } else {
        vec![("GIT_CEILING_DIRECTORIES", ceiling.as_str())]
    };

    let (ok, stdout, stderr) = run_issuefox_async(
        non_git.path(),
        &["scan", "--dry-run", "--no-issues"],
        &env_vars,
    )
    .await;
    assert!(!ok, "scan outside git repo should fail");
    assert!(
        stdout.is_empty(),
        "expected empty stdout on error, got:\n{stdout}"
    );
    assert!(
        stderr.contains("issuefox scan must be run inside a git repository"),
        "{stderr}"
    );
}

async fn mount_no_call_mocks(llm_server: &MockServer, gh_server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(llm_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(500))
        .expect(0)
        .mount(gh_server)
        .await;
}

async fn run_empty_scope_scan(repo_dir: &Path, extra_args: &[&str]) -> (String, String) {
    let mut args = vec!["scan", "--range", "HEAD..HEAD", "--dry-run", "--no-issues"];
    args.extend_from_slice(extra_args);
    let (ok, stdout, stderr) = run_issuefox_async(repo_dir, &args, &[]).await;
    assert!(
        ok,
        "empty-scope scan ({extra_args:?}) failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(stderr.contains("Nothing in scope"), "{stderr}");
    (stdout, stderr)
}

#[tokio::test]
async fn empty_scope_emits_valid_json_without_calling_llm() {
    let llm_server = MockServer::start().await;
    let gh_server = MockServer::start().await;
    mount_no_call_mocks(&llm_server, &gh_server).await;

    let repo = init_demo_repo(&llm_server.uri(), &gh_server.uri());
    let (stdout, _) = run_empty_scope_scan(repo.path(), &["--format", "json"]).await;

    let parsed: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("stdout is not valid JSON ({e}):\n{stdout}"));
    assert_eq!(parsed["scope"], "commit range `HEAD..HEAD`");
    assert_eq!(parsed["provider"], "ollama");
    assert_eq!(parsed["dry_run"], true);
    assert_eq!(parsed["suggestions"], json!([]));
    assert_eq!(parsed["created"], json!([]));
    assert_eq!(parsed["below_ci_threshold"], 0);
    assert_eq!(parsed["capped_by_max_create"], 0);
    assert!(
        parsed["head_sha"]
            .as_str()
            .is_some_and(|sha| !sha.is_empty()),
        "{parsed}"
    );
}

#[tokio::test]
async fn empty_scope_emits_valid_markdown_and_skips_tty_stdout() {
    let llm_server = MockServer::start().await;
    let gh_server = MockServer::start().await;
    mount_no_call_mocks(&llm_server, &gh_server).await;

    let repo = init_demo_repo(&llm_server.uri(), &gh_server.uri());

    // --format md must emit a valid empty Markdown report on stdout.
    let (stdout_md, _) = run_empty_scope_scan(repo.path(), &["--format", "md"]).await;
    assert!(
        stdout_md.contains("## IssueFox Scan Summary"),
        "{stdout_md}"
    );
    assert!(
        stdout_md.contains("commit range `HEAD..HEAD`"),
        "{stdout_md}"
    );
    assert!(
        stdout_md.contains("**Suggestions surfaced:** 0"),
        "{stdout_md}"
    );
    assert!(
        stdout_md.contains("No high-signal follow-up issues found for this scope."),
        "{stdout_md}"
    );

    // --ci defaults to Markdown format and must also emit valid empty Markdown on stdout.
    let (stdout_ci, _) = run_empty_scope_scan(repo.path(), &["--ci"]).await;
    assert!(
        stdout_ci.contains("## IssueFox Scan Summary"),
        "{stdout_ci}"
    );

    // --format tty preserves empty stdout with only the stderr notice.
    let (stdout_tty, _) = run_empty_scope_scan(repo.path(), &["--format", "tty"]).await;
    assert!(
        stdout_tty.is_empty(),
        "expected empty stdout in tty mode, got:\n{stdout_tty}"
    );
}

#[tokio::test]
async fn populated_format_json_keeps_stdout_pure_and_routes_diagnostics_to_stderr() {
    let llm_server = MockServer::start().await;
    let gh_server = MockServer::start().await;
    mount_llm_mocks(&llm_server).await;

    // Force an IssuesFetchWarning so diagnostics are emitted on stderr during a populated JSON scan.
    Mock::given(method("GET"))
        .and(path("/repos/octo/sample/issues"))
        .respond_with(ResponseTemplate::new(500).set_body_string("tracker boom"))
        .mount(&gh_server)
        .await;

    let repo = init_demo_repo(&llm_server.uri(), &gh_server.uri());
    let (ok, stdout, stderr) = run_issuefox_async(
        repo.path(),
        &[
            "scan",
            "--range",
            "HEAD~1..HEAD",
            "--dry-run",
            "--format",
            "json",
            "--pr-comment",
            "42",
        ],
        &[],
    )
    .await;
    assert!(
        ok,
        "populated json scan failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    assert!(
        !stdout.contains('\x1b'),
        "stdout must not contain ANSI codes:\n{stdout}"
    );
    let parsed: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("stdout is not pure JSON ({e}):\n{stdout}"));
    let suggestions = parsed["suggestions"]
        .as_array()
        .expect("suggestions must be an array");
    assert_eq!(suggestions.len(), 1, "{parsed}");
    assert_eq!(
        suggestions[0]["title"],
        "Replace unwrap() in parse_port with Result"
    );
    assert_eq!(suggestions[0]["human_value"], 9);
    assert_eq!(suggestions[0]["ai_readiness"], 9);
    assert_eq!(suggestions[0]["quadrant"], "prime-bot-snack");
    assert_eq!(parsed["token_usage"]["input_tokens"], 600);
    assert_eq!(parsed["token_usage"]["output_tokens"], 140);

    assert!(
        stderr.contains("warn: --dry-run is combined with --pr-comment 42"),
        "{stderr}"
    );
    assert!(
        stderr.contains("warn: could not fetch GitHub issues"),
        "{stderr}"
    );
    assert!(stderr.contains("Skipped PR comment on #42"), "{stderr}");
}

struct SecretFixture {
    forbidden: Vec<String>,
    env_tracker_token: String,
}

fn seed_secret_fixture_commit(repo_dir: &Path) -> SecretFixture {
    // Assemble synthetic secret-shaped fixtures at runtime so static secret scanners do not flag
    // test code as real credentials.
    let raw_gh_pat = ["ghp", "_", "1234567890abcdef1234567890abcdef1234"].concat();
    let raw_openai_key = ["sk", "-proj-", "secret1234567890abcdef1234567890"].concat();
    let raw_aws_secret = ["wJalrXUtnFEMI/", "K7MDENG/", "bPxRfiCYEXAMPLEKEY"].concat();
    let raw_pem_body = "MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn".to_string();
    let pem_label = "RSA PRIVATE KEY";
    let pem_dashes = "-----";
    let pem_begin = format!("{pem_dashes}BEGIN {pem_label}{pem_dashes}");
    let pem_end = format!("{pem_dashes}END {pem_label}{pem_dashes}");
    let raw_env_sentinel = "env_file_secret_sentinel_9876543210".to_string();
    let env_tracker_token = ["ghp", "_", "envtracker99999999999999999999999999"].concat();

    std::fs::write(
        repo_dir.join(".env"),
        format!("APP_ENV_FLAG={raw_env_sentinel}\n"),
    )
    .unwrap();
    std::fs::write(
        repo_dir.join("lib.rs"),
        format!(
            "pub fn init() {{}}\n\
             pub fn parse_port(s: &str) -> u16 {{ s.parse().unwrap() }}\n\
             const GH_TOKEN: &str = \"{raw_gh_pat}\";\n\
             const AI_KEY: &str = \"{raw_openai_key}\";\n\
             const AWS_SECRET_ACCESS_KEY: &str = \"{raw_aws_secret}\";\n\
             const CERT: &str = \"{pem_begin}\n\
             {raw_pem_body}\n\
             {pem_end}\";\n"
        ),
    )
    .unwrap();
    run_git_in(repo_dir, &["add", "-f", ".env", "lib.rs"]);
    run_git_in(repo_dir, &["commit", "-m", "add secret fixtures"]);

    SecretFixture {
        forbidden: vec![
            raw_gh_pat,
            raw_openai_key,
            raw_aws_secret,
            raw_pem_body,
            raw_env_sentinel,
            env_tracker_token.clone(),
        ],
        env_tracker_token,
    }
}

fn assert_request_has_no_secrets(req: &wiremock::Request, forbidden: &[String]) {
    let body = String::from_utf8_lossy(&req.body);
    for secret in forbidden {
        assert!(
            !body.contains(secret.as_str()),
            "outbound LLM request body leaked secret '{secret}'"
        );
    }
    for (name, value) in &req.headers {
        let header_val = value.to_str().unwrap_or_default();
        for secret in forbidden {
            assert!(
                !header_val.contains(secret.as_str()),
                "outbound LLM request header '{name}' leaked secret '{secret}'"
            );
        }
    }
}

#[tokio::test]
async fn scan_redacts_secrets_and_excludes_protected_files_from_outbound_llm_requests() {
    let llm_server = MockServer::start().await;
    let gh_server = MockServer::start().await;
    mount_llm_mocks(&llm_server).await;

    let repo = init_demo_repo(&llm_server.uri(), &gh_server.uri());
    let fixture = seed_secret_fixture_commit(repo.path());

    let (ok, stdout, stderr) = run_issuefox_async(
        repo.path(),
        &[
            "scan",
            "--range",
            "HEAD~1..HEAD",
            "--dry-run",
            "--no-issues",
            "--format",
            "json",
        ],
        &[("GITHUB_TOKEN", fixture.env_tracker_token.as_str())],
    )
    .await;
    assert!(
        ok,
        "secret redaction scan failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    let requests = llm_server
        .received_requests()
        .await
        .expect("wiremock should record requests");
    assert_eq!(requests.len(), 2, "expected Scout + Skeptic requests");

    for req in &requests {
        assert_request_has_no_secrets(req, &fixture.forbidden);
    }

    let scout_body = requests
        .iter()
        .map(|req| String::from_utf8_lossy(&req.body))
        .find(|body| body.contains("IssueFox Scout"))
        .expect("expected at least one Scout LLM request");
    for marker in [
        "[REDACTED_GITHUB_TOKEN]",
        "[REDACTED_API_KEY]",
        "[REDACTED_SECRET]",
        "[REDACTED_PRIVATE_KEY]",
    ] {
        assert!(
            scout_body.contains(marker),
            "expected {marker} in Scout prompt"
        );
    }
    assert!(
        !scout_body.contains("APP_ENV_FLAG"),
        "protected .env file content must not appear in Scout prompt"
    );
}
