use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use jiff::{SignedDuration, Timestamp};
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderMap, HeaderValue, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::scoring::{extract_fingerprint_marker, has_fingerprint_marker};
use crate::tracker::{
    CreatedIssue, ExistingIssue, FetchIssuesOptions, IssueComment, IssueTracker, MAX_COMMENT_PAGES,
    NewIssueRequest, PR_COMMENT_MARKER, PrComment, RetryPolicy, send_with_retry,
};

const MAX_ISSUE_PAGES: usize = 20;

pub struct GitHubTracker {
    client: Client,
    api_base_url: String,
    repo_slug: String,
}

#[derive(Debug, Deserialize)]
struct GhIssueResponse {
    number: u64,
    title: String,
    body: Option<String>,
    state: String,
    state_reason: Option<String>,
    labels: Vec<GhLabel>,
    html_url: String,
    updated_at: String,
    pull_request: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
struct GhLabel {
    name: String,
}

#[derive(Debug, Serialize)]
struct GhCreateIssuePayload<'a> {
    title: &'a str,
    body: &'a str,
    labels: &'a [String],
}

#[derive(Debug, Deserialize)]
struct GhCreatedIssueResponse {
    number: u64,
    html_url: String,
    title: String,
}

#[derive(Debug, Deserialize)]
struct GhIssueComment {
    id: u64,
    body: Option<String>,
    #[serde(default)]
    html_url: String,
}

#[derive(Debug, Serialize)]
struct GhCommentPayload<'a> {
    body: &'a str,
}

#[derive(Debug, Deserialize)]
struct GhCommentResponse {
    id: u64,
    html_url: String,
}

impl GitHubTracker {
    pub fn new(
        api_base_url: impl Into<String>,
        repo_slug: impl Into<String>,
        token: Option<String>,
    ) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static(concat!("issuefox/", env!("CARGO_PKG_VERSION"))),
        );
        headers.insert(
            ACCEPT,
            HeaderValue::from_static("application/vnd.github+json"),
        );
        headers.insert(
            "X-GitHub-Api-Version",
            HeaderValue::from_static("2022-11-28"),
        );

        if let Some(tok) = token {
            let value = HeaderValue::from_str(&format!("Bearer {}", tok.trim()))
                .context("Invalid GitHub token header value")?;
            headers.insert(AUTHORIZATION, value);
        }

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .context("Failed to initialize GitHub HTTP client")?;

        Ok(Self {
            client,
            api_base_url: api_base_url.into().trim_end_matches('/').to_string(),
            repo_slug: repo_slug.into(),
        })
    }

    pub fn resolve_token(preferred_env: &str) -> Option<String> {
        for key in [preferred_env, "GITHUB_TOKEN", "GH_TOKEN"] {
            if let Ok(val) = std::env::var(key)
                && !val.trim().is_empty()
            {
                return Some(val.trim().to_string());
            }
        }
        // Optional local fallback via `gh auth token`
        if let Ok(output) = Command::new("gh").args(["auth", "token"]).output()
            && output.status.success()
        {
            let tok = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !tok.is_empty() {
                return Some(tok);
            }
        }
        None
    }

    async fn fetch_issues_page(
        &self,
        state: &str,
        since: Option<&str>,
        page: usize,
    ) -> Result<Vec<GhIssueResponse>> {
        let mut url = format!(
            "{}/repos/{}/issues?state={}&per_page=100&page={}&sort=updated&direction=desc",
            self.api_base_url, self.repo_slug, state, page
        );
        if let Some(s) = since {
            url.push_str(&format!("&since={s}"));
        }

        let resp = self
            .send_with_retry(RetryPolicy::Idempotent, || self.client.get(&url))
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitHub API returned {} when fetching {} issues for {}: {}",
                status,
                state,
                self.repo_slug,
                text
            );
        }

        resp.json()
            .await
            .context("Failed to parse GitHub issues JSON")
    }

    async fn fetch_state_pages(
        &self,
        state: &str,
        since: Option<&str>,
        max_items: usize,
    ) -> Result<Vec<ExistingIssue>> {
        if max_items == 0 {
            return Ok(Vec::new());
        }

        let mut collected = Vec::new();

        for page in 1..=MAX_ISSUE_PAGES {
            let items = self.fetch_issues_page(state, since, page).await?;
            let page_len = items.len();

            for item in items {
                // GitHub's /issues endpoint also returns pull requests; skip them.
                if item.pull_request.is_some() {
                    continue;
                }
                let body = item.body.unwrap_or_default();
                let fingerprint = extract_fingerprint_marker(&body);
                collected.push(ExistingIssue {
                    number: item.number,
                    title: item.title,
                    body,
                    state: item.state,
                    state_reason: item.state_reason,
                    labels: item.labels.into_iter().map(|l| l.name).collect(),
                    html_url: item.html_url,
                    updated_at: item.updated_at,
                    fingerprint,
                });
                if collected.len() >= max_items {
                    return Ok(collected);
                }
            }

            if page_len < 100 {
                break;
            }

            if page == MAX_ISSUE_PAGES {
                warn!(
                    repo = %self.repo_slug,
                    state,
                    max_pages = MAX_ISSUE_PAGES,
                    collected = collected.len(),
                    max_items,
                    "Reached GitHub issues pagination cap before collecting requested issues; remaining pages skipped"
                );
            }
        }

        Ok(collected)
    }

    async fn list_issue_comments_page(
        &self,
        issue_number: u64,
        page: usize,
    ) -> Result<Vec<GhIssueComment>> {
        let url = format!(
            "{}/repos/{}/issues/{}/comments?per_page=100&page={}",
            self.api_base_url, self.repo_slug, issue_number, page
        );

        let resp = self
            .send_with_retry(RetryPolicy::Idempotent, || self.client.get(&url))
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitHub API returned {} when listing comments for {}#{}: {}",
                status,
                self.repo_slug,
                issue_number,
                text
            );
        }

        resp.json()
            .await
            .context("Failed to parse GitHub issue comments JSON")
    }

    async fn find_sticky_pr_comment_ids(&self, pr_number: u64) -> Result<Vec<u64>> {
        let mut matches = Vec::new();

        for page in 1..=MAX_COMMENT_PAGES {
            let items = self.list_issue_comments_page(pr_number, page).await?;
            let page_len = items.len();

            for item in items {
                if item
                    .body
                    .as_deref()
                    .is_some_and(|b| b.trim_start().starts_with(PR_COMMENT_MARKER))
                {
                    matches.push(item.id);
                }
            }

            if page_len < 100 {
                break;
            }
        }

        Ok(matches)
    }

    async fn find_comment_by_fingerprint(
        &self,
        issue_number: u64,
        fingerprint: &str,
    ) -> Result<Option<GhIssueComment>> {
        for page in 1..=MAX_COMMENT_PAGES {
            let items = self.list_issue_comments_page(issue_number, page).await?;
            let page_len = items.len();

            for item in items {
                if item
                    .body
                    .as_deref()
                    .is_some_and(|b| has_fingerprint_marker(b, fingerprint))
                {
                    return Ok(Some(item));
                }
            }

            if page_len < 100 {
                break;
            }
        }

        Ok(None)
    }

    async fn send_with_retry<F>(
        &self,
        policy: RetryPolicy,
        build_req: F,
    ) -> Result<reqwest::Response>
    where
        F: Fn() -> reqwest::RequestBuilder,
    {
        send_with_retry("GitHub", policy, build_req).await
    }
}

#[async_trait]
impl IssueTracker for GitHubTracker {
    async fn fetch_issues(&self, opts: &FetchIssuesOptions) -> Result<Vec<ExistingIssue>> {
        let mut issues = self
            .fetch_state_pages("open", None, opts.max_open_issues)
            .await?;

        if opts.include_closed_days > 0 {
            let since = (Timestamp::now()
                - SignedDuration::from_hours(i64::from(opts.include_closed_days) * 24))
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
            let closed = self.fetch_state_pages("closed", Some(&since), 100).await?;
            issues.extend(closed);
        }

        Ok(issues)
    }

    async fn create_issue(&self, req: &NewIssueRequest) -> Result<CreatedIssue> {
        let url = format!("{}/repos/{}/issues", self.api_base_url, self.repo_slug);
        let payload = GhCreateIssuePayload {
            title: &req.title,
            body: &req.body,
            labels: &req.labels,
        };

        let resp = self
            .send_with_retry(RetryPolicy::RateLimitOnly, || {
                self.client.post(&url).json(&payload)
            })
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitHub API returned {} when creating issue in {}: {}",
                status,
                self.repo_slug,
                text
            );
        }

        let created: GhCreatedIssueResponse = resp
            .json()
            .await
            .context("Failed to parse created GitHub issue JSON")?;

        Ok(CreatedIssue {
            number: created.number,
            html_url: created.html_url,
            title: created.title,
        })
    }

    async fn comment_on_issue(&self, number: u64, body: &str) -> Result<IssueComment> {
        if number == 0 {
            anyhow::bail!("Issue number must be >= 1");
        }

        if let Some(fp) = extract_fingerprint_marker(body)
            && let Some(existing) = self.find_comment_by_fingerprint(number, &fp).await?
        {
            return Ok(IssueComment {
                id: existing.id,
                issue_number: number,
                html_url: existing.html_url,
                deduplicated: true,
            });
        }

        let url = format!(
            "{}/repos/{}/issues/{}/comments",
            self.api_base_url, self.repo_slug, number
        );
        let payload = GhCommentPayload { body };
        let resp = self
            .send_with_retry(RetryPolicy::RateLimitOnly, || {
                self.client.post(&url).json(&payload)
            })
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitHub API returned {} when commenting on {}#{}: {}",
                status,
                self.repo_slug,
                number,
                text
            );
        }

        let comment: GhCommentResponse = resp
            .json()
            .await
            .context("Failed to parse GitHub issue comment JSON")?;

        Ok(IssueComment {
            id: comment.id,
            issue_number: number,
            html_url: comment.html_url,
            deduplicated: false,
        })
    }

    async fn upsert_pr_comment(&self, pr_number: u64, body: &str) -> Result<PrComment> {
        let final_body = if body.trim_start().starts_with(PR_COMMENT_MARKER) {
            body.to_string()
        } else {
            format!("{PR_COMMENT_MARKER}\n{body}")
        };

        let existing_ids = self.find_sticky_pr_comment_ids(pr_number).await?;
        let payload = GhCommentPayload { body: &final_body };

        // Try newest matching comment first; if an existing comment cannot be edited (403, e.g.
        // authored by another user), skip it and try earlier candidates before falling back to POST.
        for comment_id in existing_ids.into_iter().rev() {
            let url = format!(
                "{}/repos/{}/issues/comments/{}",
                self.api_base_url, self.repo_slug, comment_id
            );
            let resp = self
                .send_with_retry(RetryPolicy::Idempotent, || {
                    self.client.patch(&url).json(&payload)
                })
                .await?;
            let status = resp.status();
            if status == StatusCode::FORBIDDEN {
                continue;
            }
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                anyhow::bail!(
                    "GitHub API returned {} when updating PR comment on {}#{}: {}",
                    status,
                    self.repo_slug,
                    pr_number,
                    text
                );
            }

            let comment: GhCommentResponse = resp
                .json()
                .await
                .context("Failed to parse GitHub PR comment JSON")?;

            return Ok(PrComment {
                id: comment.id,
                html_url: comment.html_url,
                updated: true,
            });
        }

        let url = format!(
            "{}/repos/{}/issues/{}/comments",
            self.api_base_url, self.repo_slug, pr_number
        );
        let resp = self
            .send_with_retry(RetryPolicy::RateLimitOnly, || {
                self.client.post(&url).json(&payload)
            })
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitHub API returned {} when creating PR comment on {}#{}: {}",
                status,
                self.repo_slug,
                pr_number,
                text
            );
        }

        let comment: GhCommentResponse = resp
            .json()
            .await
            .context("Failed to parse GitHub PR comment JSON")?;

        Ok(PrComment {
            id: comment.id,
            html_url: comment.html_url,
            updated: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{body_string_contains, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn fetches_open_and_closed_issues_and_skips_prs() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "open"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "number": 12,
                    "title": "Existing bug",
                    "body": "Details\n<!-- issuefox:fp=deadbeef1234 -->",
                    "state": "open",
                    "state_reason": null,
                    "labels": [{"name": "bug"}],
                    "html_url": "https://github.com/octo/demo/issues/12",
                    "updated_at": "2026-12-01T00:00:00Z"
                },
                {
                    "number": 13,
                    "title": "A pull request",
                    "body": "PR body",
                    "state": "open",
                    "state_reason": null,
                    "labels": [],
                    "html_url": "https://github.com/octo/demo/pull/13",
                    "updated_at": "2026-12-01T00:00:00Z",
                    "pull_request": {"url": "https://api.github.com/repos/octo/demo/pulls/13"}
                }
            ])))
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "closed"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "number": 9,
                    "title": "Rejected refactor",
                    "body": "No thanks",
                    "state": "closed",
                    "state_reason": "not_planned",
                    "labels": [],
                    "html_url": "https://github.com/octo/demo/issues/9",
                    "updated_at": "2026-11-20T00:00:00Z"
                }
            ])))
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let issues = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 90,
                max_open_issues: 50,
            })
            .await
            .unwrap();

        assert_eq!(issues.len(), 2);
        assert_eq!(issues[0].number, 12);
        assert_eq!(issues[0].fingerprint.as_deref(), Some("deadbeef1234"));
        assert_eq!(issues[1].number, 9);
        assert_eq!(issues[1].state_reason.as_deref(), Some("not_planned"));
    }

    #[tokio::test]
    async fn creates_issue_via_github_api() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "number": 42,
                "html_url": "https://github.com/octo/demo/issues/42",
                "title": "Add timeout"
            })))
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let created = tracker
            .create_issue(&NewIssueRequest {
                title: "Add timeout".into(),
                body: "Details".into(),
                labels: vec!["issuefox".into()],
            })
            .await
            .unwrap();

        assert_eq!(created.number, 42);
        assert_eq!(created.html_url, "https://github.com/octo/demo/issues/42");
    }

    #[tokio::test]
    async fn upserts_sticky_pr_comment_create_then_update() {
        let server = MockServer::start().await;

        // First scan: PR has only an unrelated reviewer comment -> creates sticky comment.
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/7/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 100,
                    "body": "LGTM! Just one small nit."
                }
            ])))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/7/comments"))
            .and(body_string_contains(PR_COMMENT_MARKER))
            .and(body_string_contains("Initial summary"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 200,
                "html_url": "https://github.com/octo/demo/pull/7#issuecomment-200"
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Second scan (force-push): PR now has the sticky comment -> updates in place via PATCH.
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/7/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 100,
                    "body": "LGTM! Just one small nit."
                },
                {
                    "id": 200,
                    "body": format!("{PR_COMMENT_MARKER}\nInitial summary")
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("PATCH"))
            .and(path("/repos/octo/demo/issues/comments/200"))
            .and(body_string_contains(PR_COMMENT_MARKER))
            .and(body_string_contains("Updated summary"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": 200,
                "html_url": "https://github.com/octo/demo/pull/7#issuecomment-200"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();

        let created = tracker
            .upsert_pr_comment(7, &format!("{PR_COMMENT_MARKER}\nInitial summary"))
            .await
            .unwrap();
        assert_eq!(created.id, 200);
        assert!(!created.updated);
        assert_eq!(
            created.html_url,
            "https://github.com/octo/demo/pull/7#issuecomment-200"
        );

        let updated = tracker
            .upsert_pr_comment(7, &format!("{PR_COMMENT_MARKER}\nUpdated summary"))
            .await
            .unwrap();
        assert_eq!(updated.id, 200);
        assert!(updated.updated);
        assert_eq!(
            updated.html_url,
            "https://github.com/octo/demo/pull/7#issuecomment-200"
        );
    }

    #[tokio::test]
    async fn upsert_pr_comment_prepends_marker_when_missing_and_paginates() {
        let server = MockServer::start().await;

        // Page 1: 100 unrelated comments -> triggers page 2 fetch.
        let page1: Vec<serde_json::Value> = (1..=100)
            .map(|i| serde_json::json!({ "id": i, "body": format!("Comment {i}") }))
            .collect();
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/9/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(page1))
            .expect(1)
            .mount(&server)
            .await;

        // Page 2: contains the sticky comment (marker at start of body).
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/9/comments"))
            .and(query_param("page", "2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 505,
                    "body": format!("{PR_COMMENT_MARKER}\nOld header")
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        // Calling upsert_pr_comment without the marker should automatically include it.
        Mock::given(method("PATCH"))
            .and(path("/repos/octo/demo/issues/comments/505"))
            .and(body_string_contains(PR_COMMENT_MARKER))
            .and(body_string_contains("Plain body"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": 505,
                "html_url": "https://github.com/octo/demo/pull/9#issuecomment-505"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let comment = tracker.upsert_pr_comment(9, "Plain body").await.unwrap();
        assert_eq!(comment.id, 505);
        assert!(comment.updated);
    }

    #[tokio::test]
    async fn upsert_pr_comment_ignores_mid_body_marker_and_falls_back_on_403() {
        let server = MockServer::start().await;

        // Comment 10 mentions the marker mid-body (must be ignored).
        // Comment 11 starts with the marker but belongs to another user (PATCH returns 403).
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/12/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 10,
                    "body": format!("Quoting marker `{PR_COMMENT_MARKER}` in discussion")
                },
                {
                    "id": 11,
                    "body": format!("{PR_COMMENT_MARKER}\nSpoofed by another user")
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("PATCH"))
            .and(path("/repos/octo/demo/issues/comments/11"))
            .respond_with(ResponseTemplate::new(403).set_body_string("Forbidden"))
            .expect(1)
            .mount(&server)
            .await;

        // Falls back to creating a fresh sticky comment.
        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/12/comments"))
            .and(body_string_contains(PR_COMMENT_MARKER))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 99,
                "html_url": "https://github.com/octo/demo/pull/12#issuecomment-99"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let comment = tracker
            .upsert_pr_comment(12, &format!("{PR_COMMENT_MARKER}\nFresh summary"))
            .await
            .unwrap();
        assert_eq!(comment.id, 99);
        assert!(!comment.updated);
    }

    #[tokio::test]
    async fn comments_on_issue_and_deduplicates_matching_fingerprint() {
        use crate::scoring::format_fingerprint_marker;

        let server = MockServer::start().await;
        let fp1 = "aaaa1111bbbb2222";
        let fp2 = "cccc3333dddd4444";
        let marker1 = format_fingerprint_marker(fp1);
        let marker2 = format_fingerprint_marker(fp2);

        // Call 1 (fp1): only an unrelated human comment exists -> POST creates #301.
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/42/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 100,
                    "body": "Anyone reproduced this yet?",
                    "html_url": "https://github.com/octo/demo/issues/42#issuecomment-100"
                }
            ])))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/42/comments"))
            .and(body_string_contains(&marker1))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 301,
                "html_url": "https://github.com/octo/demo/issues/42#issuecomment-301"
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Calls 2 & 3: comment #301 with fp1 now exists on issue #42.
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/42/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 100,
                    "body": "Anyone reproduced this yet?",
                    "html_url": "https://github.com/octo/demo/issues/42#issuecomment-100"
                },
                {
                    "id": 301,
                    "body": format!("### Follow-up\nDetails\n\n{marker1}\n"),
                    "html_url": "https://github.com/octo/demo/issues/42#issuecomment-301"
                }
            ])))
            .expect(2)
            .mount(&server)
            .await;

        // Call 3 (fp2): distinct fingerprint on the same issue should still POST -> #302.
        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/42/comments"))
            .and(body_string_contains(&marker2))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 302,
                "html_url": "https://github.com/octo/demo/issues/42#issuecomment-302"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();

        let created = tracker
            .comment_on_issue(42, &format!("### Follow-up\nDetails\n\n{marker1}\n"))
            .await
            .unwrap();
        assert_eq!(created.id, 301);
        assert_eq!(created.issue_number, 42);
        assert!(!created.deduplicated);
        assert_eq!(
            created.html_url,
            "https://github.com/octo/demo/issues/42#issuecomment-301"
        );

        let deduped = tracker
            .comment_on_issue(42, &format!("### Follow-up\nRerun\n\n{marker1}\n"))
            .await
            .unwrap();
        assert_eq!(deduped.id, 301);
        assert_eq!(deduped.issue_number, 42);
        assert!(deduped.deduplicated);
        assert_eq!(
            deduped.html_url,
            "https://github.com/octo/demo/issues/42#issuecomment-301"
        );

        let distinct = tracker
            .comment_on_issue(42, &format!("### Second finding\nMore\n\n{marker2}\n"))
            .await
            .unwrap();
        assert_eq!(distinct.id, 302);
        assert_eq!(distinct.issue_number, 42);
        assert!(!distinct.deduplicated);
    }

    #[tokio::test]
    async fn comment_on_issue_deduplicates_across_paginated_comments() {
        use crate::scoring::format_fingerprint_marker;

        let server = MockServer::start().await;
        let marker = format_fingerprint_marker("faceb00c12345678");

        let page1: Vec<serde_json::Value> = (1..=100)
            .map(|i| {
                serde_json::json!({
                    "id": i,
                    "body": format!("Comment {i}"),
                    "html_url": format!("https://github.com/octo/demo/issues/15#issuecomment-{i}")
                })
            })
            .collect();
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/15/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(page1))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/15/comments"))
            .and(query_param("page", "2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 405,
                    "body": format!("Previous update\n{marker}"),
                    "html_url": "https://github.com/octo/demo/issues/15#issuecomment-405"
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let res = tracker
            .comment_on_issue(15, &format!("New update\n{marker}"))
            .await
            .unwrap();
        assert_eq!(res.id, 405);
        assert_eq!(res.issue_number, 15);
        assert!(res.deduplicated);
        assert_eq!(
            res.html_url,
            "https://github.com/octo/demo/issues/15#issuecomment-405"
        );
    }

    #[tokio::test]
    async fn comment_on_issue_without_fingerprint_posts_directly_and_rejects_zero() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/8/comments"))
            .and(body_string_contains("Plain follow-up note"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 501,
                "html_url": "https://github.com/octo/demo/issues/8#issuecomment-501"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let err = tracker.comment_on_issue(0, "Plain follow-up note").await;
        assert!(err.is_err());

        let created = tracker
            .comment_on_issue(8, "Plain follow-up note")
            .await
            .unwrap();
        assert_eq!(created.id, 501);
        assert_eq!(created.issue_number, 8);
        assert!(!created.deduplicated);
    }

    #[tokio::test]
    async fn comment_on_issue_propagates_api_errors() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/999/comments"))
            .respond_with(ResponseTemplate::new(404).set_body_string("Not Found"))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let err = tracker
            .comment_on_issue(999, "No marker here")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("404"));
        assert!(err.to_string().contains("octo/demo#999"));
    }

    #[tokio::test]
    async fn comment_on_issue_ignores_inline_quoted_fingerprint_markers() {
        use crate::scoring::format_fingerprint_marker;

        let server = MockServer::start().await;
        let marker = format_fingerprint_marker("deadbeef12345678");

        // An existing human comment quotes the marker inline — must NOT suppress posting.
        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues/55/comments"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 10,
                    "body": format!("Look at `{marker}` in the parser tests"),
                    "html_url": "https://github.com/octo/demo/issues/55#issuecomment-10"
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues/55/comments"))
            .and(body_string_contains(&marker))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 601,
                "html_url": "https://github.com/octo/demo/issues/55#issuecomment-601"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let body = format!(
            "### Follow-up\nMentions `{}` inline.\n\n{marker}\n",
            format_fingerprint_marker("quoted0000000000")
        );
        let created = tracker.comment_on_issue(55, &body).await.unwrap();
        assert_eq!(created.id, 601);
        assert!(!created.deduplicated);
    }

    fn mock_pr_json(number: u64) -> serde_json::Value {
        serde_json::json!({
            "number": number,
            "title": format!("Dependabot PR #{number}"),
            "body": "Bump dependency",
            "state": "open",
            "state_reason": null,
            "labels": [],
            "html_url": format!("https://github.com/octo/demo/pull/{number}"),
            "updated_at": "2026-12-01T00:00:00Z",
            "pull_request": {"url": format!("https://api.github.com/repos/octo/demo/pulls/{number}")}
        })
    }

    fn mock_issue_json(number: u64) -> serde_json::Value {
        serde_json::json!({
            "number": number,
            "title": format!("Issue #{number}"),
            "body": "Issue details",
            "state": "open",
            "state_reason": null,
            "labels": [{"name": "bug"}],
            "html_url": format!("https://github.com/octo/demo/issues/{number}"),
            "updated_at": "2026-12-01T00:00:00Z"
        })
    }

    #[tokio::test]
    async fn fetch_issues_stops_at_page_cap_when_pages_contain_only_prs() {
        let server = MockServer::start().await;
        let pr_page: Vec<serde_json::Value> = (1..=100).map(mock_pr_json).collect();

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "open"))
            .respond_with(ResponseTemplate::new(200).set_body_json(pr_page))
            .expect(MAX_ISSUE_PAGES as u64)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let issues = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: 50,
            })
            .await
            .unwrap();

        assert!(issues.is_empty());

        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), MAX_ISSUE_PAGES);
        let requested_pages: Vec<String> = requests
            .iter()
            .filter_map(|req| {
                req.url
                    .query_pairs()
                    .find(|(k, _)| k == "page")
                    .map(|(_, v)| v.into_owned())
            })
            .collect();
        let expected_pages: Vec<String> = (1..=MAX_ISSUE_PAGES).map(|p| p.to_string()).collect();
        assert_eq!(requested_pages, expected_pages);
    }

    #[tokio::test]
    async fn fetch_issues_returns_partial_issues_when_page_cap_reached() {
        let server = MockServer::start().await;

        for page in 1..=MAX_ISSUE_PAGES {
            let base = (page as u64) * 1000;
            let mut items: Vec<serde_json::Value> =
                (1..=99).map(|i| mock_pr_json(base + i)).collect();
            items.push(mock_issue_json(page as u64));

            Mock::given(method("GET"))
                .and(path("/repos/octo/demo/issues"))
                .and(query_param("state", "open"))
                .and(query_param("page", page.to_string()))
                .respond_with(ResponseTemplate::new(200).set_body_json(items))
                .expect(1)
                .mount(&server)
                .await;
        }

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let issues = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: MAX_ISSUE_PAGES + 10,
            })
            .await
            .unwrap();

        assert_eq!(issues.len(), MAX_ISSUE_PAGES);
        let numbers: Vec<u64> = issues.iter().map(|i| i.number).collect();
        let expected: Vec<u64> = (1..=MAX_ISSUE_PAGES as u64).collect();
        assert_eq!(numbers, expected);
    }

    #[tokio::test]
    async fn fetch_issues_retries_403_with_retry_after_and_succeeds() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "open"))
            .respond_with(
                ResponseTemplate::new(403)
                    .insert_header("Retry-After", "0")
                    .set_body_string("You have exceeded a secondary rate limit"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "open"))
            .respond_with(ResponseTemplate::new(200).set_body_json(vec![mock_issue_json(77)]))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let issues = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: 50,
            })
            .await
            .unwrap();

        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].number, 77);
    }

    #[tokio::test]
    async fn create_issue_retries_403_with_retry_after_and_succeeds() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues"))
            .respond_with(
                ResponseTemplate::new(403)
                    .insert_header("Retry-After", "0")
                    .set_body_string("You have exceeded a secondary rate limit"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "number": 88,
                "html_url": "https://github.com/octo/demo/issues/88",
                "title": "Retry secondary rate limit"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let created = tracker
            .create_issue(&NewIssueRequest {
                title: "Retry secondary rate limit".into(),
                body: "Details".into(),
                labels: vec!["bug".into()],
            })
            .await
            .unwrap();

        assert_eq!(created.number, 88);
        assert_eq!(created.html_url, "https://github.com/octo/demo/issues/88");
    }

    #[tokio::test]
    async fn fetch_issues_does_not_retry_403_without_retry_after() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "open"))
            .respond_with(ResponseTemplate::new(403).set_body_string("Forbidden"))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let err = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: 50,
            })
            .await
            .unwrap_err();

        assert!(err.to_string().contains("403"), "{err}");
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn create_issue_does_not_retry_403_without_retry_after() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/repos/octo/demo/issues"))
            .respond_with(ResponseTemplate::new(403).set_body_string("Resource not accessible"))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let err = tracker
            .create_issue(&NewIssueRequest {
                title: "No permission".into(),
                body: "Details".into(),
                labels: vec![],
            })
            .await
            .unwrap_err();

        assert!(err.to_string().contains("403"), "{err}");
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn fetch_issues_stops_retrying_403_with_retry_after_after_max_retries() {
        use crate::tracker::TRACKER_MAX_RETRIES;

        let server = MockServer::start().await;
        let expected_attempts = u64::from(TRACKER_MAX_RETRIES) + 1;

        Mock::given(method("GET"))
            .and(path("/repos/octo/demo/issues"))
            .and(query_param("state", "open"))
            .respond_with(
                ResponseTemplate::new(403)
                    .insert_header("Retry-After", "0")
                    .set_body_string("Secondary rate limit persisted"),
            )
            .expect(expected_attempts)
            .mount(&server)
            .await;

        let tracker = GitHubTracker::new(server.uri(), "octo/demo", Some("tok".into())).unwrap();
        let err = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: 50,
            })
            .await
            .unwrap_err();

        assert!(err.to_string().contains("403"), "{err}");
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            expected_attempts as usize
        );
    }
}
