use std::process::Command;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use chrono::{Duration as ChronoDuration, Utc};
use reqwest::header::{ACCEPT, AUTHORIZATION, HeaderMap, HeaderValue, RETRY_AFTER, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};

use crate::scoring::extract_fingerprint_marker;
use crate::tracker::{
    CreatedIssue, ExistingIssue, FetchIssuesOptions, IssueTracker, NewIssueRequest,
};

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

impl GitHubTracker {
    pub fn new(
        api_base_url: impl Into<String>,
        repo_slug: impl Into<String>,
        token: Option<String>,
    ) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(USER_AGENT, HeaderValue::from_static("issuefox-cli/0.1"));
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

    async fn fetch_state_pages(
        &self,
        state: &str,
        since: Option<&str>,
        max_items: usize,
    ) -> Result<Vec<ExistingIssue>> {
        let mut collected = Vec::new();
        let mut page = 1usize;

        while collected.len() < max_items {
            let mut url = format!(
                "{}/repos/{}/issues?state={}&per_page=100&page={}&sort=updated&direction=desc",
                self.api_base_url, self.repo_slug, state, page
            );
            if let Some(s) = since {
                url.push_str(&format!("&since={s}"));
            }

            let resp = self.send_with_retry(|| self.client.get(&url)).await?;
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

            let items: Vec<GhIssueResponse> = resp
                .json()
                .await
                .context("Failed to parse GitHub issues JSON")?;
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
                    break;
                }
            }

            if page_len < 100 {
                break;
            }
            page += 1;
        }

        Ok(collected)
    }

    async fn send_with_retry<F>(&self, build_req: F) -> Result<reqwest::Response>
    where
        F: Fn() -> reqwest::RequestBuilder,
    {
        let mut attempt = 0u32;
        loop {
            let resp = build_req()
                .send()
                .await
                .context("GitHub HTTP request failed")?;
            let status = resp.status();
            let retryable = status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();

            if !retryable || attempt >= 3 {
                return Ok(resp);
            }

            let delay_secs = resp
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(1u64 << attempt);

            attempt += 1;
            tokio::time::sleep(Duration::from_secs(delay_secs.min(10))).await;
        }
    }
}

#[async_trait]
impl IssueTracker for GitHubTracker {
    async fn fetch_issues(&self, opts: &FetchIssuesOptions) -> Result<Vec<ExistingIssue>> {
        let mut issues = self
            .fetch_state_pages("open", None, opts.max_open_issues)
            .await?;

        if opts.include_closed_days > 0 {
            let since = (Utc::now() - ChronoDuration::days(opts.include_closed_days as i64))
                .format("%Y-%m-%dT%H:%M:%SZ")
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
            .send_with_retry(|| self.client.post(&url).json(&payload))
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path, query_param};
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
}
