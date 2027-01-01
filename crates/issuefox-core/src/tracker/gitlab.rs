use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use jiff::{SignedDuration, Timestamp};
use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, USER_AGENT};
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};

use crate::scoring::{extract_fingerprint_marker, has_fingerprint_marker};
use crate::tracker::{
    CreatedIssue, ExistingIssue, FetchIssuesOptions, IssueComment, IssueTracker, MAX_COMMENT_PAGES,
    NewIssueRequest, PR_COMMENT_MARKER, PrComment, RetryPolicy, send_with_retry,
};

pub struct GitLabTracker {
    client: Client,
    api_base_url: String,
    project_raw: String,
    encoded_project: String,
}

#[derive(Debug, Deserialize)]
struct GlIssueResponse {
    iid: u64,
    title: String,
    description: Option<String>,
    state: String,
    #[serde(default)]
    labels: Vec<String>,
    web_url: String,
    updated_at: String,
    #[serde(default)]
    moved_to_id: Option<u64>,
    #[serde(default)]
    duplicated_to_id: Option<u64>,
}

#[derive(Debug, Serialize)]
struct GlCreateIssuePayload<'a> {
    title: &'a str,
    description: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    labels: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GlCreatedIssueResponse {
    iid: u64,
    web_url: String,
    title: String,
}

#[derive(Debug, Deserialize)]
struct GlNote {
    id: u64,
    #[serde(default)]
    body: String,
    #[serde(default)]
    system: bool,
}

#[derive(Debug, Serialize)]
struct GlNotePayload<'a> {
    body: &'a str,
}

impl GitLabTracker {
    pub fn new(
        api_base_url: impl Into<String>,
        project: impl Into<String>,
        token: Option<String>,
    ) -> Result<Self> {
        let raw_project = normalize_gitlab_project(&project.into());
        if raw_project.is_empty() {
            anyhow::bail!("GitLab project ID or namespace/project path must not be empty");
        }

        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static(concat!("issuefox/", env!("CARGO_PKG_VERSION"))),
        );
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));

        if let Some(tok) = token {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                let value =
                    HeaderValue::from_str(trimmed).context("Invalid GitLab token header value")?;
                headers.insert("PRIVATE-TOKEN", value);
            }
        }

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .context("Failed to initialize GitLab HTTP client")?;

        let encoded_project = encode_gitlab_project(&raw_project);

        Ok(Self {
            client,
            api_base_url: api_base_url.into().trim_end_matches('/').to_string(),
            project_raw: raw_project,
            encoded_project,
        })
    }

    pub fn resolve_token(preferred_env: &str) -> Option<String> {
        for key in [preferred_env, "GITLAB_TOKEN", "GL_TOKEN"] {
            if let Ok(val) = std::env::var(key)
                && !val.trim().is_empty()
            {
                return Some(val.trim().to_string());
            }
        }
        None
    }

    fn web_base_url(&self) -> &str {
        self.api_base_url
            .strip_suffix("/api/v4")
            .unwrap_or(&self.api_base_url)
    }

    fn issue_note_url(&self, issue_iid: u64, note_id: u64) -> String {
        let base = self.web_base_url();
        if self.project_raw.contains('/') {
            format!(
                "{base}/{}/-/issues/{issue_iid}#note_{note_id}",
                self.project_raw
            )
        } else {
            format!(
                "{base}/projects/{}/issues/{issue_iid}#note_{note_id}",
                self.project_raw
            )
        }
    }

    fn mr_note_url(&self, mr_iid: u64, note_id: u64) -> String {
        let base = self.web_base_url();
        if self.project_raw.contains('/') {
            format!(
                "{base}/{}/-/merge_requests/{mr_iid}#note_{note_id}",
                self.project_raw
            )
        } else {
            format!(
                "{base}/projects/{}/merge_requests/{mr_iid}#note_{note_id}",
                self.project_raw
            )
        }
    }

    async fn fetch_state_pages(
        &self,
        state: &str,
        updated_after: Option<&str>,
        max_items: usize,
    ) -> Result<Vec<ExistingIssue>> {
        let mut collected = Vec::new();
        let mut page = 1usize;

        while collected.len() < max_items {
            let mut url = format!(
                "{}/projects/{}/issues?state={}&per_page=100&page={}&order_by=updated_at&sort=desc",
                self.api_base_url, self.encoded_project, state, page
            );
            if let Some(since) = updated_after {
                url.push_str(&format!("&updated_after={since}"));
            }

            let resp = send_with_retry("GitLab", RetryPolicy::Idempotent, || self.client.get(&url))
                .await?;
            let status = resp.status();
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                anyhow::bail!(
                    "GitLab API returned {} when fetching {} issues for {}: {}",
                    status,
                    state,
                    self.project_raw,
                    text
                );
            }

            let next_page_empty = resp
                .headers()
                .get("x-next-page")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.trim().is_empty());

            let items: Vec<GlIssueResponse> = resp
                .json()
                .await
                .context("Failed to parse GitLab issues JSON")?;
            let page_len = items.len();

            for item in items {
                let body = item.description.unwrap_or_default();
                let fingerprint = extract_fingerprint_marker(&body);
                let normalized_state = if item.state.eq_ignore_ascii_case("opened") {
                    "open".to_string()
                } else {
                    item.state.to_ascii_lowercase()
                };
                let state_reason = infer_gitlab_state_reason(
                    &normalized_state,
                    item.duplicated_to_id,
                    item.moved_to_id,
                    &item.labels,
                );

                collected.push(ExistingIssue {
                    number: item.iid,
                    title: item.title,
                    body,
                    state: normalized_state,
                    state_reason,
                    labels: item.labels,
                    html_url: item.web_url,
                    updated_at: item.updated_at,
                    fingerprint,
                });

                if collected.len() >= max_items {
                    break;
                }
            }

            if page_len < 100 || next_page_empty {
                break;
            }
            page += 1;
        }

        Ok(collected)
    }

    async fn list_notes_page(
        &self,
        resource: &str,
        iid: u64,
        page: usize,
    ) -> Result<(Vec<GlNote>, bool)> {
        let url = format!(
            "{}/projects/{}/{}/{}/notes?per_page=100&page={}&sort=asc",
            self.api_base_url, self.encoded_project, resource, iid, page
        );

        let resp =
            send_with_retry("GitLab", RetryPolicy::Idempotent, || self.client.get(&url)).await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitLab API returned {} when listing notes for {} ({} #{}): {}",
                status,
                self.project_raw,
                resource,
                iid,
                text
            );
        }

        let next_page_empty = resp
            .headers()
            .get("x-next-page")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.trim().is_empty());

        let notes: Vec<GlNote> = resp
            .json()
            .await
            .context("Failed to parse GitLab notes JSON")?;
        Ok((notes, next_page_empty))
    }

    async fn find_issue_note_by_fingerprint(
        &self,
        issue_iid: u64,
        fingerprint: &str,
    ) -> Result<Option<GlNote>> {
        for page in 1..=MAX_COMMENT_PAGES {
            let (notes, next_page_empty) = self.list_notes_page("issues", issue_iid, page).await?;
            let page_len = notes.len();

            for note in notes {
                if !note.system && has_fingerprint_marker(&note.body, fingerprint) {
                    return Ok(Some(note));
                }
            }

            if page_len < 100 || next_page_empty {
                break;
            }
        }
        Ok(None)
    }

    async fn find_sticky_mr_note_ids(&self, mr_iid: u64) -> Result<Vec<u64>> {
        let mut matches = Vec::new();
        for page in 1..=MAX_COMMENT_PAGES {
            let (notes, next_page_empty) =
                self.list_notes_page("merge_requests", mr_iid, page).await?;
            let page_len = notes.len();

            for note in notes {
                if !note.system && note.body.trim_start().starts_with(PR_COMMENT_MARKER) {
                    matches.push(note.id);
                }
            }

            if page_len < 100 || next_page_empty {
                break;
            }
        }
        Ok(matches)
    }
}

#[async_trait]
impl IssueTracker for GitLabTracker {
    async fn fetch_issues(&self, opts: &FetchIssuesOptions) -> Result<Vec<ExistingIssue>> {
        let mut issues = self
            .fetch_state_pages("opened", None, opts.max_open_issues)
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
        let url = format!(
            "{}/projects/{}/issues",
            self.api_base_url, self.encoded_project
        );
        let labels = if req.labels.is_empty() {
            None
        } else {
            Some(req.labels.join(","))
        };
        let payload = GlCreateIssuePayload {
            title: &req.title,
            description: &req.body,
            labels,
        };

        let resp = send_with_retry("GitLab", RetryPolicy::RateLimitOnly, || {
            self.client.post(&url).json(&payload)
        })
        .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitLab API returned {} when creating issue in {}: {}",
                status,
                self.project_raw,
                text
            );
        }

        let created: GlCreatedIssueResponse = resp
            .json()
            .await
            .context("Failed to parse created GitLab issue JSON")?;

        Ok(CreatedIssue {
            number: created.iid,
            html_url: created.web_url,
            title: created.title,
        })
    }

    async fn comment_on_issue(&self, number: u64, body: &str) -> Result<IssueComment> {
        if number == 0 {
            anyhow::bail!("Issue number must be >= 1");
        }

        if let Some(fp) = extract_fingerprint_marker(body)
            && let Some(existing) = self.find_issue_note_by_fingerprint(number, &fp).await?
        {
            return Ok(IssueComment {
                id: existing.id,
                issue_number: number,
                html_url: self.issue_note_url(number, existing.id),
                deduplicated: true,
            });
        }

        let url = format!(
            "{}/projects/{}/issues/{}/notes",
            self.api_base_url, self.encoded_project, number
        );
        let payload = GlNotePayload { body };
        let resp = send_with_retry("GitLab", RetryPolicy::RateLimitOnly, || {
            self.client.post(&url).json(&payload)
        })
        .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitLab API returned {} when commenting on {}#{}: {}",
                status,
                self.project_raw,
                number,
                text
            );
        }

        let note: GlNote = resp
            .json()
            .await
            .context("Failed to parse GitLab issue note JSON")?;

        Ok(IssueComment {
            id: note.id,
            issue_number: number,
            html_url: self.issue_note_url(number, note.id),
            deduplicated: false,
        })
    }

    async fn upsert_pr_comment(&self, pr_number: u64, body: &str) -> Result<PrComment> {
        if pr_number == 0 {
            anyhow::bail!("Merge request number must be >= 1");
        }

        let final_body = if body.trim_start().starts_with(PR_COMMENT_MARKER) {
            body.to_string()
        } else {
            format!("{PR_COMMENT_MARKER}\n{body}")
        };

        let existing_ids = self.find_sticky_mr_note_ids(pr_number).await?;
        let payload = GlNotePayload { body: &final_body };

        for note_id in existing_ids.into_iter().rev() {
            let url = format!(
                "{}/projects/{}/merge_requests/{}/notes/{}",
                self.api_base_url, self.encoded_project, pr_number, note_id
            );
            let resp = send_with_retry("GitLab", RetryPolicy::Idempotent, || {
                self.client.put(&url).json(&payload)
            })
            .await?;
            let status = resp.status();
            if status == StatusCode::FORBIDDEN {
                continue;
            }
            if !status.is_success() {
                let text = resp.text().await.unwrap_or_default();
                anyhow::bail!(
                    "GitLab API returned {} when updating MR comment on {}!{}: {}",
                    status,
                    self.project_raw,
                    pr_number,
                    text
                );
            }

            let note: GlNote = resp
                .json()
                .await
                .context("Failed to parse GitLab MR note JSON")?;

            return Ok(PrComment {
                id: note.id,
                html_url: self.mr_note_url(pr_number, note.id),
                updated: true,
            });
        }

        let url = format!(
            "{}/projects/{}/merge_requests/{}/notes",
            self.api_base_url, self.encoded_project, pr_number
        );
        let resp = send_with_retry("GitLab", RetryPolicy::RateLimitOnly, || {
            self.client.post(&url).json(&payload)
        })
        .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "GitLab API returned {} when creating MR comment on {}!{}: {}",
                status,
                self.project_raw,
                pr_number,
                text
            );
        }

        let note: GlNote = resp
            .json()
            .await
            .context("Failed to parse GitLab MR note JSON")?;

        Ok(PrComment {
            id: note.id,
            html_url: self.mr_note_url(pr_number, note.id),
            updated: false,
        })
    }
}

pub(crate) fn normalize_gitlab_project(project: &str) -> String {
    let trimmed = project.trim();
    let bytes = trimmed.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            decoded.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        decoded.push(bytes[i]);
        i += 1;
    }

    String::from_utf8(decoded)
        .unwrap_or_else(|_| trimmed.to_string())
        .trim()
        .trim_matches('/')
        .to_string()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

pub(crate) fn encode_gitlab_project(project: &str) -> String {
    let mut out = String::with_capacity(project.len());
    for byte in project.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn infer_gitlab_state_reason(
    normalized_state: &str,
    duplicated_to_id: Option<u64>,
    moved_to_id: Option<u64>,
    labels: &[String],
) -> Option<String> {
    if normalized_state != "closed" {
        return None;
    }

    if duplicated_to_id.is_some()
        || moved_to_id.is_some()
        || labels.iter().any(|l| l.eq_ignore_ascii_case("duplicate"))
    {
        return Some("duplicate".to_string());
    }

    if labels.iter().any(|l| {
        let lower = l.trim().to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "wontfix" | "won't fix" | "not planned" | "not_planned" | "canceled" | "cancelled"
        )
    }) {
        return Some("not_planned".to_string());
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::format_fingerprint_marker;
    use wiremock::matchers::{
        body_partial_json, body_string_contains, header, method, path, query_param,
    };
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn encodes_gitlab_project_ids_and_subgroup_paths() {
        assert_eq!(encode_gitlab_project("12345"), "12345");
        assert_eq!(encode_gitlab_project("acme/demo"), "acme%2Fdemo");
        assert_eq!(
            encode_gitlab_project("acme/platform/core-api"),
            "acme%2Fplatform%2Fcore-api"
        );
        // Pre-encoded paths must normalize cleanly instead of double-encoding to %252F.
        let normalized = normalize_gitlab_project("acme%2Fplatform%2Fcore-api");
        assert_eq!(normalized, "acme/platform/core-api");
        assert_eq!(
            encode_gitlab_project(&normalized),
            "acme%2Fplatform%2Fcore-api"
        );
    }

    #[tokio::test]
    async fn fetches_open_and_closed_issues_with_fingerprint_markers_and_state_reasons() {
        let server = MockServer::start().await;

        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fplatform%2Fapi/issues"))
            .and(query_param("state", "opened"))
            .and(header("PRIVATE-TOKEN", "glpat-secret"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-next-page", "")
                    .set_body_json(serde_json::json!([
                        {
                            "iid": 14,
                            "title": "Add connection timeout",
                            "description": "Details\n\n<!-- issuefox:fp=deadbeef12345678 -->\n",
                            "state": "opened",
                            "labels": ["issuefox", "bug"],
                            "web_url": "https://gitlab.com/acme/platform/api/-/issues/14",
                            "updated_at": "2026-12-10T10:00:00Z"
                        }
                    ])),
            )
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fplatform%2Fapi/issues"))
            .and(query_param("state", "closed"))
            .and(header("PRIVATE-TOKEN", "glpat-secret"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-next-page", "")
                    .set_body_json(serde_json::json!([
                        {
                            "iid": 9,
                            "title": "Duplicate retry issue",
                            "description": "Already tracked elsewhere",
                            "state": "closed",
                            "labels": ["bug"],
                            "web_url": "https://gitlab.com/acme/platform/api/-/issues/9",
                            "updated_at": "2026-12-01T00:00:00Z",
                            "duplicated_to_id": 14
                        },
                        {
                            "iid": 8,
                            "title": "Rejected style lint",
                            "description": null,
                            "state": "closed",
                            "labels": ["wontfix"],
                            "web_url": "https://gitlab.com/acme/platform/api/-/issues/8",
                            "updated_at": "2026-11-28T00:00:00Z"
                        }
                    ])),
            )
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitLabTracker::new(
            format!("{}/api/v4", server.uri()),
            "acme/platform/api",
            Some("glpat-secret".into()),
        )
        .unwrap();

        let issues = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 90,
                max_open_issues: 50,
            })
            .await
            .unwrap();

        assert_eq!(issues.len(), 3);
        assert_eq!(issues[0].number, 14);
        assert_eq!(issues[0].state, "open");
        assert_eq!(issues[0].state_reason, None);
        assert_eq!(issues[0].fingerprint.as_deref(), Some("deadbeef12345678"));
        assert_eq!(issues[0].labels, vec!["issuefox", "bug"]);

        assert_eq!(issues[1].number, 9);
        assert_eq!(issues[1].state, "closed");
        assert_eq!(issues[1].state_reason.as_deref(), Some("duplicate"));

        assert_eq!(issues[2].number, 8);
        assert_eq!(issues[2].state, "closed");
        assert_eq!(issues[2].state_reason.as_deref(), Some("not_planned"));
        assert_eq!(issues[2].body, "");
    }

    #[tokio::test]
    async fn creates_issue_via_gitlab_rest_api_and_retries_on_429() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/api/v4/projects/9876/issues"))
            .and(header("PRIVATE-TOKEN", "gl-tok"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "0")
                    .set_body_string("Too Many Requests"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/v4/projects/9876/issues"))
            .and(header("PRIVATE-TOKEN", "gl-tok"))
            .and(body_partial_json(serde_json::json!({
                "title": "Fix nil deref",
                "description": "Details\n<!-- issuefox:fp=abcd1234 -->",
                "labels": "issuefox,bug"
            })))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "iid": 42,
                "web_url": "https://gitlab.example.com/acme/demo/-/issues/42",
                "title": "Fix nil deref"
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitLabTracker::new(
            format!("{}/api/v4", server.uri()),
            "9876",
            Some("gl-tok".into()),
        )
        .unwrap();

        let created = tracker
            .create_issue(&NewIssueRequest {
                title: "Fix nil deref".into(),
                body: "Details\n<!-- issuefox:fp=abcd1234 -->".into(),
                labels: vec!["issuefox".into(), "bug".into()],
            })
            .await
            .unwrap();

        assert_eq!(created.number, 42);
        assert_eq!(
            created.html_url,
            "https://gitlab.example.com/acme/demo/-/issues/42"
        );
        assert_eq!(created.title, "Fix nil deref");
    }

    #[tokio::test]
    async fn comments_on_issue_and_deduplicates_fingerprint_ignoring_system_notes() {
        let server = MockServer::start().await;
        let marker = format_fingerprint_marker("cafe1234babe5678");

        // Call 1: only a system note mentions the marker (ignored) -> POST creates note 501.
        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fdemo/issues/17/notes"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 100,
                    "body": format!("changed description\n{marker}"),
                    "system": true
                }
            ])))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/v4/projects/acme%2Fdemo/issues/17/notes"))
            .and(body_string_contains(&marker))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 501,
                "body": format!("Follow-up\n\n{marker}\n"),
                "system": false
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Call 2: user note 501 now exists -> deduplicates without POST.
        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fdemo/issues/17/notes"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 501,
                    "body": format!("Follow-up\n\n{marker}\n"),
                    "system": false
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitLabTracker::new(
            format!("{}/api/v4", server.uri()),
            "acme/demo",
            Some("tok".into()),
        )
        .unwrap();

        assert!(tracker.comment_on_issue(0, "invalid").await.is_err());

        let created = tracker
            .comment_on_issue(17, &format!("Follow-up\n\n{marker}\n"))
            .await
            .unwrap();
        assert_eq!(created.id, 501);
        assert_eq!(created.issue_number, 17);
        assert!(!created.deduplicated);
        assert!(
            created
                .html_url
                .ends_with("/acme/demo/-/issues/17#note_501")
        );

        let deduped = tracker
            .comment_on_issue(17, &format!("Re-run\n\n{marker}\n"))
            .await
            .unwrap();
        assert_eq!(deduped.id, 501);
        assert!(deduped.deduplicated);
    }

    #[tokio::test]
    async fn upserts_sticky_mr_comment_create_then_update_with_403_fallback() {
        let server = MockServer::start().await;

        // Pass 1: no existing sticky note -> POST creates note 801.
        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fdemo/merge_requests/5/notes"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/api/v4/projects/acme%2Fdemo/merge_requests/5/notes"))
            .and(body_string_contains(PR_COMMENT_MARKER))
            .and(body_string_contains("Initial MR summary"))
            .respond_with(ResponseTemplate::new(201).set_body_json(serde_json::json!({
                "id": 801,
                "body": format!("{PR_COMMENT_MARKER}\nInitial MR summary"),
                "system": false
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Pass 2: sticky note 801 exists -> PUT updates in place.
        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fdemo/merge_requests/5/notes"))
            .and(query_param("page", "1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {
                    "id": 801,
                    "body": format!("{PR_COMMENT_MARKER}\nInitial MR summary"),
                    "system": false
                },
                {
                    "id": 802,
                    "body": format!("{PR_COMMENT_MARKER}\nSpoofed by another user"),
                    "system": false
                }
            ])))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("PUT"))
            .and(path(
                "/api/v4/projects/acme%2Fdemo/merge_requests/5/notes/802",
            ))
            .respond_with(ResponseTemplate::new(403).set_body_string("Forbidden"))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("PUT"))
            .and(path(
                "/api/v4/projects/acme%2Fdemo/merge_requests/5/notes/801",
            ))
            .and(body_string_contains("Updated MR summary"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": 801,
                "body": format!("{PR_COMMENT_MARKER}\nUpdated MR summary"),
                "system": false
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitLabTracker::new(
            format!("{}/api/v4", server.uri()),
            "acme/demo",
            Some("tok".into()),
        )
        .unwrap();

        let created = tracker
            .upsert_pr_comment(5, "Initial MR summary")
            .await
            .unwrap();
        assert_eq!(created.id, 801);
        assert!(!created.updated);
        assert!(
            created
                .html_url
                .ends_with("/acme/demo/-/merge_requests/5#note_801")
        );

        let updated = tracker
            .upsert_pr_comment(5, &format!("{PR_COMMENT_MARKER}\nUpdated MR summary"))
            .await
            .unwrap();
        assert_eq!(updated.id, 801);
        assert!(updated.updated);
    }

    #[tokio::test]
    async fn rejects_empty_project_and_propagates_api_errors() {
        assert!(GitLabTracker::new("https://gitlab.com/api/v4", "  /  ", None).is_err());

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/v4/projects/acme%2Fprivate/issues"))
            .respond_with(ResponseTemplate::new(401).set_body_string("Unauthorized"))
            .expect(1)
            .mount(&server)
            .await;

        let tracker =
            GitLabTracker::new(format!("{}/api/v4", server.uri()), "acme/private", None).unwrap();
        let err = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: 10,
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("401"));
        assert!(err.to_string().contains("acme/private"));
    }

    #[tokio::test]
    async fn handles_pre_encoded_project_path_and_does_not_retry_502_on_create_issue() {
        let server = MockServer::start().await;

        // Pre-encoded project path must hit /projects/acme%2Fdemo/issues (not %252F),
        // and a 502 on POST must NOT retry to avoid duplicate issue creation.
        Mock::given(method("POST"))
            .and(path("/api/v4/projects/acme%2Fdemo/issues"))
            .respond_with(ResponseTemplate::new(502).set_body_string("Bad Gateway"))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = GitLabTracker::new(
            format!("{}/api/v4", server.uri()),
            "acme%2Fdemo",
            Some("tok".into()),
        )
        .unwrap();
        assert_eq!(tracker.project_raw, "acme/demo");
        assert_eq!(tracker.encoded_project, "acme%2Fdemo");

        let err = tracker
            .create_issue(&NewIssueRequest {
                title: "Test".into(),
                body: "Body".into(),
                labels: vec![],
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("502"));
    }
}
