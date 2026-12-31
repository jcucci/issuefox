pub mod github;
pub mod gitlab;
pub mod linear;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use reqwest::StatusCode;
use reqwest::header::{HeaderMap, RETRY_AFTER};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::config::{Config, TrackerConfig, TrackerKind};
use crate::git::{detect_github_repo, detect_gitlab_project};
use crate::tracker::github::GitHubTracker;
use crate::tracker::gitlab::GitLabTracker;
use crate::tracker::linear::LinearTracker;

pub(crate) const TRACKER_MAX_RETRIES: u32 = 3;
pub(crate) const TRACKER_BASE_BACKOFF: Duration = Duration::from_secs(1);
pub(crate) const TRACKER_MAX_BACKOFF: Duration = Duration::from_secs(10);
pub(crate) const TRACKER_MAX_RETRY_AFTER: Duration = Duration::from_secs(120);
pub(crate) const MAX_COMMENT_PAGES: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetryPolicy {
    /// Safe for idempotent requests (GET, PUT, PATCH, GraphQL queries): retries rate-limit
    /// responses (429 and 403 with `Retry-After`) and 5xx.
    Idempotent,
    /// Safe for non-idempotent writes (POST creates, GraphQL mutations): retries rate-limit
    /// responses (429 and 403 with `Retry-After`) only so upstream 502/504 timeouts after commit
    /// cannot duplicate created issues or comments.
    RateLimitOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExistingIssue {
    pub number: u64,
    pub title: String,
    pub body: String,
    pub state: String,
    pub state_reason: Option<String>,
    pub labels: Vec<String>,
    pub html_url: String,
    pub updated_at: String,
    pub fingerprint: Option<String>,
}

#[derive(Debug, Clone)]
pub struct FetchIssuesOptions {
    pub include_closed_days: u32,
    pub max_open_issues: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewIssueRequest {
    pub title: String,
    pub body: String,
    pub labels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreatedIssue {
    pub number: u64,
    pub html_url: String,
    pub title: String,
}

pub const PR_COMMENT_MARKER: &str = "<!-- issuefox:pr-comment -->";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IssueComment {
    pub id: u64,
    pub issue_number: u64,
    pub html_url: String,
    pub deduplicated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrComment {
    pub id: u64,
    pub html_url: String,
    pub updated: bool,
}

#[async_trait]
pub trait IssueTracker: Send + Sync {
    async fn fetch_issues(&self, opts: &FetchIssuesOptions) -> Result<Vec<ExistingIssue>>;
    async fn create_issue(&self, req: &NewIssueRequest) -> Result<CreatedIssue>;
    async fn comment_on_issue(&self, number: u64, body: &str) -> Result<IssueComment>;
    async fn upsert_pr_comment(&self, pr_number: u64, body: &str) -> Result<PrComment>;
}

/// Builds the configured issue tracker adapter, auto-detecting GitHub/GitLab remotes when
/// target slugs/projects are omitted. Returns `Ok(None)` when no tracker target is configured
/// or auto-detected (allowing local/dry-run scans to proceed without a tracker).
pub fn build_tracker(
    cfg: &TrackerConfig,
    repo_root: &Path,
) -> Result<Option<Arc<dyn IssueTracker>>> {
    let api_base_url = cfg.resolved_api_base_url();
    let token_env = cfg.resolved_token_env();

    match cfg.kind {
        TrackerKind::Github => {
            let repo_slug = cfg.repo.clone().or_else(|| detect_github_repo(repo_root));
            let Some(slug) = repo_slug else {
                return Ok(None);
            };
            let token = GitHubTracker::resolve_token(&token_env);
            let tracker = GitHubTracker::new(api_base_url, slug, token)?;
            Ok(Some(Arc::new(tracker)))
        }
        TrackerKind::Gitlab => {
            let project = cfg
                .project
                .clone()
                .or_else(|| detect_gitlab_project(repo_root, Some(&api_base_url)));
            let Some(project) = project else {
                return Ok(None);
            };
            let token = GitLabTracker::resolve_token(&token_env);
            let tracker = GitLabTracker::new(api_base_url, project, token)?;
            Ok(Some(Arc::new(tracker)))
        }
        TrackerKind::Linear => {
            let Some(team) = cfg.team.clone() else {
                return Ok(None);
            };
            let Some(token) = LinearTracker::resolve_token(&token_env) else {
                anyhow::bail!(
                    "Linear tracker requires an API key. Set the {token_env} environment variable (or pass --no-issues --dry-run)."
                );
            };
            let tracker = LinearTracker::new(api_base_url, team, Some(token))?;
            Ok(Some(Arc::new(tracker)))
        }
    }
}

/// Builds a GitHub tracker for posting PR comments in hybrid setups where issues live in Linear
/// while pull requests are hosted on GitHub.
pub fn build_github_pr_tracker(
    cfg: &Config,
    repo_root: &Path,
) -> Result<Option<Arc<dyn IssueTracker>>> {
    let repo_slug = cfg
        .github
        .repo
        .clone()
        .or_else(|| detect_github_repo(repo_root));
    let Some(slug) = repo_slug else {
        return Ok(None);
    };
    let token = GitHubTracker::resolve_token(&cfg.github.token_env);
    let tracker = GitHubTracker::new(cfg.github.api_base_url.clone(), slug, token)?;
    Ok(Some(Arc::new(tracker)))
}

fn parse_retry_after(headers: &HeaderMap, now: chrono::DateTime<Utc>) -> Option<Duration> {
    let trimmed = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    let dt = chrono::DateTime::parse_from_rfc2822(trimmed).ok()?;
    let secs = dt.signed_duration_since(now).num_seconds().max(0) as u64;
    Some(Duration::from_secs(secs))
}

pub(crate) fn retry_delay(
    headers: &HeaderMap,
    attempt: u32,
    base_delay: Duration,
    max_backoff: Duration,
    max_retry_after: Duration,
) -> Duration {
    if let Some(delay) = parse_retry_after(headers, Utc::now()) {
        return delay.min(max_retry_after);
    }

    let multiplier = 1u32.checked_shl(attempt).unwrap_or(u32::MAX);
    base_delay.saturating_mul(multiplier).min(max_backoff)
}

fn is_retryable_response(status: StatusCode, headers: &HeaderMap, policy: RetryPolicy) -> bool {
    let is_rate_limited = status == StatusCode::TOO_MANY_REQUESTS
        || (status == StatusCode::FORBIDDEN && headers.contains_key(RETRY_AFTER));
    match policy {
        RetryPolicy::Idempotent => is_rate_limited || status.is_server_error(),
        RetryPolicy::RateLimitOnly => is_rate_limited,
    }
}

pub(crate) async fn send_with_retry<F>(
    tracker_name: &str,
    policy: RetryPolicy,
    build_req: F,
) -> Result<reqwest::Response>
where
    F: Fn() -> reqwest::RequestBuilder,
{
    let mut attempt = 0u32;
    loop {
        let resp = build_req()
            .send()
            .await
            .with_context(|| format!("{tracker_name} HTTP request failed"))?;
        let status = resp.status();

        if !is_retryable_response(status, resp.headers(), policy) || attempt >= TRACKER_MAX_RETRIES
        {
            return Ok(resp);
        }

        let delay = retry_delay(
            resp.headers(),
            attempt,
            TRACKER_BASE_BACKOFF,
            TRACKER_MAX_BACKOFF,
            TRACKER_MAX_RETRY_AFTER,
        );
        drop(resp);
        attempt += 1;
        warn!(
            tracker = tracker_name,
            status = %status,
            attempt,
            max_retries = TRACKER_MAX_RETRIES,
            delay_ms = delay.as_millis() as u64,
            "Transient tracker HTTP error; retrying after backoff"
        );
        tokio::time::sleep(delay).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers_with_retry_after(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, value.parse().unwrap());
        headers
    }

    fn tracker_retry_delay(headers: &HeaderMap, attempt: u32) -> Duration {
        retry_delay(
            headers,
            attempt,
            TRACKER_BASE_BACKOFF,
            TRACKER_MAX_BACKOFF,
            TRACKER_MAX_RETRY_AFTER,
        )
    }

    #[test]
    fn retry_delay_caps_exponential_backoff_at_max_backoff() {
        let empty = HeaderMap::new();
        assert_eq!(tracker_retry_delay(&empty, 0), Duration::from_secs(1));
        assert_eq!(tracker_retry_delay(&empty, 1), Duration::from_secs(2));
        assert_eq!(tracker_retry_delay(&empty, 2), Duration::from_secs(4));
        assert_eq!(tracker_retry_delay(&empty, 5), TRACKER_MAX_BACKOFF);
        assert_eq!(tracker_retry_delay(&empty, u32::MAX), TRACKER_MAX_BACKOFF);
    }

    #[test]
    fn retry_delay_honors_numeric_retry_after_above_max_backoff_up_to_cap() {
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after("0"), 0),
            Duration::from_secs(0)
        );
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after(" 60 "), 0),
            Duration::from_secs(60)
        );
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after("120"), 0),
            TRACKER_MAX_RETRY_AFTER
        );
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after("3600"), 0),
            TRACKER_MAX_RETRY_AFTER
        );
    }

    #[test]
    fn retry_delay_honors_http_date_retry_after_and_bounds_extremes() {
        let now = Utc::now();

        let sixty_secs_gmt = (now + chrono::TimeDelta::seconds(60))
            .format("%a, %d %b %Y %H:%M:%S GMT")
            .to_string();
        let delay = tracker_retry_delay(&headers_with_retry_after(&sixty_secs_gmt), 0);
        assert!(
            delay >= Duration::from_secs(55) && delay <= Duration::from_secs(60),
            "expected ~60s delay above TRACKER_MAX_BACKOFF, got {delay:?}"
        );

        let one_hour = (now + chrono::TimeDelta::seconds(3600)).to_rfc2822();
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after(&one_hour), 0),
            TRACKER_MAX_RETRY_AFTER
        );

        let past = (now - chrono::TimeDelta::seconds(30)).to_rfc2822();
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after(&past), 2),
            Duration::from_secs(0)
        );
    }

    #[test]
    fn retry_delay_falls_back_to_backoff_on_invalid_retry_after() {
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after("not-a-number"), 1),
            Duration::from_secs(2)
        );
        assert_eq!(
            tracker_retry_delay(&headers_with_retry_after("-10"), 5),
            TRACKER_MAX_BACKOFF
        );
    }
}
