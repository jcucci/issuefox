use std::collections::HashMap;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use jiff::{SignedDuration, Timestamp};
use reqwest::Client;
use reqwest::header::{ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue, USER_AGENT};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::OnceCell;
use tracing::warn;

use crate::scoring::{extract_fingerprint_marker, has_fingerprint_marker};
use crate::tracker::{
    CreatedIssue, ExistingIssue, FetchIssuesOptions, IssueComment, IssueTracker, MAX_COMMENT_PAGES,
    NewIssueRequest, PrComment, RetryPolicy, send_with_retry,
};

const MAX_LABEL_PAGES: usize = 20;

pub struct LinearTracker {
    client: Client,
    api_url: String,
    team_ref: String,
    resolved_team_id: OnceCell<String>,
    label_cache: OnceCell<HashMap<String, String>>,
}

#[derive(Debug, Deserialize)]
struct GraphQlResponse<T> {
    data: Option<T>,
    errors: Option<Vec<GraphQlError>>,
}

#[derive(Debug, Deserialize)]
struct GraphQlError {
    message: String,
    #[serde(default)]
    extensions: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct TeamsData {
    teams: TeamNodes,
}

#[derive(Debug, Deserialize)]
struct TeamNodes {
    nodes: Vec<LinearTeam>,
}

#[derive(Debug, Deserialize)]
struct LinearTeam {
    id: String,
}

#[derive(Debug, Deserialize)]
struct IssuesData {
    issues: LinearIssueConnection,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LinearIssueConnection {
    nodes: Vec<LinearIssueNode>,
    #[serde(default)]
    page_info: LinearPageInfo,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LinearPageInfo {
    #[serde(default)]
    has_next_page: bool,
    end_cursor: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LinearIssueNode {
    number: u64,
    title: String,
    description: Option<String>,
    url: String,
    updated_at: String,
    state: Option<LinearWorkflowState>,
    #[serde(default)]
    labels: LinearLabelConnection,
}

#[derive(Debug, Deserialize)]
struct LinearWorkflowState {
    name: String,
    #[serde(rename = "type")]
    state_type: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LinearLabelConnection {
    #[serde(default)]
    nodes: Vec<LinearLabelNode>,
    #[serde(default)]
    page_info: LinearPageInfo,
}

#[derive(Debug, Deserialize)]
struct LinearLabelNode {
    #[serde(default)]
    id: String,
    name: String,
    #[serde(default)]
    team: Option<LinearTeam>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct IssueLabelsData {
    issue_labels: LinearLabelConnection,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct IssueCreateData {
    issue_create: IssueCreatePayload,
}

#[derive(Debug, Deserialize)]
struct IssueCreatePayload {
    success: bool,
    issue: Option<LinearCreatedIssue>,
}

#[derive(Debug, Deserialize)]
struct LinearCreatedIssue {
    number: u64,
    url: String,
    title: String,
}

#[derive(Debug, Deserialize)]
struct FindIssueWithCommentsData {
    issues: LinearIssueWithCommentsConnection,
}

#[derive(Debug, Deserialize)]
struct LinearIssueWithCommentsConnection {
    nodes: Vec<LinearIssueWithComments>,
}

#[derive(Debug, Deserialize)]
struct LinearIssueWithComments {
    id: String,
    url: String,
    #[serde(default)]
    comments: LinearCommentConnection,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LinearCommentConnection {
    #[serde(default)]
    nodes: Vec<LinearCommentNode>,
    #[serde(default)]
    page_info: LinearPageInfo,
}

#[derive(Debug, Deserialize)]
struct LinearCommentNode {
    id: String,
    #[serde(default)]
    body: String,
    url: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CommentCreateData {
    comment_create: CommentCreatePayload,
}

#[derive(Debug, Deserialize)]
struct CommentCreatePayload {
    success: bool,
    comment: Option<LinearCreatedComment>,
}

#[derive(Debug, Deserialize)]
struct LinearCreatedComment {
    id: String,
    url: Option<String>,
}

const RESOLVE_TEAM_QUERY: &str = r#"
query ResolveTeam($key: String!) {
  teams(filter: { key: { eqIgnoreCase: $key } }, first: 1) {
    nodes {
      id
      key
      name
    }
  }
}
"#;

const OPEN_TEAM_ISSUES_QUERY: &str = r#"
query OpenTeamIssues($teamId: ID!, $first: Int!, $after: String) {
  issues(
    filter: {
      team: { id: { eq: $teamId } }
      state: { type: { nin: ["completed", "canceled"] } }
    }
    first: $first
    after: $after
    orderBy: updatedAt
  ) {
    nodes {
      number
      title
      description
      url
      updatedAt
      state {
        name
        type
      }
      labels {
        nodes {
          name
        }
      }
    }
    pageInfo {
      hasNextPage
      endCursor
    }
  }
}
"#;

const CLOSED_TEAM_ISSUES_QUERY: &str = r#"
query ClosedTeamIssues($teamId: ID!, $since: DateTimeOrDuration!, $first: Int!, $after: String) {
  issues(
    filter: {
      team: { id: { eq: $teamId } }
      state: { type: { in: ["completed", "canceled"] } }
      updatedAt: { gte: $since }
    }
    first: $first
    after: $after
    orderBy: updatedAt
  ) {
    nodes {
      number
      title
      description
      url
      updatedAt
      state {
        name
        type
      }
      labels {
        nodes {
          name
        }
      }
    }
    pageInfo {
      hasNextPage
      endCursor
    }
  }
}
"#;

const TEAM_LABELS_QUERY: &str = r#"
query TeamLabels($teamId: ID!, $after: String) {
  issueLabels(
    filter: {
      or: [
        { team: { id: { eq: $teamId } } }
        { team: { null: true } }
      ]
    }
    first: 250
    after: $after
  ) {
    nodes {
      id
      name
      team {
        id
      }
    }
    pageInfo {
      hasNextPage
      endCursor
    }
  }
}
"#;

const CREATE_ISSUE_MUTATION: &str = r#"
mutation CreateIssue($input: IssueCreateInput!) {
  issueCreate(input: $input) {
    success
    issue {
      number
      title
      url
    }
  }
}
"#;

const FIND_ISSUE_BY_NUMBER_QUERY: &str = r#"
query FindIssueByNumber($teamId: ID!, $number: Float!) {
  issues(
    filter: {
      team: { id: { eq: $teamId } }
      number: { eq: $number }
    }
    first: 1
  ) {
    nodes {
      id
      url
    }
  }
}
"#;

const FIND_ISSUE_COMMENTS_QUERY: &str = r#"
query FindIssueComments($teamId: ID!, $number: Float!, $commentsAfter: String) {
  issues(
    filter: {
      team: { id: { eq: $teamId } }
      number: { eq: $number }
    }
    first: 1
  ) {
    nodes {
      id
      url
      comments(first: 100, after: $commentsAfter) {
        nodes {
          id
          body
          url
        }
        pageInfo {
          hasNextPage
          endCursor
        }
      }
    }
  }
}
"#;

const CREATE_COMMENT_MUTATION: &str = r#"
mutation CreateComment($input: CommentCreateInput!) {
  commentCreate(input: $input) {
    success
    comment {
      id
      url
    }
  }
}
"#;

impl LinearTracker {
    pub fn new(
        api_url: impl Into<String>,
        team: impl Into<String>,
        token: Option<String>,
    ) -> Result<Self> {
        let team_ref = team.into().trim().to_string();
        if team_ref.is_empty() {
            anyhow::bail!("Linear team key or UUID must not be empty");
        }

        let mut headers = HeaderMap::new();
        headers.insert(
            USER_AGENT,
            HeaderValue::from_static(concat!("issuefox/", env!("CARGO_PKG_VERSION"))),
        );
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));

        if let Some(tok) = token {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                // Linear personal API keys are sent verbatim in Authorization (no Bearer prefix),
                // while OAuth tokens include "Bearer <token>".
                let value = HeaderValue::from_str(trimmed)
                    .context("Invalid Linear API key header value")?;
                headers.insert(AUTHORIZATION, value);
            }
        }

        let client = Client::builder()
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .context("Failed to initialize Linear HTTP client")?;

        let resolved_team_id = if looks_like_uuid(&team_ref) {
            OnceCell::from(team_ref.clone())
        } else {
            OnceCell::new()
        };

        Ok(Self {
            client,
            api_url: api_url.into().trim_end_matches('/').to_string(),
            team_ref,
            resolved_team_id,
            label_cache: OnceCell::new(),
        })
    }

    pub fn resolve_token(preferred_env: &str) -> Option<String> {
        for key in [preferred_env, "LINEAR_API_KEY", "LINEAR_TOKEN"] {
            if let Ok(val) = std::env::var(key)
                && !val.trim().is_empty()
            {
                return Some(val.trim().to_string());
            }
        }
        None
    }

    async fn graphql_query<T: DeserializeOwned>(
        &self,
        operation: &str,
        query: &str,
        variables: Value,
    ) -> Result<T> {
        self.graphql(operation, query, variables, RetryPolicy::Idempotent)
            .await
    }

    async fn graphql_mutation<T: DeserializeOwned>(
        &self,
        operation: &str,
        query: &str,
        variables: Value,
    ) -> Result<T> {
        self.graphql(operation, query, variables, RetryPolicy::RateLimitOnly)
            .await
    }

    async fn graphql<T: DeserializeOwned>(
        &self,
        operation: &str,
        query: &str,
        variables: Value,
        retry_policy: RetryPolicy,
    ) -> Result<T> {
        let payload = json!({
            "query": query,
            "variables": variables,
        });

        let resp = send_with_retry("Linear", retry_policy, || {
            self.client.post(&self.api_url).json(&payload)
        })
        .await?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            anyhow::bail!(
                "Linear API returned {} during {} (team {}): {}",
                status,
                operation,
                self.team_ref,
                text
            );
        }

        let parsed: GraphQlResponse<T> = resp
            .json()
            .await
            .with_context(|| format!("Failed to parse Linear GraphQL JSON during {operation}"))?;

        if let Some(errors) = parsed.errors
            && !errors.is_empty()
        {
            let joined = errors
                .into_iter()
                .map(|e| {
                    let code = e
                        .extensions
                        .as_ref()
                        .and_then(|ext| ext.get("code"))
                        .and_then(Value::as_str);
                    match code {
                        Some(c) => format!("{} ({c})", e.message),
                        None => e.message,
                    }
                })
                .collect::<Vec<_>>()
                .join("; ");
            anyhow::bail!(
                "Linear GraphQL error during {} (team {}): {}",
                operation,
                self.team_ref,
                joined
            );
        }

        parsed.data.ok_or_else(|| {
            anyhow::anyhow!(
                "Linear GraphQL response missing data during {} (team {})",
                operation,
                self.team_ref
            )
        })
    }

    async fn resolve_team_id(&self) -> Result<&str> {
        let id = self
            .resolved_team_id
            .get_or_try_init(|| async {
                let data: TeamsData = self
                    .graphql_query(
                        "ResolveTeam",
                        RESOLVE_TEAM_QUERY,
                        json!({ "key": self.team_ref }),
                    )
                    .await?;
                data.teams
                    .nodes
                    .into_iter()
                    .next()
                    .map(|t| t.id)
                    .ok_or_else(|| anyhow::anyhow!("Linear team '{}' was not found", self.team_ref))
            })
            .await?;
        Ok(id.as_str())
    }

    async fn resolve_label_ids(&self, team_id: &str, requested: &[String]) -> Vec<String> {
        if requested.is_empty() {
            return Vec::new();
        }

        let map = match self
            .label_cache
            .get_or_try_init(|| async {
                let mut map: HashMap<String, (String, bool)> = HashMap::new();
                let mut cursor: Option<String> = None;

                for _ in 0..MAX_LABEL_PAGES {
                    let data: IssueLabelsData = self
                        .graphql_query(
                            "TeamLabels",
                            TEAM_LABELS_QUERY,
                            json!({ "teamId": team_id, "after": cursor }),
                        )
                        .await?;
                    let empty_page = data.issue_labels.nodes.is_empty();
                    for label in data.issue_labels.nodes {
                        if label.id.is_empty() {
                            continue;
                        }
                        let is_team_scoped = label.team.is_some();
                        let key = label.name.to_ascii_lowercase();
                        match map.get(&key) {
                            // Prefer team-scoped labels over workspace-level labels on name collisions.
                            Some((_, existing_is_team)) if *existing_is_team || !is_team_scoped => {
                            }
                            _ => {
                                map.insert(key, (label.id, is_team_scoped));
                            }
                        }
                    }

                    if empty_page || !data.issue_labels.page_info.has_next_page {
                        break;
                    }
                    match data.issue_labels.page_info.end_cursor {
                        Some(next) if !next.is_empty() => cursor = Some(next),
                        _ => break,
                    }
                }

                Ok::<HashMap<String, String>, anyhow::Error>(
                    map.into_iter().map(|(k, (id, _))| (k, id)).collect(),
                )
            })
            .await
        {
            Ok(m) => m,
            Err(err) => {
                warn!(
                    team = %self.team_ref,
                    error = %err,
                    "Failed to resolve Linear issue labels; creating issue without labels"
                );
                return Vec::new();
            }
        };

        let mut ids = Vec::new();
        for name in requested {
            if let Some(id) = map.get(&name.to_ascii_lowercase())
                && !ids.contains(id)
            {
                ids.push(id.clone());
            }
        }
        ids
    }

    async fn fetch_paginated_issues(
        &self,
        operation: &str,
        query: &str,
        team_id: &str,
        since: Option<&str>,
        max_items: usize,
    ) -> Result<Vec<ExistingIssue>> {
        let mut collected = Vec::new();
        let mut cursor: Option<String> = None;

        while collected.len() < max_items {
            let page_size = (max_items - collected.len()).min(100);
            let mut vars = json!({
                "teamId": team_id,
                "first": page_size,
                "after": cursor,
            });
            if let Some(s) = since {
                vars["since"] = json!(s);
            }

            let data: IssuesData = self.graphql_query(operation, query, vars).await?;
            let page_nodes = data.issues.nodes;
            let empty_page = page_nodes.is_empty();

            for node in page_nodes {
                let body = node.description.unwrap_or_default();
                let fingerprint = extract_fingerprint_marker(&body);
                let labels: Vec<String> = node.labels.nodes.into_iter().map(|l| l.name).collect();
                let (state, state_reason) = map_linear_state(node.state.as_ref(), &labels);

                collected.push(ExistingIssue {
                    number: node.number,
                    title: node.title,
                    body,
                    state,
                    state_reason,
                    labels,
                    html_url: node.url,
                    updated_at: node.updated_at,
                    fingerprint,
                });

                if collected.len() >= max_items {
                    break;
                }
            }

            if empty_page || !data.issues.page_info.has_next_page {
                break;
            }
            match data.issues.page_info.end_cursor {
                Some(next) if !next.is_empty() => cursor = Some(next),
                _ => break,
            }
        }

        Ok(collected)
    }
}

#[async_trait]
impl IssueTracker for LinearTracker {
    async fn fetch_issues(&self, opts: &FetchIssuesOptions) -> Result<Vec<ExistingIssue>> {
        let team_id = self.resolve_team_id().await?;
        let mut issues = self
            .fetch_paginated_issues(
                "OpenTeamIssues",
                OPEN_TEAM_ISSUES_QUERY,
                team_id,
                None,
                opts.max_open_issues,
            )
            .await?;

        if opts.include_closed_days > 0 {
            let since = (Timestamp::now()
                - SignedDuration::from_hours(i64::from(opts.include_closed_days) * 24))
            .strftime("%Y-%m-%dT%H:%M:%SZ")
            .to_string();
            let closed = self
                .fetch_paginated_issues(
                    "ClosedTeamIssues",
                    CLOSED_TEAM_ISSUES_QUERY,
                    team_id,
                    Some(&since),
                    100,
                )
                .await?;
            issues.extend(closed);
        }

        Ok(issues)
    }

    async fn create_issue(&self, req: &NewIssueRequest) -> Result<CreatedIssue> {
        let team_id = self.resolve_team_id().await?;
        let label_ids = self.resolve_label_ids(team_id, &req.labels).await;

        let mut input = json!({
            "teamId": team_id,
            "title": req.title,
            "description": req.body,
        });
        if !label_ids.is_empty() {
            input["labelIds"] = json!(label_ids);
        }

        let data: IssueCreateData = self
            .graphql_mutation(
                "CreateIssue",
                CREATE_ISSUE_MUTATION,
                json!({ "input": input }),
            )
            .await?;

        if !data.issue_create.success {
            anyhow::bail!(
                "Linear issueCreate returned success=false for team {}",
                self.team_ref
            );
        }

        let created = data.issue_create.issue.ok_or_else(|| {
            anyhow::anyhow!(
                "Linear issueCreate succeeded without returning issue payload for team {}",
                self.team_ref
            )
        })?;

        Ok(CreatedIssue {
            number: created.number,
            html_url: created.url,
            title: created.title,
        })
    }

    async fn comment_on_issue(&self, number: u64, body: &str) -> Result<IssueComment> {
        if number == 0 {
            anyhow::bail!("Issue number must be >= 1");
        }

        let team_id = self.resolve_team_id().await?;
        let target_fp = extract_fingerprint_marker(body);

        let (issue_id, issue_url) = if let Some(fp) = target_fp {
            let mut cursor: Option<String> = None;
            let mut found_id: Option<String> = None;
            let mut found_url = String::new();

            for _ in 0..MAX_COMMENT_PAGES {
                let data: FindIssueWithCommentsData = self
                    .graphql_query(
                        "FindIssueComments",
                        FIND_ISSUE_COMMENTS_QUERY,
                        json!({
                            "teamId": team_id,
                            "number": number,
                            "commentsAfter": cursor,
                        }),
                    )
                    .await?;

                let Some(issue) = data.issues.nodes.into_iter().next() else {
                    anyhow::bail!("Linear issue #{number} not found in team {}", self.team_ref);
                };

                found_id = Some(issue.id);
                found_url = issue.url;

                for comment in &issue.comments.nodes {
                    if has_fingerprint_marker(&comment.body, &fp) {
                        return Ok(IssueComment {
                            id: stable_u64_id(&comment.id),
                            issue_number: number,
                            html_url: comment.url.clone().unwrap_or(found_url),
                            deduplicated: true,
                        });
                    }
                }

                if !issue.comments.page_info.has_next_page {
                    break;
                }
                match issue.comments.page_info.end_cursor {
                    Some(next) if !next.is_empty() => cursor = Some(next),
                    _ => break,
                }
            }

            let id = found_id.ok_or_else(|| {
                anyhow::anyhow!("Linear issue #{number} not found in team {}", self.team_ref)
            })?;
            (id, found_url)
        } else {
            let data: FindIssueWithCommentsData = self
                .graphql_query(
                    "FindIssueByNumber",
                    FIND_ISSUE_BY_NUMBER_QUERY,
                    json!({
                        "teamId": team_id,
                        "number": number,
                    }),
                )
                .await?;
            let Some(issue) = data.issues.nodes.into_iter().next() else {
                anyhow::bail!("Linear issue #{number} not found in team {}", self.team_ref);
            };
            (issue.id, issue.url)
        };

        let data: CommentCreateData = self
            .graphql_mutation(
                "CreateComment",
                CREATE_COMMENT_MUTATION,
                json!({
                    "input": {
                        "issueId": issue_id,
                        "body": body,
                    }
                }),
            )
            .await?;

        if !data.comment_create.success {
            anyhow::bail!(
                "Linear commentCreate returned success=false for {}#{number}",
                self.team_ref
            );
        }

        let created = data.comment_create.comment.ok_or_else(|| {
            anyhow::anyhow!(
                "Linear commentCreate succeeded without returning comment payload for {}#{number}",
                self.team_ref
            )
        })?;

        Ok(IssueComment {
            id: stable_u64_id(&created.id),
            issue_number: number,
            html_url: created.url.unwrap_or(issue_url),
            deduplicated: false,
        })
    }

    async fn upsert_pr_comment(&self, pr_number: u64, _body: &str) -> Result<PrComment> {
        anyhow::bail!(
            "Linear does not support pull request comments (PR #{pr_number}). Configure [github] alongside [tracker] to post PR comments on GitHub, or omit --pr-comment."
        )
    }
}

fn map_linear_state(
    state: Option<&LinearWorkflowState>,
    labels: &[String],
) -> (String, Option<String>) {
    let Some(state) = state else {
        return ("open".to_string(), None);
    };

    let state_type = state.state_type.trim().to_ascii_lowercase();
    let state_name = state.name.trim().to_ascii_lowercase();
    let has_duplicate_label = labels.iter().any(|l| l.eq_ignore_ascii_case("duplicate"));

    match state_type.as_str() {
        "completed" => ("closed".to_string(), Some("completed".to_string())),
        "canceled" | "cancelled" => {
            if state_name.contains("duplicate") || has_duplicate_label {
                ("closed".to_string(), Some("duplicate".to_string()))
            } else {
                ("closed".to_string(), Some("not_planned".to_string()))
            }
        }
        _ if state_name.contains("duplicate") => {
            ("closed".to_string(), Some("duplicate".to_string()))
        }
        _ => ("open".to_string(), None),
    }
}

fn looks_like_uuid(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 36 {
        return false;
    }
    for (idx, b) in bytes.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if *b != b'-' {
                return false;
            }
        } else if !b.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

fn stable_u64_id(uuid: &str) -> u64 {
    let digest = Sha256::digest(uuid.as_bytes());
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(buf).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::format_fingerprint_marker;
    use wiremock::matchers::{body_string_contains, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const TEAM_UUID: &str = "11111111-2222-3333-4444-555555555555";

    #[test]
    fn recognizes_uuids_and_maps_linear_workflow_states() {
        assert!(looks_like_uuid(TEAM_UUID));
        assert!(!looks_like_uuid("ENG"));
        assert!(!looks_like_uuid("11111111-2222-3333-4444-55555555555g"));

        let started = LinearWorkflowState {
            name: "In Progress".into(),
            state_type: "started".into(),
        };
        assert_eq!(map_linear_state(Some(&started), &[]), ("open".into(), None));

        let completed = LinearWorkflowState {
            name: "Done".into(),
            state_type: "completed".into(),
        };
        assert_eq!(
            map_linear_state(Some(&completed), &[]),
            ("closed".into(), Some("completed".into()))
        );

        let canceled = LinearWorkflowState {
            name: "Canceled".into(),
            state_type: "canceled".into(),
        };
        assert_eq!(
            map_linear_state(Some(&canceled), &[]),
            ("closed".into(), Some("not_planned".into()))
        );

        let duplicate_state = LinearWorkflowState {
            name: "Duplicate".into(),
            state_type: "canceled".into(),
        };
        assert_eq!(
            map_linear_state(Some(&duplicate_state), &[]),
            ("closed".into(), Some("duplicate".into()))
        );

        assert_eq!(
            map_linear_state(Some(&canceled), &["Duplicate".into()]),
            ("closed".into(), Some("duplicate".into()))
        );
    }

    #[tokio::test]
    async fn resolves_team_key_and_fetches_open_completed_canceled_and_duplicate_issues() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(header("Authorization", "lin_api_testkey"))
            .and(body_string_contains("ResolveTeam"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "teams": {
                        "nodes": [{
                            "id": TEAM_UUID,
                            "key": "ENG",
                            "name": "Engineering"
                        }]
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Open issues: page 1 with cursor -> page 2
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("OpenTeamIssues"))
            .and(body_string_contains("\"after\":null"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issues": {
                        "nodes": [{
                            "number": 101,
                            "title": "Fix race condition in worker pool",
                            "description": "Details\n\n<!-- issuefox:fp=abcd1234ef567890 -->\n",
                            "url": "https://linear.app/acme/issue/ENG-101/fix-race-condition",
                            "updatedAt": "2026-12-20T12:00:00Z",
                            "state": { "name": "In Progress", "type": "started" },
                            "labels": { "nodes": [{ "name": "bug" }, { "name": "issuefox" }] }
                        }],
                        "pageInfo": {
                            "hasNextPage": true,
                            "endCursor": "cursor-page-2"
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("OpenTeamIssues"))
            .and(body_string_contains("cursor-page-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issues": {
                        "nodes": [{
                            "number": 102,
                            "title": "Add retry tests",
                            "description": null,
                            "url": "https://linear.app/acme/issue/ENG-102/add-retry-tests",
                            "updatedAt": "2026-12-19T08:00:00Z",
                            "state": { "name": "Backlog", "type": "backlog" },
                            "labels": { "nodes": [] }
                        }],
                        "pageInfo": {
                            "hasNextPage": false,
                            "endCursor": null
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Closed/canceled issues including completed, canceled (not_planned), and duplicate
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("ClosedTeamIssues"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issues": {
                        "nodes": [
                            {
                                "number": 95,
                                "title": "Already shipped optimization",
                                "description": "Done",
                                "url": "https://linear.app/acme/issue/ENG-95",
                                "updatedAt": "2026-12-10T00:00:00Z",
                                "state": { "name": "Done", "type": "completed" },
                                "labels": { "nodes": [] }
                            },
                            {
                                "number": 94,
                                "title": "Rewrite in assembly",
                                "description": "No thanks",
                                "url": "https://linear.app/acme/issue/ENG-94",
                                "updatedAt": "2026-12-09T00:00:00Z",
                                "state": { "name": "Canceled", "type": "canceled" },
                                "labels": { "nodes": [] }
                            },
                            {
                                "number": 93,
                                "title": "Worker pool lock contention",
                                "description": "Duplicate of ENG-101",
                                "url": "https://linear.app/acme/issue/ENG-93",
                                "updatedAt": "2026-12-08T00:00:00Z",
                                "state": { "name": "Duplicate", "type": "canceled" },
                                "labels": { "nodes": [] }
                            }
                        ],
                        "pageInfo": {
                            "hasNextPage": false,
                            "endCursor": null
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = LinearTracker::new(
            format!("{}/graphql", server.uri()),
            "ENG",
            Some("lin_api_testkey".into()),
        )
        .unwrap();

        let issues = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 90,
                max_open_issues: 50,
            })
            .await
            .unwrap();

        assert_eq!(issues.len(), 5);
        assert_eq!(issues[0].number, 101);
        assert_eq!(issues[0].state, "open");
        assert_eq!(issues[0].state_reason, None);
        assert_eq!(issues[0].fingerprint.as_deref(), Some("abcd1234ef567890"));
        assert_eq!(issues[0].labels, vec!["bug", "issuefox"]);

        assert_eq!(issues[1].number, 102);
        assert_eq!(issues[1].state, "open");
        assert_eq!(issues[1].body, "");

        assert_eq!(issues[2].number, 95);
        assert_eq!(issues[2].state, "closed");
        assert_eq!(issues[2].state_reason.as_deref(), Some("completed"));

        assert_eq!(issues[3].number, 94);
        assert_eq!(issues[3].state, "closed");
        assert_eq!(issues[3].state_reason.as_deref(), Some("not_planned"));

        assert_eq!(issues[4].number, 93);
        assert_eq!(issues[4].state, "closed");
        assert_eq!(issues[4].state_reason.as_deref(), Some("duplicate"));
    }

    #[tokio::test]
    async fn creates_issue_with_uuid_team_and_resolved_labels_with_429_retry() {
        let server = MockServer::start().await;

        // Team UUID skips ResolveTeam and goes straight to TeamLabels + CreateIssue.
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("TeamLabels"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issueLabels": {
                        "nodes": [
                            { "id": "lbl-1", "name": "IssueFox" },
                            { "id": "lbl-2", "name": "Bug" }
                        ]
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("CreateIssue"))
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
            .and(path("/graphql"))
            .and(body_string_contains("CreateIssue"))
            .and(body_string_contains(TEAM_UUID))
            .and(body_string_contains("lbl-1"))
            .and(body_string_contains("lbl-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issueCreate": {
                        "success": true,
                        "issue": {
                            "number": 205,
                            "title": "Harden GraphQL error handling",
                            "url": "https://linear.app/acme/issue/ENG-205/harden-graphql"
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = LinearTracker::new(
            format!("{}/graphql", server.uri()),
            TEAM_UUID,
            Some("lin_api_key".into()),
        )
        .unwrap();

        let created = tracker
            .create_issue(&NewIssueRequest {
                title: "Harden GraphQL error handling".into(),
                body: "Body\n<!-- issuefox:fp=11223344 -->".into(),
                labels: vec!["issuefox".into(), "bug".into(), "unknown-label".into()],
            })
            .await
            .unwrap();

        assert_eq!(created.number, 205);
        assert_eq!(created.title, "Harden GraphQL error handling");
        assert_eq!(
            created.html_url,
            "https://linear.app/acme/issue/ENG-205/harden-graphql"
        );
    }

    #[tokio::test]
    async fn comments_on_issue_and_deduplicates_fingerprint() {
        let server = MockServer::start().await;
        let marker = format_fingerprint_marker("faceb00c99887766");

        // Call 1: issue has no matching comment -> CreateComment posts new comment.
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("FindIssueComments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issues": {
                        "nodes": [{
                            "id": "issue-uuid-42",
                            "url": "https://linear.app/acme/issue/ENG-42",
                            "comments": {
                                "nodes": [{
                                    "id": "comment-human-1",
                                    "body": "Looks tricky",
                                    "url": "https://linear.app/acme/issue/ENG-42#comment-1"
                                }],
                                "pageInfo": { "hasNextPage": false, "endCursor": null }
                            }
                        }]
                    }
                }
            })))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("CreateComment"))
            .and(body_string_contains("issue-uuid-42"))
            .and(body_string_contains(&marker))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "commentCreate": {
                        "success": true,
                        "comment": {
                            "id": "comment-fox-99",
                            "url": "https://linear.app/acme/issue/ENG-42#comment-99"
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Call 2: comment-fox-99 now exists -> deduplicated with matching stable u64 ID.
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("FindIssueComments"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issues": {
                        "nodes": [{
                            "id": "issue-uuid-42",
                            "url": "https://linear.app/acme/issue/ENG-42",
                            "comments": {
                                "nodes": [{
                                    "id": "comment-fox-99",
                                    "body": format!("Follow-up\n\n{marker}\n"),
                                    "url": "https://linear.app/acme/issue/ENG-42#comment-99"
                                }],
                                "pageInfo": { "hasNextPage": false, "endCursor": null }
                            }
                        }]
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = LinearTracker::new(
            format!("{}/graphql", server.uri()),
            TEAM_UUID,
            Some("lin_api_key".into()),
        )
        .unwrap();

        assert!(tracker.comment_on_issue(0, "invalid").await.is_err());

        let created = tracker
            .comment_on_issue(42, &format!("Follow-up\n\n{marker}\n"))
            .await
            .unwrap();
        assert_eq!(created.issue_number, 42);
        assert!(!created.deduplicated);
        assert_eq!(
            created.html_url,
            "https://linear.app/acme/issue/ENG-42#comment-99"
        );

        let deduped = tracker
            .comment_on_issue(42, &format!("Rerun\n\n{marker}\n"))
            .await
            .unwrap();
        assert_eq!(deduped.id, created.id);
        assert!(deduped.deduplicated);
    }

    #[tokio::test]
    async fn surfaces_graphql_errors_and_rejects_pr_comments() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": null,
                "errors": [{
                    "message": "Authentication required",
                    "extensions": { "code": "AUTHENTICATION_ERROR" }
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker =
            LinearTracker::new(format!("{}/graphql", server.uri()), TEAM_UUID, None).unwrap();

        let err = tracker
            .fetch_issues(&FetchIssuesOptions {
                include_closed_days: 0,
                max_open_issues: 10,
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Authentication required"));
        assert!(err.to_string().contains("AUTHENTICATION_ERROR"));

        let pr_err = tracker.upsert_pr_comment(12, "summary").await.unwrap_err();
        assert!(
            pr_err
                .to_string()
                .contains("does not support pull request comments")
        );
    }

    #[tokio::test]
    async fn paginates_labels_prefers_team_scoped_and_avoids_502_mutation_retry() {
        let server = MockServer::start().await;

        // Page 1: workspace-level "bug" label (team: null), with cursor to page 2.
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("TeamLabels"))
            .and(body_string_contains("\"after\":null"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issueLabels": {
                        "nodes": [
                            { "id": "lbl-workspace-bug", "name": "bug", "team": null }
                        ],
                        "pageInfo": { "hasNextPage": true, "endCursor": "lbl-cursor-2" }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Page 2: team-scoped "Bug" label overrides workspace "bug", plus "issuefox".
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("TeamLabels"))
            .and(body_string_contains("lbl-cursor-2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issueLabels": {
                        "nodes": [
                            { "id": "lbl-team-bug", "name": "Bug", "team": { "id": TEAM_UUID } },
                            { "id": "lbl-issuefox", "name": "issuefox", "team": null }
                        ],
                        "pageInfo": { "hasNextPage": false, "endCursor": null }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        // Mutation returns 502: must NOT retry (expect(1)) to avoid duplicate issues,
        // and must carry lbl-team-bug (not lbl-workspace-bug) + lbl-issuefox.
        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("CreateIssue"))
            .and(body_string_contains("lbl-team-bug"))
            .and(body_string_contains("lbl-issuefox"))
            .respond_with(ResponseTemplate::new(502).set_body_string("Bad Gateway"))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = LinearTracker::new(
            format!("{}/graphql", server.uri()),
            TEAM_UUID,
            Some("lin_api_key".into()),
        )
        .unwrap();

        let err = tracker
            .create_issue(&NewIssueRequest {
                title: "Check team label priority".into(),
                body: "Body".into(),
                labels: vec!["bug".into(), "issuefox".into()],
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("502"));
    }

    #[tokio::test]
    async fn comment_without_fingerprint_uses_lightweight_issue_lookup() {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("FindIssueByNumber"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "issues": {
                        "nodes": [{
                            "id": "issue-uuid-7",
                            "url": "https://linear.app/acme/issue/ENG-7"
                        }]
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        Mock::given(method("POST"))
            .and(path("/graphql"))
            .and(body_string_contains("CreateComment"))
            .and(body_string_contains("issue-uuid-7"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "commentCreate": {
                        "success": true,
                        "comment": {
                            "id": "comment-plain-1",
                            "url": "https://linear.app/acme/issue/ENG-7#comment-plain-1"
                        }
                    }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let tracker = LinearTracker::new(
            format!("{}/graphql", server.uri()),
            TEAM_UUID,
            Some("lin_api_key".into()),
        )
        .unwrap();

        let created = tracker
            .comment_on_issue(7, "Plain comment with no fingerprint")
            .await
            .unwrap();
        assert_eq!(created.issue_number, 7);
        assert!(!created.deduplicated);
        assert_eq!(
            created.html_url,
            "https://linear.app/acme/issue/ENG-7#comment-plain-1"
        );
    }
}
