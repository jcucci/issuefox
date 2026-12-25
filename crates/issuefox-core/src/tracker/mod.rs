pub mod github;

use anyhow::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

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
