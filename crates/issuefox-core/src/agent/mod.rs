pub mod scout;
pub mod skeptic;
pub mod tools;

use std::fmt;

use crate::ci::{format_cost_usd, format_token_count};
use crate::llm::TokenUsage;

/// Optional per-scan spending and token guardrails enforced during Stage 1 exploration.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScanBudget {
    pub max_total_tokens: Option<u64>,
    pub max_cost_usd: Option<f64>,
}

impl ScanBudget {
    pub fn is_configured(&self) -> bool {
        self.max_total_tokens.is_some() || self.max_cost_usd.is_some()
    }

    pub fn check(
        &self,
        usage: TokenUsage,
        estimated_cost_usd: Option<f64>,
    ) -> Option<BudgetBreach> {
        if let Some(limit) = self.max_total_tokens {
            let used = usage.total_tokens();
            if used >= limit {
                return Some(BudgetBreach::MaxTokens { used, limit });
            }
        }
        if let Some(limit_usd) = self.max_cost_usd
            && let Some(used_usd) = estimated_cost_usd
            && used_usd >= limit_usd
        {
            return Some(BudgetBreach::MaxCostUsd {
                used_usd,
                limit_usd,
            });
        }
        None
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum BudgetBreach {
    MaxTokens { used: u64, limit: u64 },
    MaxCostUsd { used_usd: f64, limit_usd: f64 },
}

impl fmt::Display for BudgetBreach {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MaxTokens { used, limit } => write!(
                f,
                "token budget {} reached ({} total tokens used)",
                format_token_count(*limit),
                format_token_count(*used)
            ),
            Self::MaxCostUsd {
                used_usd,
                limit_usd,
            } => write!(
                f,
                "cost budget {} reached (est. {} spent)",
                format_cost_usd(*limit_usd),
                format_cost_usd(*used_usd)
            ),
        }
    }
}

/// Wrapper error preserving accumulated stage token usage and estimated cost when an LLM stage
/// fails mid-run (e.g., HTTP timeout, 4xx/5xx error, or invalid JSON).
#[derive(Debug)]
pub struct StageUsageError {
    pub stage: &'static str,
    pub model: String,
    pub turns_completed: usize,
    pub usage: TokenUsage,
    pub estimated_cost_usd: Option<f64>,
    pub source: anyhow::Error,
}

impl fmt::Display for StageUsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.source)
    }
}

impl std::error::Error for StageUsageError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}
