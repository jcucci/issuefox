use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DismissedEntry {
    pub fingerprint: String,
    pub title: String,
    pub category: String,
    pub dismissed_at: String,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DismissalStore {
    #[serde(default)]
    pub entries: Vec<DismissedEntry>,
}

impl DismissalStore {
    pub fn store_path(repo_root: &Path) -> PathBuf {
        repo_root.join(".issuefox").join("dismissed.json")
    }

    pub fn load(repo_root: &Path) -> Result<Self> {
        let path = Self::store_path(repo_root);
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let store: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        Ok(store)
    }

    pub fn save(&self, repo_root: &Path) -> Result<()> {
        let path = Self::store_path(repo_root);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, format!("{json}\n"))
            .with_context(|| format!("Failed to write {}", path.display()))?;
        Ok(())
    }

    pub fn is_dismissed(&self, fingerprint: &str) -> bool {
        self.entries.iter().any(|e| e.fingerprint == fingerprint)
    }

    pub fn dismiss(&mut self, fingerprint: String, title: String, category: String) {
        if !self.is_dismissed(&fingerprint) {
            self.entries.push(DismissedEntry {
                fingerprint,
                title,
                category,
                dismissed_at: Timestamp::now().to_string(),
            });
        }
    }

    pub fn remove_by_prefix(&mut self, prefix: &str) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| !e.fingerprint.starts_with(prefix));
        before - self.entries.len()
    }

    pub fn clear(&mut self) -> usize {
        let count = self.entries.len();
        self.entries.clear();
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn persists_and_removes_dismissals() {
        let dir = tempdir().unwrap();
        let mut store = DismissalStore::default();
        store.dismiss(
            "abcd1234ef567890".into(),
            "Skip me".into(),
            "tech-debt".into(),
        );
        store.save(dir.path()).unwrap();

        let mut loaded = DismissalStore::load(dir.path()).unwrap();
        assert!(loaded.is_dismissed("abcd1234ef567890"));
        assert_eq!(loaded.remove_by_prefix("abcd"), 1);
        assert!(!loaded.is_dismissed("abcd1234ef567890"));
    }
}
