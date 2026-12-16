use crate::schema::Action;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MacroEntry {
    pub bundle_id: String,
    pub normalized_instruction: String,
    pub actions: Vec<Action>,
}

/// Lightweight local workflow/macro cache (~/.mac-agent/macros.json) so verified
/// multi-step tasks in a given app can replay deterministically without re-planning.
pub struct MacroCache {
    path: PathBuf,
    entries: HashMap<String, MacroEntry>,
}

impl MacroCache {
    pub fn default_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".mac-agent").join("macros.json")
    }

    pub fn load_default() -> Self {
        Self::load(Self::default_path())
    }

    pub fn load(path: PathBuf) -> Self {
        let entries = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<HashMap<String, MacroEntry>>(&s).ok())
            .unwrap_or_default();
        Self { path, entries }
    }

    pub fn normalize_key(bundle_id: &str, instruction: &str) -> String {
        let norm_instr: String = instruction
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        format!("{bundle_id}::{norm_instr}")
    }

    pub fn lookup(&self, bundle_id: &str, instruction: &str) -> Option<&[Action]> {
        let key = Self::normalize_key(bundle_id, instruction);
        self.entries.get(&key).map(|e| e.actions.as_slice())
    }

    pub fn record(&mut self, bundle_id: &str, instruction: &str, actions: Vec<Action>) {
        if actions.is_empty() || bundle_id.is_empty() {
            return;
        }
        let key = Self::normalize_key(bundle_id, instruction);
        self.entries.insert(
            key,
            MacroEntry {
                bundle_id: bundle_id.to_string(),
                normalized_instruction: instruction.trim().to_string(),
                actions,
            },
        );
        if let Some(parent) = self.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&self.entries) {
            let _ = std::fs::write(&self.path, json);
        }
    }
}
