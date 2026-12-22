use crate::schema::{Action, ActionTarget, ActionType};
use std::collections::HashSet;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiskTier {
    ReadOnly,
    Reversible,
    SensitiveOrIrreversible,
}

/// Shared vocabulary for UI controls that can trigger an external or
/// otherwise consequential side effect. Keep this app-agnostic; callers must
/// inspect the actual action target, not arbitrary page text.
pub fn contains_consequential_control_term(label: &str) -> bool {
    let words = label.split(|ch: char| !ch.is_alphanumeric());
    const TERMS: &[&str] = &[
        "send",
        "publish",
        "post",
        "submit",
        "delete",
        "remove",
        "trash",
        "buy",
        "purchase",
        "pay",
        "transfer",
        "order",
        "confirm",
        "share",
        "invite",
        "subscribe",
        "unsubscribe",
        "reserve",
        "book",
    ];
    words
        .filter(|word| !word.is_empty())
        .any(|word| TERMS.iter().any(|term| word.eq_ignore_ascii_case(term)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    RequireConfirmation { reason: String, delay_ms: u64 },
    Deny { reason: String },
}

#[derive(Debug, Clone)]
pub struct PolicyConfig {
    pub allow_shell: bool,
    pub allow_permanent_delete: bool,
    pub max_steps_per_task: usize,
    pub max_task_duration: Duration,
    pub min_action_interval: Duration,
    pub confirmation_delay_ms: u64,
    pub allowed_bundle_ids: Option<HashSet<String>>,
    pub denied_bundle_ids: HashSet<String>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        let mut denied = HashSet::new();
        // Protect sensitive system apps by default.
        denied.insert("com.apple.keychainaccess".to_string());
        denied.insert("com.apple.systempreferences".to_string());

        Self {
            allow_shell: false,
            allow_permanent_delete: false,
            max_steps_per_task: 10_000,
            max_task_duration: Duration::from_secs(3600),
            min_action_interval: Duration::from_millis(50),
            confirmation_delay_ms: 1500,
            allowed_bundle_ids: None,
            denied_bundle_ids: denied,
        }
    }
}

pub struct PolicyEngine {
    config: PolicyConfig,
    task_started_at: Instant,
    steps_executed: usize,
    last_action_at: Option<Instant>,
}

impl PolicyEngine {
    pub fn new(config: PolicyConfig) -> Self {
        Self {
            config,
            task_started_at: Instant::now(),
            steps_executed: 0,
            last_action_at: None,
        }
    }

    pub fn remaining_action_delay(&self, action: &Action) -> Duration {
        if Self::classify(action.action) == RiskTier::ReadOnly {
            return Duration::ZERO;
        }
        if let Some(last) = self.last_action_at {
            let elapsed = last.elapsed();
            if elapsed < self.config.min_action_interval {
                return self.config.min_action_interval - elapsed;
            }
        }
        Duration::ZERO
    }

    pub fn reset_task(&mut self) {
        self.task_started_at = Instant::now();
        self.steps_executed = 0;
        self.last_action_at = None;
    }

    pub fn classify(action_type: ActionType) -> RiskTier {
        match action_type {
            ActionType::ObserveUi
            | ActionType::ReadElement
            | ActionType::Reply
            | ActionType::AskUser => RiskTier::ReadOnly,
            ActionType::OpenApp
            | ActionType::OpenUrl
            | ActionType::OpenSpotlight
            | ActionType::OpenFolder
            | ActionType::WindowControl
            | ActionType::MediaControl
            | ActionType::FocusWindow
            | ActionType::PressElement
            | ActionType::TypeText
            | ActionType::Scroll
            | ActionType::PressShortcut
            | ActionType::SelectMenuItem
            | ActionType::MouseClick
            | ActionType::MouseDrag => RiskTier::Reversible,
            ActionType::SubmitForm
            | ActionType::SendMessage
            | ActionType::DeleteToTrash
            | ActionType::PermanentDelete
            | ActionType::ChangeSystemSetting
            | ActionType::CredentialInput
            | ActionType::Purchase
            | ActionType::ShellCommand => RiskTier::SensitiveOrIrreversible,
        }
    }

    /// Evaluates an action against safety, scope, and rate-limit rules.
    /// Must be called independently of any planner/LLM before execution.
    pub fn evaluate(&mut self, action: &Action, active_bundle_id: Option<&str>) -> PolicyDecision {
        // 1. Hard-blocked capabilities
        if action.action == ActionType::PressShortcut {
            let shortcut = action
                .params
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_lowercase()
                .replace("cmd+", "command+");
            if shortcut == "command+q" {
                return PolicyDecision::Deny {
                    reason: "Quitting apps via command+q is blocked; use open_app with bundle_id to switch apps.".into(),
                };
            }
            if let Some(reason) = validate_app_shortcut(&shortcut, active_bundle_id) {
                return PolicyDecision::Deny { reason };
            }
        }
        if action.action == ActionType::ShellCommand && !self.config.allow_shell {
            return PolicyDecision::Deny {
                reason: "Shell access is disabled by default policy".to_string(),
            };
        }
        if action.action == ActionType::PermanentDelete && !self.config.allow_permanent_delete {
            return PolicyDecision::Deny {
                reason: "Permanent deletion is blocked; use DeleteToTrash instead".to_string(),
            };
        }

        // 2. Step and time limits
        if self.steps_executed >= self.config.max_steps_per_task {
            return PolicyDecision::Deny {
                reason: format!(
                    "Task step limit reached ({})",
                    self.config.max_steps_per_task
                ),
            };
        }
        if self.task_started_at.elapsed() > self.config.max_task_duration {
            return PolicyDecision::Deny {
                reason: "Task time limit exceeded".to_string(),
            };
        }

        // 3. Rate limit (skip for ReadOnly)
        let tier = Self::classify(action.action);
        if tier != RiskTier::ReadOnly {
            if let Some(last) = self.last_action_at {
                if last.elapsed() < self.config.min_action_interval {
                    return PolicyDecision::Deny {
                        reason: "Action rate limit exceeded".to_string(),
                    };
                }
            }
        }

        // 4. App allow/deny controls
        let target_bundle = match &action.target {
            ActionTarget::App { bundle_id } => Some(bundle_id.as_str()),
            _ => active_bundle_id,
        };
        if let Some(bundle) = target_bundle {
            if self.config.denied_bundle_ids.contains(bundle) {
                return PolicyDecision::Deny {
                    reason: format!("Application '{bundle}' is on the session deny list"),
                };
            }
            if let Some(allowed) = &self.config.allowed_bundle_ids {
                if !allowed.contains(bundle) {
                    return PolicyDecision::Deny {
                        reason: format!("Application '{bundle}' is not on the session allow list"),
                    };
                }
            }
        }

        // 4b. Honor explicit confirmation flags (from `confirm` prefix or semantic risk gate).
        if action
            .params
            .get("requires_confirmation")
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            let reason = action
                .params
                .get("confirmation_reason")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("Action '{:?}' requires confirmation", action.action));
            return PolicyDecision::RequireConfirmation {
                reason,
                delay_ms: self.config.confirmation_delay_ms,
            };
        }

        // 5. Confirmation gate for sensitive/irreversible actions
        match tier {
            RiskTier::ReadOnly | RiskTier::Reversible => PolicyDecision::Allow,
            RiskTier::SensitiveOrIrreversible => PolicyDecision::RequireConfirmation {
                reason: format!(
                    "Action '{:?}' is classified as sensitive/irreversible",
                    action.action
                ),
                delay_ms: self.config.confirmation_delay_ms,
            },
        }
    }

    pub fn record_execution(&mut self, action_type: ActionType) {
        self.steps_executed += 1;
        if Self::classify(action_type) != RiskTier::ReadOnly {
            self.last_action_at = Some(Instant::now());
        }
    }
}

/// Enforces a strict app-aware shortcut allowlist so the agent never fires unsupported
/// or misleading shortcuts (e.g. command+n / command+s in Safari for web app actions).
pub fn validate_app_shortcut(shortcut: &str, active_bundle_id: Option<&str>) -> Option<String> {
    let bundle = active_bundle_id.unwrap_or("");
    let is_browser = matches!(
        bundle,
        "com.apple.Safari"
            | "com.google.Chrome"
            | "company.thebrowser.Browser"
            | "com.brave.Browser"
            | "org.mozilla.firefox"
            | "com.microsoft.edgemac"
    );
    let is_tabbed = is_browser
        || matches!(
            bundle,
            "notion.id"
                | "com.apple.Terminal"
                | "com.googlecode.iterm2"
                | "dev.warp.Warp-Stable"
                | "com.apple.Finder"
        );
    let is_doc_editor = matches!(
        bundle,
        "com.apple.TextEdit"
            | "com.apple.Notes"
            | "notion.id"
            | "com.apple.iWork.Pages"
            | "com.microsoft.Word"
            | "com.apple.dt.Xcode"
            | "com.microsoft.VSCode"
    );

    // Universal OS editing & navigation keys
    if matches!(
        shortcut,
        "command+c"
            | "command+v"
            | "command+x"
            | "command+z"
            | "command+shift+z"
            | "command+a"
            | "command+f"
            | "command+enter"
            | "command+return"
            | "command+backspace"
            | "return"
            | "enter"
            | "escape"
            | "esc"
            | "tab"
            | "shift+tab"
            | "space"
            | "backspace"
            | "delete"
            | "forwarddelete"
            | "up"
            | "down"
            | "left"
            | "right"
            | "home"
            | "end"
            | "pageup"
            | "pagedown"
    ) {
        return None;
    }

    if shortcut == "command+k" && (is_doc_editor || bundle.is_empty()) {
        return None;
    }

    // Tabbed app shortcuts
    if matches!(
        shortcut,
        "command+t"
            | "command+w"
            | "command+shift+t"
            | "command+l"
            | "command+r"
            | "command+["
            | "command+]"
    ) {
        if is_tabbed || bundle.is_empty() {
            return None;
        }
        return Some(format!(
            "Shortcut '{shortcut}' is not supported in '{bundle}'; click the UI element instead."
        ));
    }

    // Document / New-item shortcuts: explicitly blocked in browsers so web actions click the page UI
    if matches!(
        shortcut,
        "command+n" | "command+s" | "command+o" | "command+p"
    ) {
        if is_browser {
            return Some(format!(
                "Shortcut '{shortcut}' in browser '{bundle}' affects browser windows/pages, not web app actions; click the UI element on the page instead."
            ));
        }
        if is_doc_editor
            || (shortcut == "command+n" && bundle == "com.apple.Finder")
            || bundle.is_empty()
        {
            return None;
        }
        return Some(format!(
            "Shortcut '{shortcut}' is not verified for '{bundle}'; click the UI element or menu item instead."
        ));
    }

    Some(format!(
        "Shortcut '{shortcut}' is not on the verified allowlist for '{bundle}'; click the visible UI element instead."
    ))
}

#[cfg(test)]
mod consequential_control_term_tests {
    use super::contains_consequential_control_term;

    #[test]
    fn recognizes_consequential_verbs_across_generic_ui_labels() {
        assert!(contains_consequential_control_term("Publish"));
        assert!(contains_consequential_control_term("Send invitation"));
        assert!(contains_consequential_control_term("Place Order"));
        assert!(contains_consequential_control_term("Move to Trash"));
    }

    #[test]
    fn does_not_match_unrelated_words_or_substrings() {
        assert!(!contains_consequential_control_term("Compose message"));
        assert!(!contains_consequential_control_term("Posture settings"));
        assert!(!contains_consequential_control_term("Search"));
    }
}
