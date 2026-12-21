use crate::bridge::{publish_agent_status, NativeBridge};
use crate::interrupt::InterruptController;
use crate::policy::{PolicyDecision, PolicyEngine};
use crate::schema::{Action, ActionResult, ActionTarget, ActionType, ExpectedResult, UiSnapshot};
use crate::state::StateCache;
use crate::trace::TimingSpan;
use std::time::Instant;

pub struct AgentExecutor<B: NativeBridge> {
    bridge: B,
    cache: StateCache,
    policy: PolicyEngine,
    interrupts: InterruptController,
}

impl<B: NativeBridge> AgentExecutor<B> {
    pub fn new(bridge: B, policy: PolicyEngine, interrupts: InterruptController) -> Self {
        Self {
            bridge,
            cache: StateCache::new(),
            policy,
            interrupts,
        }
    }

    pub fn bridge(&self) -> &B {
        &self.bridge
    }

    pub fn cache(&self) -> &StateCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut StateCache {
        &mut self.cache
    }

    pub fn policy_mut(&mut self) -> &mut PolicyEngine {
        &mut self.policy
    }

    pub fn interrupts(&self) -> &InterruptController {
        &self.interrupts
    }

    pub async fn refresh_state(&mut self, force_refresh: bool) -> Result<&UiSnapshot, String> {
        let snap = {
            let _timing = TimingSpan::start(
                None,
                "native_bridge.get_snapshot",
                serde_json::json!({"force_refresh": force_refresh}),
            );
            self.bridge
                .get_snapshot(force_refresh)
                .await
                .map_err(|e| e.to_string())?
        };
        self.cache.update(snap);
        self.cache
            .current()
            .ok_or_else(|| "Snapshot missing after update".to_string())
    }

    /// Executes a single action with independent policy checks, interruption guards,
    /// precondition validation, and deterministic postcondition verification.
    pub async fn execute(&mut self, mut action: Action) -> ActionResult {
        let _action_timing = TimingSpan::start(
            None,
            "action.total",
            serde_json::json!({"action_id": action.id, "action": format!("{:?}", action.action)}),
        );
        // 1. User interruption always wins.
        if let Err(reason) = self.interrupts.check() {
            return ActionResult {
                action_id: action.id,
                success: false,
                verified: false,
                execution_ms: 0,
                verification_ms: 0,
                observed_value: None,
                error: Some(reason.to_string()),
            };
        }

        let target = match &action.target {
            ActionTarget::ElementId { id } => self
                .cache
                .current()
                .and_then(|snapshot| snapshot.elements.iter().find(|element| element.id == *id))
                .and_then(|element| element.title.as_deref().or(element.label.as_deref()))
                .unwrap_or("the selected item")
                .to_string(),
            ActionTarget::App { bundle_id } => bundle_id.clone(),
            ActionTarget::MenuPath { path } => path.join(" > "),
            ActionTarget::Shortcut { keys } => keys.join(" + "),
            ActionTarget::Som { index } => format!("target {index}"),
            ActionTarget::Coordinates { .. } => "the selected position".into(),
            ActionTarget::None => "the current screen".into(),
        };
        let activity = match action.action {
            ActionType::OpenApp => format!(
                "Opening {}",
                action
                    .params
                    .get("open_target")
                    .and_then(|value| value.as_str())
                    .unwrap_or(&target)
            ),
            ActionType::OpenUrl => format!(
                "Opening {}",
                action
                    .params
                    .get("url")
                    .and_then(|value| value.as_str())
                    .unwrap_or(&target)
            ),
            ActionType::MouseClick | ActionType::PressElement => format!("Clicking {target}"),
            ActionType::TypeText | ActionType::CredentialInput => {
                format!("Typing into {target}")
            }
            ActionType::Scroll => "Scrolling the current screen".into(),
            ActionType::PressShortcut => format!("Pressing {target}"),
            ActionType::SelectMenuItem => format!("Opening {target}"),
            _ => format!("Performing {:?}", action.action),
        };
        publish_agent_status(&self.bridge, "working", &activity).await;

        if let ActionTarget::ElementId { id } = &action.target {
            if let Err(error) = self.refresh_state(true).await {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!(
                        "Failed to refresh UI before validating target '{id}': {error}"
                    )),
                };
            }
            let Some(element) = self.cache.find_element(id) else {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!(
                        "Target element '{id}' is not present in the latest UI snapshot"
                    )),
                };
            };
            if !element.enabled {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!("Target element '{id}' is disabled")),
                };
            }
            let supports_press = element.actions.iter().any(|name| name == "AXPress");
            if action.action == ActionType::MouseClick {
                if supports_press {
                    action.action = ActionType::PressElement;
                } else {
                    return ActionResult {
                        action_id: action.id,
                        success: false,
                        verified: false,
                        execution_ms: 0,
                        verification_ms: 0,
                        observed_value: None,
                        error: Some(format!(
                            "Target element '{id}' does not support AXPress; mouse_click requires coordinates"
                        )),
                    };
                }
            } else if action.action == ActionType::PressElement && !supports_press {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!("Target element '{id}' does not support AXPress")),
                };
            }
        }

        // 2. Ensure we have a current state snapshot for policy & preconditions.
        if self.cache.current().is_none() {
            if let Err(e) = self.refresh_state(false).await {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!("Failed to observe UI before action: {e}")),
                };
            }
        }

        let before_snap = self.cache.current().cloned();
        let active_bundle = before_snap.as_ref().map(|s| s.bundle_id.as_str());

        // 3. Independent policy engine check.
        match self.policy.evaluate(&action, active_bundle) {
            PolicyDecision::Deny { reason } => {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!("Policy denied: {reason}")),
                };
            }
            PolicyDecision::RequireConfirmation { reason, delay_ms } => {
                let approved = self
                    .bridge
                    .show_confirmation(format!("Confirm {:?}", action.action), reason, delay_ms)
                    .await
                    .unwrap_or(false);
                if !approved {
                    return ActionResult {
                        action_id: action.id,
                        success: false,
                        verified: false,
                        execution_ms: 0,
                        verification_ms: 0,
                        observed_value: None,
                        error: Some("User declined sensitive action confirmation".to_string()),
                    };
                }
                // Clicking "Approve" on ConfirmationOverlay fires InputMonitor; clear transient pause.
                self.interrupts.resume_from_pause();
            }
            PolicyDecision::Allow => {}
        }

        // 3b. In browsers, `type TEXT` often arrives with ActionTarget::None while a contenteditable
        // composer reports [focused] on its outer container. Attach that element ID so the native
        // daemon clicks its real center before pasting.
        let mut action = action;
        if action.action == ActionType::TypeText
            && matches!(action.target, ActionTarget::None)
            && active_bundle.is_some_and(|b| !b.starts_with("com.apple.") || b == "com.apple.Safari")
        {
            if let Some(snap) = self.cache.current() {
                if let Some(focused) = snap.elements.iter().find(|e| e.focused && e.bounds.is_some()) {
                    println!("[TypeText] Attaching focused browser target {} ({:?})", focused.id, focused.title.as_deref().or(focused.label.as_deref()));
                    action.target = ActionTarget::ElementId { id: focused.id.clone() };
                }
            }
        }

        // 4. Deterministic precondition check.
        if let Err(reason) = self.check_preconditions(&action) {
            return ActionResult {
                action_id: action.id,
                success: false,
                verified: false,
                execution_ms: 0,
                verification_ms: 0,
                observed_value: None,
                error: Some(format!("Precondition failed: {reason}")),
            };
        }

        // Capture the visual-change generation before pointer actions so the
        // verifier can distinguish a real screen response from a dispatched event.
        let screen_generation_before = if matches!(
            action.action,
            ActionType::PressElement | ActionType::MouseClick | ActionType::MouseDrag
        ) {
            self.bridge.screen_change_generation().await.ok().flatten()
        } else {
            None
        };

        // 5. Execute via Swift native bridge.
        let exec_start = Instant::now();
        let exec_res = {
            let _timing = TimingSpan::start(
                None,
                "native_bridge.execute_action",
                serde_json::json!({"action_id": action.id, "action": format!("{:?}", action.action)}),
            );
            self.bridge.execute_native_action(action.clone()).await
        };
        let execution_ms = exec_start.elapsed().as_millis() as u64;
        self.policy.record_execution(action.action);

        let observed_value = match exec_res {
            Ok(val) => val,
            Err(e) => {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(e.to_string()),
                };
            }
        };

        // 6. Re-check interruption before verification.
        if let Err(reason) = self.interrupts.check() {
            return ActionResult {
                action_id: action.id,
                success: false,
                verified: false,
                execution_ms,
                verification_ms: 0,
                observed_value,
                error: Some(reason.to_string()),
            };
        }

        // 7. Deterministic postcondition verification + general UI diff via refreshed AX snapshot.
        let verify_start = Instant::now();
        let (verified, verify_err, diff_summary) = {
            let _timing = TimingSpan::start(
                None,
                "action.verify_postconditions",
                serde_json::json!({"action_id": action.id}),
            );
            self.verify_postconditions(&action, before_snap.as_ref(), screen_generation_before)
                .await
        };
        let verification_ms = verify_start.elapsed().as_millis() as u64;
        let mut open_url_status: Option<String> = None;
        if action.action == ActionType::OpenUrl {
            let url = action
                .params
                .get("url")
                .and_then(|v| v.as_str())
                .unwrap_or("page");
            if verified {
                let mut still_loading = false;
                let mut ready_state = String::from("unknown");
                for _ in 0..20 {
                    let snap = self.cache.current();
                    let (loading, state_str) = match snap {
                        Some(sn) => match sn.page_ready_state.as_deref() {
                            Some(rs) => (rs == "loading", rs.to_string()),
                            None => {
                                let ax_loading = sn.elements.iter().any(|e| {
                                    let label = e
                                        .title
                                        .as_deref()
                                        .or(e.label.as_deref())
                                        .unwrap_or("");
                                    label.to_ascii_lowercase().contains("stop loading")
                                });
                                (ax_loading, if ax_loading { "loading" } else { "complete" }.to_string())
                            }
                        },
                        None => (false, "unknown".to_string()),
                    };
                    still_loading = loading;
                    ready_state = state_str;
                    if !still_loading {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                    let _ = self.refresh_state(true).await;
                }
                open_url_status = Some(if still_loading {
                    format!(
                        "Effect: OpenUrl {url} is still loading (document.readyState={ready_state}; do NOT call open again)"
                    )
                } else {
                    format!(
                        "Effect: OpenUrl loaded {url} (document.readyState={ready_state} — page ready, do NOT call open again; interact with AXControls)"
                    )
                });
            } else {
                let reason = verify_err
                    .as_deref()
                    .unwrap_or("navigation could not be verified");
                open_url_status = Some(format!(
                    "Effect: OpenUrl failed to load {url} ({reason})"
                ));
            }
        }
        let final_observed = match (observed_value, diff_summary, open_url_status) {
            (Some(obs), Some(diff), Some(status)) => Some(format!("{obs} | {diff} | {status}")),
            (Some(obs), None, Some(status)) => Some(format!("{obs} | {status}")),
            (None, Some(diff), Some(status)) => Some(format!("{diff} | {status}")),
            (None, None, Some(status)) => Some(status),
            (Some(obs), Some(diff), None) => Some(format!("{obs} | {diff}")),
            (Some(obs), None, None) => Some(obs),
            (None, Some(diff), None) => Some(diff),
            (None, None, None) => None,
        };

        ActionResult {
            action_id: action.id,
            success: verified,
            verified,
            execution_ms,
            verification_ms,
            observed_value: final_observed,
            error: verify_err,
        }
    }

    fn check_preconditions(&self, action: &Action) -> Result<(), String> {
        let snap = self
            .cache
            .current()
            .ok_or_else(|| "No UI snapshot available".to_string())?;

        if !matches!(action.action, ActionType::OpenApp | ActionType::OpenUrl) {
            if let Some(req_bundle) = &action.preconditions.required_bundle_id {
                if &snap.bundle_id != req_bundle {
                    return Err(format!(
                        "Expected active bundle '{req_bundle}', found '{}'",
                        snap.bundle_id
                    ));
                }
            }
        }

        if let ActionTarget::ElementId { id } = &action.target {
            let el = self
                .cache
                .find_element(id)
                .ok_or_else(|| format!("Target element '{id}' not found in UI cache"))?;
            if action.preconditions.target_must_be_enabled.unwrap_or(false) && !el.enabled {
                return Err(format!("Target element '{id}' is disabled"));
            }
        }

        Ok(())
    }

    async fn verify_postconditions(
        &mut self,
        action: &Action,
        before_snap: Option<&UiSnapshot>,
        screen_generation_before: Option<u64>,
    ) -> (bool, Option<String>, Option<String>) {
        let is_click_or_drag = matches!(
            action.action,
            ActionType::PressElement | ActionType::MouseClick | ActionType::MouseDrag
        );
        let should_settle = matches!(
            action.action,
            ActionType::PressElement
                | ActionType::MouseClick
                | ActionType::OpenUrl
                | ActionType::PressShortcut
        );
        let visual_change_detected = if is_click_or_drag {
            match screen_generation_before {
                Some(generation) => self
                    .bridge
                    .wait_for_screen_change_since(generation, 900)
                    .await
                    .unwrap_or(false),
                None => false,
            }
        } else {
            false
        };
        if should_settle {
            let _ = self.bridge.wait_for_screen_settle(160, 650).await;
        }
        let needs_explicit = !is_click_or_drag
            && (action.action == ActionType::OpenApp
                || !is_empty_expected(&action.expected_result));
        let max_attempts = if action.action == ActionType::OpenApp {
            8
        } else if needs_explicit {
            3
        } else {
            1
        };

        // Refresh iteratively to catch async app launches / UI updates without arbitrary long sleeps.
        for attempt in 0..max_attempts {
            if attempt > 0 {
                let wait_ms = if action.action == ActionType::OpenApp {
                    100
                } else {
                    60
                };
                tokio::time::sleep(std::time::Duration::from_millis(wait_ms)).await;
            }
            if let Err(e) = self.refresh_state(true).await {
                return (
                    false,
                    Some(format!("Verification refresh failed: {e}")),
                    None,
                );
            }
            if needs_explicit {
                if let Some(snap) = self.cache.current() {
                    if matches_expected(snap, action).is_ok() {
                        let diff = summarize_ui_diff(before_snap, Some(snap));
                        return (true, None, diff);
                    }
                }
            }
        }

        match self.cache.current() {
            Some(snap) => {
                let diff = summarize_ui_diff(before_snap, Some(snap));
                if !needs_explicit {
                    if is_click_or_drag && screen_generation_before.is_some() {
                        let ax_changed = diff
                            .as_deref()
                            .is_some_and(|value| !value.contains("no AX state change detected"));
                        if visual_change_detected {
                            let visual_effect = Some(match diff.as_deref() {
                                Some(value) if !ax_changed => {
                                    format!("{value}; visual screen change detected")
                                }
                                Some(value) => format!("{value}; visual screen change detected"),
                                None => "Effect: visual screen change detected".to_string(),
                            });
                            (true, None, visual_effect)
                        } else if ax_changed {
                            (true, None, diff)
                        } else {
                            (
                                false,
                                Some("No accessibility or visual screen change detected after pointer action".into()),
                                diff,
                            )
                        }
                    } else {
                        (true, None, diff)
                    }
                } else {
                    match matches_expected(snap, action) {
                        Ok(()) => (true, None, diff),
                        Err(reason) => {
                            (false, Some(format!("Postcondition failed: {reason}")), diff)
                        }
                    }
                }
            }
            None => (
                false,
                Some("No UI snapshot available for verification".into()),
                None,
            ),
        }
    }
}

fn is_empty_expected(exp: &ExpectedResult) -> bool {
    exp.active_bundle_id.is_none()
        && exp.window_title_contains.is_none()
        && exp.field_contains.is_none()
        && exp.element_exists.is_none()
        && exp.element_gone.is_none()
}

fn matches_expected(snap: &UiSnapshot, action: &Action) -> Result<(), String> {
    let exp = &action.expected_result;

    if action.action == ActionType::OpenApp {
        let ActionTarget::App { bundle_id } = &action.target else {
            return Err("OpenApp action must target an app bundle".into());
        };
        if &snap.bundle_id != bundle_id {
            return Err(format!(
                "Expected launched app '{bundle_id}', observed '{}'",
                snap.bundle_id
            ));
        }
    }

    if let Some(expected_bundle) = &exp.active_bundle_id {
        if &snap.bundle_id != expected_bundle {
            return Err(format!(
                "Expected bundle '{expected_bundle}', observed '{}'",
                snap.bundle_id
            ));
        }
    }

    if !matches!(action.action, ActionType::OpenApp | ActionType::OpenUrl) {
        if let Some(sub) = &exp.window_title_contains {
            let title = snap.window_title.as_deref().unwrap_or("");
            if !title.contains(sub.as_str()) {
                return Err(format!(
                    "Expected window title containing '{sub}', observed '{title}'"
                ));
            }
        }
    }

    if let Some(needle) = &exp.field_contains {
        let target_id = match &action.target {
            ActionTarget::ElementId { id } => Some(id.as_str()),
            _ => None,
        };
        let found = snap.elements.iter().any(|el| {
            let id_ok = target_id.map(|tid| el.id == tid).unwrap_or(true);
            id_ok
                && el
                    .value
                    .as_deref()
                    .map(|v| v.contains(needle.as_str()))
                    .unwrap_or(false)
        });
        if !found {
            return Err(format!("No target field contains '{needle}'"));
        }
    }

    if let Some(id) = &exp.element_exists {
        if !snap.elements.iter().any(|el| &el.id == id) {
            return Err(format!("Expected element '{id}' to exist"));
        }
    }

    if let Some(id) = &exp.element_gone {
        if snap.elements.iter().any(|el| &el.id == id) {
            return Err(format!("Expected element '{id}' to disappear"));
        }
    }

    Ok(())
}

fn element_display_name(el: &crate::schema::UiElement) -> Option<String> {
    el.title
        .as_deref()
        .or(el.label.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(40).collect())
}

fn summarize_ui_diff(before: Option<&UiSnapshot>, after: Option<&UiSnapshot>) -> Option<String> {
    let (Some(b), Some(a)) = (before, after) else {
        return None;
    };
    let mut parts: Vec<String> = Vec::new();
    if b.bundle_id != a.bundle_id {
        parts.push(format!(
            "active app changed to {} ({})",
            a.app_name, a.bundle_id
        ));
    } else if b.window_title != a.window_title {
        parts.push(format!(
            "window title changed to {:?}",
            a.window_title.as_deref().unwrap_or("")
        ));
    }

    let b_focused = b.elements.iter().find(|e| e.focused);
    let a_focused = a.elements.iter().find(|e| e.focused);
    if b_focused.map(|e| e.id.as_str()) != a_focused.map(|e| e.id.as_str()) {
        if let Some(fe) = a_focused {
            let desc = element_display_name(fe).unwrap_or_else(|| fe.role.clone());
            parts.push(format!("focus moved to {} ({})", desc, fe.role));
        }
    }

    let before_ids: std::collections::HashSet<&str> =
        b.elements.iter().map(|e| e.id.as_str()).collect();
    let after_ids: std::collections::HashSet<&str> =
        a.elements.iter().map(|e| e.id.as_str()).collect();
    let mut added_names: Vec<String> = a
        .elements
        .iter()
        .filter(|e| !before_ids.contains(e.id.as_str()))
        .filter_map(element_display_name)
        .collect();
    added_names.dedup();
    if !added_names.is_empty() {
        let total = added_names.len();
        added_names.truncate(6);
        parts.push(format!(
            "{total} new UI elements appeared: {:?}",
            added_names
        ));
    }
    let removed_count = b
        .elements
        .iter()
        .filter(|e| !after_ids.contains(e.id.as_str()))
        .count();
    if removed_count > 0 && added_names.is_empty() {
        parts.push(format!("{removed_count} UI element(s) disappeared"));
    }
    for ae in &a.elements {
        if let Some(be) = b.elements.iter().find(|e| e.id == ae.id) {
            if be.value != ae.value {
                let lbl = element_display_name(ae).unwrap_or_else(|| ae.role.clone());
                let new_val = ae.value.as_deref().unwrap_or("");
                let short: String = new_val.chars().take(40).collect();
                parts.push(format!("value of {:?} changed to {:?}", lbl, short));
                break;
            }
        }
    }

    if parts.is_empty() {
        Some("Effect: no AX state change detected".to_string())
    } else {
        Some(format!("Effect: {}", parts.join("; ")))
    }
}
