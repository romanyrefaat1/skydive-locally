use crate::bridge::{publish_agent_status, NativeBridge};
use crate::interrupt::InterruptController;
use crate::policy::{contains_consequential_control_term, PolicyDecision, PolicyEngine};
use crate::schema::{
    Action, ActionResult, ActionTarget, ActionType, ExpectedResult, UiElement, UiSnapshot,
    VerificationOutcome, VisionCapture,
};
use crate::state::StateCache;
use crate::trace::TimingSpan;
use std::time::Instant;

fn text_input_role_rank(role: &str) -> u8 {
    match role {
        "DOM:textbox" => 5,
        "AXTextArea" | "DOM:textarea" => 4,
        "AXTextField" | "DOM:input" => 3,
        "AXComboBox" | "AXSearchField" | "DOM:combobox" | "DOM:searchbox" => 2,
        _ => 0,
    }
}

fn is_text_input_element(element: &UiElement) -> bool {
    text_input_role_rank(&element.role) > 0
}

fn focused_text_input_id(snapshot: &UiSnapshot) -> Result<String, String> {
    let mut candidates: Vec<&UiElement> = snapshot
        .elements
        .iter()
        .filter(|element| element.enabled && element.focused && is_text_input_element(element))
        .collect();
    candidates.sort_by(|a, b| {
        let rank = text_input_role_rank(&b.role).cmp(&text_input_role_rank(&a.role));
        if rank != std::cmp::Ordering::Equal {
            return rank;
        }
        let area_a = a
            .bounds
            .map(|bounds| bounds.width * bounds.height)
            .unwrap_or(f64::MAX);
        let area_b = b
            .bounds
            .map(|bounds| bounds.width * bounds.height)
            .unwrap_or(f64::MAX);
        area_a.total_cmp(&area_b)
    });
    let Some(best) = candidates.first() else {
        return Err("No focused, enabled text input was found. Choose a listed AX/DOM input ID or focus an editable field.".into());
    };
    if let Some(second) = candidates.get(1) {
        let same_rank = text_input_role_rank(&best.role) == text_input_role_rank(&second.role);
        let similarly_sized = match (best.bounds, second.bounds) {
            (Some(a), Some(b)) => {
                let area_a = a.width * a.height;
                let area_b = b.width * b.height;
                (area_a - area_b).abs() <= area_a.max(area_b) * 0.01 + 1.0
            }
            (None, None) => true,
            _ => false,
        };
        if same_rank && similarly_sized {
            return Err("Multiple focused text inputs are equally plausible. Specify the intended AX/DOM input ID.".into());
        }
    }
    Ok(best.id.clone())
}

fn normalize_text_for_match(value: &str) -> String {
    value
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn normalize_ocr_text_for_match(value: &str) -> String {
    value
        .chars()
        .filter(|character| character.is_alphanumeric() || character.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn ocr_contains_expected_text_with_min(
    capture: &VisionCapture,
    action: &Action,
    min_chars: usize,
) -> bool {
    let Some(expected) = verification_text_for_action(action) else {
        return false;
    };
    let normalized_expected = normalize_ocr_text_for_match(&expected);
    if normalized_expected.chars().count() < min_chars {
        return false;
    }
    let visible_text = capture
        .ocr_elements
        .iter()
        .map(|element| element.text.as_str())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    normalize_ocr_text_for_match(&visible_text).contains(&normalized_expected)
}

fn ocr_contains_expected_text(capture: &VisionCapture, action: &Action) -> bool {
    ocr_contains_expected_text_with_min(capture, action, 12)
}

fn parse_verify_crop_rect(action: &Action) -> Option<[f64; 4]> {
    let arr = action.params.get("verify_crop_rect")?.as_array()?;
    if arr.len() != 4 {
        return None;
    }
    let coords = [
        arr[0].as_f64()?,
        arr[1].as_f64()?,
        arr[2].as_f64()?,
        arr[3].as_f64()?,
    ];
    if coords.iter().all(|v| v.is_finite()) && coords[2] > coords[0] && coords[3] > coords[1] {
        Some(coords)
    } else {
        None
    }
}

fn verification_text_for_action(action: &Action) -> Option<String> {
    let text = action.params.get("text")?.as_str()?;
    let mode = action
        .params
        .get("mode")
        .and_then(|value| value.as_str())
        .unwrap_or("append");
    let expected = match mode {
        "delete_word" => return None,
        "replace_part" => text
            .split_once(" -> ")
            .map(|(_, replacement)| replacement)
            .unwrap_or(text),
        _ => text,
    };
    let normalized = expected.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return None;
    }
    Some(normalized.chars().take(48).collect())
}

fn is_actionable_element(element: &UiElement) -> bool {
    element.actions.iter().any(|action| action == "AXPress")
        || matches!(
            element.role.as_str(),
            "AXButton" | "AXMenuItem" | "AXPopUpButton" | "AXLink" | "DOM:button" | "DOM:link"
        )
}

fn element_consequential_label(element: &UiElement) -> Option<&str> {
    [
        element.title.as_deref(),
        element.label.as_deref(),
        element.identifier.as_deref(),
    ]
    .into_iter()
    .flatten()
    .find(|label| contains_consequential_control_term(label))
    .or_else(|| {
        is_actionable_element(element)
            .then_some(element.value.as_deref())
            .flatten()
            .filter(|label| contains_consequential_control_term(label))
    })
}

fn is_multiline_text_role(role: &str) -> bool {
    matches!(
        role,
        "AXTextArea" | "AXTextView" | "DOM:textarea" | "DOM:contenteditable"
    )
}

/// Independent executor-side guard for consequential controls. It runs even
/// when a planner forgets to emit the confirm prefix or uses an AX ID.
fn consequential_action_confirmation_reason(
    action: &Action,
    snapshot: Option<&UiSnapshot>,
) -> Option<String> {
    if action
        .params
        .get("requires_confirmation")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return None;
    }

    let snapshot = snapshot?;
    let target_element = match &action.target {
        ActionTarget::ElementId { id } => {
            snapshot.elements.iter().find(|element| element.id == *id)
        }
        _ => None,
    };
    let target_label = match &action.target {
        ActionTarget::ElementId { .. } => target_element.and_then(element_consequential_label),
        ActionTarget::Coordinates { x, y } => snapshot
            .elements
            .iter()
            .filter(|element| {
                element.bounds.is_some_and(|bounds| {
                    *x >= bounds.x
                        && *x <= bounds.x + bounds.width
                        && *y >= bounds.y
                        && *y <= bounds.y + bounds.height
                })
            })
            .filter_map(element_consequential_label)
            .min_by_key(|label| label.len()),
        ActionTarget::MenuPath { path } => path
            .last()
            .map(String::as_str)
            .filter(|label| contains_consequential_control_term(label)),
        _ => None,
    };

    let should_inspect_target = matches!(
        action.action,
        ActionType::PressElement | ActionType::MouseClick | ActionType::SelectMenuItem
    );
    if should_inspect_target {
        if let Some(label) = target_label {
            return Some(format!(
                "The selected UI control is consequential ('{label}'). Confirm before activating it."
            ));
        }
    }

    if action.action == ActionType::TypeText {
        let includes_submit_key = action
            .params
            .get("text")
            .and_then(|value| value.as_str())
            .is_some_and(|text| text.ends_with('\n') || text.ends_with('\r'));
        let is_multiline =
            target_element.is_some_and(|element| is_multiline_text_role(&element.role));
        if includes_submit_key && !is_multiline {
            return Some(
                "Text entry includes a Return/Enter key in a single-line or unknown input; confirm before it can submit the current form."
                    .into(),
            );
        }
    }

    // Enter in a single-line field may activate a consequential form control.
    if action.action == ActionType::PressShortcut {
        let keys = action
            .params
            .get("text")
            .and_then(|value| value.as_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let is_enter = keys
            .split(|ch: char| !ch.is_alphanumeric())
            .any(|key| matches!(key, "enter" | "return"));
        if is_enter {
            if let Some(focused) = snapshot.elements.iter().find(|element| element.focused) {
                let single_line_input = matches!(
                    focused.role.as_str(),
                    "AXTextField" | "AXSearchField" | "AXComboBox" | "DOM:input" | "DOM:searchbox"
                );
                let consequential_control_in_same_context =
                    snapshot.elements.iter().any(|element| {
                        is_actionable_element(element)
                            && element_consequential_label(element).is_some()
                            && focused.parent_context.is_some()
                            && element.parent_context == focused.parent_context
                    });
                if single_line_input && consequential_control_in_same_context {
                    return Some(
                        "Enter may activate a consequential form control in the focused input's context. Confirm before proceeding."
                            .into(),
                    );
                }
            }
        }
    }

    None
}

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

        if action.action == ActionType::TypeText && matches!(&action.target, ActionTarget::None) {
            if let Err(error) = self.refresh_state(true).await {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!(
                        "Failed to refresh UI before resolving the focused text input: {error}"
                    )),
                };
            }
            let Some(snapshot) = self.cache.current() else {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(
                        "No UI snapshot available to resolve the focused text input".into(),
                    ),
                };
            };
            match focused_text_input_id(snapshot) {
                Ok(id) => {
                    println!("[TypeText] Resolved focused editable target {id}");
                    action.target = ActionTarget::ElementId { id };
                }
                Err(error) => {
                    return ActionResult {
                        action_id: action.id,
                        success: false,
                        verified: false,
                        execution_ms: 0,
                        verification_ms: 0,
                        observed_value: None,
                        error: Some(error),
                    };
                }
            }
        }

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

            // Pressing an already-selected tool/option checkbox is not a fresh action.
            // Treat it as a verified no-op instead of dispatching a redundant AXPress
            // and then labelling the unchanged screen "indeterminate".
            let explicit_toggle = action
                .params
                .get("allow_toggle")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if action.action == ActionType::PressElement
                && !explicit_toggle
                && is_already_active_ax_toggle(element)
            {
                let label = element
                    .title
                    .as_deref()
                    .or(element.label.as_deref())
                    .unwrap_or(id);
                return ActionResult {
                    action_id: action.id,
                    success: true,
                    verified: true,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: Some(format!(
                        "Effect: \\"{label}\\" is already active; skipped redundant press"
                    )),
                    error: None,
                };
            }
        }

        if action.action == ActionType::TypeText {
            let ActionTarget::ElementId { id } = &action.target else {
                return ActionResult {
                    action_id: action.id, success: false, verified: false, execution_ms: 0,
                    verification_ms: 0, observed_value: None,
                    error: Some("TypeText requires an explicit AX/DOM input ID or a resolvable focused input".into()),
                };
            };
            let Some(element) = self.cache.find_element(id) else {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!("Text input target {id} disappeared before typing")),
                };
            };
            if !is_text_input_element(element) {
                return ActionResult {
                    action_id: action.id,
                    success: false,
                    verified: false,
                    execution_ms: 0,
                    verification_ms: 0,
                    observed_value: None,
                    error: Some(format!(
                        "Target {id} has role {} and is not an editable text input",
                        element.role
                    )),
                };
            }
            if let Some(needle) = verification_text_for_action(&action) {
                action.expected_result.field_contains = Some(needle);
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

        // Apply a target-aware confirmation guard independently of planner output.
        if let Some(reason) =
            consequential_action_confirmation_reason(&action, before_snap.as_ref())
        {
            action
                .params
                .insert("requires_confirmation".into(), serde_json::json!(true));
            action
                .params
                .insert("confirmation_reason".into(), serde_json::json!(reason));
        }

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
                success: true,
                verified: false,
                execution_ms,
                verification_ms: 0,
                observed_value,
                error: Some(reason.to_string()),
            };
        }

        // 7. Deterministic postcondition verification + general UI diff via refreshed AX snapshot.
        let verify_start = Instant::now();
        let (verification, verify_err, diff_summary) = {
            let _timing = TimingSpan::start(
                None,
                "action.verify_postconditions",
                serde_json::json!({"action_id": action.id}),
            );
            self.verify_postconditions(&action, before_snap.as_ref(), screen_generation_before)
                .await
        };
        let verification_ms = verify_start.elapsed().as_millis() as u64;
        let verified = verification == VerificationOutcome::Verified;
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
                                    let label =
                                        e.title.as_deref().or(e.label.as_deref()).unwrap_or("");
                                    label.to_ascii_lowercase().contains("stop loading")
                                });
                                (
                                    ax_loading,
                                    if ax_loading { "loading" } else { "complete" }.to_string(),
                                )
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
                    "Effect: OpenUrl {url} was dispatched, but its result could not be verified ({reason})"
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
            success: true,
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
    ) -> (VerificationOutcome, Option<String>, Option<String>) {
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
        // Text injection must be verified even when the planner omitted an explicit
        // expected_result; the text payload itself is the expected observable value.
        let needs_explicit = !is_click_or_drag
            && (action.action == ActionType::TypeText
                || action.action == ActionType::OpenApp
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
                    VerificationOutcome::Indeterminate,
                    Some(format!("Verification refresh failed: {e}")),
                    None,
                );
            }
            if needs_explicit {
                if let Some(snap) = self.cache.current() {
                    if matches_expected(snap, action).is_ok() {
                        let diff = summarize_ui_diff(before_snap, Some(snap));
                        return (VerificationOutcome::Verified, None, diff);
                    }
                }
            }
        }

        if action.action == ActionType::TypeText && needs_explicit {
            let target_pid = self.cache.current().map(|snapshot| snapshot.pid);
            let crop_rect = parse_verify_crop_rect(action);
            let ocr_result = match crop_rect {
                Some(rect) => {
                    self.bridge
                        .capture_ocr_region_timeout(
                            target_pid,
                            rect,
                            std::time::Duration::from_millis(1200),
                        )
                        .await
                }
                None => {
                    self.bridge
                        .capture_ocr_for_pid_with_image_timeout(
                            false,
                            target_pid,
                            std::time::Duration::from_secs(2),
                        )
                        .await
                }
            };
            if let Ok(capture) = ocr_result {
                let min_chars = if crop_rect.is_some() { 2 } else { 12 };
                if ocr_contains_expected_text_with_min(&capture, action, min_chars) {
                    let diff = summarize_ui_diff(before_snap, self.cache.current());
                    let label = if crop_rect.is_some() {
                        "typed content confirmed by cropped region OCR"
                    } else {
                        "typed content confirmed by screen OCR"
                    };
                    let effect = match diff {
                        Some(summary) => format!("{summary}; {label}"),
                        None => format!("Effect: {label}"),
                    };
                    return (VerificationOutcome::Verified, None, Some(effect));
                }
            }
        }

        match self.cache.current() {
            Some(snap) => {
                let diff = summarize_ui_diff(before_snap, Some(snap));
                if !needs_explicit {
                    if is_click_or_drag {
                        let ax_changed = before_snap
                            .map(|before| {
                                before.bundle_id != snap.bundle_id
                                    || before.pid != snap.pid
                                    || before.window_title != snap.window_title
                                    || before.window_bounds != snap.window_bounds
                                    || before.page_ready_state != snap.page_ready_state
                                    || before.visible_windows != snap.visible_windows
                                    || before.elements != snap.elements
                            })
                            .unwrap_or(false);
                        if ax_changed {
                            let effect = diff
                                .clone()
                                .filter(|value| !value.contains("no AX state change detected"))
                                .or_else(|| Some("Effect: accessibility state changed".into()));
                            (VerificationOutcome::Verified, None, effect)
                        } else if screen_generation_before.is_none() {
                            (
                                VerificationOutcome::Indeterminate,
                                Some("Action was dispatched, but the visual-change monitor was unavailable; its effect is indeterminate".into()),
                                diff,
                            )
                        } else if visual_change_detected {
                            (
                                VerificationOutcome::Indeterminate,
                                Some("A visual screen change was detected, but its meaning is not yet confirmed; reconcile it against a fresh screenshot".into()),
                                diff,
                            )
                        } else {
                            (
                                VerificationOutcome::Indeterminate,
                                Some("Action was dispatched, but no accessibility or visual change was detected; its effect is indeterminate".into()),
                                diff,
                            )
                        }
                    } else if matches!(
                        action.action,
                        ActionType::ObserveUi
                            | ActionType::ReadElement
                            | ActionType::Reply
                            | ActionType::AskUser
                    ) {
                        (VerificationOutcome::Verified, None, diff)
                    } else {
                        // Non-pointer UI actions also need an observable state transition.
                        // A successful IPC call alone only proves that the input was dispatched.
                        let ax_changed = before_snap
                            .map(|before| {
                                before.bundle_id != snap.bundle_id
                                    || before.pid != snap.pid
                                    || before.window_title != snap.window_title
                                    || before.window_bounds != snap.window_bounds
                                    || before.page_ready_state != snap.page_ready_state
                                    || before.visible_windows != snap.visible_windows
                                    || before.elements != snap.elements
                            })
                            .unwrap_or(false);
                        if ax_changed {
                            (VerificationOutcome::Verified, None, diff)
                        } else {
                            (
                                VerificationOutcome::Indeterminate,
                                Some("Action was dispatched, but no accessibility state transition was observed; its effect is indeterminate".into()),
                                diff,
                            )
                        }
                    }
                } else {
                    match matches_expected(snap, action) {
                        Ok(()) => (VerificationOutcome::Verified, None, diff),
                        Err(reason) => {
                            (VerificationOutcome::Indeterminate, Some(format!("The action was dispatched, but its expected result could not be confirmed: {reason}")), diff)
                        }
                    }
                }
            }
            None => (
                VerificationOutcome::Indeterminate,
                Some("No UI snapshot available to verify the dispatched action".into()),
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

    let inferred_field_contains = if action.action == ActionType::TypeText {
        verification_text_for_action(action)
    } else {
        None
    };
    let field_contains = exp
        .field_contains
        .as_deref()
        .or(inferred_field_contains.as_deref());
    if action.action == ActionType::TypeText && field_contains.is_none() {
        return Err("Text entry has no verifiable resulting text; the dispatched action remains unconfirmed".into());
    }

    if let Some(needle) = field_contains {
        let target_id = match &action.target {
            ActionTarget::ElementId { id } => Some(id.as_str()),
            _ => None,
        };
        let needle_normalized = normalize_text_for_match(needle);
        let found = if action.action == ActionType::TypeText {
            let target_element =
                target_id.and_then(|id| snap.elements.iter().find(|element| element.id == id));
            let target_bounds = target_element.and_then(|element| element.bounds);
            let direct = target_element.is_some_and(|element| {
                element.value.as_deref().is_some_and(|value| {
                    normalize_text_for_match(value).contains(&needle_normalized)
                })
            });
            direct
                || snap.elements.iter().any(|element| {
                    let same_target_or_ax_dom_twin = target_id == Some(element.id.as_str())
                        || target_bounds
                            .zip(element.bounds)
                            .is_some_and(|(target, candidate)| {
                                let (tx, ty) = target.center();
                                let (cx, cy) = candidate.center();
                                (tx - cx).abs() <= 16.0 && (ty - cy).abs() <= 16.0
                            });
                    same_target_or_ax_dom_twin
                        && is_text_input_element(element)
                        && element.focused
                        && element.value.as_deref().is_some_and(|value| {
                            normalize_text_for_match(value).contains(&needle_normalized)
                        })
                })
        } else {
            snap.elements.iter().any(|element| {
                target_id.map(|id| element.id == id).unwrap_or(true)
                    && element
                        .value
                        .as_deref()
                        .is_some_and(|value| value.contains(needle))
            })
        };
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

fn is_already_active_ax_toggle(element: &crate::schema::UiElement) -> bool {
    match element.role.as_str() {
        "AXCheckBox" => element.checked == Some(true),
        "AXRadioButton" => element.selected == Some(true) || element.checked == Some(true),
        _ => false,
    }
}

#[cfg(test)]
mod active_ax_toggle_tests {
    use super::is_already_active_ax_toggle;
    use crate::schema::UiElement;

    fn control(role: &str, selected: Option<bool>, checked: Option<bool>) -> UiElement {
        UiElement {
            id: "tool".into(),
            role: role.into(),
            subrole: None,
            title: Some("Rectangle".into()),
            label: None,
            value: None,
            identifier: None,
            bounds: None,
            enabled: true,
            focused: false,
            actions: vec!["AXPress".into()],
            parent_context: Some("toolbar".into()),
            selected,
            checked,
            expanded: None,
            pressed: None,
        }
    }

    #[test]
    fn checked_checkbox_is_already_active() {
        assert!(is_already_active_ax_toggle(&control("AXCheckBox", None, Some(true))));
        assert!(!is_already_active_ax_toggle(&control("AXCheckBox", None, Some(false))));
    }

    #[test]
    fn selected_radio_button_is_already_active() {
        assert!(is_already_active_ax_toggle(&control("AXRadioButton", Some(true), None)));
        assert!(is_already_active_ax_toggle(&control("AXRadioButton", None, Some(true))));
        assert!(!is_already_active_ax_toggle(&control("AXRadioButton", Some(false), None)));
    }

    #[test]
    fn ordinary_buttons_are_not_suppressed() {
        assert!(!is_already_active_ax_toggle(&control("AXButton", Some(true), Some(true))));
    }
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
                let total_chars = new_val.chars().count();
                if total_chars > 120 {
                    let short: String = new_val.chars().take(120).collect();
                    parts.push(format!(
                        "value of {:?} changed to {:?}... ({} chars total; already entered)",
                        lbl, short, total_chars
                    ));
                } else {
                    parts.push(format!("value of {:?} changed to {:?}", lbl, new_val));
                }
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

#[cfg(test)]
mod text_input_tests {
    use super::{
        focused_text_input_id, is_text_input_element, matches_expected, ocr_contains_expected_text,
        verification_text_for_action,
    };
    use crate::schema::{
        Action, ActionTarget, ActionType, ExpectedResult, OcrElement, Precondition, Rect,
        UiElement, UiSnapshot, VisionCapture,
    };
    use std::collections::BTreeMap;

    fn element(id: &str, role: &str, focused: bool, value: Option<&str>, x: f64) -> UiElement {
        UiElement {
            id: id.into(),
            role: role.into(),
            subrole: None,
            title: Some("Editor".into()),
            label: Some("Editor".into()),
            value: value.map(str::to_string),
            identifier: None,
            bounds: Some(Rect {
                x,
                y: 40.0,
                width: 360.0,
                height: 100.0,
            }),
            enabled: true,
            focused,
            selected: None,
            checked: None,
            expanded: None,
            pressed: None,
            actions: vec![],
            parent_context: Some("webpage".into()),
        }
    }

    fn snapshot(elements: Vec<UiElement>) -> UiSnapshot {
        UiSnapshot {
            timestamp_ms: 0,
            app_name: "Safari".into(),
            bundle_id: "com.apple.Safari".into(),
            pid: 1,
            window_title: Some("Facebook".into()),
            window_bounds: None,
            elements,
            from_notification: false,
            visible_windows: vec![],
            page_ready_state: Some("complete".into()),
        }
    }

    fn type_action(target_id: &str, expected: &str) -> Action {
        Action {
            id: "type-test".into(),
            action: ActionType::TypeText,
            target: ActionTarget::ElementId {
                id: target_id.into(),
            },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult {
                field_contains: Some(expected.into()),
                ..ExpectedResult::default()
            },
        }
    }

    #[test]
    fn focused_resolution_ignores_focused_containers_and_uses_editable_dom_input() {
        let snap = snapshot(vec![
            element("ax_container", "AXGroup", true, None, 0.0),
            element("dom_composer", "DOM:textbox", true, None, 20.0),
        ]);
        assert_eq!(focused_text_input_id(&snap).unwrap(), "dom_composer");
    }

    #[test]
    fn focused_resolution_refuses_when_only_a_container_is_focused() {
        let snap = snapshot(vec![element("ax_container", "AXGroup", true, None, 0.0)]);
        assert!(focused_text_input_id(&snap)
            .unwrap_err()
            .contains("No focused, enabled text input"));
    }

    #[test]
    fn focused_resolution_can_use_a_real_input_without_accessibility_bounds() {
        let mut input = element("dom_composer", "DOM:textbox", true, None, 0.0);
        input.bounds = None;
        assert_eq!(
            focused_text_input_id(&snapshot(vec![input])).unwrap(),
            "dom_composer"
        );
    }

    #[test]
    fn focused_resolution_refuses_equally_plausible_editors() {
        let snap = snapshot(vec![
            element("ax_a", "AXTextArea", true, None, 0.0),
            element("ax_b", "AXTextArea", true, None, 500.0),
        ]);
        assert!(focused_text_input_id(&snap)
            .unwrap_err()
            .contains("Multiple focused text inputs"));
    }

    #[test]
    fn only_supported_editable_roles_are_accepted() {
        assert!(is_text_input_element(&element(
            "dom_editor",
            "DOM:textbox",
            true,
            None,
            0.0
        )));
        assert!(!is_text_input_element(&element(
            "ax_container",
            "AXGroup",
            true,
            None,
            0.0
        )));
    }

    #[test]
    fn typing_verification_requires_the_requested_content_in_the_target() {
        let action = type_action("dom_composer", "AI changed the world");
        let good = snapshot(vec![element(
            "dom_composer",
            "DOM:textbox",
            true,
            Some("My post: AI changed the world today"),
            0.0,
        )]);
        let empty = snapshot(vec![element(
            "dom_composer",
            "DOM:textbox",
            true,
            None,
            0.0,
        )]);
        assert!(matches_expected(&good, &action).is_ok());
        assert!(matches_expected(&empty, &action)
            .unwrap_err()
            .contains("No target field contains"));
    }

    #[test]
    fn typing_verification_accepts_the_focused_ax_dom_twin() {
        let action = type_action("ax_editor", "AI changed the world");
        let snap = snapshot(vec![
            element("ax_editor", "AXTextArea", false, None, 0.0),
            element(
                "dom_editor",
                "DOM:textbox",
                true,
                Some("AI changed the world"),
                1.0,
            ),
        ]);
        assert!(matches_expected(&snap, &action).is_ok());
    }

    #[test]
    fn visible_ocr_can_verify_rich_text_when_ax_value_is_unavailable() {
        let mut action = type_action("dom_composer", "unused");
        let expected = "AI has truly changed the world in ways we never imagined";
        action
            .params
            .insert("text".into(), serde_json::json!(expected));
        let capture = VisionCapture {
            ocr_elements: vec![
                OcrElement {
                    text: "AI has truly changed the world".into(),
                    x: 0.0,
                    y: 0.0,
                    width: 300.0,
                    height: 30.0,
                },
                OcrElement {
                    text: "in ways we never imagined".into(),
                    x: 0.0,
                    y: 32.0,
                    width: 300.0,
                    height: 30.0,
                },
            ],
            image_base64: None,
            window_width: 800.0,
            window_height: 600.0,
            window_x: 0.0,
            window_y: 0.0,
            image_pixel_width: 0.0,
            image_pixel_height: 0.0,
        };
        assert!(ocr_contains_expected_text(&capture, &action));
    }

    #[test]
    fn OCR_does_not_verify_very_short_or_missing_text() {
        let mut action = type_action("dom_composer", "unused");
        action
            .params
            .insert("text".into(), serde_json::json!("hello"));
        let capture = VisionCapture {
            ocr_elements: vec![OcrElement {
                text: "hello".into(),
                x: 0.0,
                y: 0.0,
                width: 80.0,
                height: 20.0,
            }],
            image_base64: None,
            window_width: 800.0,
            window_height: 600.0,
            window_x: 0.0,
            window_y: 0.0,
            image_pixel_width: 0.0,
            image_pixel_height: 0.0,
        };
        assert!(!ocr_contains_expected_text(&capture, &action));
    }

    #[test]
    fn typing_verification_does_not_accept_matching_text_in_an_unrelated_focused_field() {
        let action = type_action("dom_target", "AI changed the world");
        let snap = snapshot(vec![
            element("dom_target", "DOM:textbox", false, None, 0.0),
            element(
                "dom_other",
                "DOM:textbox",
                true,
                Some("AI changed the world"),
                700.0,
            ),
        ]);
        assert!(matches_expected(&snap, &action)
            .unwrap_err()
            .contains("No target field contains"));
    }

    #[test]
    fn text_verification_normalizes_whitespace_and_bounds_the_match_prefix() {
        let mut action = type_action("dom_editor", "unused");
        action.params.insert(
            "text".into(),
            serde_json::json!("A long line\nwith    spaces"),
        );
        let expected = verification_text_for_action(&action).unwrap();
        assert_eq!(expected, "A long line with spaces");
        assert!(expected.len() <= 48);
    }

    #[test]
    fn ax_consequential_controls_require_confirmation_even_without_model_flag() {
        use super::consequential_action_confirmation_reason;
        let mut target = element("post-button", "AXButton", false, None, 10.0);
        target.title = Some("Post".into());
        target.label = Some("Post".into());
        let snap = snapshot(vec![target]);
        let action = Action {
            id: "press-post".into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId {
                id: "post-button".into(),
            },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult::default(),
        };
        assert!(consequential_action_confirmation_reason(&action, Some(&snap)).is_some());
    }

    #[test]
    fn ordinary_controls_do_not_require_consequential_confirmation() {
        use super::consequential_action_confirmation_reason;
        let target = element("compose", "AXButton", false, None, 10.0);
        let snap = snapshot(vec![target]);
        let action = Action {
            id: "press-compose".into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId {
                id: "compose".into(),
            },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult::default(),
        };
        assert!(consequential_action_confirmation_reason(&action, Some(&snap)).is_none());
    }

    #[test]
    fn newline_in_single_line_text_input_requires_confirmation() {
        use super::consequential_action_confirmation_reason;
        let snap = snapshot(vec![element("field", "AXTextField", true, None, 10.0)]);
        let mut action = type_action("field", "submit");
        action
            .params
            .insert("text".into(), serde_json::json!("submit\n"));
        assert!(consequential_action_confirmation_reason(&action, Some(&snap)).is_some());
    }

    #[test]
    fn newline_in_multiline_editor_does_not_require_confirmation() {
        use super::consequential_action_confirmation_reason;
        let snap = snapshot(vec![element("editor", "AXTextArea", true, None, 10.0)]);
        let mut action = type_action("editor", "paragraph");
        action
            .params
            .insert("text".into(), serde_json::json!("paragraph\n"));
        assert!(consequential_action_confirmation_reason(&action, Some(&snap)).is_none());
    }
}
