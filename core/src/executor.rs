use crate::bridge::NativeBridge;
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
    pub async fn execute(&mut self, action: Action) -> ActionResult {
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

        let active_bundle = self.cache.current().map(|s| s.bundle_id.as_str());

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

        // 7. Deterministic postcondition verification via refreshed AX snapshot.
        let verify_start = Instant::now();
        let (verified, verify_err) = {
            let _timing = TimingSpan::start(
                None,
                "action.verify_postconditions",
                serde_json::json!({"action_id": action.id}),
            );
            self.verify_postconditions(&action).await
        };
        let verification_ms = verify_start.elapsed().as_millis() as u64;

        ActionResult {
            action_id: action.id,
            success: verified,
            verified,
            execution_ms,
            verification_ms,
            observed_value,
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
            if action.preconditions.target_must_exist.unwrap_or(false) {
                let el = self
                    .cache
                    .find_element(id)
                    .ok_or_else(|| format!("Target element '{id}' not found in UI cache"))?;
                if action.preconditions.target_must_be_enabled.unwrap_or(false) && !el.enabled {
                    return Err(format!("Target element '{id}' is disabled"));
                }
            }
        }

        Ok(())
    }

    async fn verify_postconditions(&mut self, action: &Action) -> (bool, Option<String>) {
        if action.action != ActionType::OpenApp && is_empty_expected(&action.expected_result) {
            return (true, None);
        }

        // Refresh up to 2 times to catch async UI updates without arbitrary long sleeps.
        for attempt in 0..2 {
            if attempt > 0 {
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            if let Err(e) = self.refresh_state(true).await {
                return (false, Some(format!("Verification refresh failed: {e}")));
            }
            if let Some(snap) = self.cache.current() {
                if matches_expected(snap, action).is_ok() {
                    return (true, None);
                }
            }
        }

        match self.cache.current() {
            Some(snap) => match matches_expected(snap, action) {
                Ok(()) => (true, None),
                Err(reason) => (false, Some(format!("Postcondition failed: {reason}"))),
            },
            None => (
                false,
                Some("No UI snapshot available for verification".into()),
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
