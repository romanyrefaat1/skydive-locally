use agent_core::bridge::{BoxFuture, BridgeError, NativeBridge, PermissionStatus};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::policy::{PolicyConfig, PolicyDecision, PolicyEngine, RiskTier};
use agent_core::schema::{
    Action, ActionTarget, ActionType, AppEntry, ExpectedResult, MenuItemEntry, Precondition, Rect,
    UiElement, UiSnapshot,
};
use agent_core::state::StateCache;
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Mutex;

fn sample_element(id: &str, role: &str, value: Option<&str>, x: f64) -> UiElement {
    UiElement {
        id: id.to_string(),
        role: role.to_string(),
        subrole: None,
        title: Some(id.to_string()),
        label: None,
        value: value.map(str::to_string),
        identifier: Some(id.to_string()),
        bounds: Some(Rect {
            x,
            y: 20.0,
            width: 100.0,
            height: 30.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".to_string()],
        selected: None,
        checked: None,
        expanded: None,
        pressed: None,
        parent_context: None,
    }
}

fn sample_snapshot(bundle: &str, elements: Vec<UiElement>) -> UiSnapshot {
    UiSnapshot {
        timestamp_ms: 100,
        app_name: "TestApp".to_string(),
        bundle_id: bundle.to_string(),
        pid: 123,
        window_title: Some("Main".to_string()),
        window_bounds: None,
        elements,
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    }
}

#[test]
fn state_cache_computes_minimal_diffs() {
    let mut cache = StateCache::new();
    let s1 = sample_snapshot(
        "com.apple.TextEdit",
        vec![
            sample_element("btn_save", "AXButton", None, 10.0),
            sample_element("field_search", "AXTextField", Some("hello"), 50.0),
        ],
    );
    let d1 = cache.update(s1);
    assert!(d1.app_changed);
    assert_eq!(d1.added.len(), 2);
    assert!(d1.removed_ids.is_empty());

    // btn_save removed, field_search value changed, btn_cancel added
    let s2 = sample_snapshot(
        "com.apple.TextEdit",
        vec![
            sample_element("field_search", "AXTextField", Some("world"), 50.0),
            sample_element("btn_cancel", "AXButton", None, 90.0),
        ],
    );
    let d2 = cache.update(s2);
    assert!(!d2.app_changed);
    assert!(!d2.window_changed);
    assert_eq!(d2.removed_ids, vec!["btn_save"]);
    assert_eq!(d2.added.len(), 1);
    assert_eq!(d2.added[0].id, "btn_cancel");
    assert_eq!(d2.updated.len(), 1);
    assert_eq!(d2.updated[0].id, "field_search");
    assert_eq!(d2.updated[0].value, Some(Some("world".to_string())));
}

#[test]
fn state_cache_reports_control_selection_and_toggle_changes() {
    let mut before_control = sample_element("toolbar_rect", "AXButton", None, 10.0);
    before_control.selected = Some(false);
    before_control.checked = Some(false);
    before_control.expanded = Some(false);
    before_control.pressed = Some(false);

    let mut cache = StateCache::new();
    cache.update(sample_snapshot("com.example.Canvas", vec![before_control]));

    let mut after_control = sample_element("toolbar_rect", "AXButton", None, 10.0);
    after_control.selected = Some(true);
    after_control.checked = Some(true);
    after_control.expanded = Some(true);
    after_control.pressed = Some(true);
    let diff = cache.update(sample_snapshot("com.example.Canvas", vec![after_control]));

    assert_eq!(diff.updated.len(), 1);
    let change = &diff.updated[0];
    assert_eq!(change.selected, Some(Some(true)));
    assert_eq!(change.checked, Some(Some(true)));
    assert_eq!(change.expanded, Some(Some(true)));
    assert_eq!(change.pressed, Some(Some(true)));
}

#[test]
fn policy_engine_enforces_tiers_and_blocks_shell() {
    let mut policy = PolicyEngine::new(PolicyConfig::default());
    assert_eq!(
        PolicyEngine::classify(ActionType::ObserveUi),
        RiskTier::ReadOnly
    );
    assert_eq!(
        PolicyEngine::classify(ActionType::TypeText),
        RiskTier::Reversible
    );
    assert_eq!(
        PolicyEngine::classify(ActionType::SendMessage),
        RiskTier::SensitiveOrIrreversible
    );

    let shell_action = Action {
        id: "a1".into(),
        action: ActionType::ShellCommand,
        target: ActionTarget::None,
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    assert!(matches!(
        policy.evaluate(&shell_action, Some("com.apple.TextEdit")),
        PolicyDecision::Deny { .. }
    ));

    let perm_del = Action {
        id: "a2".into(),
        action: ActionType::PermanentDelete,
        target: ActionTarget::None,
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    assert!(matches!(
        policy.evaluate(&perm_del, Some("com.apple.Finder")),
        PolicyDecision::Deny { .. }
    ));

    let send_msg = Action {
        id: "a3".into(),
        action: ActionType::SendMessage,
        target: ActionTarget::ElementId { id: "send".into() },
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    assert!(matches!(
        policy.evaluate(&send_msg, Some("com.apple.MobileSMS")),
        PolicyDecision::RequireConfirmation { .. }
    ));

    // Keychain is denied by default
    let read_keychain = Action {
        id: "a4".into(),
        action: ActionType::ObserveUi,
        target: ActionTarget::None,
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };
    assert!(matches!(
        policy.evaluate(&read_keychain, Some("com.apple.keychainaccess")),
        PolicyDecision::Deny { .. }
    ));
}

#[test]
fn policy_engine_enforces_allow_list_and_step_limit() {
    let mut allowed = HashSet::new();
    allowed.insert("com.apple.TextEdit".to_string());
    let cfg = PolicyConfig {
        max_steps_per_task: 1,
        allowed_bundle_ids: Some(allowed),
        ..Default::default()
    };
    let mut policy = PolicyEngine::new(cfg);

    let act = Action {
        id: "a1".into(),
        action: ActionType::ObserveUi,
        target: ActionTarget::None,
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };

    assert!(matches!(
        policy.evaluate(&act, Some("com.apple.Safari")),
        PolicyDecision::Deny { .. }
    ));
    assert_eq!(
        policy.evaluate(&act, Some("com.apple.TextEdit")),
        PolicyDecision::Allow
    );
    policy.record_execution(ActionType::ObserveUi);
    assert!(matches!(
        policy.evaluate(&act, Some("com.apple.TextEdit")),
        PolicyDecision::Deny { .. }
    ));
}

#[test]
fn interrupt_controller_emergency_stop_cannot_be_resumed() {
    let ic = InterruptController::new();
    assert!(ic.check().is_ok());
    // trigger_user_input_pause is intentionally disabled (no-op).
    ic.trigger_user_input_pause();
    assert!(ic.check().is_ok());
    ic.resume_from_pause();
    assert!(ic.check().is_ok());

    ic.trigger_emergency_stop();
    assert!(ic.check().is_err());
    ic.resume_from_pause();
    assert!(ic.check().is_err());
}

struct TestBridge {
    snapshot: Arc<Mutex<UiSnapshot>>,
    confirm_approved: Arc<AtomicBool>,
}

impl NativeBridge for TestBridge {
    fn check_permissions(&self) -> BoxFuture<'_, Result<PermissionStatus, BridgeError>> {
        Box::pin(async {
            Ok(PermissionStatus {
                accessibility_trusted: true,
                screen_recording_granted: false,
                microphone_granted: false,
            })
        })
    }

    fn list_apps(&self) -> BoxFuture<'_, Result<Vec<AppEntry>, BridgeError>> {
        Box::pin(async { Ok(vec![]) })
    }

    fn list_menu_items(&self) -> BoxFuture<'_, Result<Vec<MenuItemEntry>, BridgeError>> {
        Box::pin(async { Ok(vec![]) })
    }

    fn get_snapshot(&self, _force_refresh: bool) -> BoxFuture<'_, Result<UiSnapshot, BridgeError>> {
        Box::pin(async { Ok(self.snapshot.lock().await.clone()) })
    }

    fn execute_native_action(
        &self,
        action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        Box::pin(async move {
            if action.action == ActionType::OpenUrl {
                if let ActionTarget::App { bundle_id } = &action.target {
                    let mut snap = self.snapshot.lock().await;
                    snap.bundle_id = bundle_id.clone();
                    snap.app_name = bundle_id.rsplit('.').next().unwrap_or("App").to_string();
                }
                return Ok(action
                    .params
                    .get("url")
                    .and_then(|value| value.as_str())
                    .map(str::to_string));
            }
            if action.action == ActionType::OpenApp {
                if let ActionTarget::App { bundle_id } = action.target {
                    let mut snap = self.snapshot.lock().await;
                    snap.bundle_id = bundle_id.clone();
                    snap.app_name = bundle_id.rsplit('.').next().unwrap_or("App").to_string();
                }
                return Ok(None);
            }
            if action.action == ActionType::TypeText {
                let text = action
                    .params
                    .get("text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let mut snap = self.snapshot.lock().await;
                if let Some(el) = snap.elements.iter_mut().find(|e| e.id == "search_field") {
                    el.value = Some(text.clone());
                }
                return Ok(Some(text));
            }
            Ok(None)
        })
    }

    fn show_confirmation(
        &self,
        _title: String,
        _detail: String,
        _delay_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async { Ok(self.confirm_approved.load(Ordering::SeqCst)) })
    }

    fn set_agent_status(&self, _status: String) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async { Ok(()) })
    }
}

#[tokio::test]
async fn opening_a_url_does_not_fail_while_the_browser_title_is_stale() {
    let snap = Arc::new(Mutex::new(sample_snapshot("com.microsoft.VSCode", vec![])));
    let bridge = TestBridge {
        snapshot: Arc::clone(&snap),
        confirm_approved: Arc::new(AtomicBool::new(true)),
    };
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: std::time::Duration::ZERO,
            ..Default::default()
        }),
        InterruptController::new(),
    );
    let mut params = BTreeMap::new();
    params.insert("url".into(), serde_json::json!("https://gmail.com"));

    let result = exec
        .execute(Action {
            id: "open_gmail".into(),
            action: ActionType::OpenUrl,
            target: ActionTarget::App {
                bundle_id: "com.apple.Safari".into(),
            },
            params,
            preconditions: Precondition {
                required_bundle_id: Some("com.apple.Safari".into()),
                ..Default::default()
            },
            expected_result: ExpectedResult {
                active_bundle_id: Some("com.apple.Safari".into()),
                window_title_contains: Some("Gmail".into()),
                ..Default::default()
            },
        })
        .await;

    assert!(result.success, "{result:?}");
    assert!(result.verified);
    assert_eq!(snap.lock().await.window_title.as_deref(), Some("Main"));
}

#[tokio::test]
async fn opening_an_app_does_not_require_it_to_be_active_before_launch() {
    let snap = Arc::new(Mutex::new(sample_snapshot("com.microsoft.VSCode", vec![])));
    let bridge = TestBridge {
        snapshot: Arc::clone(&snap),
        confirm_approved: Arc::new(AtomicBool::new(true)),
    };
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: std::time::Duration::ZERO,
            ..Default::default()
        }),
        InterruptController::new(),
    );

    let result = exec
        .execute(Action {
            id: "open_safari".into(),
            action: ActionType::OpenApp,
            target: ActionTarget::App {
                bundle_id: "com.apple.Safari".into(),
            },
            params: BTreeMap::new(),
            preconditions: Precondition {
                required_bundle_id: Some("com.apple.Safari".into()),
                ..Default::default()
            },
            expected_result: ExpectedResult::default(),
        })
        .await;

    assert!(result.success, "{result:?}");
    assert!(result.verified);
    assert_eq!(snap.lock().await.bundle_id, "com.apple.Safari");
}

#[tokio::test]
async fn executor_verifies_postconditions_and_blocks_declined_confirmations() {
    let snap = Arc::new(Mutex::new(sample_snapshot(
        "com.apple.TextEdit",
        vec![sample_element(
            "search_field",
            "AXTextField",
            Some(""),
            10.0,
        )],
    )));
    let confirm_approved = Arc::new(AtomicBool::new(false));
    let bridge = TestBridge {
        snapshot: snap,
        confirm_approved: Arc::clone(&confirm_approved),
    };
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: std::time::Duration::ZERO,
            ..Default::default()
        }),
        InterruptController::new(),
    );

    let mut params = BTreeMap::new();
    params.insert("text".into(), serde_json::json!("example query"));
    let res = exec
        .execute(Action {
            id: "type_1".into(),
            action: ActionType::TypeText,
            target: ActionTarget::ElementId {
                id: "search_field".into(),
            },
            params,
            preconditions: Precondition {
                required_bundle_id: Some("com.apple.TextEdit".into()),
                target_must_exist: Some(true),
                target_must_be_enabled: Some(true),
            },
            expected_result: ExpectedResult {
                field_contains: Some("example query".into()),
                ..Default::default()
            },
        })
        .await;
    assert!(res.success);
    assert!(res.verified);

    // Sensitive action declined by user
    let sensitive_res = exec
        .execute(Action {
            id: "send_1".into(),
            action: ActionType::SendMessage,
            target: ActionTarget::ElementId {
                id: "search_field".into(),
            },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult::default(),
        })
        .await;
    assert!(!sensitive_res.success);
    assert!(sensitive_res.error.unwrap_or_default().contains("declined"));
}
