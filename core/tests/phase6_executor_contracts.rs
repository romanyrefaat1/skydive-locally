//! Phase 6A tests: contract-based `verify_postconditions` inside `AgentExecutor`.

use agent_core::bridge::{BoxFuture, BridgeError, NativeBridge, PermissionStatus};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::policy::{PolicyConfig, PolicyEngine};
use agent_core::schema::{
    Action, ActionTarget, ActionType, AppEntry, ExpectedResult, MenuItemEntry, Precondition,
    Rect, UiElement, UiSnapshot, VisionCapture,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

struct Phase6MockBridge {
    snapshot: Arc<Mutex<UiSnapshot>>,
    flip_checkbox_on_press: bool,
    screen_changed: Arc<AtomicBool>,
    capture_calls: Arc<AtomicUsize>,
    action_calls: Arc<AtomicUsize>,
}

impl Phase6MockBridge {
    fn new(
        snapshot: UiSnapshot,
        flip_checkbox_on_press: bool,
        screen_changed: bool,
    ) -> Self {
        Self {
            snapshot: Arc::new(Mutex::new(snapshot)),
            flip_checkbox_on_press,
            screen_changed: Arc::new(AtomicBool::new(screen_changed)),
            capture_calls: Arc::new(AtomicUsize::new(0)),
            action_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl NativeBridge for Phase6MockBridge {
    fn check_permissions(&self) -> BoxFuture<'_, Result<PermissionStatus, BridgeError>> {
        Box::pin(async {
            Ok(PermissionStatus {
                accessibility_trusted: true,
                screen_recording_granted: true,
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

    fn get_snapshot(
        &self,
        _force_refresh: bool,
    ) -> BoxFuture<'_, Result<UiSnapshot, BridgeError>> {
        let snap = Arc::clone(&self.snapshot);
        Box::pin(async move { Ok(snap.lock().await.clone()) })
    }

    fn execute_native_action(
        &self,
        action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        let snap = Arc::clone(&self.snapshot);
        let flip = self.flip_checkbox_on_press;
        let calls = Arc::clone(&self.action_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            if flip && action.action == ActionType::PressElement {
                let mut guard = snap.lock().await;
                if let ActionTarget::ElementId { id } = &action.target {
                    if let Some(el) = guard.elements.iter_mut().find(|e| e.id == *id) {
                        el.is_checked = Some(true);
                        el.value = Some("1".into());
                    }
                }
            }
            Ok(Some("dispatched".into()))
        })
    }

    fn show_confirmation(
        &self,
        _title: String,
        _detail: String,
        _delay_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async { Ok(true) })
    }

    fn set_agent_status(&self, _status: String) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async { Ok(()) })
    }

    fn capture_ocr_with_image(
        &self,
        _include_image: bool,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        let calls = Arc::clone(&self.capture_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Err(BridgeError::Remote(
                "unexpected screenshot capture during Phase 6A contract evaluation".into(),
            ))
        })
    }

    fn screen_change_generation(&self) -> BoxFuture<'_, Result<Option<u64>, BridgeError>> {
        Box::pin(async { Ok(Some(1)) })
    }

    fn wait_for_screen_change_since(
        &self,
        _since_generation: u64,
        _timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        let changed = self.screen_changed.load(Ordering::SeqCst);
        Box::pin(async move { Ok(changed) })
    }

    fn wait_for_screen_change(
        &self,
        _timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        let changed = self.screen_changed.load(Ordering::SeqCst);
        Box::pin(async move { Ok(changed) })
    }
}

fn base_snapshot(elements: Vec<UiElement>) -> UiSnapshot {
    UiSnapshot {
        timestamp_ms: 100,
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 42,
        window_title: Some("Canvas".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 800.0,
        }),
        elements,
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    }
}

fn make_executor(bridge: Phase6MockBridge) -> AgentExecutor<Phase6MockBridge> {
    AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: Duration::ZERO,
            ..PolicyConfig::default()
        }),
        InterruptController::new(),
    )
}

#[tokio::test]
async fn opaque_canvas_click_returns_dispatch_success_without_false_failure() {
    let bridge = Phase6MockBridge::new(base_snapshot(vec![]), false, false);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let action = Action {
        id: "act_canvas_click".into(),
        action: ActionType::MouseClick,
        target: ActionTarget::Coordinates { x: 400.0, y: 400.0 },
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };

    let res = exec.execute(action).await;
    assert!(res.success, "dispatch succeeded; missing AX/pixel change must not be a false failure");
    assert!(!res.verified, "no post-action change was observed");
    assert!(res.error.is_none(), "no legacy error string should be emitted: {:?}", res.error);
    assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
    assert_eq!(action_calls.load(Ordering::SeqCst), 1, "must not auto-retry");
}

#[tokio::test]
async fn native_checkbox_is_checked_flip_confirms_with_zero_captures() {
    let checkbox = UiElement {
        id: "ax_cb_1".into(),
        role: "AXCheckBox".into(),
        subrole: None,
        title: Some("Enable grid".into()),
        label: Some("Enable grid".into()),
        value: Some("0".into()),
        identifier: None,
        bounds: Some(Rect {
            x: 20.0,
            y: 20.0,
            width: 120.0,
            height: 24.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: Some("toolbar".into()),
        is_checked: Some(false),
        is_selected: None,
    };

    let bridge = Phase6MockBridge::new(base_snapshot(vec![checkbox]), true, false);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let action = Action {
        id: "act_toggle_cb".into(),
        action: ActionType::PressElement,
        target: ActionTarget::ElementId {
            id: "ax_cb_1".into(),
        },
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };

    let res = exec.execute(action).await;
    assert!(res.success);
    assert!(res.verified, "semantic is_checked transition must confirm");
    assert!(res.error.is_none());
    assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
    assert_eq!(action_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn visual_screen_change_without_semantic_contract_notes_visual_effect() {
    let bridge = Phase6MockBridge::new(base_snapshot(vec![]), false, true);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let action = Action {
        id: "act_drag_canvas".into(),
        action: ActionType::MouseDrag,
        target: ActionTarget::Coordinates { x: 200.0, y: 200.0 },
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    };

    let res = exec.execute(action).await;
    assert!(res.success);
    assert!(res.verified);
    assert!(res.error.is_none());
    let obs = res.observed_value.unwrap_or_default();
    assert!(
        obs.contains("visual effect observed"),
        "expected terse visual-effect label, got: {obs}"
    );
    assert!(!obs.contains("EffectObserved"));
    assert!(!obs.contains("ActionVerificationStatus"));
    assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
}
