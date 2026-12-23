//! Phase 2 regression test proving that wiring `verification_resolver` into
//! `script.rs` adds zero extra `capture_ocr` calls and never retries actions
//! when individual verification contracts are unavailable.

use agent_core::bridge::{BoxFuture, BridgeError, NativeBridge, PermissionStatus};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::policy::{PolicyConfig, PolicyEngine};
use agent_core::schema::{
    Action, ActionType, AppEntry, MenuItemEntry, Rect, UiElement, UiSnapshot, VisionCapture,
};
use agent_core::script::{parse_script, run_script, ScriptStopReason};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

struct CountingBridge {
    snapshot: Arc<Mutex<UiSnapshot>>,
    capture_calls: Arc<AtomicUsize>,
    action_calls: Arc<AtomicUsize>,
    snapshot_calls: Arc<AtomicUsize>,
}

impl CountingBridge {
    fn new(snapshot: UiSnapshot) -> Self {
        Self {
            snapshot: Arc::new(Mutex::new(snapshot)),
            capture_calls: Arc::new(AtomicUsize::new(0)),
            action_calls: Arc::new(AtomicUsize::new(0)),
            snapshot_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl NativeBridge for CountingBridge {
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
        let calls = Arc::clone(&self.snapshot_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(snap.lock().await.clone())
        })
    }

    fn execute_native_action(
        &self,
        action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        let calls = Arc::clone(&self.action_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            if action.action == ActionType::PressElement {
                Ok(Some("pressed".into()))
            } else {
                Ok(None)
            }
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
                "unexpected screenshot capture during zero-capture Phase 2 test".into(),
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
        Box::pin(async { Ok(false) })
    }

    fn wait_for_screen_change(
        &self,
        _timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async { Ok(false) })
    }
}

fn empty_capture() -> VisionCapture {
    VisionCapture {
        ocr_elements: vec![],
        image_base64: None,
        window_width: 1000.0,
        window_height: 800.0,
        window_x: 0.0,
        window_y: 0.0,
        image_pixel_width: 1000.0,
        image_pixel_height: 800.0,
    }
}

#[tokio::test]
async fn script_with_unavailable_contracts_adds_zero_captures_and_no_retries() {
    let btn = UiElement {
        id: "ax_tool".into(),
        role: "AXButton".into(),
        subrole: None,
        title: Some("Tool".into()),
        label: Some("Tool".into()),
        value: None,
        identifier: None,
        bounds: Some(Rect {
            x: 10.0,
            y: 10.0,
            width: 40.0,
            height: 40.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: Some("toolbar".into()),
        is_checked: None,
        is_selected: None,
    };
    let snap = UiSnapshot {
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
        elements: vec![btn],
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    };
    let bridge = CountingBridge::new(snap);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let action_calls = Arc::clone(&bridge.action_calls);

    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: Duration::ZERO,
            ..PolicyConfig::default()
        }),
        InterruptController::new(),
    );
    exec.refresh_state(true).await.unwrap();

    let script = parse_script("press ax_tool\ndrag 150 300 300 400", &empty_capture(), &[]).unwrap();
    let outcome = run_script(&mut exec, &script).await;

    assert_eq!(outcome.stop_reason, ScriptStopReason::Completed);
    assert_eq!(outcome.completed_steps.len(), 2);
    assert_eq!(
        capture_calls.load(Ordering::SeqCst),
        0,
        "Phase 2 must not capture screenshots for unavailable contracts"
    );
    assert_eq!(
        action_calls.load(Ordering::SeqCst),
        2,
        "Unavailable contracts must not trigger automatic retries"
    );
    for step in &outcome.completed_steps {
        assert!(!step.contains("ActionVerificationStatus"));
        assert!(!step.contains("DispatchStatus"));
        assert!(!step.contains("Unavailable"));
    }
}
