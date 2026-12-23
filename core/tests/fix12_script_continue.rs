//! Regression test for Fix 1: accepted-but-unverified actions (e.g. web AXCheckBox
//! that does not expose state flips to macOS AX) must continue without aborting or retrying.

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

struct UnflippingCheckboxBridge {
    snapshot: Arc<Mutex<UiSnapshot>>,
    action_calls: Arc<AtomicUsize>,
    capture_calls: Arc<AtomicUsize>,
}

impl UnflippingCheckboxBridge {
    fn new(snapshot: UiSnapshot) -> Self {
        Self {
            snapshot: Arc::new(Mutex::new(snapshot)),
            action_calls: Arc::new(AtomicUsize::new(0)),
            capture_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl NativeBridge for UnflippingCheckboxBridge {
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
            Err(BridgeError::Remote("unexpected capture".into()))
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
async fn script_continues_when_dispatch_accepted_but_ax_not_observed() {
    let checkbox = UiElement {
        id: "ax_rect_tool".into(),
        role: "AXCheckBox".into(),
        subrole: None,
        title: Some("Rectangle".into()),
        label: Some("Rectangle".into()),
        value: Some("0".into()),
        identifier: None,
        bounds: Some(Rect {
            x: 20.0,
            y: 20.0,
            width: 40.0,
            height: 40.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: Some("webpage".into()),
        is_checked: Some(false),
        is_selected: None,
    };
    let snap = UiSnapshot {
        timestamp_ms: 100,
        app_name: "Safari".into(),
        bundle_id: "com.apple.Safari".into(),
        pid: 42,
        window_title: Some("Canvas".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 800.0,
        }),
        elements: vec![checkbox],
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    };
    let bridge = UnflippingCheckboxBridge::new(snap);
    let action_calls = Arc::clone(&bridge.action_calls);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: Duration::ZERO,
            ..PolicyConfig::default()
        }),
        InterruptController::new(),
    );
    exec.refresh_state(true).await.unwrap();

    let script = parse_script("press ax_rect_tool\nclick 450 400", &empty_capture(), &[]).unwrap();
    let outcome = run_script(&mut exec, &script).await;

    assert_eq!(outcome.stop_reason, ScriptStopReason::Completed);
    assert_eq!(outcome.completed_steps.len(), 2);
    assert_eq!(action_calls.load(Ordering::SeqCst), 2, "must not retry or abort after step 1");
    assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
}
