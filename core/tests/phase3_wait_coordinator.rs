//! Phase 3 tests for the unified wait coordinator, planning boundaries,
//! crop-scoped debounce, timeout reporting, and interruption handling.

use agent_core::action_verification::{WaitOutcome, WaitSpec};
use agent_core::bridge::{BoxFuture, BridgeError, NativeBridge, PermissionStatus};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::policy::{PolicyConfig, PolicyEngine};
use agent_core::schema::{AppEntry, MenuItemEntry, ScreenSettleStatus, UiSnapshot, VisionCapture};
use agent_core::script::{parse_script, run_script, ScriptStmt, ScriptStopReason};
use agent_core::wait_coordinator::{execute_wait, WaitDebounceConfig};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

struct WaitTestBridge {
    snapshot: UiSnapshot,
    capture_calls: Arc<AtomicUsize>,
    crop_rects: Arc<Mutex<Vec<Option<[f64; 4]>>>>,
    capture_pids: Arc<Mutex<Vec<Option<i32>>>>,
    snapshot_calls: Arc<AtomicUsize>,
    settle_calls: Arc<AtomicUsize>,
    wait_change_calls: Arc<AtomicUsize>,
    change_on_call: usize,
    frames: Arc<Mutex<Vec<String>>>,
    frame_idx: Arc<AtomicUsize>,
    always_timeout: Arc<AtomicBool>,
}

impl WaitTestBridge {
    fn new(change_on_call: usize, frames: Vec<&str>) -> Self {
        Self {
            snapshot: UiSnapshot {
                timestamp_ms: 0,
                app_name: "Demo".into(),
                bundle_id: "com.example.demo".into(),
                pid: 4242,
                window_title: Some("Window".into()),
                window_bounds: None,
                elements: vec![],
                from_notification: false,
                visible_windows: vec![],
                page_ready_state: None,
            },
            capture_calls: Arc::new(AtomicUsize::new(0)),
            crop_rects: Arc::new(Mutex::new(vec![])),
            capture_pids: Arc::new(Mutex::new(vec![])),
            snapshot_calls: Arc::new(AtomicUsize::new(0)),
            settle_calls: Arc::new(AtomicUsize::new(0)),
            wait_change_calls: Arc::new(AtomicUsize::new(0)),
            change_on_call,
            frames: Arc::new(Mutex::new(frames.into_iter().map(str::to_string).collect())),
            frame_idx: Arc::new(AtomicUsize::new(0)),
            always_timeout: Arc::new(AtomicBool::new(false)),
        }
    }

    fn capture_with_payload(payload: String) -> VisionCapture {
        VisionCapture {
            ocr_elements: vec![],
            image_base64: Some(payload),
            window_width: 100.0,
            window_height: 100.0,
            window_x: 0.0,
            window_y: 0.0,
            image_pixel_width: 100.0,
            image_pixel_height: 100.0,
        }
    }
}

impl NativeBridge for WaitTestBridge {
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
        let snap = self.snapshot.clone();
        let calls = Arc::clone(&self.snapshot_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(snap)
        })
    }

    fn execute_native_action(
        &self,
        _action: agent_core::schema::Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        Box::pin(async { Ok(None) })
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
        self.capture_ocr_scoped_timeout(true, None, "full_screen".into(), None, None, None, Duration::from_secs(2))
    }

    fn capture_ocr_for_pid_with_image_timeout(
        &self,
        include_image: bool,
        target_pid: Option<i32>,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_scoped_timeout(
            include_image,
            target_pid,
            "focused_app".into(),
            None,
            None,
            None,
            timeout,
        )
    }

    fn capture_ocr_scoped_timeout(
        &self,
        _include_image: bool,
        target_pid: Option<i32>,
        _capture_mode: String,
        _target_window_title: Option<String>,
        _target_window_bounds: Option<[f64; 4]>,
        crop_rect: Option<[f64; 4]>,
        _timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        let calls = Arc::clone(&self.capture_calls);
        let rects = Arc::clone(&self.crop_rects);
        let pids = Arc::clone(&self.capture_pids);
        let frames = Arc::clone(&self.frames);
        let idx = Arc::clone(&self.frame_idx);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            rects.lock().await.push(crop_rect);
            pids.lock().await.push(target_pid);
            let frames = frames.lock().await;
            let i = idx.fetch_add(1, Ordering::SeqCst);
            let payload = frames
                .get(i)
                .or_else(|| frames.last())
                .cloned()
                .unwrap_or_else(|| "frame_default".into());
            Ok(Self::capture_with_payload(payload))
        })
    }

    fn wait_for_screen_settle(
        &self,
        _quiet_ms: u64,
        _timeout_ms: u64,
    ) -> BoxFuture<'_, Result<ScreenSettleStatus, BridgeError>> {
        let calls = Arc::clone(&self.settle_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(ScreenSettleStatus {
                settled: true,
                last_diff: 0.0,
                quiet_for_ms: 250,
                elapsed_ms: 250,
            })
        })
    }

    fn screen_change_generation(&self) -> BoxFuture<'_, Result<Option<u64>, BridgeError>> {
        Box::pin(async { Ok(Some(7)) })
    }

    fn wait_for_screen_change_since(
        &self,
        _since_generation: u64,
        timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        self.wait_for_screen_change(timeout_ms)
    }

    fn wait_for_screen_change(&self, _timeout_ms: u64) -> BoxFuture<'_, Result<bool, BridgeError>> {
        let calls = Arc::clone(&self.wait_change_calls);
        let change_on = self.change_on_call;
        let always_timeout = Arc::clone(&self.always_timeout);
        Box::pin(async move {
            let n = calls.fetch_add(1, Ordering::SeqCst) + 1;
            if always_timeout.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(20)).await;
                return Ok(false);
            }
            Ok(n >= change_on)
        })
    }
}

fn sample_capture() -> VisionCapture {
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

#[test]
fn parses_canonical_wait_variants_and_diff_alias() {
    let cap = sample_capture();
    let s1 = parse_script("wait 0.2", &cap, &[]).unwrap();
    assert!(matches!(
        s1.lines[0].stmt,
        ScriptStmt::Wait(WaitSpec::Fixed { duration_ms: 200 })
    ));

    let s2 = parse_script("wait full_screen", &cap, &[]).unwrap();
    assert!(matches!(
        s2.lines[0].stmt,
        ScriptStmt::Wait(WaitSpec::FullScreen { timeout_ms: None })
    ));

    let s3 = parse_script("wait focused_app 15", &cap, &[]).unwrap();
    assert!(matches!(
        s3.lines[0].stmt,
        ScriptStmt::Wait(WaitSpec::FocusedApp {
            timeout_ms: Some(15_000)
        })
    ));

    let s4 = parse_script("wait region 10 20 200 300 12", &cap, &[]).unwrap();
    assert!(matches!(
        s4.lines[0].stmt,
        ScriptStmt::Wait(WaitSpec::RegionChange {
            timeout_ms: 12_000,
            ..
        })
    ));

    // Migration alias routes to the exact same WaitSpec variant.
    let s5 = parse_script("wait diff 10 20 200 300 12", &cap, &[]).unwrap();
    assert_eq!(s4.lines[0].stmt, s5.lines[0].stmt);

    // Invalid bounds rejected.
    assert!(parse_script("wait full_screen 0.2", &cap, &[]).is_err());
    assert!(parse_script("wait focused_app 121", &cap, &[]).is_err());
    assert!(parse_script("wait region 200 20 100 300", &cap, &[]).is_err());
}

#[tokio::test]
async fn fixed_wait_stops_script_at_boundary_with_zero_captures_or_ax_polls() {
    let bridge = WaitTestBridge::new(1, vec![]);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let snapshot_calls = Arc::clone(&bridge.snapshot_calls);
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig::default()),
        InterruptController::new(),
    );

    let script = parse_script("wait 0.1\nclick 100 100", &sample_capture(), &[]).unwrap();
    let outcome = run_script(&mut exec, &script).await;

    assert!(matches!(
        outcome.stop_reason,
        ScriptStopReason::WaitBoundary {
            spec: WaitSpec::Fixed { duration_ms: 100 },
            outcome: WaitOutcome::Completed { .. },
            settled: true,
        }
    ));
    assert_eq!(outcome.remaining_lines, vec!["click 100 100"]);
    assert_eq!(capture_calls.load(Ordering::SeqCst), 0);
    assert_eq!(snapshot_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn full_screen_and_focused_app_waits_settle_and_preserve_scope() {
    let bridge = WaitTestBridge::new(1, vec!["full_after"]);
    let capture_pids = Arc::clone(&bridge.capture_pids);
    let settle_calls = Arc::clone(&bridge.settle_calls);
    let interrupts = InterruptController::new();

    let full_res = execute_wait(
        &bridge,
        &interrupts,
        Some(4242),
        &WaitSpec::FullScreen {
            timeout_ms: Some(2_000),
        },
        WaitDebounceConfig::default(),
    )
    .await;
    assert!(matches!(
        full_res.outcome,
        WaitOutcome::ScreenChangedWakeup { .. }
    ));
    assert!(full_res.settled);
    assert_eq!(settle_calls.load(Ordering::SeqCst), 1);

    let app_res = execute_wait(
        &bridge,
        &interrupts,
        Some(4242),
        &WaitSpec::FocusedApp {
            timeout_ms: Some(2_000),
        },
        WaitDebounceConfig::default(),
    )
    .await;
    assert!(matches!(
        app_res.outcome,
        WaitOutcome::ScreenChangedWakeup { .. }
    ));
    assert!(app_res.settled);
    assert_eq!(settle_calls.load(Ordering::SeqCst), 2);
    assert_eq!(*capture_pids.lock().await, vec![None, Some(4242)]);
}

#[tokio::test]
async fn region_wait_uses_crop_only_and_debounces_until_stable() {
    // Baseline "a" -> wake "b" -> debounce sample "b" (stable 1) -> "b" (stable 2, done).
    let rect = [100.0, 150.0, 400.0, 450.0];
    let bridge = WaitTestBridge::new(1, vec!["a", "b", "b", "b"]);
    let crop_rects = Arc::clone(&bridge.crop_rects);
    let interrupts = InterruptController::new();

    let debounce = WaitDebounceConfig {
        settle_quiet_ms: 50,
        max_settle_ms: 500,
        poll_interval_ms: 10,
        stable_samples_required: 2,
    };
    let result = execute_wait(
        &bridge,
        &interrupts,
        Some(4242),
        &WaitSpec::RegionChange {
            rect,
            timeout_ms: 2_000,
        },
        debounce,
    )
    .await;

    assert!(matches!(
        result.outcome,
        WaitOutcome::ScreenChangedWakeup { .. }
    ));
    assert!(result.settled);
    assert_eq!(result.stable_samples, 2);
    // Every single capture during region wait + debounce stayed inside the crop rect.
    let rects = crop_rects.lock().await;
    assert_eq!(rects.len(), 4);
    assert!(rects.iter().all(|r| *r == Some(rect)));
}

#[tokio::test]
async fn region_wait_timeout_returns_structured_timeout_without_claiming_no_effect() {
    let rect = [50.0, 50.0, 200.0, 200.0];
    let bridge = WaitTestBridge::new(999, vec!["same"]);
    bridge.always_timeout.store(true, Ordering::SeqCst);
    let interrupts = InterruptController::new();

    let result = execute_wait(
        &bridge,
        &interrupts,
        Some(4242),
        &WaitSpec::RegionChange {
            rect,
            timeout_ms: 100,
        },
        WaitDebounceConfig::default(),
    )
    .await;

    assert!(matches!(result.outcome, WaitOutcome::TimedOut { .. }));
    let fb = result.format_feedback();
    assert!(fb.contains("timed out"));
    assert!(!fb.contains("nothing happened"));
}

#[test]
fn region_ocr_diff_reports_added_and_removed_tokens() {
    use agent_core::schema::OcrElement;
    use agent_core::wait_coordinator::region_ocr_diff;

    let before = VisionCapture {
        ocr_elements: vec![
            OcrElement {
                text: "Building".into(),
                x: 10.0,
                y: 10.0,
                width: 80.0,
                height: 20.0,
            },
            OcrElement {
                text: "Step 1".into(),
                x: 10.0,
                y: 40.0,
                width: 60.0,
                height: 20.0,
            },
        ],
        image_base64: Some("frame_a".into()),
        window_width: 100.0,
        window_height: 100.0,
        window_x: 0.0,
        window_y: 0.0,
        image_pixel_width: 100.0,
        image_pixel_height: 100.0,
    };
    let after = VisionCapture {
        ocr_elements: vec![
            OcrElement {
                text: "Complete".into(),
                x: 10.0,
                y: 10.0,
                width: 80.0,
                height: 20.0,
            },
            OcrElement {
                text: "Step 1".into(),
                x: 10.0,
                y: 40.0,
                width: 60.0,
                height: 20.0,
            },
        ],
        image_base64: Some("frame_b".into()),
        window_width: 100.0,
        window_height: 100.0,
        window_x: 0.0,
        window_y: 0.0,
        image_pixel_width: 100.0,
        image_pixel_height: 100.0,
    };

    let diff = region_ocr_diff(&before, &after);
    assert!(!diff.is_empty());
    assert_eq!(diff.added, vec!["Complete"]);
    assert_eq!(diff.removed, vec!["Building"]);
    let summary = diff.format_terse();
    assert!(summary.contains("+Complete"));
    assert!(summary.contains("-Building"));
}
