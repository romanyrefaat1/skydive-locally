//! Phase 0 regression characterization fixtures for the verification/wait plan.
//!
//! Baseline recorded from back-to-working at 77381e1f4b6e45f09b435c381662eddd3e5d2d56:
//! - working tree clean and aligned with origin/back-to-working
//! - cargo build succeeds
//! - cargo test: 76 passed, 8 failed (four completion-validator expectations,
//!   three script parser expectations, and one grammar-string expectation)
//!
//! Several tests below intentionally characterize unsafe/ambiguous baseline behavior.
//! Later phases should replace those assertions with the desired contract, not preserve
//! the behavior being characterized.

use agent_core::bridge::{BoxFuture, BridgeError, NativeBridge, PermissionStatus};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::policy::{PolicyConfig, PolicyEngine};
use agent_core::schema::{
    Action, ActionTarget, ActionType, AppEntry, ExpectedResult, MenuItemEntry, Precondition,
    UiSnapshot, VisionCapture,
};
use agent_core::script::{parse_script, run_script, ScriptStopReason};
use agent_core::ui_tars::{
    build_action_grammar, build_action_tools, UiTarsActionConstraints,
};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

#[derive(Clone, Copy)]
enum ScreenChangeBehavior {
    NoGeneration,
    NoChange,
    Immediate,
    DelayedBeyondCurrentTimeout,
}

struct FixtureBridge {
    snapshot: Arc<Mutex<UiSnapshot>>,
    action_calls: Arc<AtomicUsize>,
    generation: Arc<AtomicU64>,
    wait_behavior: ScreenChangeBehavior,
    delayed_change_scheduled: Arc<AtomicBool>,
    captures: Arc<Mutex<VecDeque<VisionCapture>>>,
    capture_calls: Arc<AtomicUsize>,
}

impl FixtureBridge {
    fn new(
        wait_behavior: ScreenChangeBehavior,
        captures: Vec<VisionCapture>,
    ) -> Self {
        Self {
            snapshot: Arc::new(Mutex::new(UiSnapshot {
                timestamp_ms: 1,
                app_name: "TestApp".into(),
                bundle_id: "com.example.test".into(),
                pid: 123,
                window_title: Some("Test Window".into()),
                window_bounds: None,
                elements: vec![],
                from_notification: false,
                visible_windows: vec![],
                page_ready_state: None,
            })),
            action_calls: Arc::new(AtomicUsize::new(0)),
            generation: Arc::new(AtomicU64::new(1)),
            wait_behavior,
            delayed_change_scheduled: Arc::new(AtomicBool::new(false)),
            captures: Arc::new(Mutex::new(captures.into())),
            capture_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl NativeBridge for FixtureBridge {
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
        Box::pin(async { Ok(self.snapshot.lock().await.clone()) })
    }

    fn execute_native_action(
        &self,
        _action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        let calls = Arc::clone(&self.action_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(None)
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
        let captures = Arc::clone(&self.captures);
        let calls = Arc::clone(&self.capture_calls);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            captures
                .lock()
                .await
                .pop_front()
                .ok_or_else(|| BridgeError::Remote("fixture capture queue is empty".into()))
        })
    }

    fn screen_change_generation(
        &self,
    ) -> BoxFuture<'_, Result<Option<u64>, BridgeError>> {
        let behavior = self.wait_behavior;
        let generation = Arc::clone(&self.generation);
        Box::pin(async move {
            if matches!(behavior, ScreenChangeBehavior::NoGeneration) {
                Ok(None)
            } else {
                Ok(Some(generation.load(Ordering::SeqCst)))
            }
        })
    }

    fn wait_for_screen_change_since(
        &self,
        since_generation: u64,
        timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        let behavior = self.wait_behavior;
        let generation = Arc::clone(&self.generation);
        let scheduled = Arc::clone(&self.delayed_change_scheduled);
        Box::pin(async move {
            match behavior {
                ScreenChangeBehavior::NoGeneration | ScreenChangeBehavior::NoChange => Ok(false),
                ScreenChangeBehavior::Immediate => Ok(true),
                ScreenChangeBehavior::DelayedBeyondCurrentTimeout => {
                    if !scheduled.swap(true, Ordering::SeqCst) {
                        let delayed_generation = Arc::clone(&generation);
                        tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_millis(350)).await;
                            delayed_generation.store(since_generation + 1, Ordering::SeqCst);
                        });
                    }
                    tokio::time::sleep(Duration::from_millis(timeout_ms)).await;
                    Ok(generation.load(Ordering::SeqCst) > since_generation)
                }
            }
        })
    }

    fn wait_for_screen_change(
        &self,
        _timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async { Ok(true) })
    }
}

fn make_executor(
    bridge: FixtureBridge,
) -> AgentExecutor<FixtureBridge> {
    AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig {
            min_action_interval: Duration::ZERO,
            ..PolicyConfig::default()
        }),
        InterruptController::new(),
    )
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

fn image_capture(image_base64: &str) -> VisionCapture {
    VisionCapture {
        image_base64: Some(image_base64.into()),
        image_pixel_width: 32.0,
        image_pixel_height: 32.0,
        window_width: 32.0,
        window_height: 32.0,
        window_x: 0.0,
        window_y: 0.0,
        ocr_elements: vec![],
    }
}

fn click_action() -> Action {
    Action {
        id: "fixture-click".into(),
        action: ActionType::MouseClick,
        target: ActionTarget::Coordinates { x: 500.0, y: 500.0 },
        params: BTreeMap::new(),
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    }
}

#[tokio::test]
async fn baseline_pointer_action_rejects_a_canvas_update_that_arrives_after_300ms() {
    let bridge = FixtureBridge::new(
        ScreenChangeBehavior::DelayedBeyondCurrentTimeout,
        vec![],
    );
    let generation = Arc::clone(&bridge.generation);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let result = exec.execute(click_action()).await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    assert_eq!(action_calls.load(Ordering::SeqCst), 1);
    assert_eq!(generation.load(Ordering::SeqCst), 2, "the UI change did arrive");
    assert!(
        !result.verified,
        "baseline verifier misses a delayed change outside its 300ms window: {result:?}"
    );
}

#[tokio::test]
async fn baseline_canvas_click_treats_any_screen_change_as_verified_without_ax_diff() {
    let bridge = FixtureBridge::new(ScreenChangeBehavior::Immediate, vec![]);
    let snapshot = Arc::clone(&bridge.snapshot);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let result = exec.execute(click_action()).await;

    assert_eq!(action_calls.load(Ordering::SeqCst), 1);
    assert!(snapshot.lock().await.elements.is_empty(), "fixture models a canvas with no AX items");
    assert!(
        result.verified,
        "baseline treats an unrelated/generic screen-change signal as sufficient proof: {result:?}"
    );
}

#[tokio::test]
async fn baseline_noop_shortcut_is_reported_verified_without_observed_effect() {
    let bridge = FixtureBridge::new(ScreenChangeBehavior::NoGeneration, vec![]);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let result = exec
        .execute(Action {
            id: "fixture-noop-shortcut".into(),
            action: ActionType::PressShortcut,
            target: ActionTarget::Shortcut {
                keys: vec!["command+x".into()],
            },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult::default(),
        })
        .await;

    assert_eq!(action_calls.load(Ordering::SeqCst), 1);
    assert!(
        result.verified,
        "baseline reports native dispatch as verified even though the mock UI did not change: {result:?}"
    );
}

#[tokio::test]
async fn failed_pointer_postcondition_does_not_execute_the_next_script_action() {
    let bridge = FixtureBridge::new(ScreenChangeBehavior::NoChange, vec![]);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let script = parse_script(
        "click 500 500\nclick 600 600",
        &empty_capture(),
        &[],
    )
    .unwrap();
    let outcome = run_script(&mut exec, &script).await;

    assert_eq!(action_calls.load(Ordering::SeqCst), 1);
    assert!(matches!(outcome.stop_reason, ScriptStopReason::ActionFailed { .. }));
    assert_eq!(outcome.remaining_lines, vec!["click 600 600".to_string()]);
}

#[tokio::test]
async fn baseline_wait_diff_returns_on_the_first_changed_animation_frame() {
    // Tiny embedded JPEG fixtures: black baseline, white intermediate frame, gray final frame.
    // The current wait-diff loop stops after the first changed frame and never samples the final.
    const BLACK: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAgACADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD+f+gAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgD/2Q==";
    const WHITE: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAgACADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD9/KACgAoAKACgAoAKACgAoAKACgAoAKACgAoAKAP/2Q==";
    const GRAY: &str = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAgQDAgICAgUEBAMEBgUGBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/2wBDAQICAgICAgUDAwUKBwYHCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgr/wAARCAAgACADAREAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/9oADAMBAAIRAxEAPwAoAKACgAoAKACgAoAKACgAoAKACgAoAKACgAoA/9k==";

    let bridge = FixtureBridge::new(
        ScreenChangeBehavior::NoGeneration,
        vec![
            image_capture(BLACK),
            image_capture(WHITE),
            image_capture(GRAY),
        ],
    );
    let captures_left = Arc::clone(&bridge.captures);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let mut exec = make_executor(bridge);
    let script = parse_script(
        "wait diff 0 0 1000 1000 1",
        &empty_capture(),
        &[],
    )
    .unwrap();

    let outcome = run_script(&mut exec, &script).await;

    assert_eq!(outcome.stop_reason, ScriptStopReason::Completed);
    assert_eq!(capture_calls.load(Ordering::SeqCst), 2);
    assert_eq!(captures_left.lock().await.len(), 1, "the final frame was never inspected");
}

#[tokio::test]
async fn baseline_fixed_wait_continues_with_later_script_actions_but_watch_stops() {
    let bridge = FixtureBridge::new(ScreenChangeBehavior::NoGeneration, vec![]);
    let action_calls = Arc::clone(&bridge.action_calls);
    let mut exec = make_executor(bridge);
    exec.refresh_state(true).await.unwrap();

    let fixed_wait = parse_script(
        "wait 0.01\nclick 500 500",
        &empty_capture(),
        &[],
    )
    .unwrap();
    let outcome = run_script(&mut exec, &fixed_wait).await;
    assert_eq!(outcome.stop_reason, ScriptStopReason::Completed);
    assert_eq!(action_calls.load(Ordering::SeqCst), 1);

    let watch = parse_script(
        "watch \"the screen changes\"\nclick 600 600",
        &empty_capture(),
        &[],
    )
    .unwrap();
    let watch_outcome = run_script(&mut exec, &watch).await;
    assert!(matches!(watch_outcome.stop_reason, ScriptStopReason::Watch { .. }));
    assert_eq!(watch_outcome.remaining_lines, vec!["click 600 600"]);
    assert_eq!(action_calls.load(Ordering::SeqCst), 1, "watch must not run the following action");
}

#[test]
fn local_grammar_and_hosted_tools_share_dynamic_target_constraints() {
    let constraints = UiTarsActionConstraints {
        ax_ids: vec!["ax_compose".into(), "ax_submit".into()],
        text_input_ids: vec!["dom_editor".into()],
        target_numbers: vec![1, 3],
    };
    let grammar = build_action_grammar(&constraints);
    let tools = build_action_tools(&constraints);
    let tools = tools.as_array().expect("hosted tools are an array");

    assert!(grammar.contains(r#"ax_id ::= "ax_compose" | "ax_submit""#));
    assert!(grammar.contains(r#"text_input_id ::= "dom_editor""#));
    assert!(grammar.contains(r#"target_number ::= "1" | "3""#));

    let tool = |name: &str| {
        tools
            .iter()
            .find(|item| item["function"]["name"] == name)
            .unwrap_or_else(|| panic!("missing hosted tool {name}"))
    };
    let string_enum = |name: &str, property: &str| {
        tool(name)["function"]["parameters"]["properties"][property]["enum"]
            .as_array()
            .expect("string enum")
            .iter()
            .map(|value| value.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    };

    assert_eq!(string_enum("press", "element_id"), constraints.ax_ids);
    assert_eq!(
        string_enum("type", "place"),
        vec!["focused".to_string(), "dom_editor".to_string()]
    );

    let target_numbers = tool("click_target")["function"]["parameters"]["properties"]
        ["target_number"]["enum"]
        .as_array()
        .expect("target number enum")
        .iter()
        .map(|value| value.as_u64().unwrap() as usize)
        .collect::<Vec<_>>();
    assert_eq!(target_numbers, constraints.target_numbers);
}
