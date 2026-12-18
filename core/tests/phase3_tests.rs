use agent_core::bridge::{BoxFuture, BridgeError, NativeBridge, PermissionStatus};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::llm::{LlmClient, LlmError, LlmRequest, LlmResponse};
use agent_core::planner::Planner;
use agent_core::policy::{PolicyConfig, PolicyEngine};
use agent_core::schema::{
    Action, AppEntry, IpcMessage, IpcRequest, MenuItemEntry, NativeEvent, UiSnapshot,
};
use agent_core::voice::SpeculativePlanner;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

struct CountingMockBridge {
    exec_calls: Arc<AtomicUsize>,
    capture_calls: Arc<AtomicUsize>,
}

impl CountingMockBridge {
    fn new() -> Self {
        Self {
            exec_calls: Arc::new(AtomicUsize::new(0)),
            capture_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl NativeBridge for CountingMockBridge {
    fn check_permissions(&self) -> BoxFuture<'_, Result<PermissionStatus, BridgeError>> {
        Box::pin(async {
            Ok(PermissionStatus {
                accessibility_trusted: true,
                screen_recording_granted: false,
                microphone_granted: true,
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
        Box::pin(async {
            Ok(UiSnapshot {
                timestamp_ms: 1,
                app_name: "Finder".into(),
                bundle_id: "com.apple.Finder".into(),
                pid: 100,
                window_title: Some("Desktop".into()),
                window_bounds: None,
                elements: vec![],
                from_notification: false,
                visible_windows: vec![],
                page_ready_state: None,
            })
        })
    }

    fn execute_native_action(
        &self,
        _action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        self.exec_calls.fetch_add(1, Ordering::SeqCst);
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
    ) -> BoxFuture<'_, Result<agent_core::schema::VisionCapture, BridgeError>> {
        self.capture_calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Err(BridgeError::Remote("mock capture failure".into())) })
    }
}

struct MockLlm {
    calls: Arc<AtomicUsize>,
}

impl LlmClient for MockLlm {
    fn model_name(&self) -> &str {
        "mock-qwen"
    }

    fn complete(
        &self,
        _req: LlmRequest,
    ) -> agent_core::llm::BoxFuture<'_, Result<LlmResponse, LlmError>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            Ok(LlmResponse {
                raw_text: r#"{"done":true,"summary":"speculative","actions":[{"id":"a1","action":"open_app","target":{"kind":"app","bundle_id":"com.apple.TextEdit"},"params":{},"preconditions":{},"expected_result":{"active_bundle_id":"com.apple.TextEdit"}}]}"#.to_string(),
                inference_ms: 1,
            })
        })
    }
}

#[test]
fn voice_events_deserialize_from_ndjson() {
    let partial = r#"{"type":"event","event":{"kind":"voice_partial","text":"open textedit","duration_ms":800}}"#;
    let msg: IpcMessage = serde_json::from_str(partial).unwrap();
    match msg {
        IpcMessage::Event {
            event: NativeEvent::VoicePartial { text, duration_ms },
        } => {
            assert_eq!(text, "open textedit");
            assert_eq!(duration_ms, 800);
        }
        other => panic!("Unexpected message: {other:?}"),
    }

    let final_ev = r#"{"type":"event","event":{"kind":"voice_final","text":"open textedit and type hello","duration_ms":1900}}"#;
    let msg2: IpcMessage = serde_json::from_str(final_ev).unwrap();
    match msg2 {
        IpcMessage::Event {
            event: NativeEvent::VoiceFinal { text, duration_ms },
        } => {
            assert_eq!(text, "open textedit and type hello");
            assert_eq!(duration_ms, 1900);
        }
        other => panic!("Unexpected message: {other:?}"),
    }
}

#[test]
fn cancel_capture_request_carries_original_request_id() {
    let request = IpcRequest::CancelCapture {
        id: "cancel_2".into(),
        request_id: "req_1".into(),
    };
    let value = serde_json::to_value(request).unwrap();
    assert_eq!(value["type"], "cancel_capture");
    assert_eq!(value["id"], "cancel_2");
    assert_eq!(value["request_id"], "req_1");
}

#[tokio::test]
async fn speculative_planning_never_executes_actions_on_partials() {
    let bridge = CountingMockBridge::new();
    let exec_calls = Arc::clone(&bridge.exec_calls);
    let capture_calls = Arc::clone(&bridge.capture_calls);
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig::default()),
        InterruptController::new(),
    );
    let llm_calls = Arc::new(AtomicUsize::new(0));
    let planner = Arc::new(Planner::new(MockLlm {
        calls: Arc::clone(&llm_calls),
    }));
    let mut spec = SpeculativePlanner::new();

    spec.on_partial("open", 500, &mut exec, Arc::clone(&planner), true)
        .await;
    spec.on_partial(
        "open textedit and type",
        1800,
        &mut exec,
        Arc::clone(&planner),
        true,
    )
    .await;
    spec.on_partial(
        "open textedit and type hello",
        2600,
        &mut exec,
        Arc::clone(&planner),
        true,
    )
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;

    // Crucial Phase 3 safety invariant: zero executions during partial speech.
    assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
    assert_eq!(llm_calls.load(Ordering::SeqCst), 1);
    assert_eq!(capture_calls.load(Ordering::SeqCst), 0);

    spec.on_partial(
        "open textedit and type hello",
        6100,
        &mut exec,
        Arc::clone(&planner),
        true,
    )
    .await;
    spec.on_partial(
        "open textedit and type hello",
        7000,
        &mut exec,
        Arc::clone(&planner),
        true,
    )
    .await;
    assert_eq!(
        capture_calls.load(Ordering::SeqCst),
        0,
        "do not prewarm a screenshot for a command that navigates before interacting"
    );

    // Matching final transcript reuses the precomputed speculative plan.
    let hit = spec
        .take_matching_or_cancel("Open TextEdit and type!")
        .await;
    assert!(hit.is_some());
    let plan = hit.unwrap();
    assert_eq!(plan.plan.actions.len(), 1);
    assert_eq!(exec_calls.load(Ordering::SeqCst), 0);

    spec.on_partial(
        "click the visible button",
        6100,
        &mut exec,
        planner.clone(),
        true,
    )
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    assert_eq!(llm_calls.load(Ordering::SeqCst), 2);
    assert_eq!(capture_calls.load(Ordering::SeqCst), 1);
    spec.on_partial("click the visible button", 7000, &mut exec, planner, true)
        .await;
    assert_eq!(capture_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn speculative_plan_is_discarded_when_final_transcript_changes() {
    let bridge = CountingMockBridge::new();
    let exec_calls = Arc::clone(&bridge.exec_calls);
    let mut exec = AgentExecutor::new(
        bridge,
        PolicyEngine::new(PolicyConfig::default()),
        InterruptController::new(),
    );
    let planner = Arc::new(Planner::new(MockLlm {
        calls: Arc::new(AtomicUsize::new(0)),
    }));
    let mut spec = SpeculativePlanner::new();

    spec.on_partial(
        "open textedit and type hello",
        2600,
        &mut exec,
        planner,
        true,
    )
    .await;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;

    let hit = spec
        .take_matching_or_cancel("send a message to Alice")
        .await;
    assert!(hit.is_none());
    assert_eq!(exec_calls.load(Ordering::SeqCst), 0);
}
