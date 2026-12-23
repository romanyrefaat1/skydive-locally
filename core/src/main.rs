use agent_core::bridge::{
    publish_agent_status, BoxFuture, BridgeError, NativeBridge, PermissionStatus, UdsNativeBridge,
};
use agent_core::executor::AgentExecutor;
use agent_core::interrupt::InterruptController;
use agent_core::llm::{LlmClient, OllamaClient, OpenAiCompatClient};
use agent_core::loop_runner::LoopConfig;
use agent_core::planner::Planner;
use agent_core::policy::{PolicyConfig, PolicyEngine};
use agent_core::router::{AnyEmbedder, Embedder, OllamaEmbedder, OpenAiEmbedder, SemanticRouter};
use agent_core::schema::{
    Action, ActionTarget, ActionType, AppEntry, ExpectedResult, MenuItemEntry, NativeEvent,
    Precondition, Rect, UiElement, UiSnapshot,
};
use agent_core::trace::TimingSpan;
use agent_core::session::{classify_pending_input, PendingInputIntent, TaskState};
use agent_core::voice::{
    execute_instruction, execute_text_instruction_with_state, resume_pending_interaction,
    run_voice_loop,
};
use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;

struct MockTextEditBridge {
    state: Arc<Mutex<(String, String)>>,
}

impl MockTextEditBridge {
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(("com.apple.Finder".to_string(), String::new()))),
        }
    }
}

impl NativeBridge for MockTextEditBridge {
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
        Box::pin(async {
            let (bundle, text) = self.state.lock().await.clone();
            let elements = if bundle == "com.apple.TextEdit" {
                vec![UiElement {
                    id: "textedit_doc_area".to_string(),
                    role: "AXTextArea".to_string(),
                    subrole: None,
                    title: Some("Document".to_string()),
                    label: None,
                    value: Some(text),
                    identifier: Some("TextEditBody".to_string()),
                    bounds: Some(Rect {
                        x: 100.0,
                        y: 120.0,
                        width: 600.0,
                        height: 400.0,
                    }),
                    enabled: true,
                    focused: true,
                    actions: vec!["AXConfirm".to_string()],
                    parent_context: None,
                    is_checked: None,
                    is_selected: None,
                }]
            } else {
                vec![]
            };
            Ok(UiSnapshot {
                timestamp_ms: 1,
                app_name: if bundle == "com.apple.TextEdit" {
                    "TextEdit".into()
                } else {
                    "Finder".into()
                },
                bundle_id: bundle,
                pid: 4242,
                window_title: Some("Untitled".to_string()),
                window_bounds: None,
                elements,
                from_notification: true,
                visible_windows: vec![],
                page_ready_state: None,
            })
        })
    }

    fn execute_native_action(
        &self,
        action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        Box::pin(async move {
            let mut st = self.state.lock().await;
            match action.action {
                ActionType::OpenApp => {
                    if let ActionTarget::App { bundle_id } = action.target {
                        st.0 = bundle_id;
                    }
                    Ok(None)
                }
                ActionType::TypeText => {
                    let text = action
                        .params
                        .get("text")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    st.1 = text.clone();
                    Ok(Some(text))
                }
                _ => Ok(None),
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
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let args: Vec<String> = std::env::args().collect();
    let use_mock = args.iter().any(|a| a == "--mock");
    let use_voice = args.iter().any(|a| a == "--voice");
    let use_interactive_text = args.iter().any(|a| a == "--interactive");
    let use_activity = args.iter().any(|a| a == "--activity");
    let voice_file = arg_value(&args, "--voice-file");
    let task = arg_value(&args, "--task");
    let provider = arg_value(&args, "--provider").unwrap_or_else(|| "omlx".to_string());
    let model = arg_value(&args, "--model").unwrap_or_else(|| {
        if provider == "omlx" {
            "qwen4".to_string()
        } else {
            "qwen3:8b".to_string()
        }
    });
    let trace_path = arg_value(&args, "--trace").map(PathBuf::from);
    let socket_path = std::env::var("MAC_AGENT_SOCKET")
        .unwrap_or_else(|_| "/tmp/mac-agent-native.sock".to_string());

    let interrupts = InterruptController::new();
    let policy = PolicyEngine::new(PolicyConfig::default());

    if use_mock {
        println!("[Phase 1] Running hardcoded TextEdit demo in --mock mode...");
        let bridge = MockTextEditBridge::new();
        let mut exec = AgentExecutor::new(bridge, policy, interrupts);
        run_phase1_demo(&mut exec, Some("textedit_doc_area".to_string())).await;
        return;
    }

    let (event_tx, event_rx) = tokio::sync::mpsc::channel(128);
    let bridge = {
        let _timing =
            TimingSpan::start(None, "startup.native_bridge_connect", serde_json::json!({}));
        UdsNativeBridge::connect(&socket_path, interrupts.clone(), Some(event_tx)).await
    }
    .expect("Failed to connect to Swift native daemon. Start MacAgentNative first or pass --mock.");
    let perms = {
        let _timing = TimingSpan::start(None, "startup.check_permissions", serde_json::json!({}));
        bridge.check_permissions().await
    }
    .expect("Failed to check macOS permissions");
    if !perms.accessibility_trusted {
        eprintln!("Accessibility permission not granted. Grant access in System Settings > Privacy & Security > Accessibility.");
        std::process::exit(1);
    }
    let mut exec = AgentExecutor::new(bridge, policy, interrupts);

    let omlx_base =
        std::env::var("OMLX_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".to_string());
    let ollama_base =
        std::env::var("OLLAMA_BASE_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".to_string());

    let normalizer_prewarm =
        tokio::task::spawn_blocking(agent_core::router::prewarm_command_normalizer);
    let router = build_semantic_router(&omlx_base, &ollama_base).await;
    let _ = normalizer_prewarm.await;
    let loop_cfg = LoopConfig {
        trace_path,
        ..Default::default()
    };

    if use_voice {
        if provider == "omlx" {
            let planner = Arc::new(Planner::new(OpenAiCompatClient::planner_from_env(
                &omlx_base, &model,
            )));
            run_voice_loop(&mut exec, planner, router.as_ref(), loop_cfg, event_rx).await;
        } else {
            let planner = Arc::new(Planner::new(OllamaClient::new(&ollama_base, &model)));
            run_voice_loop(&mut exec, planner, router.as_ref(), loop_cfg, event_rx).await;
        }
        return;
    }

    if let Some(wav_path) = voice_file {
        println!("[Phase 3] Transcribing audio file via Parakeet TDT 0.6B v3: {wav_path}");
        let transcription = {
            let _timing = TimingSpan::start(
                None,
                "voice.transcribe_audio_file",
                serde_json::json!({"model": "Parakeet TDT 0.6B v3"}),
            );
            exec.bridge().transcribe_audio(wav_path).await
        };
        match transcription {
            Ok(transcript) if !transcript.trim().is_empty() => {
                println!("[Phase 3] Transcript: {transcript}");
                if provider == "omlx" {
                    let planner =
                        Planner::new(OpenAiCompatClient::planner_from_env(&omlx_base, &model));
                    execute_instruction(
                        &transcript,
                        &mut exec,
                        &planner,
                        router.as_ref(),
                        loop_cfg,
                        None,
                        None,
                    )
                    .await;
                } else {
                    let planner = Planner::new(OllamaClient::new(&ollama_base, &model));
                    execute_instruction(
                        &transcript,
                        &mut exec,
                        &planner,
                        router.as_ref(),
                        loop_cfg,
                        None,
                        None,
                    )
                    .await;
                }
            }
            Ok(_) => println!("[Phase 3] Empty transcript; nothing to run."),
            Err(e) => eprintln!("[Phase 3] Transcription error: {e}"),
        }
        return;
    }

    if task.is_some() || use_interactive_text || use_activity {
        let keep_session_open = use_interactive_text || use_activity || io::stdin().is_terminal();
        let session_event_rx = Some(event_rx);
        if provider == "omlx" {
            let planner = Planner::new(OpenAiCompatClient::planner_from_env(&omlx_base, &model));
            run_text_session(
                &mut exec,
                &planner,
                router.as_ref(),
                loop_cfg,
                task,
                keep_session_open,
                session_event_rx,
                use_activity,
            )
            .await;
        } else {
            let planner = Planner::new(OllamaClient::new(&ollama_base, &model));
            run_text_session(
                &mut exec,
                &planner,
                router.as_ref(),
                loop_cfg,
                task,
                keep_session_open,
                session_event_rx,
                use_activity,
            )
            .await;
        }
    } else {
        println!("[Phase 1] Connected to Swift native daemon. Running hardcoded TextEdit demo...");
        run_phase1_demo(&mut exec, None).await;
    }
}

async fn build_semantic_router(
    omlx_base: &str,
    ollama_base: &str,
) -> Option<SemanticRouter<AnyEmbedder>> {
    let _timing = TimingSpan::start(None, "startup.semantic_router", serde_json::json!({}));
    let embed_provider = std::env::var("EMBED_PROVIDER").unwrap_or_else(|_| "omlx".to_string());
    let embed_model_env = std::env::var("EMBED_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty());

    if embed_provider != "ollama" {
        let candidate = match embed_model_env.clone() {
            Some(m) => Some(m),
            None => OpenAiEmbedder::discover_model(omlx_base).await,
        };
        if let Some(model_id) = candidate {
            match SemanticRouter::init(AnyEmbedder::OpenAi(OpenAiEmbedder::new(omlx_base, &model_id))).await {
                Ok(r) => {
                    println!("[FastPath] Initialized oMLX embedder: {model_id}");
                    return Some(r);
                }
                Err(e) => eprintln!("[FastPath] oMLX embedder '{model_id}' init failed: {e}; falling back to Ollama"),
            }
        }
    }

    let ollama_model = embed_model_env.unwrap_or_else(|| "qwen3-embedding:4b".to_string());
    match SemanticRouter::init(AnyEmbedder::Ollama(OllamaEmbedder::new(
        ollama_base,
        &ollama_model,
    )))
    .await
    {
        Ok(r) => {
            println!("[FastPath] Initialized Ollama embedder: {ollama_model}");
            Some(r)
        }
        Err(e) => {
            eprintln!("[FastPath] Embedder init error: {e}");
            None
        }
    }
}
async fn run_phase1_demo<B: NativeBridge>(
    exec: &mut AgentExecutor<B>,
    known_text_area_id: Option<String>,
) {
    let open_res = exec
        .execute(Action {
            id: "step_1_open_textedit".into(),
            action: ActionType::OpenApp,
            target: ActionTarget::App {
                bundle_id: "com.apple.TextEdit".into(),
            },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult {
                active_bundle_id: Some("com.apple.TextEdit".into()),
                ..Default::default()
            },
        })
        .await;
    println!("Step 1 (Open TextEdit): {:?}", open_res);
    if !open_res.verified {
        return;
    }

    tokio::time::sleep(std::time::Duration::from_millis(55)).await;
    let _ = exec.refresh_state(true).await;
    let target_id = known_text_area_id.or_else(|| {
        exec.cache()
            .find_first_by_role("AXTextArea")
            .map(|el| el.id.clone())
    });

    let Some(el_id) = target_id else {
        eprintln!(
            "Could not locate AXTextArea in TextEdit. Ensure a document window is open (Cmd+N)."
        );
        return;
    };

    let mut params = BTreeMap::new();
    params.insert(
        "text".into(),
        serde_json::Value::String("Phase 1 Accessibility-First Verification".into()),
    );
    let type_res = exec
        .execute(Action {
            id: "step_2_type_text".into(),
            action: ActionType::TypeText,
            target: ActionTarget::ElementId { id: el_id },
            params,
            preconditions: Precondition {
                required_bundle_id: Some("com.apple.TextEdit".into()),
                target_must_exist: Some(true),
                target_must_be_enabled: Some(true),
            },
            expected_result: ExpectedResult {
                field_contains: Some("Phase 1 Accessibility-First Verification".into()),
                ..Default::default()
            },
        })
        .await;
    println!("Step 2 (Type & Verify): {:?}", type_res);
}

/// Runs text tasks in one live process so the native daemon, UI cache, and recent
/// conversation context survive between user turns.
async fn run_text_session<B, C, E>(
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
    first_instruction: Option<String>,
    keep_open: bool,
    mut event_rx: Option<tokio::sync::mpsc::Receiver<NativeEvent>>,
    activity_mode: bool,
) where
    B: NativeBridge,
    C: LlmClient,
    E: Embedder,
{
    let mut task_state = TaskState::new();
    let mut next_instruction = first_instruction;
    let mut stdin_lines = {
        use tokio::io::AsyncBufReadExt;
        tokio::io::BufReader::new(tokio::io::stdin()).lines()
    };
    if activity_mode || keep_open {
        publish_agent_status(exec.bridge(), "ready", "Ready for a task").await;
    }

    loop {
        let instruction = match next_instruction.take() {
            Some(instruction) => instruction,
            None if keep_open || activity_mode => {
                if keep_open && !activity_mode {
                    print!("\nYou> ");
                    let _ = io::stdout().flush();
                }
                loop {
                    tokio::select! {
                        ev = async {
                            match event_rx.as_mut() {
                                Some(rx) => rx.recv().await,
                                None => std::future::pending().await,
                            }
                        } => {
                            match ev {
                                Some(NativeEvent::TaskSubmitted { text }) if !text.trim().is_empty() => {
                                    break text.trim().to_string();
                                }
                                Some(NativeEvent::VoiceFinal { text, .. }) if !text.trim().is_empty() => {
                                    println!("\n[Voice] {text}");
                                    break text.trim().to_string();
                                }
                                Some(_) => continue,
                                None if activity_mode => break String::new(),
                                None => continue,
                            }
                        }
                        line_res = stdin_lines.next_line(), if keep_open && !activity_mode => {
                            match line_res {
                                Ok(Some(raw)) => {
                                    let line = raw.trim().to_string();
                                    if line.eq_ignore_ascii_case("/exit") || line.eq_ignore_ascii_case("/quit") {
                                        println!("[TextSession] Exiting text session.");
                                        break String::new();
                                    }
                                    if line.is_empty() {
                                        print!("You> ");
                                        let _ = io::stdout().flush();
                                        continue;
                                    }
                                    break line;
                                }
                                Ok(None) => break String::new(),
                                Err(error) => {
                                    eprintln!("[TextSession] Could not read input: {error}");
                                    break String::new();
                                }
                            }
                        }
                    }
                }
            }
            None => break,
        };
        if instruction.trim().is_empty() {
            break;
        }

        println!("\n[TextSession] Task: {instruction}");
        if let Some(pending) = task_state.take_pending() {
            match classify_pending_input(&instruction, &pending) {
                PendingInputIntent::Cancel => {
                    println!("[TextSession] Paused task cancelled.");
                    if activity_mode {
                        publish_agent_status(exec.bridge(), "ready", "Paused task cancelled").await;
                    }
                    if !keep_open {
                        break;
                    }
                    continue;
                }
                PendingInputIntent::SideQuery => {
                    println!(
                        "[TextSession] Handling side request while keeping paused task: {}",
                        pending.prompt_text()
                    );
                    let _ = execute_text_instruction_with_state(
                        &instruction,
                        exec,
                        planner,
                        router,
                        loop_cfg.clone(),
                        &mut task_state,
                        event_rx.as_mut(),
                    )
                    .await;
                    if !task_state.has_pending() {
                        task_state.set_pending(Some(pending));
                        println!(
                            "[TextSession] Paused task is still waiting: {}",
                            task_state.pending().map(|p| p.prompt_text()).unwrap_or("")
                        );
                    }
                }
                PendingInputIntent::Resume => {
                    resume_pending_interaction(
                        pending,
                        &instruction,
                        exec,
                        planner,
                        router,
                        loop_cfg.clone(),
                        &mut task_state,
                        event_rx.as_mut(),
                    )
                    .await;
                }
            }
        } else {
            let _ = execute_text_instruction_with_state(
                &instruction,
                exec,
                planner,
                router,
                loop_cfg.clone(),
                &mut task_state,
                event_rx.as_mut(),
            )
            .await;
        }

        if activity_mode {
            if let Some(question) = task_state.pending_question() {
                publish_agent_status(exec.bridge(), "question", question).await;
            } else if let Some(condition) = task_state.pending_watch_condition() {
                publish_agent_status(
                    exec.bridge(),
                    "watching",
                    &format!("Waiting for: {condition}"),
                )
                .await;
            } else {
                publish_agent_status(exec.bridge(), "ready", "Ready for another task").await;
            }
        }

        if !keep_open {
            break;
        }
        println!("[TextSession] Ready for the next request. Type /exit to quit.");
    }
}
