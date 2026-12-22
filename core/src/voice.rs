use crate::bridge::{publish_agent_status, NativeBridge};
use crate::executor::AgentExecutor;
use crate::llm::{AsrCorrector, CommandSplitter, CommandStepStrategy, LlmClient};
use crate::loop_runner::{LoopConfig, TaskProgress};
use crate::macro_cache::MacroCache;
use crate::planner::{
    count_interactive_elements, navigation_precedes_interaction, needs_visual_vlm, PlanOutput,
    Planner, StatePayload,
};
use crate::router::{
    cached_list_apps, extract_safari_search_query, match_installed_app,
    normalize_asr_command_with_screen, try_ax_dom_click_route, try_deterministic_route, Embedder,
    SemanticRouter,
};
use crate::schema::{
    Action, ActionTarget, ActionType, ExpectedResult, NativeEvent, Precondition, VisibleWindow,
    VisionCapture,
};
use crate::state::StateCache;
use crate::trace::{TimingScope, TimingSpan};
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinHandle;

static IN_VOICE_LOOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct VoiceLoopGuard;
impl Drop for VoiceLoopGuard {
    fn drop(&mut self) {
        IN_VOICE_LOOP.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

async fn prompt_text_clarification<B: NativeBridge>(bridge: &B, question: &str) -> Option<String> {
    println!("\n[Agent Question] {question}");
    let answer = match bridge.request_user_input(question.to_string()).await {
        Ok(Some(answer)) => answer,
        Ok(None) => return None,
        Err(error) => {
            eprintln!("[Agent Question] Could not request text input: {error}");
            return None;
        }
    };
    let trimmed = answer.trim().to_string();
    if trimmed.is_empty() || is_voice_stop_phrase(&trimmed) {
        None
    } else {
        Some(trimmed)
    }
}

/// Resumes a paused `PendingInteraction` (`Clarification` or `Watch`) using the
/// shared `TaskState`, preserving executed action history, session facts, and any
/// remaining split steps across `--voice`, `--interactive`, and `--activity`.
pub async fn resume_pending_interaction<B: NativeBridge, C: LlmClient, E: Embedder>(
    pending: crate::session::PendingInteraction,
    answer: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
    task_state: &mut crate::session::TaskState,
    mut user_event_rx: Option<&mut mpsc::Receiver<NativeEvent>>,
) {
    let resumed_instruction = crate::session::TaskState::to_resumed_instruction(&pending, answer);
    let current_goal = match &pending {
        crate::session::PendingInteraction::Clarification { paused_step, .. } => {
            paused_step.clone()
        }
        crate::session::PendingInteraction::Watch { original_goal, .. } => original_goal.clone(),
    };
    println!("[Session] Resuming paused task: {resumed_instruction}");
    exec.interrupts().reset_all();
    let mut resume_cfg = loop_cfg.clone();
    resume_cfg.session_history = task_state.format_session_history();
    resume_cfg.initial_action_history = task_state.executed_action_history.clone();
    resume_cfg.initial_session_memories = task_state.session_memories.clone();
    resume_cfg.task_progress = Some(TaskProgress {
        original_goal: pending.original_goal().to_string(),
        completed_goals: pending.completed_goals().to_vec(),
        current_goal: current_goal.clone(),
        remaining_goals: pending.remaining_steps().to_vec(),
    });
    let outcome = crate::loop_runner::run_task_loop_with_ocr_router_and_state(
        exec,
        planner,
        &resumed_instruction,
        resume_cfg,
        None,
        router,
        Some(&mut *task_state),
        user_event_rx.as_mut().map(|rx| &mut **rx),
    )
    .await;
    if !outcome.completed {
        if let Some(q) = outcome
            .summary
            .strip_prefix("Clarification needed:")
            .map(str::trim)
        {
            println!("\n[Agent Question] {q}");
            return;
        }
        if let Some(cond) = task_state.pending_watch_condition() {
            println!("[Session] Still watching: {cond}");
            return;
        }
        println!(
            "[Session] Outcome: completed={} steps={} replans={} summary={}",
            outcome.completed, outcome.steps_taken, outcome.replans, outcome.summary
        );
        return;
    }
    println!(
        "[Session] Resumed step completed (steps={} summary={})",
        outcome.steps_taken, outcome.summary
    );
    let mut completed_goals = pending.completed_goals().to_vec();
    completed_goals.push(current_goal);
    let remaining_steps = pending.remaining_steps().to_vec();
    for (idx, rem) in remaining_steps.iter().enumerate() {
        let mut rem_cfg = loop_cfg.clone();
        rem_cfg.session_history = task_state.format_session_history();
        rem_cfg.initial_action_history = task_state.executed_action_history.clone();
        rem_cfg.initial_session_memories = task_state.session_memories.clone();
        rem_cfg.task_progress = Some(TaskProgress {
            original_goal: pending.original_goal().to_string(),
            completed_goals: completed_goals.clone(),
            current_goal: rem.clone(),
            remaining_goals: remaining_steps[idx + 1..].to_vec(),
        });
        execute_instruction_inner(
            rem,
            exec,
            planner,
            router,
            rem_cfg,
            None,
            None,
            IN_VOICE_LOOP.load(std::sync::atomic::Ordering::Relaxed),
            None,
            Some(&mut *task_state),
            user_event_rx.as_mut().map(|rx| &mut **rx),
        )
        .await;
        if task_state.has_pending() {
            return;
        }
        completed_goals.push(rem.clone());
    }
}

const SPECULATIVE_SCREENSHOT_AFTER_MS: u64 = 1_200;
const MAX_VOICE_HISTORY_TURNS: usize = 8;
const MAX_VOICE_HISTORY_CHARS: usize = 6_000;

fn push_voice_history(history: &mut std::collections::VecDeque<String>, utterance: &str) {
    let clean = utterance.trim();
    if clean.is_empty() {
        return;
    }
    history.push_back(clean.chars().take(1_500).collect());
    while history.len() > MAX_VOICE_HISTORY_TURNS {
        history.pop_front();
    }
    while history.len() > 1
        && history.iter().map(String::len).sum::<usize>() > MAX_VOICE_HISTORY_CHARS
    {
        history.pop_front();
    }
}

fn voice_history_prompt(history: &std::collections::VecDeque<String>) -> Option<String> {
    if history.is_empty() {
        return None;
    }
    Some(
        history
            .iter()
            .enumerate()
            .map(|(i, turn)| format!("Turn {}: {}", i + 1, turn))
            .collect::<Vec<_>>()
            .join("\\n"),
    )
}

const SPECULATIVE_DRAFT_SETTLE_MS: u64 = 2_500;

#[derive(Debug, Clone)]
struct SpeculativeDraft {
    normalized_text: String,
    plan_out: PlanOutput,
}

/// Runs speculative planning on partial voice transcripts to warm the LLM KV cache
/// and pre-compute candidate plans without ever executing any UI action.
pub struct SpeculativePlanner {
    last_partial: String,
    speculation_started: bool,
    prewarm_attempted: bool,
    in_flight: Option<JoinHandle<()>>,
    draft: Arc<Mutex<Option<SpeculativeDraft>>>,
    cached_ocr: Arc<Mutex<Option<(String, VisionCapture)>>>,
}

impl SpeculativePlanner {
    pub fn new() -> Self {
        Self {
            last_partial: String::new(),
            speculation_started: false,
            prewarm_attempted: false,
            in_flight: None,
            draft: Arc::new(Mutex::new(None)),
            cached_ocr: Arc::new(Mutex::new(None)),
        }
    }

    fn window_key(bundle_id: &str, window_title: Option<&str>) -> String {
        format!("{}|{}", bundle_id, window_title.unwrap_or(""))
    }

    pub async fn take_cached_ocr(
        &self,
        bundle_id: &str,
        window_title: Option<&str>,
    ) -> Option<VisionCapture> {
        let key = Self::window_key(bundle_id, window_title);
        let mut guard = self.cached_ocr.lock().await;
        if let Some((k, _)) = guard.as_ref() {
            if *k == key {
                return guard.take().map(|(_, cap)| cap);
            }
        }
        None
    }

    pub fn normalize(text: &str) -> String {
        text.split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphanumeric())
                    .to_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Returns true when a finalized ASR transcript is a short noise/hesitation filler
/// (e.g. "yeah maybe", "um okay", "hold on") that should not trigger FastPath or the LLM.
pub fn is_filler_utterance(text: &str) -> bool {
    let norm = SpeculativePlanner::normalize(text);
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.len() < 2 {
        return true;
    }
    let filler_phrases = [
        "yeah maybe",
        "yes maybe",
        "um okay",
        "uh okay",
        "oh okay",
        "uh huh",
        "mm hmm",
        "hold on",
        "one second",
        "just a second",
        "wait a second",
        "let me see",
        "i think",
        "you know",
        "all right",
        "alright then",
        "thank you",
        "thanks a lot",
        "excuse me",
        "never mind",
        "i guess",
        "not really",
    ];
    if filler_phrases.contains(&norm.as_str()) {
        return true;
    }
    let filler_tokens = [
        "um", "uh", "umm", "uhh", "hmm", "hm", "erm", "ah", "oh", "yeah", "yea", "yep", "nope",
        "maybe", "okay", "ok", "well", "so", "like", "right", "actually",
    ];
    words.len() <= 3 && words.iter().all(|w| filler_tokens.contains(w))
}

impl SpeculativePlanner {
    /// Zero-GPU local pre-warm during partial speech: refreshes clean AX state
    /// and dynamically pre-captures Vision OCR when AX is weak or speech is long.
    pub async fn prewarm_local<B: NativeBridge>(
        &mut self,
        partial_text: &str,
        duration_ms: u64,
        exec: &mut AgentExecutor<B>,
    ) {
        let norm = Self::normalize(partial_text);
        let word_count = norm.split_whitespace().count();
        if duration_ms < 1500 || word_count < 3 || norm == self.last_partial {
            return;
        }
        self.last_partial = norm;

        let _ = exec.refresh_state(false).await;
        let Some(snap) = exec.cache().current().cloned() else {
            return;
        };

        let win_key = Self::window_key(&snap.bundle_id, snap.window_title.as_deref());
        let needs_ocr =
            duration_ms >= SPECULATIVE_SCREENSHOT_AFTER_MS && count_interactive_elements(&snap) < 5;
        if needs_ocr {
            let has_cached = {
                let guard = self.cached_ocr.lock().await;
                guard.as_ref().map(|(k, _)| *k == win_key).unwrap_or(false)
            };
            if !has_cached {
                let capture_result = {
                    let mut timing = TimingSpan::start(
                        None,
                        "voice.prewarm_ocr_capture",
                        serde_json::json!({"include_image": true}),
                    );
                    let result = exec
                        .bridge()
                        .capture_ocr_with_image_timeout(true, std::time::Duration::from_millis(800))
                        .await;
                    timing.finish(capture_result_phase(&result));
                    result
                };
                match capture_result {
                    Ok(cap) => *self.cached_ocr.lock().await = Some((win_key, cap)),
                    Err(error) => eprintln!("[Voice] OCR prewarm failed: {error}"),
                }
            }
        }
    }

    /// Triggers a read-only speculative `planner.plan(...)` call for a partial transcript.
    /// Guarantees zero side-effect execution: `AgentExecutor::execute` is never called here.
    pub async fn on_partial<B: NativeBridge, C: LlmClient + 'static>(
        &mut self,
        partial_text: &str,
        duration_ms: u64,
        exec: &mut AgentExecutor<B>,
        planner: Arc<Planner<C>>,
        run_llm_speculation: bool,
    ) {
        let norm = Self::normalize(partial_text);
        let word_count = norm.split_whitespace().count();
        if duration_ms < 900 || word_count < 2 {
            return;
        }
        let is_new_partial = norm != self.last_partial;
        let in_flight_done = self
            .in_flight
            .as_ref()
            .map(|h| h.is_finished())
            .unwrap_or(true);
        let should_start_plan =
            run_llm_speculation && is_new_partial && (!self.speculation_started || in_flight_done);
        let target_needs_visual = exec
            .cache()
            .current()
            .map(|snapshot| needs_visual_vlm(partial_text, snapshot, None))
            .unwrap_or(true);
        let should_prewarm = !self.prewarm_attempted
            && duration_ms >= SPECULATIVE_SCREENSHOT_AFTER_MS
            && target_needs_visual
            && !navigation_precedes_interaction(partial_text);
        if !should_start_plan && !should_prewarm {
            return;
        }
        if is_new_partial {
            self.last_partial = norm.clone();
        }

        // Snapshot refresh and planning are read-only; partial transcripts never execute actions.
        if let Err(error) = exec.refresh_state(false).await {
            eprintln!("[Voice] Speculative snapshot refresh failed: {error}");
            return;
        }
        let Some(snap) = exec.cache().current().cloned() else {
            return;
        };

        let win_key = Self::window_key(&snap.bundle_id, snap.window_title.as_deref());
        let ocr_opt = {
            let existing = {
                let guard = self.cached_ocr.lock().await;
                guard
                    .as_ref()
                    .and_then(|(k, v)| if *k == win_key { Some(v.clone()) } else { None })
            };
            existing
        };

        if should_start_plan {
            self.speculation_started = true;
            let mut cache_clone = StateCache::new();
            cache_clone.update(snap.clone());
            let draft_slot = Arc::clone(&self.draft);
            let partial_owned = partial_text.to_string();
            let normalized_text = norm;
            let ocr_for_plan = ocr_opt.clone();

            let handle = tokio::spawn(async move {
                if let Ok(plan_out) = planner
                    .plan_with_ocr(
                        &partial_owned,
                        StatePayload::Full(&snap),
                        &cache_clone,
                        ocr_for_plan.as_ref(),
                        None,
                    )
                    .await
                {
                    *draft_slot.lock().await = Some(SpeculativeDraft {
                        normalized_text,
                        plan_out,
                    });
                }
            });
            self.in_flight = Some(handle);
        }

        if should_prewarm {
            self.prewarm_attempted = true;
            if ocr_opt.is_none() {
                let capture_result = {
                    let mut timing = TimingSpan::start(
                        None,
                        "voice.prewarm_ocr_capture",
                        serde_json::json!({
                            "include_image": true,
                            "utterance_attempt": true,
                            "speech_duration_ms": duration_ms,
                        }),
                    );
                    let result = exec
                        .bridge()
                        .capture_ocr_with_image_timeout(true, std::time::Duration::from_millis(800))
                        .await;
                    timing.finish(capture_result_phase(&result));
                    result
                };
                match capture_result {
                    Ok(cap) => *self.cached_ocr.lock().await = Some((win_key, cap)),
                    Err(error) => eprintln!("[Voice] OCR prewarm failed: {error}"),
                }
            }
        }
    }

    /// Briefly lets an exact-match speculative draft finish, then returns it if available.
    pub async fn take_matching_or_cancel(&mut self, final_text: &str) -> Option<PlanOutput> {
        let norm = Self::normalize(final_text);
        if let Some(mut handle) = self.in_flight.take() {
            if self.last_partial == norm {
                match tokio::time::timeout(
                    std::time::Duration::from_millis(SPECULATIVE_DRAFT_SETTLE_MS),
                    &mut handle,
                )
                .await
                {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        eprintln!("[Voice] Speculative planner task failed: {error}");
                    }
                    Err(_) => {
                        handle.abort();
                        println!(
                            "[Voice] Matching speculative draft was not ready within {}ms; canceled it.",
                            SPECULATIVE_DRAFT_SETTLE_MS
                        );
                    }
                }
            } else {
                handle.abort();
            }
        }
        self.last_partial.clear();
        self.speculation_started = false;
        self.prewarm_attempted = false;
        let Some(guard) = self.draft.lock().await.take() else {
            println!(
                "[Voice] No completed speculative draft was available for the final transcript."
            );
            return None;
        };
        let extra_words = norm
            .strip_prefix(&guard.normalized_text)
            .map(|rest| rest.split_whitespace().count())
            .unwrap_or(usize::MAX);
        if guard.normalized_text == norm
            || (extra_words <= 2 && !guard.plan_out.plan.actions.is_empty())
        {
            println!("[Voice] Final transcript matched speculative draft.");
            Some(guard.plan_out)
        } else {
            println!("[Voice] Speculative draft transcript did not match the final transcript.");
            None
        }
    }

    /// Pops a completed speculative draft's first safe navigation action (`OpenApp` / `OpenUrl`)
    /// so the agent can start switching/opening while the user is still speaking.
    pub async fn take_ready_safe_nav_action(&mut self) -> Option<(String, crate::schema::Action)> {
        let mut guard = self.draft.lock().await;
        let draft = guard.as_ref()?;
        let first = draft.plan_out.plan.actions.first()?;
        if !matches!(first.action, ActionType::OpenApp | ActionType::OpenUrl) {
            return None;
        }
        let action = first.clone();
        let text = draft.normalized_text.clone();
        *guard = None;
        self.speculation_started = false;
        Some((text, action))
    }
}

impl Default for SpeculativePlanner {
    fn default() -> Self {
        Self::new()
    }
}

pub async fn execute_text_instruction<B: NativeBridge, C: LlmClient, E: Embedder>(
    instruction: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
) -> Option<String> {
    let mut observed: Option<String> = None;
    execute_instruction_inner(
        instruction,
        exec,
        planner,
        router,
        loop_cfg,
        None,
        None,
        false,
        Some(&mut observed),
        None,
        None,
    )
    .await;
    observed
}

/// Runs a text/activity instruction with a shared `TaskState` and optional live
/// event receiver so `Clarification` and `Watch` interactions pause and resume
/// with full execution context across turns.
pub async fn execute_text_instruction_with_state<B: NativeBridge, C: LlmClient, E: Embedder>(
    instruction: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    mut loop_cfg: LoopConfig,
    task_state: &mut crate::session::TaskState,
    user_event_rx: Option<&mut mpsc::Receiver<NativeEvent>>,
) -> Option<String> {
    let mut observed: Option<String> = None;
    loop_cfg.session_history = task_state.format_session_history();
    loop_cfg.initial_action_history = task_state.executed_action_history.clone();
    loop_cfg.initial_session_memories = task_state.session_memories.clone();
    execute_instruction_inner(
        instruction,
        exec,
        planner,
        router,
        loop_cfg,
        None,
        None,
        false,
        Some(&mut observed),
        Some(task_state),
        user_event_rx,
    )
    .await;
    observed
}

pub async fn execute_instruction<B: NativeBridge, C: LlmClient, E: Embedder>(
    instruction: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
    speculative_hit: Option<PlanOutput>,
    prewarmed_ocr: Option<VisionCapture>,
) {
    execute_instruction_inner(
        instruction,
        exec,
        planner,
        router,
        loop_cfg,
        speculative_hit,
        prewarmed_ocr,
        true,
        None,
        None,
        None,
    )
    .await;
}

/// Runs a voice instruction wired to the shared `TaskState`.
pub async fn execute_instruction_with_state<B: NativeBridge, C: LlmClient, E: Embedder>(
    instruction: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    mut loop_cfg: LoopConfig,
    speculative_hit: Option<PlanOutput>,
    prewarmed_ocr: Option<VisionCapture>,
    task_state: &mut crate::session::TaskState,
) {
    loop_cfg.session_history = task_state.format_session_history();
    loop_cfg.initial_action_history = task_state.executed_action_history.clone();
    loop_cfg.initial_session_memories = task_state.session_memories.clone();
    execute_instruction_inner(
        instruction,
        exec,
        planner,
        router,
        loop_cfg,
        speculative_hit,
        prewarmed_ocr,
        true,
        None,
        Some(task_state),
        None,
    )
    .await;
}

fn explicit_app_reference(instruction: &str, app_name: &str) -> bool {
    let lower = instruction.to_lowercase();
    let app_l = app_name.trim().to_lowercase();
    if app_l.is_empty() {
        return false;
    }
    for prefix in [
        "open ",
        "launch ",
        "start ",
        "switch to ",
        "in ",
        "on ",
        "use ",
        "using ",
        "into ",
    ] {
        let pat = format!("{prefix}{app_l}");
        if let Some(pos) = lower.find(&pat) {
            let after = &lower[pos + pat.len()..];
            let boundary_ok = after
                .chars()
                .next()
                .map(|c| !c.is_alphanumeric())
                .unwrap_or(true);
            if boundary_ok {
                return true;
            }
        }
    }
    false
}

async fn execute_instruction_inner<B: NativeBridge, C: LlmClient, E: Embedder>(
    instruction: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
    mut speculative_hit: Option<PlanOutput>,
    mut prewarmed_ocr: Option<VisionCapture>,
    is_voice: bool,
    mut last_observation: Option<&mut Option<String>>,
    mut task_state: Option<&mut crate::session::TaskState>,
    mut user_event_rx: Option<&mut mpsc::Receiver<NativeEvent>>,
) {
    publish_agent_status(
        exec.bridge(),
        "working",
        &format!("Working on: {}", instruction.trim()),
    )
    .await;
    let task_timing = TimingScope::new(
        "voice_instruction",
        serde_json::json!({"source": if is_voice { "voice_or_audio" } else { "text_task" }}),
    );
    let task_id = task_timing.task_id();
    let normalized_instr = if is_voice {
        let screen_words: Vec<String> = exec
            .cache()
            .current()
            .map(|s| {
                let mut w = Vec::new();
                if let Some(wt) = s.window_title.as_deref() {
                    w.push(wt.to_string());
                }
                for el in s.elements.iter().take(20) {
                    if let Some(t) = el.title.as_deref() {
                        w.push(t.to_string());
                    }
                    if let Some(l) = el.label.as_deref() {
                        w.push(l.to_string());
                    }
                }
                w
            })
            .unwrap_or_default();
        let _timing = TimingSpan::start(
            Some(task_id),
            "voice.command_normalization",
            serde_json::json!({"screen_terms": screen_words.len()}),
        );
        normalize_asr_command_with_screen(instruction, &screen_words)
    } else {
        instruction.trim().to_string()
    };
    exec.policy_mut().reset_task();
    let mut instruction_owned = normalized_instr.clone();
    let instruction = instruction_owned.as_str();
    // 1. Run zero-snapshot deterministic fast-path first (handles any OpenApp, OpenUrl,
    //    Shortcut, or Scroll in <5ms without forcing an AX tree refresh).
    let use_fastpath = std::env::var("ENABLE_FASTPATH")
        .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false);
    let initial_route = if !use_fastpath {
        None
    } else {
        let _timing = TimingSpan::start(
            Some(task_id),
            "routing.deterministic",
            serde_json::json!({"stage": "before_app_focus"}),
        );
        try_deterministic_route(instruction, exec.bridge()).await
    };
    if let Some(route) = initial_route {
        if !matches!(route.intent, crate::router::FastIntent::WriteFocused) {
            println!(
                "[FastPath] Deterministic {:?} (confidence={:.2}) -> {:?}",
                route.intent, route.confidence, route.action.action
            );
            exec.interrupts().reset_all();
            let res = exec.execute(route.action).await;
            println!("[FastPath] Result: {:?}", res);
            return;
        }
    }

    // 2. Target-app awareness: if the user explicitly references an app (e.g. "in Notion, write ..."),
    //    activate it before running field-write fast-path or planning.
    let mut focused_target_app = false;
    if let Ok(apps) = cached_list_apps(exec.bridge()).await {
        if let Some(target_app) = match_installed_app(instruction, &apps)
            .filter(|app| explicit_app_reference(instruction, &app.name))
        {
            focused_target_app = true;
            let current_bundle = exec
                .refresh_state(false)
                .await
                .ok()
                .map(|s| s.bundle_id.clone())
                .unwrap_or_default();
            if current_bundle != target_app.bundle_id {
                println!(
                    "[Voice] Focusing target app '{}' ({}) before acting...",
                    target_app.name, target_app.bundle_id
                );
                exec.interrupts().reset_all();
                let focus_result = exec
                    .execute(Action {
                        id: "voice_focus_target_app".into(),
                        action: ActionType::OpenApp,
                        target: ActionTarget::App {
                            bundle_id: target_app.bundle_id.clone(),
                        },
                        params: std::collections::BTreeMap::new(),
                        preconditions: Precondition::default(),
                        expected_result: ExpectedResult {
                            active_bundle_id: Some(target_app.bundle_id.clone()),
                            ..Default::default()
                        },
                    })
                    .await;
                if !focus_result.success || !focus_result.verified {
                    eprintln!(
                        "[Voice] Failed to focus target app '{}' before planning: {:?}",
                        target_app.name, focus_result
                    );
                    return;
                }
                tokio::time::sleep(std::time::Duration::from_millis(250)).await;
                speculative_hit = None;
                if prewarmed_ocr.take().is_some() {
                    println!("[Voice] Discarded prewarmed screenshot after switching target apps");
                }
            }
        }
    }
    let _ = exec.refresh_state(true).await;
    let _ = focused_target_app;
    let refreshed_route = if !use_fastpath {
        None
    } else {
        let _timing = TimingSpan::start(
            Some(task_id),
            "routing.deterministic",
            serde_json::json!({"stage": "after_app_focus"}),
        );
        try_deterministic_route(instruction, exec.bridge()).await
    };
    if let Some(route) = refreshed_route {
        println!(
            "[FastPath] Deterministic {:?} (confidence={:.2}) -> {:?}",
            route.intent, route.confidence, route.action.action
        );
        exec.interrupts().reset_all();
        let res = exec.execute(route.action).await;
        println!("[FastPath] Result: {:?}", res);
        return;
    }

    if use_fastpath {
        if let Some(first_clause) = first_clause_before_conjunction(instruction) {
            if let Some(nav_route) = try_deterministic_route(first_clause, exec.bridge()).await {
                if matches!(
                    nav_route.action.action,
                    ActionType::OpenApp | ActionType::OpenUrl | ActionType::OpenFolder
                ) {
                    let already_there = match &nav_route.action.target {
                        ActionTarget::App { bundle_id } => exec
                            .cache()
                            .current()
                            .is_some_and(|s| s.bundle_id.eq_ignore_ascii_case(bundle_id)),
                        _ if nav_route.action.action == ActionType::OpenUrl => exec
                            .cache()
                            .current()
                            .is_some_and(|s| snapshot_matches_action_url(s, &nav_route.action)),
                        _ => false,
                    };
                    if !already_there {
                        println!(
                            "[FastPath] Leading Nav {:?} -> {:?}",
                            nav_route.intent, nav_route.action.action
                        );
                        exec.interrupts().reset_all();
                        let nav_res = exec.execute(nav_route.action).await;
                        println!("[FastPath] Leading Nav Result: {:?}", nav_res);
                        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                        let _ = exec.refresh_state(true).await;
                    }
                }
            }
        }
    }

    if use_fastpath {
        if let Some(snap) = exec.cache().current().cloned() {
            if let Some(route) = try_ax_dom_click_route(instruction, &snap) {
                println!(
                    "[FastPath] AX/DOM Click (confidence={:.2}) -> {:?}",
                    route.confidence, route.action.action
                );
                exec.interrupts().reset_all();
                let res = exec.execute(route.action).await;
                println!("[FastPath] Result: {:?}", res);
                return;
            }
            // Compound "<nav> and <click...>" where nav already landed on target app/site:
            let tail = latest_partial_clause(instruction);
            if tail != instruction {
                // Brief wait if Safari is still finishing initial load after EarlyNav
                let mut active_snap = snap;
                for _ in 0..8 {
                    if let Some(route) = try_ax_dom_click_route(tail, &active_snap) {
                        println!(
                            "[FastPath] Tail AX/DOM Click (confidence={:.2}) -> {:?}",
                            route.confidence, route.action.action
                        );
                        exec.interrupts().reset_all();
                        let res = exec.execute(route.action).await;
                        println!("[FastPath] Result: {:?}", res);
                        return;
                    }
                    if !active_snap
                        .bundle_id
                        .eq_ignore_ascii_case("com.apple.Safari")
                    {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                    if let Ok(fresh) = exec.refresh_state(true).await {
                        active_snap = fresh.clone();
                    } else {
                        break;
                    }
                }
            }
        }
    }

    if use_fastpath && !focused_target_app {
        if let Some(search_query) = extract_safari_search_query(instruction) {
            let encoded: String = search_query
                .split_whitespace()
                .collect::<Vec<_>>()
                .join("+");
            let search_url = format!("https://www.google.com/search?q={encoded}");
            println!(
                "[FastPath] Unknown target {:?} -> searching in Safari ({})",
                search_query, search_url
            );
            let mut params = std::collections::BTreeMap::new();
            params.insert("url".into(), serde_json::json!(search_url));
            exec.interrupts().reset_all();
            let nav_res = exec
                .execute(Action {
                    id: "fast_safari_search".into(),
                    action: ActionType::OpenUrl,
                    target: ActionTarget::App {
                        bundle_id: "com.apple.Safari".into(),
                    },
                    params,
                    preconditions: Precondition::default(),
                    expected_result: ExpectedResult::default(),
                })
                .await;
            if nav_res.success && nav_res.verified {
                for _ in 0..7 {
                    tokio::time::sleep(std::time::Duration::from_millis(350)).await;
                    if let Ok(snap) = exec.refresh_state(true).await {
                        if let Some(first_res) = snap
                            .elements
                            .iter()
                            .find(|e| e.role == "DOM:search_result" && e.bounds.is_some())
                        {
                            if let Some(b) = first_res.bounds {
                                let (cx, cy) = b.center();
                                println!(
                                    "[FastPath] Clicking first search result {:?} at ({:.0}, {:.0})",
                                    first_res.label.as_deref().unwrap_or(""),
                                    cx,
                                    cy
                                );
                                let _ = exec
                                    .execute(Action {
                                        id: "fast_click_first_result".into(),
                                        action: ActionType::MouseClick,
                                        target: ActionTarget::Coordinates { x: cx, y: cy },
                                        params: std::collections::BTreeMap::new(),
                                        preconditions: Precondition::default(),
                                        expected_result: ExpectedResult::default(),
                                    })
                                    .await;
                                return;
                            }
                        }
                        let loaded = snap
                            .window_title
                            .as_deref()
                            .map(|t| {
                                !t.trim().is_empty() && !t.trim().eq_ignore_ascii_case("untitled")
                            })
                            .unwrap_or(false);
                        if loaded {
                            break;
                        }
                    }
                }
                let fallback_instr = format!("Click the first search result for {search_query}");
                let outcome = crate::loop_runner::run_task_loop_with_ocr_and_router(
                    exec,
                    planner,
                    &fallback_instr,
                    loop_cfg,
                    None,
                    router,
                )
                .await;
                println!(
                    "[Voice] Search-first outcome: completed={} steps={} summary={}",
                    outcome.completed, outcome.steps_taken, outcome.summary
                );
                return;
            }
        }
    }

    if let Some(router) = router {
        let semantic_route = if !use_fastpath {
            None
        } else {
            let _timing = TimingSpan::start(
                Some(task_id),
                "routing.semantic_fast_path",
                serde_json::json!({}),
            );
            router.try_route(instruction, exec.bridge()).await
        };
        if let Some(route) = semantic_route {
            println!(
                "[FastPath] Matched {:?} (confidence={:.2}) -> {:?}",
                route.intent, route.confidence, route.action.action
            );
            exec.interrupts().reset_all();
            let res = exec.execute(route.action).await;
            println!("[FastPath] Result: {:?}", res);
            return;
        }

        // Optional ultra-fast tiny-LLM ASR cleanup when FastPath misses in voice mode.
        let base_url = std::env::var("OMLX_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into());
        if is_voice {
            if let Some(corrector) = AsrCorrector::discover_omlx(&base_url).await {
                let (active_app, screen_labels) = exec
                    .cache()
                    .current()
                    .map(|s| {
                        let mut labels: Vec<String> = Vec::new();
                        if let Some(w) = s.window_title.as_deref().filter(|v| !v.is_empty()) {
                            labels.push(w.to_string());
                        }
                        for el in &s.elements {
                            for cand in [el.title.as_deref(), el.label.as_deref()] {
                                if let Some(txt) = cand.filter(|v| !v.is_empty() && v.len() <= 40) {
                                    if !labels.iter().any(|x| x == txt) {
                                        labels.push(txt.to_string());
                                        if labels.len() >= 15 {
                                            break;
                                        }
                                    }
                                }
                            }
                            if labels.len() >= 15 {
                                break;
                            }
                        }
                        (s.app_name.clone(), labels)
                    })
                    .unwrap_or_default();
                if let Some(fixed) = corrector
                    .correct(instruction, &active_app, &screen_labels)
                    .await
                {
                    if fixed.to_lowercase() != instruction.to_lowercase() {
                        println!(
                            "[ASR-Fix ({})] {:?} -> {:?}",
                            corrector.model_name(),
                            instruction,
                            fixed
                        );
                        instruction_owned = fixed;
                        if use_fastpath {
                            if let Some(route) = router
                                .try_route(instruction_owned.as_str(), exec.bridge())
                                .await
                            {
                                println!(
                                    "[FastPath] Matched {:?} (confidence={:.2}) -> {:?}",
                                    route.intent, route.confidence, route.action.action
                                );
                                exec.interrupts().reset_all();
                                let res = exec.execute(route.action).await;
                                println!("[FastPath] Result: {:?}", res);
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    let instruction = instruction_owned.as_str();

    if let Some(plan_out) = speculative_hit {
        if !plan_out.plan.actions.is_empty() {
            println!(
                "[Voice] Speculative plan hit ({} actions pre-computed, inference={}ms)",
                plan_out.plan.actions.len(),
                plan_out.inference_ms
            );
            exec.interrupts().resume_from_pause();
            let mut all_ok = true;
            for action in plan_out.plan.actions {
                let res = exec.execute(action).await;
                if !res.success || !res.verified {
                    all_ok = false;
                    break;
                }
            }
            if all_ok && plan_out.plan.done {
                println!(
                    "[Voice] Completed via speculative plan: {}",
                    plan_out.plan.summary
                );
                return;
            }
            if all_ok {
                println!(
                    "[Voice] Executed speculative step ({}); continuing task loop.",
                    plan_out.plan.summary
                );
            }
            prewarmed_ocr = None;
        } else {
            println!(
                "[Voice] Speculative plan was not reusable (done={}, actions={}, summary={:?}); continuing with final-command planning.",
                plan_out.plan.done,
                plan_out.plan.actions.len(),
                plan_out.plan.summary
            );
        }
    }

    // Command splitting is opt-in; default off to avoid unrelated inferred steps.
    let command_splitting_enabled = std::env::var("ENABLE_COMMAND_SPLITTING")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false);
    if likely_multi_step_command(instruction) && command_splitting_enabled {
        let base_url = std::env::var("OMLX_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into());
        if let Some(splitter) = CommandSplitter::discover_omlx(&base_url).await {
            if let Some(steps) = splitter.split_plan(instruction).await {
                println!(
                    "[Splitter ({})] Split into {} steps: {:?}",
                    splitter.model_name(),
                    steps.len(),
                    steps
                        .iter()
                        .map(|step| (&step.strategy, &step.instruction))
                        .collect::<Vec<_>>()
                );
                exec.interrupts().reset_all();
                let inherited_progress = loop_cfg.task_progress.as_ref();
                let root_task_goal = inherited_progress
                    .map(|progress| progress.original_goal.clone())
                    .unwrap_or_else(|| instruction.to_string());
                let inherited_remaining_goals = inherited_progress
                    .map(|progress| progress.remaining_goals.clone())
                    .unwrap_or_default();
                let mut prewarm_usable = true;
                let mut completed_step_goals = inherited_progress
                    .map(|progress| progress.completed_goals.clone())
                    .unwrap_or_default();
                for (idx, step) in steps.iter().enumerate() {
                    if let Err(reason) = exec.interrupts().check() {
                        println!(
                            "[Splitter] Stopped before step {}/{}: {reason}",
                            idx + 1,
                            steps.len()
                        );
                        return;
                    }
                    let step_instruction = step.instruction.as_str();
                    let route = if step.strategy == CommandStepStrategy::Visual || !use_fastpath {
                        None
                    } else if let Some(route) =
                        try_deterministic_route(step_instruction, exec.bridge()).await
                    {
                        Some(route)
                    } else if let Some(router) = router {
                        router.try_route(step_instruction, exec.bridge()).await
                    } else {
                        None
                    };
                    if let Some(route) = route {
                        let already_on_target_url = idx == 0
                            && route.action.action == ActionType::OpenUrl
                            && route
                                .action
                                .params
                                .get("url")
                                .and_then(|v| v.as_str())
                                .and_then(|url| {
                                    let host = url
                                        .trim_start_matches("https://")
                                        .trim_start_matches("http://")
                                        .trim_start_matches("www.")
                                        .split('/')
                                        .next()
                                        .unwrap_or("");
                                    let stem = host.split('.').next().unwrap_or("");
                                    if stem.len() < 3 {
                                        return None;
                                    }
                                    exec.cache().current().map(|snap| {
                                        let bundle_ok = match &route.action.target {
                                            ActionTarget::App { bundle_id } => {
                                                snap.bundle_id == *bundle_id
                                            }
                                            _ => true,
                                        };
                                        let title_ok = snap
                                            .window_title
                                            .as_deref()
                                            .map(|t| {
                                                t.to_lowercase().contains(&stem.to_lowercase())
                                            })
                                            .unwrap_or(false);
                                        bundle_ok && title_ok
                                    })
                                })
                                .unwrap_or(false);
                        if already_on_target_url {
                            println!(
                                "[Splitter Step {}/{}] Target URL already active; skipping redundant OpenUrl.",
                                idx + 1,
                                steps.len()
                            );
                            completed_step_goals.push(step_instruction.to_string());
                            continue;
                        }
                        println!(
                            "[Splitter Step {}/{}] Function {:?} -> {:?}",
                            idx + 1,
                            steps.len(),
                            route.intent,
                            route.action.action
                        );
                        let opened_target = matches!(
                            route.action.action,
                            ActionType::OpenApp | ActionType::OpenUrl
                        );
                        exec.interrupts().reset_all();
                        let res = exec.execute(route.action).await;
                        if !res.success || !res.verified {
                            eprintln!(
                                "[Splitter] Function step failed verification: {:?}",
                                res.error
                            );
                            return;
                        }
                        prewarm_usable = false;
                        prewarmed_ocr = None;
                        completed_step_goals.push(step_instruction.to_string());
                        if opened_target && idx + 1 < steps.len() {
                            for _ in 0..8 {
                                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                                let _ = exec.refresh_state(true).await;
                                let still_loading = exec
                                    .cache()
                                    .current()
                                    .map(|s| {
                                        s.elements.iter().any(|e| {
                                            e.title.as_deref() == Some("Stop loading this page")
                                                || e.label.as_deref()
                                                    == Some("Stop loading this page")
                                        })
                                    })
                                    .unwrap_or(false);
                                if !still_loading {
                                    break;
                                }
                            }
                        } else {
                            tokio::time::sleep(std::time::Duration::from_millis(220)).await;
                        }
                    } else {
                        let _ = exec.refresh_state(true).await;
                        if let Some(snap) = exec.cache().current().cloned() {
                            let matched_route =
                                if step.strategy == CommandStepStrategy::Visual || !use_fastpath {
                                    None
                                } else if let Some(ax_route) =
                                    try_ax_dom_click_route(step_instruction, &snap)
                                {
                                    Some(("AX/DOM Click", ax_route))
                                } else if let Some(r) = router {
                                    r.match_ax_element_for_step(step_instruction, &snap.elements)
                                        .await
                                        .map(|emb_route| ("Embedding 0.6B AX/DOM", emb_route))
                                } else {
                                    None
                                };
                            if let Some((tag, ax_route)) = matched_route {
                                println!(
                                    "[Splitter Step {}/{}] {} (conf={:.2}) -> {:?}",
                                    idx + 1,
                                    steps.len(),
                                    tag,
                                    ax_route.confidence,
                                    ax_route.action.action
                                );
                                exec.interrupts().reset_all();
                                let res = exec.execute(ax_route.action).await;
                                if !res.success || !res.verified {
                                    eprintln!("[Splitter] {} failed: {:?}", tag, res.error);
                                    return;
                                }
                                prewarm_usable = false;
                                prewarmed_ocr = None;
                                completed_step_goals.push(step_instruction.to_string());
                                continue;
                            }
                        }
                        println!(
                            "[Splitter Step {}/{}] {:?} -> planner",
                            idx + 1,
                            steps.len(),
                            step.strategy
                        );
                        let mut step_cfg = loop_cfg.clone();
                        step_cfg.force_visual = step.strategy == CommandStepStrategy::Visual;
                        let mut remaining_goals: Vec<String> = steps[idx + 1..]
                            .iter()
                            .map(|remaining| remaining.instruction.clone())
                            .collect();
                        remaining_goals.extend(inherited_remaining_goals.iter().cloned());
                        step_cfg.task_progress = Some(TaskProgress {
                            original_goal: root_task_goal.clone(),
                            completed_goals: completed_step_goals.clone(),
                            current_goal: step_instruction.to_string(),
                            remaining_goals,
                        });
                        let mut current_step = step_instruction.to_string();
                        let mut step_capture = if prewarm_usable {
                            prewarmed_ocr.take()
                        } else {
                            None
                        };
                        loop {
                            if let Some(progress) = step_cfg.task_progress.as_mut() {
                                progress.current_goal = current_step.clone();
                            }
                            let outcome =
                                crate::loop_runner::run_task_loop_with_ocr_router_and_state(
                                    exec,
                                    planner,
                                    &current_step,
                                    step_cfg.clone(),
                                    step_capture.take(),
                                    router,
                                    task_state.as_mut().map(|s| &mut **s),
                                    user_event_rx.as_mut().map(|rx| &mut **rx),
                                )
                                .await;
                            if !outcome.completed {
                                if let Some(q) = outcome
                                    .summary
                                    .strip_prefix("Clarification needed:")
                                    .map(str::trim)
                                {
                                    let prev_bundle = exec
                                        .cache()
                                        .current()
                                        .map(|c| c.bundle_id.clone())
                                        .filter(|b| !b.is_empty());
                                    if let Some(state) = task_state.as_mut() {
                                        let mut remaining: Vec<String> = steps[idx + 1..]
                                            .iter()
                                            .map(|s| s.instruction.clone())
                                            .collect();
                                        remaining.extend(inherited_remaining_goals.iter().cloned());
                                        state.set_pending(Some(
                                            crate::session::PendingInteraction::Clarification {
                                                paused_step: current_step,
                                                question: q.to_string(),
                                                original_goal: root_task_goal.clone(),
                                                completed_goals: completed_step_goals.clone(),
                                                remaining_steps: remaining,
                                            },
                                        ));
                                        println!("\n[Agent Question] {q}");
                                        println!("[Session] Reply to continue (or say \"cancel\" to stop).");
                                        return;
                                    } else if let Some(answer) =
                                        prompt_text_clarification(exec.bridge(), q).await
                                    {
                                        publish_agent_status(
                                            exec.bridge(),
                                            "working",
                                            "Continuing with your answer",
                                        )
                                        .await;
                                        if let Some(bundle_id) = prev_bundle {
                                            let script = format!(
                                                "tell application id \"{bundle_id}\" to activate"
                                            );
                                            let _ = tokio::task::spawn_blocking(move || {
                                                std::process::Command::new("osascript")
                                                    .args(["-e", &script])
                                                    .status()
                                            })
                                            .await;
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                300,
                                            ))
                                            .await;
                                            let _ = exec.refresh_state(true).await;
                                        }
                                        current_step = format!("{current_step} (Agent asked: {q} | User answered: {answer})");
                                        exec.interrupts().reset_all();
                                        continue;
                                    }
                                }
                                eprintln!(
                                    "[Splitter] Step {}/{} did not complete: {}",
                                    idx + 1,
                                    steps.len(),
                                    outcome.summary
                                );
                                return;
                            }
                            break;
                        }
                        completed_step_goals.push(step_instruction.to_string());
                        prewarm_usable = false;
                        prewarmed_ocr = None;
                    }
                }
                println!("[Voice] Completed all split steps.");
                return;
            } else {
                println!(
                    "[Splitter ({})] Could not safely split -> using the full task planner.",
                    splitter.model_name()
                );
            }
        }
    }

    // Check verified MacroCache before waking the LLM planner.
    let current_bundle = exec
        .cache()
        .current()
        .map(|s| s.bundle_id.clone())
        .unwrap_or_default();
    if !current_bundle.is_empty() {
        let macros = MacroCache::load_default();
        if let Some(cached_actions) = macros.lookup(&current_bundle, instruction) {
            println!(
                "[MacroCache] Replaying {} verified actions for '{}'",
                cached_actions.len(),
                current_bundle
            );
            exec.interrupts().reset_all();
            let mut macro_ok = true;
            for (idx, act) in cached_actions.iter().enumerate() {
                if idx > 0 {
                    tokio::time::sleep(std::time::Duration::from_millis(55)).await;
                }
                let res = exec.execute(act.clone()).await;
                if !res.success || !res.verified {
                    macro_ok = false;
                    break;
                }
            }
            if macro_ok {
                println!("[Voice] Completed via MacroCache.");
                return;
            } else {
                println!("[MacroCache] Replay failed partway; refreshing UI and falling back to planner.");
                let _ = exec.refresh_state(true).await;
            }
        }
    }

    let mut current_instruction = instruction.to_string();
    let mut current_ocr = prewarmed_ocr;
    loop {
        exec.interrupts().reset_all();
        let outcome = crate::loop_runner::run_task_loop_with_ocr_router_and_state(
            exec,
            planner,
            &current_instruction,
            loop_cfg.clone(),
            current_ocr.take(),
            router,
            task_state.as_mut().map(|s| &mut **s),
            user_event_rx.as_mut().map(|rx| &mut **rx),
        )
        .await;
        if !outcome.completed {
            if let Some(q) = outcome
                .summary
                .strip_prefix("Clarification needed:")
                .map(str::trim)
            {
                let prev_bundle = exec
                    .cache()
                    .current()
                    .map(|c| c.bundle_id.clone())
                    .filter(|b| !b.is_empty());
                if let Some(state) = task_state.as_mut() {
                    if !state.has_pending() {
                        state.set_pending(Some(
                            crate::session::PendingInteraction::Clarification {
                                paused_step: current_instruction,
                                question: q.to_string(),
                                original_goal: loop_cfg
                                    .task_progress
                                    .as_ref()
                                    .map(|progress| progress.original_goal.clone())
                                    .unwrap_or_else(|| instruction.to_string()),
                                completed_goals: loop_cfg
                                    .task_progress
                                    .as_ref()
                                    .map(|progress| progress.completed_goals.clone())
                                    .unwrap_or_default(),
                                remaining_steps: loop_cfg
                                    .task_progress
                                    .as_ref()
                                    .map(|progress| progress.remaining_goals.clone())
                                    .unwrap_or_default(),
                            },
                        ));
                    }
                    println!("\n[Agent Question] {q}");
                    println!("[Session] Reply to continue (or say \"cancel\" to stop).");
                    if let Some(slot) = last_observation.as_deref_mut() {
                        *slot = Some(outcome.summary.clone());
                    }
                    return;
                } else if let Some(answer) = prompt_text_clarification(exec.bridge(), q).await {
                    if let Some(bundle_id) = prev_bundle {
                        let script = format!("tell application id \"{bundle_id}\" to activate");
                        let _ = tokio::task::spawn_blocking(move || {
                            std::process::Command::new("osascript")
                                .args(["-e", &script])
                                .status()
                        })
                        .await;
                        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                        let _ = exec.refresh_state(true).await;
                    }
                    current_instruction = format!(
                        "{current_instruction} (Agent asked: {q} | User answered: {answer})"
                    );
                    continue;
                }
            }
        }
        println!(
            "[Voice] Outcome: completed={} steps={} replans={} summary={}",
            outcome.completed, outcome.steps_taken, outcome.replans, outcome.summary
        );
        if let Some(slot) = last_observation.as_deref_mut() {
            let trimmed = outcome.summary.trim();
            if !trimmed.is_empty() {
                *slot = Some(trimmed.to_string());
            }
        }
        break;
    }
}

fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let mut prev: Vec<usize> = (0..=b_bytes.len()).collect();
    let mut curr = vec![0usize; b_bytes.len() + 1];
    for (i, &ca) in a_bytes.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_bytes.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_bytes.len()]
}

/// Matches an instruction (including ASR homophones like "excaled draw") against
/// other visible on-screen windows (e.g. Safari tiled beside VS Code).
pub fn match_visible_window<'a>(
    instruction: &str,
    windows: &'a [VisibleWindow],
) -> Option<&'a VisibleWindow> {
    let lower_instr = instruction.to_lowercase();
    let has_nav_intent = lower_instr.split(|c: char| !c.is_alphanumeric()).any(|w| {
        matches!(
            w,
            "open"
                | "switch"
                | "focus"
                | "go"
                | "visit"
                | "close"
                | "minimize"
                | "maximize"
                | "tile"
                | "draw"
                | "drag"
                | "click"
                | "press"
                | "type"
                | "write"
                | "scroll"
                | "in"
                | "on"
        )
    });
    if !has_nav_intent {
        return None;
    }
    const STOP: &[&str] = &[
        "open", "switch", "focus", "draw", "click", "press", "tap", "type", "write", "the", "and",
        "in", "on", "to", "a", "an", "my", "this", "that", "circle", "square", "window", "app",
        "new", "page", "create", "desktop", "make", "tab", "file", "edit", "view", "close", "save",
        "send", "find", "move",
    ];
    let instr_words: Vec<String> = instruction
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|w| w.len() >= 4)
        .collect();
    let mut instr_candidates: Vec<String> = instr_words
        .iter()
        .filter(|w| !STOP.contains(&w.as_str()))
        .cloned()
        .collect();
    for pair in instr_words.windows(2) {
        let joined = format!("{}{}", pair[0], pair[1]);
        if joined.len() >= 6 {
            instr_candidates.push(joined);
        }
    }
    if instr_candidates.is_empty() {
        return None;
    }

    let mut best: Option<(usize, &VisibleWindow)> = None;
    for win in windows {
        let title_lower = win.window_title.to_lowercase();
        let app_lower = win.app_name.to_lowercase();
        let mut title_words: Vec<String> = title_lower
            .split(|c: char| !c.is_alphanumeric())
            .chain(app_lower.split(|c: char| !c.is_alphanumeric()))
            .filter(|w| w.len() >= 4 && !STOP.contains(w))
            .map(str::to_string)
            .collect();
        title_words.sort();
        title_words.dedup();

        for cand in &instr_candidates {
            if title_lower.contains(cand.as_str()) || app_lower.contains(cand.as_str()) {
                return Some(win);
            }
            let cand_pk = crate::phonetic_lm::phonetic_key(cand);
            if cand_pk.len() < 4 {
                continue;
            }
            for tw in &title_words {
                let tw_pk = crate::phonetic_lm::phonetic_key(tw);
                let dist = levenshtein_distance(&cand_pk, &tw_pk);
                let max_dist = if cand_pk.len() < 6 { 1 } else { 2 };
                if dist <= max_dist {
                    let score = 100usize.saturating_sub(dist * 25) + tw.len();
                    if best.map(|(s, _)| score > s).unwrap_or(true) {
                        best = Some((score, win));
                    }
                }
            }
        }
    }
    best.map(|(_, w)| w)
}

fn snapshot_matches_action_url(snap: &crate::schema::UiSnapshot, action: &Action) -> bool {
    let Some(url) = action.params.get("url").and_then(|v| v.as_str()) else {
        return false;
    };
    let host = url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_start_matches("www.")
        .split('/')
        .next()
        .unwrap_or("");
    let stem = host.split('.').next().unwrap_or("");
    if stem.len() < 3 {
        return false;
    }
    let bundle_ok = match &action.target {
        ActionTarget::App { bundle_id } => snap.bundle_id == *bundle_id,
        _ => snap.bundle_id.eq_ignore_ascii_case("com.apple.Safari"),
    };
    let title_ok = snap
        .window_title
        .as_deref()
        .map(|t| t.to_lowercase().contains(&stem.to_lowercase()))
        .unwrap_or(false);
    bundle_ok && title_ok
}

fn first_clause_before_conjunction(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    let lower = trimmed.to_lowercase();
    let mut candidate: Option<&str> = None;
    for suffix in [" and", " then"] {
        if lower.ends_with(suffix) {
            let cut = trimmed.len() - suffix.len();
            let head = trimmed[..cut].trim();
            if !head.is_empty() {
                candidate = Some(head);
                break;
            }
        }
    }
    if candidate.is_none() {
        let mut earliest: Option<usize> = None;
        for sep in [" and ", " then "] {
            if let Some(pos) = lower.find(sep) {
                if earliest.map(|e| pos < e).unwrap_or(true) {
                    earliest = Some(pos);
                }
            }
        }
        candidate = earliest.and_then(|pos| {
            let head = trimmed[..pos].trim();
            if head.is_empty() {
                None
            } else {
                Some(head)
            }
        });
    }
    let head = candidate?;
    let words: Vec<&str> = head.split_whitespace().collect();
    let starts_with_nav = words.first().is_some_and(|w| {
        matches!(
            w.to_lowercase().as_str(),
            "open" | "launch" | "switch" | "go" | "visit"
        )
    });
    if starts_with_nav && (2..=4).contains(&words.len()) {
        Some(head)
    } else {
        None
    }
}

fn latest_partial_clause(partial: &str) -> &str {
    let lower = partial.to_lowercase();
    let mut best_end = 0usize;
    for sep in [" and ", " then "] {
        if let Some(pos) = lower.rfind(sep) {
            let candidate_start = pos + sep.len();
            if candidate_start > best_end && candidate_start < partial.len() {
                best_end = candidate_start;
            }
        }
    }
    if best_end > 0 {
        partial[best_end..].trim()
    } else {
        partial.trim()
    }
}

fn likely_multi_step_command(instruction: &str) -> bool {
    let normalized = format!(" {} ", instruction.to_lowercase());
    // Let the main planner handle reading/research/summary commands directly so
    // the small local splitter doesn't drop content clauses.
    if [
        " read ",
        " summar",
        " news ",
        " research ",
        " article",
        " latest ",
        " find out ",
        " look up ",
    ]
    .iter()
    .any(|kw| normalized.contains(kw))
    {
        return false;
    }
    [
        " and ",
        " then ",
        " after ",
        " before ",
        " once ",
        " next ",
        " followed by ",
        " afterward ",
        " afterwards ",
        ";",
    ]
    .iter()
    .any(|marker| normalized.contains(marker))
}

pub async fn run_voice_loop<B: NativeBridge, C: LlmClient + 'static, E: Embedder>(
    exec: &mut AgentExecutor<B>,
    planner: Arc<Planner<C>>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
    mut event_rx: mpsc::Receiver<NativeEvent>,
) {
    IN_VOICE_LOOP.store(true, std::sync::atomic::Ordering::Relaxed);
    let _voice_guard = VoiceLoopGuard;
    println!("[Phase 3] Starting Silero VAD + Parakeet TDT 0.6B v3 voice listener...");
    let mut normalizer_timing = TimingSpan::start(
        None,
        "voice.command_normalizer_prewarm",
        serde_json::json!({}),
    );
    match tokio::task::spawn_blocking(crate::router::prewarm_command_normalizer).await {
        Ok(()) => normalizer_timing.finish("success"),
        Err(error) => {
            normalizer_timing.finish("error");
            eprintln!("[Phase 3] Command normalizer prewarm failed: {error}");
        }
    }
    let start_result = {
        let _timing = TimingSpan::start(
            None,
            "voice.start_listener_and_load_models",
            serde_json::json!({"models": ["Silero VAD", "Parakeet TDT 0.6B v3"]}),
        );
        exec.bridge().start_voice().await
    };
    if let Err(err) = start_result {
        eprintln!("[Phase 3] Failed to start voice listener: {err}");
        return;
    }

    let mut speculative = SpeculativePlanner::new();
    let mut task_state = crate::session::TaskState::new();
    let mut prev_partial_norm = String::new();
    let mut early_executed: Option<String> = None;
    let speculative_llm_enabled =
        speculative_planning_enabled(std::env::var("SPECULATIVE_LLM").ok().as_deref());
    println!(
        "[Phase 3] Speculative planning during speech: {}",
        if speculative_llm_enabled {
            "enabled"
        } else {
            "disabled"
        }
    );
    println!("[Phase 3] Speak a command (press Ctrl+C or Cmd+Shift+Esc to stop)...");

    loop {
        tokio::select! {
                    _ = tokio::signal::ctrl_c() => {
                        println!("\n[Phase 3] Stopping voice mode...");
                        let _ = exec.bridge().stop_voice().await;
                        break;
                    }
                    maybe_ev = event_rx.recv() => {
                        let Some(ev) = maybe_ev else { break; };
                        match ev {
                            NativeEvent::VoiceStatus { state, detail } => {
                                if let Some(d) = detail {
                                    println!("[VoiceStatus] {state}: {d}");
                                } else {
                                    println!("[VoiceStatus] {state}");
                                }
                            }

                            NativeEvent::VoicePartial { text, duration_ms } => {
                                println!("[Partial {}ms] {}", duration_ms, text);
                                if task_state.has_pending() {
                                    continue;
                                }
                                let partial_norm = SpeculativePlanner::normalize(&text);
                                let stabilized = !partial_norm.is_empty() && partial_norm == prev_partial_norm;
                                prev_partial_norm = partial_norm.clone();
                                let early_fastpath_enabled = std::env::var("ENABLE_FASTPATH")
                                    .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "on" | "yes"))
                                    .unwrap_or(false);
                                if early_fastpath_enabled
                                    && early_executed.is_none()
                                    && duration_ms >= 900
                                {
                                    let mut route = try_deterministic_route(&text, exec.bridge()).await;
                                    if route.is_none() {
                                        let base_url = std::env::var("OMLX_URL")
                                            .unwrap_or_else(|_| "http://127.0.0.1:8000".into());
                                        if let Some(fast) = CommandSplitter::discover_omlx(&base_url).await {
                                            if let Some(extracted) = fast.extract_fast_action(&text).await {
                                                println!("[Voice][EarlyFastModel] '{}' -> '{}'", text, extracted);
                                                route = try_deterministic_route(&extracted, exec.bridge()).await;
                                            }
                                        }
                                    }
                                    if let Some(route) = route {
                                        if matches!(
                                            route.action.action,
                                            ActionType::OpenApp | ActionType::OpenUrl | ActionType::Scroll
                                        ) {
                                            println!(
                                                "[Voice][Early] Executing {:?} during speech: {:?}",
                                                route.intent, route.action.action
                                            );
                                            exec.interrupts().reset_all();
                                            let res = exec.execute(route.action).await;
                                            if res.success {
                                                early_executed = Some(partial_norm);
                                            }
                                            continue;
                                        }
                                    }
                                }
                                if speculative_llm_enabled
                                    && early_executed.is_none()
                                    && duration_ms >= 1_300
                                {
                                    if let Some((draft_norm, nav_action)) = speculative.take_ready_safe_nav_action().await {
                                        println!(
                                            "[Voice][EarlyLLM] Executing safe navigation during speech: {:?}",
                                            nav_action.action
                                        );
                                        exec.interrupts().reset_all();
                                        let res = exec.execute(nav_action).await;
                                        if res.success {
                                            early_executed = Some(draft_norm);
                                        }
                                    }
                                }
                                if task_state.is_empty() {
                                    speculative
                                        .on_partial(
                                            &text,
                                            duration_ms,
                                            exec,
                                            Arc::clone(&planner),
                                            speculative_llm_enabled,
                                        )
                                        .await;
                                }
                            }
                            NativeEvent::VoiceFinal { text, duration_ms } => {
                                println!("[Final {}ms] {}", duration_ms, text);
                                prev_partial_norm.clear();
                                if let Some(pending) = task_state.take_pending() {
                                    if text.trim().is_empty() {
                                        task_state.set_pending(Some(pending));
                                        continue;
                                    }
                                    early_executed = None;
                                    let _ = speculative.take_matching_or_cancel(&text).await;
                                    match crate::session::classify_pending_input(&text, &pending) {
                                        crate::session::PendingInputIntent::Cancel => {
                                            println!("[Voice] Paused task cancelled.");
                                            continue;
                                        }
                                        crate::session::PendingInputIntent::SideQuery => {
                                            println!(
                                                "[Voice] Handling side request while keeping paused task: {}",
                                                pending.prompt_text()
                                            );
                                            execute_instruction_with_state(
                                                &text,
                                                exec,
                                                planner.as_ref(),
                                                router,
                                                loop_cfg.clone(),
                                                None,
                                                None,
                                                &mut task_state,
                                            )
                                            .await;
                                            if !task_state.has_pending() {
                                                task_state.set_pending(Some(pending));
                                                println!(
                                                    "[Voice] Paused task is still waiting: {}",
                                                    task_state.pending().map(|p| p.prompt_text()).unwrap_or("")
                                                );
                                            }
                                            continue;
                                        }
                                        crate::session::PendingInputIntent::Resume => {
                                            resume_pending_interaction(
                                                pending,
                                                &text,
                                                exec,
                                                planner.as_ref(),
                                                router,
                                                loop_cfg.clone(),
                                                &mut task_state,
                                                None,
                                            )
                                            .await;
                                            continue;
                                        }
                                    }
                                }
                                if is_filler_utterance(&text) {
                                    println!("[Voice] Ignoring short/filler transcript: {:?}", text);
                                    early_executed = None;
                                    let _ = speculative.take_matching_or_cancel(&text).await;
                                    continue;
                                }
                                let mut text = text;
                                if let Some(early_norm) = early_executed.take() {
                                    let final_norm = SpeculativePlanner::normalize(&text);
                                    if final_norm == early_norm {
                                        println!("[Voice][Early] Final transcript already executed during speech.");
                                        task_state.record_quick_turn(&text, true, "Executed early during speech.");
                                        let _ = speculative.take_matching_or_cancel(&text).await;
                                        continue;
                                    } else if let Some(rest) = final_norm.strip_prefix(&early_norm) {
                                        let tail = rest
                                            .trim()
                                            .trim_start_matches("and ")
                                            .trim_start_matches("then ")
                                            .trim();
                                        if !tail.is_empty() {
                                            println!("[Voice][Early] Continuing with remaining tail: {:?}", tail);
                                            text = tail.to_string();
                                        }
                                    }
                                }
                                let mut dispatch_timing = TimingSpan::start(
                                    None,
                                    "voice.final_event_dispatch_prepare",
                                    serde_json::json!({"transcript_chars": text.len()}),
                                );
                                let hit = speculative.take_matching_or_cancel(&text).await;
                                let prewarmed_ocr = if let Some(snap) = exec.cache().current() {
                                    speculative.take_cached_ocr(&snap.bundle_id, snap.window_title.as_deref()).await
                                } else {
                                    None
                                };
                                dispatch_timing.finish("ready");
                                let mut next_cmd: Option<(String, Option<PlanOutput>, Option<VisionCapture>)> = Some((text, hit, prewarmed_ocr));
                                let interrupts = exec.interrupts().clone();
                                while let Some((cmd, cmd_hit, cmd_ocr)) = next_cmd.take() {
                                    let fut = execute_instruction_with_state(
                                        &cmd,
                                        exec,
                                        planner.as_ref(),
                                        router,
                                        loop_cfg.clone(),
                                        cmd_hit,
                                        cmd_ocr,
                                        &mut task_state,
                                    );
                                    tokio::pin!(fut);
                                    let mut partial_stop_sent = false;
                                    loop {
                                        tokio::select! {
                                            _ = &mut fut => break,
                                            _ = tokio::signal::ctrl_c() => {
                                                interrupts.trigger_emergency_stop();
                                                println!("\n[Phase 3] Interrupted while thinking.");
                                                return;
                                            }
                                            maybe_ev = event_rx.recv() => {
                                                let Some(ev) = maybe_ev else { return; };
                                                match ev {
                                                    NativeEvent::VoicePartial { text: barge_text, .. } => {
                                                        if !partial_stop_sent && is_voice_stop_phrase(&barge_text) {
                                                            partial_stop_sent = true;
                                                            println!("[Voice] Interrupted mid-speech by voice ({barge_text:?}).");
                                                            interrupts.trigger_cancel_think();
                                                        }
                                                    }
                                                    NativeEvent::VoiceFinal { text: barge_text, duration_ms } => {
                                                        if is_voice_stop_phrase(&barge_text) {
                                                            if !partial_stop_sent {
                                                                println!("[Voice] Interrupted by voice ({barge_text:?}).");
                                                            }
                                                            interrupts.trigger_cancel_think();
                                                        } else if is_valid_barge_in_command(&barge_text, duration_ms) {
                                                            let cleaned = crate::router::normalize_asr_command(&barge_text);
                                                            println!("[Voice] Barge-in command: {cleaned:?}");
                                                            interrupts.trigger_cancel_think();
                                                            next_cmd = Some((cleaned, None, None));
                                                        } else {
                                                            println!("[Voice] Ignoring non-command speech during execution: {barge_text:?}");
                                                        }
                                                    }
                                                    NativeEvent::EmergencyStopPressed { .. } => {
                                                        println!("[Phase 3] Emergency stop pressed; exiting.");
                                                        interrupts.trigger_emergency_stop();
                                                        return;
                                                    }
                                                    _ => {}
                                                }
                                            }
                                        }
                                    }

                                }
                            }
                            NativeEvent::EmergencyStopPressed { .. } => {
                                println!("[Phase 3] Emergency stop pressed; exiting voice loop.");
                                let _ = exec.bridge().stop_voice().await;
                                break;
                            }
                            _ => {}
                        }
                    }
                }
    }
}

fn is_voice_stop_phrase(text: &str) -> bool {
    let norm = SpeculativePlanner::normalize(text);
    if matches!(
        norm.as_str(),
        "stop"
            | "stop it"
            | "stop now"
            | "cancel"
            | "abort"
            | "never mind"
            | "nevermind"
            | "pause"
            | "hold on"
            | "wait"
    ) {
        return true;
    }
    let words: Vec<&str> = norm.split_whitespace().collect();
    words.len() <= 3 && matches!(words.first().copied(), Some("stop" | "cancel" | "abort"))
}

fn is_valid_barge_in_command(text: &str, duration_ms: u64) -> bool {
    if is_filler_utterance(text) || duration_ms < 800 {
        return false;
    }
    let normalized = crate::router::normalize_asr_command(text);
    let norm = SpeculativePlanner::normalize(&normalized);
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.len() < 2 {
        return false;
    }
    const ACTION_VERBS: &[&str] = &[
        "open", "launch", "go", "visit", "switch", "focus", "close", "click", "press", "tap",
        "type", "write", "enter", "hit", "scroll", "drag", "draw", "move", "tile", "snap",
        "select", "choose", "create", "post", "delete", "search", "find", "read", "copy", "paste",
        "undo", "redo", "save", "refresh", "reload",
    ];
    words.len() >= 5
        || words.iter().any(|w| {
            ACTION_VERBS.contains(w)
                || (w.len() >= 3 && {
                    let pk = crate::phonetic_lm::phonetic_key(w);
                    !pk.is_empty()
                        && ACTION_VERBS.iter().any(|&v| {
                            crate::phonetic_lm::phonetic_key(v) == pk
                                && crate::phonetic_lm::levenshtein_ascii(w, v) <= 1
                        })
                })
        })
}

fn speculative_planning_enabled(setting: Option<&str>) -> bool {
    setting
        .map(|value| !matches!(value.to_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

fn capture_result_phase(
    result: &Result<VisionCapture, crate::bridge::BridgeError>,
) -> &'static str {
    match result {
        Ok(_) => "success",
        Err(crate::bridge::BridgeError::Timeout(_)) => "timeout",
        Err(_) => "error",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        is_valid_barge_in_command, likely_multi_step_command, match_visible_window,
        push_voice_history, speculative_planning_enabled, voice_history_prompt,
        MAX_VOICE_HISTORY_CHARS, MAX_VOICE_HISTORY_TURNS,
    };
    use crate::schema::VisibleWindow;
    use std::collections::VecDeque;

    #[test]
    fn voice_history_is_bounded_and_keeps_the_latest_turns() {
        let mut history = VecDeque::new();
        for i in 0..(MAX_VOICE_HISTORY_TURNS + 3) {
            push_voice_history(&mut history, &format!("turn {i}"));
        }
        assert_eq!(history.len(), MAX_VOICE_HISTORY_TURNS);
        assert!(history.back().unwrap().contains("turn"));
        assert!(history.iter().map(String::len).sum::<usize>() <= MAX_VOICE_HISTORY_CHARS);
        assert!(voice_history_prompt(&history).unwrap().contains("Turn 1:"));
    }

    #[test]
    fn voice_history_ignores_empty_utterances() {
        let mut history = VecDeque::new();
        push_voice_history(&mut history, "   ");
        assert!(history.is_empty());
        assert!(voice_history_prompt(&history).is_none());
    }

    #[test]
    fn speculative_planning_is_on_unless_explicitly_disabled() {
        assert!(speculative_planning_enabled(None));
        assert!(!speculative_planning_enabled(Some("off")));
        assert!(!speculative_planning_enabled(Some("0")));
        assert!(!speculative_planning_enabled(Some("false")));
        assert!(speculative_planning_enabled(Some("1")));
        assert!(speculative_planning_enabled(Some("true")));
    }

    #[test]
    fn ignores_non_command_barge_in_noise() {
        assert!(!is_valid_barge_in_command("Quick emotional mind.", 1200));
        assert!(!is_valid_barge_in_command("Open Safari", 400));
        assert!(is_valid_barge_in_command("Open Safari", 1100));
        assert!(is_valid_barge_in_command("Click create post", 1300));
        assert!(is_valid_barge_in_command("Tybe, tybe, hello guys.", 1100));
        assert!(super::is_voice_stop_phrase("stop"));
        assert!(super::is_voice_stop_phrase("Stop it please"));
        assert!(super::is_voice_stop_phrase("hold on"));
        assert!(!super::is_voice_stop_phrase(
            "stop typing hello guys and press enter"
        ));
    }

    #[test]
    fn only_compound_commands_are_sent_to_the_splitter() {
        assert!(!likely_multi_step_command("Open Safari"));
        assert!(likely_multi_step_command(
            "Open Safari and go to example.com"
        ));
        assert!(likely_multi_step_command(
            "Open a browser, then click the requested button"
        ));
        assert!(likely_multi_step_command(
            "Open a browser followed by clicking the requested button"
        ));
    }

    #[test]
    fn matches_tiled_safari_window_with_asr_typo() {
        let windows = vec![VisibleWindow {
            app_name: "Safari".into(),
            bundle_id: "com.apple.Safari".into(),
            window_title: "Excalidraw Whiteboard".into(),
        }];
        let matched = match_visible_window("Draw circle and excaled draw.", &windows);
        assert_eq!(
            matched.map(|w| w.bundle_id.as_str()),
            Some("com.apple.Safari")
        );
    }
}
