use crate::bridge::NativeBridge;
use crate::executor::AgentExecutor;
use crate::llm::{AsrCorrector, CommandSplitter, CommandStepStrategy, LlmClient};
use crate::loop_runner::LoopConfig;
use crate::macro_cache::MacroCache;
use crate::planner::{
    count_interactive_elements, navigation_precedes_interaction, needs_visual_vlm, PlanOutput,
    Planner, StatePayload,
};
use crate::router::{
    cached_list_apps, match_installed_app, normalize_asr_command_with_screen,
    try_deterministic_route, Embedder, SemanticRouter,
};
use crate::schema::{
    Action, ActionTarget, ActionType, ExpectedResult, NativeEvent, Precondition, VisionCapture,
};
use crate::state::StateCache;
use crate::trace::{TimingScope, TimingSpan};
use std::sync::Arc;
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinHandle;

const SPECULATIVE_SCREENSHOT_AFTER_MS: u64 = 6_000;
const SPECULATIVE_DRAFT_SETTLE_MS: u64 = 100;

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
    ) {
        let norm = Self::normalize(partial_text);
        let word_count = norm.split_whitespace().count();
        if duration_ms < 1500 || word_count < 3 {
            return;
        }
        if try_deterministic_route(partial_text, exec.bridge())
            .await
            .is_some()
        {
            return;
        }

        let is_new_partial = norm != self.last_partial;
        let should_start_plan = is_new_partial && !self.speculation_started;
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
            let cache_clone = StateCache::new();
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
        if guard.normalized_text == norm {
            println!("[Voice] Final transcript matched speculative draft.");
            Some(guard.plan_out)
        } else {
            println!("[Voice] Speculative draft transcript did not match the final transcript.");
            None
        }
    }
}

impl Default for SpeculativePlanner {
    fn default() -> Self {
        Self::new()
    }
}

pub async fn execute_instruction<B: NativeBridge, C: LlmClient, E: Embedder>(
    instruction: &str,
    exec: &mut AgentExecutor<B>,
    planner: &Planner<C>,
    router: Option<&SemanticRouter<E>>,
    loop_cfg: LoopConfig,
    mut speculative_hit: Option<PlanOutput>,
    mut prewarmed_ocr: Option<VisionCapture>,
) {
    let task_timing = TimingScope::new(
        "voice_instruction",
        serde_json::json!({"source": "voice_or_audio"}),
    );
    let task_id = task_timing.task_id();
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
    let normalized_instr = {
        let _timing = TimingSpan::start(
            Some(task_id),
            "voice.command_normalization",
            serde_json::json!({"screen_terms": screen_words.len()}),
        );
        normalize_asr_command_with_screen(instruction, &screen_words)
    };
    let mut instruction_owned = normalized_instr.clone();
    let instruction = instruction_owned.as_str();
    // 1. Run zero-snapshot deterministic fast-path first (handles any OpenApp, OpenUrl,
    //    Shortcut, or Scroll in <5ms without forcing an AX tree refresh).
    let initial_route = {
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

    // 2. Target-app awareness: if the user names an app (e.g. "in Notion, write ...") that isn't frontmost,
    //    activate it before running field-write fast-path or planning.
    if let Ok(apps) = cached_list_apps(exec.bridge()).await {
        if let Some(target_app) = match_installed_app(instruction, &apps) {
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
    let refreshed_route = {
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

    if let Some(router) = router {
        let semantic_route = {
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

        // Optional ultra-fast tiny-LLM ASR cleanup when FastPath misses and a sub-2B model is available.
        let base_url = std::env::var("OMLX_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into());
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
    let instruction = instruction_owned.as_str();

    if let Some(plan_out) = speculative_hit {
        if plan_out.plan.done && !plan_out.plan.actions.is_empty() {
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
            if all_ok {
                println!(
                    "[Voice] Completed via speculative plan: {}",
                    plan_out.plan.summary
                );
                return;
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

    // Avoid even the compact split-model call for commands that appear atomic.
    if likely_multi_step_command(instruction) {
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
                let mut prewarm_usable = true;
                for (idx, step) in steps.iter().enumerate() {
                    let step_instruction = step.instruction.as_str();
                    let route = if let Some(route) =
                        try_deterministic_route(step_instruction, exec.bridge()).await
                    {
                        Some(route)
                    } else if let Some(router) = router {
                        router.try_route(step_instruction, exec.bridge()).await
                    } else {
                        None
                    };
                    if let Some(route) = route {
                        println!(
                            "[Splitter Step {}/{}] Function {:?} -> {:?}",
                            idx + 1,
                            steps.len(),
                            route.intent,
                            route.action.action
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
                        tokio::time::sleep(std::time::Duration::from_millis(220)).await;
                    } else {
                        println!(
                            "[Splitter Step {}/{}] {:?} -> planner",
                            idx + 1,
                            steps.len(),
                            step.strategy
                        );
                        let mut step_cfg = loop_cfg.clone();
                        step_cfg.force_visual = step.strategy == CommandStepStrategy::Visual;
                        let step_capture = if prewarm_usable {
                            prewarmed_ocr.take()
                        } else {
                            None
                        };
                        let outcome = crate::loop_runner::run_task_loop_with_ocr(
                            exec,
                            planner,
                            step_instruction,
                            step_cfg,
                            step_capture,
                        )
                        .await;
                        if !outcome.completed {
                            eprintln!(
                                "[Splitter] Step {}/{} did not complete: {}",
                                idx + 1,
                                steps.len(),
                                outcome.summary
                            );
                            return;
                        }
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
            }
        }
    }

    exec.interrupts().reset_all();
    let outcome = crate::loop_runner::run_task_loop_with_ocr(
        exec,
        planner,
        instruction,
        loop_cfg,
        prewarmed_ocr,
    )
    .await;
    println!(
        "[Voice] Outcome: completed={} steps={} replans={} summary={}",
        outcome.completed, outcome.steps_taken, outcome.replans, outcome.summary
    );
}

fn likely_multi_step_command(instruction: &str) -> bool {
    let normalized = format!(" {} ", instruction.to_lowercase());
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
                        if speculative_llm_enabled {
                            speculative.on_partial(&text, duration_ms, exec, Arc::clone(&planner)).await;
                        }
                    }
                    NativeEvent::VoiceFinal { text, duration_ms } => {
                        println!("[Final {}ms] {}", duration_ms, text);
                        if is_filler_utterance(&text) {
                            println!("[Voice] Ignoring short/filler transcript: {:?}", text);
                            let _ = speculative.take_matching_or_cancel(&text).await;
                            continue;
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
                            let fut = execute_instruction(
                                &cmd,
                                exec,
                                planner.as_ref(),
                                router,
                                loop_cfg.clone(),
                                cmd_hit,
                                cmd_ocr,
                            );
                            tokio::pin!(fut);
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
                                            NativeEvent::VoiceFinal { text: barge_text, .. } => {
                                                let norm = SpeculativePlanner::normalize(&barge_text);
                                                let wc = norm.split_whitespace().count();
                                                if matches!(norm.as_str(), "stop" | "cancel" | "abort" | "never mind" | "nevermind") {
                                                    println!("[Voice] Interrupted by voice ({barge_text:?}).");
                                                    interrupts.trigger_cancel_think();
                                                } else if wc >= 2 {
                                                    println!("[Voice] Barge-in command: {barge_text:?}");
                                                    interrupts.trigger_cancel_think();
                                                    next_cmd = Some((barge_text, None, None));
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

fn speculative_planning_enabled(setting: Option<&str>) -> bool {
    setting
        .map(|value| matches!(value.to_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false)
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
    use super::{likely_multi_step_command, speculative_planning_enabled};

    #[test]
    fn speculative_planning_is_off_unless_explicitly_enabled() {
        assert!(!speculative_planning_enabled(None));
        assert!(!speculative_planning_enabled(Some("off")));
        assert!(!speculative_planning_enabled(Some("0")));
        assert!(!speculative_planning_enabled(Some("unexpected")));
        assert!(speculative_planning_enabled(Some("1")));
        assert!(speculative_planning_enabled(Some("true")));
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
}
