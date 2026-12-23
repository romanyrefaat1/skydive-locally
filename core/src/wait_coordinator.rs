use crate::action_verification::{WaitOutcome, WaitSpec};
use crate::bridge::NativeBridge;
use crate::interrupt::InterruptController;
use crate::schema::VisionCapture;
use std::time::{Duration, Instant};

const WAIT_POLL_CHUNK_MS: u64 = 2_000;
const CAPTURE_TIMEOUT: Duration = Duration::from_secs(2);

/// Configurable debounce parameters for event-driven and region waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaitDebounceConfig {
    /// Quiet period requested from native `wait_for_screen_settle` for full-screen/focused-app waits.
    pub settle_quiet_ms: u64,
    /// Upper bound spent waiting for a screen or crop to stabilize after the first change.
    pub max_settle_ms: u64,
    /// Delay between consecutive crop-only samples during region debounce.
    pub poll_interval_ms: u64,
    /// Number of consecutive unchanged crop samples required to consider a region settled.
    pub stable_samples_required: u32,
}

impl Default for WaitDebounceConfig {
    fn default() -> Self {
        Self {
            settle_quiet_ms: 250,
            max_settle_ms: 1_500,
            poll_interval_ms: 150,
            stable_samples_required: 2,
        }
    }
}

/// Unified result returned by the wait coordinator at every planning boundary.
/// Zero-extra-capture diff between OCR text tokens of two scoped captures.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OcrTextDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
}

impl OcrTextDiff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }

    pub fn format_terse(&self) -> String {
        let mut parts = Vec::new();
        if !self.added.is_empty() {
            parts.push(format!("+{}", self.added.iter().take(4).cloned().collect::<Vec<_>>().join(", ")));
        }
        if !self.removed.is_empty() {
            parts.push(format!("-{}", self.removed.iter().take(4).cloned().collect::<Vec<_>>().join(", ")));
        }
        parts.join(" ")
    }
}

/// Pure, zero-extra-capture comparison of `ocr_elements` already returned by `capture_ocr_scoped_timeout`.
pub fn region_ocr_diff(before: &VisionCapture, after: &VisionCapture) -> OcrTextDiff {
    use std::collections::BTreeSet;
    let to_tokens = |cap: &VisionCapture| -> BTreeSet<String> {
        cap.ocr_elements
            .iter()
            .map(|el| el.text.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|s| !s.is_empty())
            .collect()
    };
    let b = to_tokens(before);
    let a = to_tokens(after);
    OcrTextDiff {
        added: a.difference(&b).cloned().collect(),
        removed: b.difference(&a).cloned().collect(),
    }
}

#[derive(Debug, Clone)]
pub struct WaitExecutionResult {
    pub spec: WaitSpec,
    pub outcome: WaitOutcome,
    pub settled: bool,
    pub stable_samples: u32,
    pub fresh_capture: Option<VisionCapture>,
    pub ocr_diff: Option<OcrTextDiff>,
}

impl WaitExecutionResult {
    pub fn format_feedback(&self) -> String {
        let base = self.outcome.format_terse();
        let mut out = match &self.outcome {
            WaitOutcome::ScreenChangedWakeup { .. } if self.settled => format!("{base} (settled)"),
            WaitOutcome::ScreenChangedWakeup { .. } => format!("{base} (still changing)"),
            _ => base,
        };
        if let Some(diff) = &self.ocr_diff {
            if !diff.is_empty() {
                out.push_str(&format!(" [text: {}]", diff.format_terse()));
            }
        }
        out
    }
}

/// Executes any `WaitSpec` variant through a single wait coordinator:
/// - `Fixed`: sleeps with interrupt support and performs ZERO AX/screenshot calls.
/// - `FullScreen` / `FocusedApp`: waits on native screen-change events, runs bounded
///   settle debounce, then captures one fresh observation for the requested scope.
/// - `RegionChange`: captures only the requested crop rect for baseline, wake checks,
///   and bounded crop-scoped stability debounce (no repeated full-screen captures).
pub async fn execute_wait<B: NativeBridge>(
    bridge: &B,
    interrupts: &InterruptController,
    target_pid: Option<i32>,
    spec: &WaitSpec,
    debounce: WaitDebounceConfig,
) -> WaitExecutionResult {
    match *spec {
        WaitSpec::Fixed { duration_ms } => execute_fixed_wait(interrupts, spec.clone(), duration_ms).await,
        WaitSpec::FullScreen { timeout_ms } => {
            execute_scope_wait(bridge, interrupts, None, spec.clone(), timeout_ms, debounce).await
        }
        WaitSpec::FocusedApp { timeout_ms } => {
            execute_scope_wait(bridge, interrupts, target_pid, spec.clone(), timeout_ms, debounce)
                .await
        }
        WaitSpec::RegionChange { rect, timeout_ms } => {
            execute_region_wait(
                bridge,
                interrupts,
                target_pid,
                spec.clone(),
                rect,
                timeout_ms,
                debounce,
                false,
            )
            .await
        }
        WaitSpec::RegionTextChange { rect, timeout_ms } => {
            execute_region_wait(
                bridge,
                interrupts,
                target_pid,
                spec.clone(),
                rect,
                timeout_ms,
                debounce,
                true,
            )
            .await
        }
    }
}

async fn execute_fixed_wait(
    interrupts: &InterruptController,
    spec: WaitSpec,
    duration_ms: u64,
) -> WaitExecutionResult {
    let started = Instant::now();
    tokio::select! {
        _ = tokio::time::sleep(Duration::from_millis(duration_ms)) => {
            WaitExecutionResult {
                spec,
                outcome: WaitOutcome::Completed {
                    elapsed_ms: started.elapsed().as_millis() as u64,
                },
                settled: true,
                stable_samples: 0,
                fresh_capture: None,
                ocr_diff: None,
            }
        }
        reason = interrupts.wait_for_think_interrupt() => {
            WaitExecutionResult {
                spec,
                outcome: WaitOutcome::Interrupted {
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    reason: reason.to_string(),
                },
                settled: false,
                stable_samples: 0,
                fresh_capture: None,
                ocr_diff: None,
            }
        }
    }
}

async fn execute_scope_wait<B: NativeBridge>(
    bridge: &B,
    interrupts: &InterruptController,
    target_pid: Option<i32>,
    spec: WaitSpec,
    timeout_ms: Option<u64>,
    debounce: WaitDebounceConfig,
) -> WaitExecutionResult {
    let started = Instant::now();
    let baseline_gen = bridge.screen_change_generation().await.ok().flatten();
    let mut changed = false;

    loop {
        if let Some(limit_ms) = timeout_ms {
            let elapsed_ms = started.elapsed().as_millis() as u64;
            if elapsed_ms >= limit_ms {
                break;
            }
        }
        let chunk_ms = match timeout_ms {
            Some(limit_ms) => {
                let remaining = limit_ms.saturating_sub(started.elapsed().as_millis() as u64);
                remaining.clamp(50, WAIT_POLL_CHUNK_MS)
            }
            None => WAIT_POLL_CHUNK_MS,
        };

        let wait_fut = async {
            match baseline_gen {
                Some(since) => bridge.wait_for_screen_change_since(since, chunk_ms).await,
                None => bridge.wait_for_screen_change(chunk_ms).await,
            }
        };

        tokio::select! {
            res = wait_fut => {
                if res.ok().unwrap_or(false) {
                    changed = true;
                    break;
                }
            }
            reason = interrupts.wait_for_think_interrupt() => {
                return WaitExecutionResult {
                    spec,
                    outcome: WaitOutcome::Interrupted {
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        reason: reason.to_string(),
                    },
                    settled: false,
                    stable_samples: 0,
                    fresh_capture: None,
                    ocr_diff: None,
                };
            }
        }
    }

    let settled = if changed && debounce.max_settle_ms > 0 {
        bridge
            .wait_for_screen_settle(debounce.settle_quiet_ms, debounce.max_settle_ms)
            .await
            .map(|status| status.settled)
            .unwrap_or(false)
    } else {
        !changed
    };

    let fresh_capture = bridge
        .capture_ocr_for_pid_with_image_timeout(true, target_pid, CAPTURE_TIMEOUT)
        .await
        .ok();

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let outcome = if changed {
        WaitOutcome::ScreenChangedWakeup { elapsed_ms }
    } else {
        WaitOutcome::TimedOut { elapsed_ms }
    };

    WaitExecutionResult {
        spec,
        outcome,
        settled,
        stable_samples: u32::from(settled && changed),
        fresh_capture,
        ocr_diff: None,
    }
}

async fn execute_region_wait<B: NativeBridge>(
    bridge: &B,
    interrupts: &InterruptController,
    target_pid: Option<i32>,
    spec: WaitSpec,
    rect: [f64; 4],
    timeout_ms: u64,
    debounce: WaitDebounceConfig,
    text_only: bool,
) -> WaitExecutionResult {
    let started = Instant::now();
    let baseline = bridge
        .capture_ocr_scoped_timeout(
            true,
            target_pid,
            "focused_app".into(),
            None,
            None,
            Some(rect),
            CAPTURE_TIMEOUT,
        )
        .await
        .ok();

    let Some(baseline_frame) = baseline else {
        return WaitExecutionResult {
            spec,
            outcome: WaitOutcome::TimedOut {
                elapsed_ms: started.elapsed().as_millis() as u64,
            },
            settled: false,
            stable_samples: 0,
            fresh_capture: None,
            ocr_diff: None,
        };
    };

    let deadline = Duration::from_millis(timeout_ms);
    let mut changed_frame: Option<VisionCapture> = None;

    while started.elapsed() < deadline {
        let wait_ms = deadline
            .saturating_sub(started.elapsed())
            .as_millis()
            .clamp(50, WAIT_POLL_CHUNK_MS as u128) as u64;

        tokio::select! {
            _ = bridge.wait_for_screen_change(wait_ms) => {}
            reason = interrupts.wait_for_think_interrupt() => {
                return WaitExecutionResult {
                    spec,
                    outcome: WaitOutcome::Interrupted {
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        reason: reason.to_string(),
                    },
                    settled: false,
                    stable_samples: 0,
                    fresh_capture: None,
                    ocr_diff: None,
                };
            }
        }

        if let Ok(candidate) = bridge
            .capture_ocr_scoped_timeout(
                true,
                target_pid,
                "focused_app".into(),
                None,
                None,
                Some(rect),
                CAPTURE_TIMEOUT,
            )
            .await
        {
            let woke = if text_only {
                !region_ocr_diff(&baseline_frame, &candidate).is_empty()
            } else {
                frames_differ_in_region(&baseline_frame, &candidate, rect)
            };
            if woke {
                changed_frame = Some(candidate);
                break;
            }
        }
    }

    let Some(mut latest) = changed_frame else {
        return WaitExecutionResult {
            spec,
            outcome: WaitOutcome::TimedOut {
                elapsed_ms: started.elapsed().as_millis() as u64,
            },
            settled: false,
            stable_samples: 0,
            fresh_capture: None,
            ocr_diff: None,
        };
    };

    // Bounded crop-scoped debounce: poll ONLY the requested crop rect until consecutive
    // samples stop changing or `max_settle_ms` expires.
    let mut stable_samples: u32 = 0;
    let mut settled = debounce.stable_samples_required == 0 || debounce.max_settle_ms == 0;
    let settle_started = Instant::now();
    let max_settle = Duration::from_millis(debounce.max_settle_ms);

    while !settled && settle_started.elapsed() < max_settle {
        let sleep_ms = debounce
            .poll_interval_ms
            .min(max_settle.saturating_sub(settle_started.elapsed()).as_millis() as u64)
            .max(1);

        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(sleep_ms)) => {}
            reason = interrupts.wait_for_think_interrupt() => {
                return WaitExecutionResult {
                    spec,
                    outcome: WaitOutcome::Interrupted {
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        reason: reason.to_string(),
                    },
                    settled: false,
                    stable_samples,
                    fresh_capture: Some(latest),
                    ocr_diff: None,
                };
            }
        }

        if let Ok(next_crop) = bridge
            .capture_ocr_scoped_timeout(
                true,
                target_pid,
                "focused_app".into(),
                None,
                None,
                Some(rect),
                CAPTURE_TIMEOUT,
            )
            .await
        {
            if !frames_differ_in_region(&latest, &next_crop, rect) {
                stable_samples += 1;
                if stable_samples >= debounce.stable_samples_required {
                    settled = true;
                }
            } else {
                stable_samples = 0;
            }
            latest = next_crop;
        }
    }

    let diff = region_ocr_diff(&baseline_frame, &latest);
    WaitExecutionResult {
        spec,
        outcome: WaitOutcome::ScreenChangedWakeup {
            elapsed_ms: started.elapsed().as_millis() as u64,
        },
        settled,
        stable_samples,
        fresh_capture: Some(latest),
        ocr_diff: if diff.is_empty() { None } else { Some(diff) },
    }
}

fn frames_differ_in_region(before: &VisionCapture, after: &VisionCapture, rect: [f64; 4]) -> bool {
    if before.image_base64 == after.image_base64 {
        return false;
    }
    if let Some(changed) = crate::loop_runner::region_pixels_changed(before, after, rect) {
        return changed;
    }
    // Fallback for test/non-JPEG payloads (e.g., stub base64 frames) where bitmap decoding
    // isn't available: compare raw payload equality so crop-scoped wake-up and debounce stay
    // deterministic without performing any full-screen capture.
    match (before.image_base64.as_deref(), after.image_base64.as_deref()) {
        (Some(a), Some(b)) => a != b,
        _ => false,
    }
}
