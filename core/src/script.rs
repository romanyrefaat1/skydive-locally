use crate::bridge::NativeBridge;
use crate::executor::AgentExecutor;
use crate::schema::{Action, ActionTarget, ActionType, UiElement, UiSnapshot, VisionCapture};
use crate::ui_tars::{parse_ui_tars_response, UiTarsDecision, VisualTarget};
use std::collections::HashMap;
use std::time::Duration;

pub const MAX_SCRIPT_STEPS: usize = 10_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckCapability {
    Visual,
    Ax,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScriptAssert {
    Changed,
    Focused,
    HasText(String),
    Diff([f64; 4]),
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScriptStmt {
    Action(Action),
    Wait(crate::action_verification::WaitSpec),
    ScreenshotMark,
    Check {
        capability: CheckCapability,
        expectation: String,
    },
    Assert(ScriptAssert),
    Remember(String),
    Watch(String),
    Done,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScriptLine {
    pub line_number: usize,
    pub raw: String,
    pub stmt: ScriptStmt,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkydiveScript {
    pub lines: Vec<ScriptLine>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScriptStopReason {
    Completed,
    Done,
    CheckPoint {
        capability: CheckCapability,
        expectation: String,
    },
    WaitBoundary {
        spec: crate::action_verification::WaitSpec,
        outcome: crate::action_verification::WaitOutcome,
        settled: bool,
    },
    Watch {
        condition: String,
    },
    ActionFailed {
        error: String,
    },
    Interrupted {
        reason: String,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ScriptOutcome {
    pub completed_steps: Vec<String>,
    pub stop_reason: ScriptStopReason,
    pub stopped_at_line: Option<usize>,
    pub remaining_lines: Vec<String>,
}

impl ScriptOutcome {
    pub fn format_feedback(&self) -> String {
        let mut parts = Vec::new();
        if !self.completed_steps.is_empty() {
            let summary = if self.completed_steps.len() > 12 {
                let omitted = self.completed_steps.len() - 9;
                format!(
                    "{}; ... ({omitted} omitted) ...; {}",
                    self.completed_steps[..3].join("; "),
                    self.completed_steps[self.completed_steps.len() - 6..].join("; "),
                )
            } else {
                self.completed_steps.join("; ")
            };
            parts.push(format!(
                "Completed {} step(s): [{summary}]",
                self.completed_steps.len(),
            ));
        }
        match &self.stop_reason {
            ScriptStopReason::Completed => {
                parts.push("Script finished all steps.".into());
            }
            ScriptStopReason::Done => {
                parts.push("Script reported done.".into());
            }
            ScriptStopReason::CheckPoint {
                capability,
                expectation,
            } => {
                let cap = match capability {
                    CheckCapability::Visual => "visual",
                    CheckCapability::Ax => "ax",
                };
                parts.push(format!("Checkpoint ({cap}): verify \"{expectation}\""));
            }
            ScriptStopReason::WaitBoundary { outcome, settled, .. } => {
                let base = outcome.format_terse();
                match outcome {
                    crate::action_verification::WaitOutcome::ScreenChangedWakeup { .. }
                        if *settled =>
                    {
                        parts.push(format!("{base} (settled)"));
                    }
                    crate::action_verification::WaitOutcome::ScreenChangedWakeup { .. } => {
                        parts.push(format!("{base} (still changing)"));
                    }
                    _ => parts.push(base),
                }
            }
            ScriptStopReason::Watch { condition } => {
                parts.push(format!("Watching for: \"{condition}\""));
            }
            ScriptStopReason::ActionFailed { error } => {
                let line_label = self
                    .stopped_at_line
                    .map(|n| format!("line {n}"))
                    .unwrap_or_else(|| "step".into());
                parts.push(format!("Stopped at {line_label}: {error}"));
            }
            ScriptStopReason::Interrupted { reason } => {
                parts.push(format!("Interrupted: {reason}"));
            }
        }
        if !self.remaining_lines.is_empty() {
            parts.push(format!(
                "Remaining unexecuted lines: [{}]",
                self.remaining_lines.join("; ")
            ));
        }
        parts.join(" | ")
    }
}

/// Parses and statically validates a SkydiveScript v1 program.
///
/// Reuses `ui_tars::parse_ui_tars_response` for action lines so coordinate
/// normalization, comma handling, and action construction stay in one place.
/// Splits a response into non-trivial script lines, ignoring blanks, `#` comments,
/// and markdown fences. If the model emits a single compact line chained with
/// ` | ` (e.g. `press ax_1 | drag 100 100 200 200 | done`), expands those segments
/// so they execute as a SkydiveScript instead of failing single-line parsing.
pub fn count_script_lines(raw: &str) -> usize {
    collect_script_lines(raw).len()
}

fn should_split_inline_pipes(line: &str) -> bool {
    if !line.contains(" | ") {
        return false;
    }
    let lower = line.to_ascii_lowercase();
    !(lower.starts_with("reply ")
        || lower.starts_with("ask ")
        || lower.starts_with("type ")
        || lower.starts_with("watch ")
        || lower.starts_with("check ")
        || lower.starts_with("screenshot "))
}

fn collect_script_lines(raw: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (idx, original_line) in raw.lines().enumerate() {
        let trimmed = original_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("```") {
            continue;
        }
        let line_number = idx + 1;
        if should_split_inline_pipes(trimmed) {
            for part in trimmed
                .split(" | ")
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                out.push((line_number, part.to_string()));
            }
        } else {
            out.push((line_number, trimmed.to_string()));
        }
    }
    out
}

pub fn parse_script(
    raw: &str,
    capture: &VisionCapture,
    targets: &[VisualTarget],
) -> Result<SkydiveScript, String> {
    let mut lines = Vec::new();
    for (line_number, trimmed) in collect_script_lines(raw) {
        let stmt = parse_script_line(&trimmed, capture, targets)
            .map_err(|err| format!("line {line_number} (`{trimmed}`): {err}"))?;
        lines.push(ScriptLine {
            line_number,
            raw: trimmed,
            stmt,
        });
    }
    if lines.is_empty() {
        return Err("script is empty".into());
    }
    if lines.len() > MAX_SCRIPT_STEPS {
        return Err("script exceeds the parser's internal safety capacity".into());
    }
    Ok(SkydiveScript { lines })
}

fn parse_script_line(
    line: &str,
    capture: &VisionCapture,
    targets: &[VisualTarget],
) -> Result<ScriptStmt, String> {
    if let Some(rest) = line
        .strip_prefix("confirm ")
        .or_else(|| line.strip_prefix("Confirm "))
    {
        let mut stmt = parse_script_line(rest.trim(), capture, targets)?;
        if let ScriptStmt::Action(ref mut action) = stmt {
            action
                .params
                .insert("requires_confirmation".into(), serde_json::json!(true));
            action.params.insert(
                "confirmation_reason".into(),
                serde_json::json!("Model flagged this step as requiring confirmation"),
            );
        }
        return Ok(stmt);
    }
    let command = line.split_whitespace().next().unwrap_or_default();
    if !crate::ui_tars::is_script_command(command) {
        return Err(format!(
            "`{command}` is not a SkydiveScript statement. Valid statements: {}",
            crate::ui_tars::script_command_reference()
        ));
    }
    let lower = line.to_ascii_lowercase();
    if lower == "screenshot" || lower.starts_with("screenshot ") {
        let raw_arg = if lower == "screenshot" {
            ""
        } else {
            line["screenshot".len()..]
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .trim()
        };
        let arg_lower = raw_arg.to_ascii_lowercase();
        if arg_lower == "mark" {
            return Ok(ScriptStmt::ScreenshotMark);
        }
        let expectation = if raw_arg.is_empty() {
            return Err("bare `screenshot` is invalid; specify a scope: full_screen, focused_app, region X1 Y1 X2 Y2 [PADDING], element AX_ID [PADDING], mark, or diff".into());
        } else if arg_lower == "diff" {
            "__diff__".to_string()
        } else if matches!(arg_lower.as_str(), "full_screen" | "fullscreen") {
            "__capture_mode__:full_screen".to_string()
        } else if matches!(arg_lower.as_str(), "focused_app" | "focused app" | "app") {
            "__capture_mode__:focused_app".to_string()
        } else if arg_lower == "region" || arg_lower == "coordinates" || arg_lower == "coordinate" {
            return Err("screenshot region expects x1 y1 x2 y2 and optional padding, all in 0..1000".into());
        } else if arg_lower.starts_with("region ") || arg_lower.starts_with("coordinates ") || arg_lower.starts_with("coordinate ") {
            let prefix_len = if arg_lower.starts_with("region ") {
                "region ".len()
            } else if arg_lower.starts_with("coordinates ") {
                "coordinates ".len()
            } else {
                "coordinate ".len()
            };
            let rest = &raw_arg[prefix_len..];
            let (coords, padding) = parse_screenshot_coordinates(rest)
                .ok_or_else(|| "screenshot region expects x1 y1 x2 y2 and optional padding, all in 0..1000".to_string())?;
            format!(
                "__capture_crop__:{:.1},{:.1},{:.1},{:.1}:padding={:.1}",
                coords[0], coords[1], coords[2], coords[3], padding
            )
        } else if matches!(arg_lower.as_str(), "element" | "dom" | "dom item" | "ax item") {
            return Err("screenshot element expects an AX/DOM element ID and optional padding from 0 to 250".into());
        } else if arg_lower.starts_with("element ") || arg_lower.starts_with("dom item ") || arg_lower.starts_with("dom ") || arg_lower.starts_with("ax item ") {
            let prefix_len = if arg_lower.starts_with("element ") {
                "element ".len()
            } else if arg_lower.starts_with("dom item ") {
                "dom item ".len()
            } else if arg_lower.starts_with("ax item ") {
                "ax item ".len()
            } else {
                "dom ".len()
            };
            let rest = &raw_arg[prefix_len..];
            let mut parts = rest.split_whitespace();
            let id = parts.next().unwrap_or_default();
            let padding_raw = parts.next();
            let padding = match padding_raw {
                Some(value) => value.parse::<f64>().map_err(|_| "screenshot dom item padding must be a number from 0 to 250".to_string())?,
                None => 32.0,
            };
            if !is_screenshot_target_token(id, targets) || !padding.is_finite() || !(0.0..=250.0).contains(&padding) {
                return Err("screenshot dom item expects an AX/DOM element ID and optional padding from 0 to 250".into());
            }
            format!("__capture_dom__:{id}:padding={padding:.1}")
        } else if let Some(coords) = parse_screenshot_crop_coords(raw_arg) {
            let padded = expand_screenshot_crop(coords, 32.0);
            format!(
                "__capture_crop__:{:.1},{:.1},{:.1},{:.1}:padding=32",
                padded[0], padded[1], padded[2], padded[3]
            )
        } else if is_screenshot_target_token(raw_arg, targets) {
            format!("__crop_target__:{raw_arg}")
        } else {
            // Backwards compatibility: older prompts used a free-form reason such as
            // "screenshot verify dialog opened". Keep the reason explicit internally
            // so it remains a requested checkpoint without changing its public syntax.
            format!("__capture_reason__:{raw_arg}")
        };
        return Ok(ScriptStmt::Check {
            capability: CheckCapability::Visual,
            expectation,
        });
    }
    if let Some(after) = lower.strip_prefix("check ") {
        let rest = &line[6..];
        let (capability, expectation_raw) = if after.starts_with("visual ") {
            (CheckCapability::Visual, rest[7..].trim())
        } else if after.starts_with("ax ") {
            (CheckCapability::Ax, rest[3..].trim())
        } else {
            return Err("check expects `visual <expectation>` or `ax <expectation>`".into());
        };
        let expectation = expectation_raw
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        if expectation.is_empty() {
            return Err("check expectation cannot be empty".into());
        }
        return Ok(ScriptStmt::Check {
            capability,
            expectation,
        });
    }
    if let Some(after) = lower.strip_prefix("assert ") {
        let after_trim = after.trim();
        let rest = line["assert ".len()..].trim();
        let assertion = if after_trim == "changed" {
            ScriptAssert::Changed
        } else if after_trim == "focused" {
            ScriptAssert::Focused
        } else if after_trim.starts_with("diff ") {
            let coords = parse_screenshot_crop_coords(rest[5..].trim())
                .ok_or_else(|| "assert diff expects 4 coordinates: `assert diff X1 Y1 X2 Y2`".to_string())?;
            ScriptAssert::Diff(coords)
        } else if after_trim.starts_with("has ") {
            let needle = rest[4..]
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .trim()
                .to_string();
            if needle.is_empty() {
                return Err("assert has expectation cannot be empty".into());
            }
            ScriptAssert::HasText(needle)
        } else {
            return Err("assert expects `changed`, `focused`, `has \"TEXT\"`, or `diff X1 Y1 X2 Y2`".into());
        };
        return Ok(ScriptStmt::Assert(assertion));
    }

    if let Some(_after) = lower.strip_prefix("wait ") {
        let rest = line["wait ".len()..].trim();
        let rest_lower = rest.to_ascii_lowercase();
        if rest_lower == "full_screen" || rest_lower.starts_with("full_screen ") {
            let tail = rest["full_screen".len()..].trim();
            let timeout_secs = if tail.is_empty() {
                None
            } else {
                Some(
                    tail.parse::<f64>()
                        .map_err(|_| "wait full_screen timeout must be a positive number of seconds".to_string())?,
                )
            };
            let wait_spec = crate::action_verification::WaitSpec::full_screen(timeout_secs)?;
            return Ok(ScriptStmt::Wait(wait_spec));
        }
        if rest_lower == "focused_app" || rest_lower.starts_with("focused_app ") {
            let tail = rest["focused_app".len()..].trim();
            let timeout_secs = if tail.is_empty() {
                None
            } else {
                Some(
                    tail.parse::<f64>()
                        .map_err(|_| "wait focused_app timeout must be a positive number of seconds".to_string())?,
                )
            };
            let wait_spec = crate::action_verification::WaitSpec::focused_app(timeout_secs)?;
            return Ok(ScriptStmt::Wait(wait_spec));
        }
        // Canonical `wait region_text` (OCR text diff only) and `wait region` (with `wait diff` alias).
        let (region_tail, text_only) = if let Some(_) = rest_lower.strip_prefix("region_text ") {
            (Some(rest["region_text ".len()..].trim()), true)
        } else if let Some(_) = rest_lower.strip_prefix("region ") {
            (Some(rest["region ".len()..].trim()), false)
        } else if let Some(_) = rest_lower.strip_prefix("diff ") {
            (Some(rest["diff ".len()..].trim()), false)
        } else {
            (None, false)
        };
        if let Some(raw_args) = region_tail {
            let parts: Vec<&str> = raw_args
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter(|t| !t.is_empty())
                .collect();
            if parts.len() != 4 && parts.len() != 5 {
                return Err(
                    "wait region expects `wait region X1 Y1 X2 Y2 [TIMEOUT_SECONDS]`".into(),
                );
            }
            let rect: [f64; 4] = [
                parts[0].parse::<f64>().map_err(|_| "wait region expects 4 normalized coordinates (0..1000)".to_string())?,
                parts[1].parse::<f64>().map_err(|_| "wait region expects 4 normalized coordinates (0..1000)".to_string())?,
                parts[2].parse::<f64>().map_err(|_| "wait region expects 4 normalized coordinates (0..1000)".to_string())?,
                parts[3].parse::<f64>().map_err(|_| "wait region expects 4 normalized coordinates (0..1000)".to_string())?,
            ];
            let timeout_secs = if parts.len() == 5 {
                Some(
                    parts[4].parse::<f64>().map_err(|_| {
                        "wait region timeout must be a positive number of seconds".to_string()
                    })?,
                )
            } else {
                None
            };
            let wait_spec = if text_only {
                crate::action_verification::WaitSpec::region_text_change(rect, timeout_secs)?
            } else {
                crate::action_verification::WaitSpec::region_change(rect, timeout_secs)?
            };
            return Ok(ScriptStmt::Wait(wait_spec));
        }
        let seconds = rest
            .parse::<f64>()
            .map_err(|_| "wait expects a finite duration in seconds (0.1..=2.0), `full_screen`, `focused_app`, or `region X1 Y1 X2 Y2 [TIMEOUT]`".to_string())?;
        let wait_spec = crate::action_verification::WaitSpec::fixed_secs(seconds)?;
        return Ok(ScriptStmt::Wait(wait_spec));
    }

    if let Some(_after) = lower.strip_prefix("remember ") {
        let note = line["remember ".len()..]
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        if note.is_empty() {
            return Err("remember note cannot be empty".into());
        }
        return Ok(ScriptStmt::Remember(note));
    }

    if let Some(_after) = lower.strip_prefix("watch ") {
        let condition = line["watch ".len()..]
            .trim()
            .trim_matches('"')
            .trim_matches('\'')
            .trim()
            .to_string();
        if condition.is_empty() {
            return Err("watch condition cannot be empty".into());
        }
        return Ok(ScriptStmt::Watch(condition));
    }

    match parse_ui_tars_response(line, capture, targets)? {
        UiTarsDecision::Execute(action) => Ok(ScriptStmt::Action(action)),
        UiTarsDecision::Wait(duration) => Ok(ScriptStmt::Wait(crate::action_verification::WaitSpec::Fixed { duration_ms: duration.as_millis() as u64 })),
        UiTarsDecision::Finished(_) if command.eq_ignore_ascii_case("done") => Ok(ScriptStmt::Done),
        UiTarsDecision::Finished(_) => Err(format!(
            "`{command}` is a one-shot decision and cannot appear inside a script"
        )),
        UiTarsDecision::Watch(_) | UiTarsDecision::HandBack(_) => Err(format!(
            "`{command}` is a one-shot decision and cannot appear inside a script"
        )),
    }
}

/// Returns true when a screenshot command requests a scoped observation.

pub(crate) fn is_special_screenshot_command(raw: &str) -> bool {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower == "screenshot" {
        return false;
    }
    let Some(rest) = lower.strip_prefix("screenshot ") else {
        return false;
    };
    let arg = rest.trim().trim_matches('"').trim_matches('\'').trim();
    let lower = arg.to_ascii_lowercase();
    if matches!(lower.as_str(), "mark" | "diff" | "full_screen" | "fullscreen" | "focused_app" | "focused app" | "app")
        || lower.starts_with("region ")
        || lower.starts_with("element ")
        || lower.starts_with("coordinates ")
        || lower.starts_with("coordinate ")
        || lower.starts_with("dom item ")
        || lower.starts_with("dom ")
        || lower.starts_with("ax item ")
    {
        return true;
    }
    if parse_screenshot_crop_coords(arg).is_some() {
        return true;
    }
    // Any non-empty free-form argument is a deliberate visual checkpoint.
    // Older prompts used natural-language reasons (which commonly contain spaces),
    // while newer prompts can choose an explicit capture scope.
    !arg.is_empty()
}

fn parse_screenshot_coordinates(raw: &str) -> Option<([f64; 4], f64)> {
    let parts: Vec<&str> = raw
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|part| !part.is_empty() && !part.eq_ignore_ascii_case("padding"))
        .collect();
    if parts.len() < 4 || parts.len() > 5 {
        return None;
    }
    let coords = [
        parts[0].parse::<f64>().ok()?,
        parts[1].parse::<f64>().ok()?,
        parts[2].parse::<f64>().ok()?,
        parts[3].parse::<f64>().ok()?,
    ];
    let padding = match parts.get(4) {
        Some(part) => part.parse::<f64>().ok()?,
        None => 32.0,
    };
    if !coords.iter().all(|v| v.is_finite() && (0.0..=1000.0).contains(v))
        || coords[2] <= coords[0]
        || coords[3] <= coords[1]
        || !padding.is_finite()
        || !(0.0..=250.0).contains(&padding)
    {
        return None;
    }
    Some((expand_screenshot_crop(coords, padding), padding))
}

fn expand_screenshot_crop(rect: [f64; 4], padding: f64) -> [f64; 4] {
    [
        (rect[0] - padding).clamp(0.0, 1000.0),
        (rect[1] - padding).clamp(0.0, 1000.0),
        (rect[2] + padding).clamp(0.0, 1000.0),
        (rect[3] + padding).clamp(0.0, 1000.0),
    ]
}

fn parse_screenshot_crop_coords(raw: &str) -> Option<[f64; 4]> {
    let parts: Vec<&str> = raw
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() != 4 {
        return None;
    }
    let x1 = parts[0].parse::<f64>().ok()?;
    let y1 = parts[1].parse::<f64>().ok()?;
    let x2 = parts[2].parse::<f64>().ok()?;
    let y2 = parts[3].parse::<f64>().ok()?;
    if ![x1, y1, x2, y2]
        .iter()
        .all(|v| v.is_finite() && (0.0..=1000.0).contains(v))
    {
        return None;
    }
    let (lo_x, hi_x) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
    let (lo_y, hi_y) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
    if hi_x - lo_x < 5.0 || hi_y - lo_y < 5.0 {
        return None;
    }
    Some([lo_x, lo_y, hi_x, hi_y])
}

fn is_screenshot_target_token(raw: &str, targets: &[VisualTarget]) -> bool {
    if raw.is_empty() || raw.contains(char::is_whitespace) {
        return false;
    }
    if let Ok(idx) = raw.parse::<usize>() {
        return targets.iter().any(|t| t.index == idx);
    }
    raw.starts_with("el_") || raw.starts_with("ax_") || raw.starts_with("dom_")
}

fn element_label(el: &UiElement) -> Option<&str> {
    el.title
        .as_deref()
        .or(el.label.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Validates a `press <element_id>` target against the latest observed snapshot.
/// If an ID became stale after a DOM/AX re-render mid-script, transparently rebinds
/// to a unique enabled element with the same `(role, label)` from script start.
fn validate_and_rebind_press_target(
    action: &mut Action,
    snapshot: &UiSnapshot,
    initial_labels: &HashMap<String, (String, String)>,
) -> Result<(), String> {
    if action.action != ActionType::PressElement {
        return Ok(());
    }
    let ActionTarget::ElementId { id } = &action.target else {
        return Ok(());
    };
    if let Some(el) = snapshot.elements.iter().find(|e| e.id == *id) {
        if !el.enabled {
            return Err(format!("element `{id}` is disabled"));
        }
        return Ok(());
    }
    if let Some((role, label)) = initial_labels.get(id) {
        let matches: Vec<&UiElement> = snapshot
            .elements
            .iter()
            .filter(|e| e.enabled && e.role == *role && element_label(e) == Some(label.as_str()))
            .collect();
        if matches.len() == 1 {
            let fresh_id = matches[0].id.clone();
            action.target = ActionTarget::ElementId { id: fresh_id };
            return Ok(());
        }
    }
    Err(format!("element `{id}` not found in current AX snapshot"))
}

/// Executes a validated SkydiveScript sequentially through `AgentExecutor`.
///
/// Stops immediately on the first interrupt, failed/unverified action, `check`
/// checkpoint, or `done`, returning completed steps and remaining lines so the
/// caller can replan or resume cleanly.
pub async fn run_script<B: NativeBridge>(
    exec: &mut AgentExecutor<B>,
    script: &SkydiveScript,
) -> ScriptOutcome {
    run_script_with_mark(exec, script, None).await
}

fn snapshot_ax_state(
    snapshot: Option<&crate::schema::UiSnapshot>,
) -> HashMap<String, (String, bool, String, bool)> {
    let Some(snap) = snapshot else {
        return HashMap::new();
    };
    snap.elements
        .iter()
        .filter_map(|el| {
            let label = element_label(el).unwrap_or("").trim().to_string();
            let val = el.value.as_deref().unwrap_or("").trim().to_string();
            if label.is_empty() && !el.focused && val.is_empty() {
                None
            } else {
                let name = if label.is_empty() { el.role.clone() } else { label };
                Some((el.id.clone(), (name, el.focused, val, el.enabled)))
            }
        })
        .collect()
}

fn format_ax_delta(
    before: &HashMap<String, (String, bool, String, bool)>,
    after: &HashMap<String, (String, bool, String, bool)>,
) -> String {
    let mut changes: Vec<String> = Vec::new();
    for (id, (name, focused, val, enabled)) in after {
        if let Some((_, prev_focused, prev_val, prev_enabled)) = before.get(id) {
            if *focused && !*prev_focused {
                changes.push(format!("focus -> \"{name}\""));
            }
            if val != prev_val {
                let short_old: String = prev_val.chars().take(24).collect();
                let short_new: String = val.chars().take(24).collect();
                changes.push(format!("\"{name}\": \"{short_old}\" -> \"{short_new}\""));
            }
            if *enabled != *prev_enabled {
                changes.push(format!("\"{name}\" {}", if *enabled { "enabled" } else { "disabled" }));
            }
        } else if *focused {
            changes.push(format!("focus -> \"{name}\""));
        }
        if changes.len() >= 3 {
            break;
        }
    }
    if changes.is_empty() {
        "no AX change".to_string()
    } else {
        changes.join("; ")
    }
}

pub(crate) fn build_verification_rule_input(
    action: &Action,
    before_snapshot: Option<&UiSnapshot>,
    has_marked_frame: bool,
) -> crate::action_verification::VerificationRuleInput {
    use crate::action_verification::{
        AccessibilityCapabilities, CoordinateFrame, ObservationKind, ObservationReference,
        TargetIdentity, VerificationRuleInput, WindowIdentity,
    };

    let owning_window = before_snapshot
        .map(WindowIdentity::from)
        .unwrap_or_else(|| WindowIdentity {
            app_name: String::new(),
            bundle_id: String::new(),
            pid: 0,
            window_title: None,
            window_bounds: None,
        });

    let (target_identity, ax_capabilities) = match &action.target {
        ActionTarget::ElementId { id } => {
            if let Some(el) = before_snapshot.and_then(|s| s.elements.iter().find(|e| e.id == *id)) {
                (
                    TargetIdentity::AxElement {
                        element_id: el.id.clone(),
                        role: el.role.clone(),
                        bounds: el.bounds,
                        owning_window: owning_window.clone(),
                    },
                    Some(AccessibilityCapabilities::from(el)),
                )
            } else {
                (TargetIdentity::None, None)
            }
        }
        ActionTarget::Coordinates { x, y } => {
            if let Some(el) =
                before_snapshot.and_then(|s| crate::verification_resolver::hit_test_ax_element(s, *x, *y))
            {
                (
                    TargetIdentity::AxElement {
                        element_id: el.id.clone(),
                        role: el.role.clone(),
                        bounds: el.bounds,
                        owning_window: owning_window.clone(),
                    },
                    Some(AccessibilityCapabilities::from(el)),
                )
            } else {
                let wb = before_snapshot.and_then(|s| s.window_bounds);
                let frame = CoordinateFrame::normalized_window(
                    wb.map(|b| b.width).unwrap_or(1000.0).max(1.0),
                    wb.map(|b| b.height).unwrap_or(800.0).max(1.0),
                );
                (
                    TargetIdentity::OpaqueCanvas {
                        region: None,
                        frame,
                    },
                    None,
                )
            }
        }
        _ => (TargetIdentity::None, None),
    };

    let baseline_observation = if has_marked_frame {
        Some(ObservationReference {
            generation: 0,
            timestamp_ms: before_snapshot.map(|s| s.timestamp_ms).unwrap_or(0),
            kind: ObservationKind::Screenshot,
        })
    } else {
        before_snapshot.map(|s| ObservationReference {
            generation: 0,
            timestamp_ms: s.timestamp_ms,
            kind: ObservationKind::AccessibilitySnapshot,
        })
    };

    VerificationRuleInput {
        action: action.clone(),
        target_identity,
        ax_capabilities,
        baseline_observation,
        owning_window,
        coordinate_frame: None,
        visual_region: None,
    }
}

pub async fn run_script_with_mark<B: NativeBridge>(
    exec: &mut AgentExecutor<B>,
    script: &SkydiveScript,
    mut marked_frame: Option<&mut Option<VisionCapture>>,
) -> ScriptOutcome {
    let mut completed_steps = Vec::new();
    let total = script.lines.len();
    let mut last_action_changed = false;
    let mut last_ax_delta = String::new();
    let mut last_pointer_norm: Option<(f64, f64)> = None;
    let initial_labels: HashMap<String, (String, String)> = exec
        .cache()
        .current()
        .map(|snap| {
            snap.elements
                .iter()
                .filter_map(|el| {
                    element_label(el).map(|lbl| (el.id.clone(), (el.role.clone(), lbl.to_string())))
                })
                .collect()
        })
        .unwrap_or_default();

    for (idx, item) in script.lines.iter().enumerate() {
        let remaining = |start: usize| -> Vec<String> {
            script.lines[start..total]
                .iter()
                .map(|l| l.raw.clone())
                .collect()
        };

        if let Err(reason) = exec.interrupts().check() {
            return ScriptOutcome {
                completed_steps,
                stop_reason: ScriptStopReason::Interrupted {
                    reason: reason.to_string(),
                },
                stopped_at_line: Some(item.line_number),
                remaining_lines: remaining(idx),
            };
        }

        match &item.stmt {
            ScriptStmt::Done => {
                return ScriptOutcome {
                    completed_steps,
                    stop_reason: ScriptStopReason::Done,
                    stopped_at_line: Some(item.line_number),
                    remaining_lines: remaining(idx + 1),
                };
            }
            ScriptStmt::Wait(spec) => {
                let target_pid = exec.cache().current().map(|snap| snap.pid);
                let wait_result = crate::wait_coordinator::execute_wait(
                    exec.bridge(),
                    exec.interrupts(),
                    target_pid,
                    spec,
                    crate::wait_coordinator::WaitDebounceConfig::default(),
                )
                .await;
                if let Some(fresh) = wait_result.fresh_capture.clone() {
                    if let Some(slot) = marked_frame.as_mut() {
                        **slot = Some(fresh);
                    }
                }
                completed_steps.push(format!("{} ({})", item.raw, wait_result.format_feedback()));
                // Every wait is a planning boundary: stop the script and return to the planner
                // so no subsequent line executes against state that changed while waiting.
                return ScriptOutcome {
                    completed_steps,
                    stop_reason: ScriptStopReason::WaitBoundary {
                        spec: wait_result.spec,
                        outcome: wait_result.outcome,
                        settled: wait_result.settled,
                    },
                    stopped_at_line: Some(item.line_number),
                    remaining_lines: remaining(idx + 1),
                };
            }
            ScriptStmt::ScreenshotMark => {
                if let Some(slot) = marked_frame.as_deref_mut() {
                    let target_pid = exec.cache().current().map(|snapshot| snapshot.pid);
                    match exec
                        .bridge()
                        .capture_ocr_for_pid_with_image_timeout(
                            true,
                            target_pid,
                            Duration::from_secs(3),
                        )
                        .await
                    {
                        Ok(capture) => {
                            println!("[Screenshot] Marked baseline frame");
                            *slot = Some(capture);
                        }
                        Err(error) => {
                            return ScriptOutcome {
                                completed_steps,
                                stop_reason: ScriptStopReason::ActionFailed {
                                    error: format!("screenshot mark failed: {error}"),
                                },
                                stopped_at_line: Some(item.line_number),
                                remaining_lines: remaining(idx),
                            };
                        }
                    }
                }
                completed_steps.push(item.raw.clone());
            }
            ScriptStmt::Check {
                capability,
                expectation,
            } => {
                return ScriptOutcome {
                    completed_steps,
                    stop_reason: ScriptStopReason::CheckPoint {
                        capability: capability.clone(),
                        expectation: expectation.clone(),
                    },
                    stopped_at_line: Some(item.line_number),
                    remaining_lines: remaining(idx + 1),
                };
            }
            ScriptStmt::Watch(condition) => {
                return ScriptOutcome {
                    completed_steps,
                    stop_reason: ScriptStopReason::Watch {
                        condition: condition.clone(),
                    },
                    stopped_at_line: Some(item.line_number),
                    remaining_lines: remaining(idx + 1),
                };
            }
            ScriptStmt::Assert(assertion) => {
                let fail_msg = match assertion {
                    ScriptAssert::Changed => {
                        if last_action_changed {
                            None
                        } else {
                            Some(if last_ax_delta.is_empty() {
                                "assert changed failed: previous action did not produce a verified change".to_string()
                            } else {
                                format!("assert changed failed: previous action did not produce a verified change (last AX delta: {last_ax_delta})")
                            })
                        }
                    }
                    ScriptAssert::Focused => {
                        let has_focused_input = exec
                            .cache()
                            .current()
                            .map(|snap| {
                                snap.elements.iter().any(|el| {
                                    let role = el.role.to_ascii_lowercase();
                                    el.focused
                                        && (role.contains("textfield")
                                            || role.contains("textarea")
                                            || role.contains("textbox")
                                            || role.contains("combobox")
                                            || role.contains("searchfield"))
                                })
                            })
                            .unwrap_or(false);
                        if has_focused_input {
                            None
                        } else {
                            {
                            let actual = exec
                                .cache()
                                .current()
                                .and_then(|snap| snap.elements.iter().find(|el| el.focused))
                                .map(|el| {
                                    let lbl = element_label(el).unwrap_or("");
                                    format!("\"{lbl}\" (role: {})", el.role)
                                })
                                .unwrap_or_else(|| "none".to_string());
                            Some(format!("assert focused failed: no text input is focused (currently focused: {actual})"))
                        }
                        }
                    }
                    ScriptAssert::Diff(rect) => {
                        let baseline = marked_frame.as_deref().and_then(|slot| slot.as_ref());
                        let Some(prev) = baseline else {
                            let error = "assert diff failed: no baseline frame; call `screenshot mark` first".to_string();
                            return ScriptOutcome {
                                completed_steps,
                                stop_reason: ScriptStopReason::ActionFailed { error },
                                stopped_at_line: Some(item.line_number),
                                remaining_lines: remaining(idx),
                            };
                        };
                        let target_pid = exec.cache().current().map(|snap| snap.pid);
                        match exec
                            .bridge()
                            .capture_ocr_for_pid_with_image_timeout(true, target_pid, Duration::from_secs(2))
                            .await
                        {
                            Ok(after) => match crate::loop_runner::region_pixels_changed(prev, &after, *rect) {
                                Some(true) => None,
                                Some(false) => Some(format!(
                                    "assert diff failed: no pixel change inside [{:.0},{:.0},{:.0},{:.0}]",
                                    rect[0], rect[1], rect[2], rect[3]
                                )),
                                None => Some("assert diff failed: could not decode baseline/current frame".to_string()),
                            },
                            Err(err) => Some(format!("assert diff failed: screenshot capture error: {err}")),
                        }
                    }
                    ScriptAssert::HasText(needle) => {
                        let needle_lower = needle.to_ascii_lowercase();
                        let found = exec
                            .cache()
                            .current()
                            .map(|snap| {
                                snap.elements.iter().any(|el| {
                                    element_label(el)
                                        .is_some_and(|lbl| lbl.to_ascii_lowercase().contains(&needle_lower))
                                        || el.value.as_deref()
                                            .is_some_and(|v| v.to_ascii_lowercase().contains(&needle_lower))
                                })
                            })
                            .unwrap_or(false);
                        if found {
                            None
                        } else {
                            {
                            let actual_val = exec
                                .cache()
                                .current()
                                .and_then(|snap| {
                                    snap.elements
                                        .iter()
                                        .find(|el| el.focused && el.value.as_deref().is_some_and(|v| !v.is_empty()))
                                        .and_then(|el| el.value.as_deref())
                                })
                                .map(|v| {
                                    let short: String = v.chars().take(80).collect();
                                    format!(" (focused field currently has: \"{short}\")")
                                })
                                .unwrap_or_default();
                            Some(format!("assert has failed: no AX element contains \"{needle}\"{actual_val}"))
                        }
                        }
                    }
                };
                if let Some(error) = fail_msg {
                    return ScriptOutcome {
                        completed_steps,
                        stop_reason: ScriptStopReason::ActionFailed { error },
                        stopped_at_line: Some(item.line_number),
                        remaining_lines: remaining(idx),
                    };
                }
                completed_steps.push(item.raw.clone());
            }
            ScriptStmt::Remember(note) => {
                println!("[Remember] {note}");
                completed_steps.push(item.raw.clone());
            }
            ScriptStmt::Action(action) => {
                let mut resolved_action = action.clone();
                // Track the most recent normalized click/double point so `type focused`
                // can verify text with a fast cropped OCR check on that exact region.
                if matches!(resolved_action.action, ActionType::MouseClick) {
                    let parts: Vec<&str> = item.raw.split_whitespace().collect();
                    if parts.len() >= 3
                        && (parts[0].eq_ignore_ascii_case("click")
                            || parts[0].eq_ignore_ascii_case("double"))
                    {
                        if let (Ok(x), Ok(y)) = (parts[1].parse::<f64>(), parts[2].parse::<f64>()) {
                            if x.is_finite() && y.is_finite() && (0.0..=1000.0).contains(&x) && (0.0..=1000.0).contains(&y) {
                                last_pointer_norm = Some((x, y));
                            }
                        }
                    }
                } else if resolved_action.action == ActionType::TypeText {
                    if let Some((cx, cy)) = last_pointer_norm {
                        let x1 = (cx - 140.0).clamp(0.0, 1000.0);
                        let y1 = (cy - 70.0).clamp(0.0, 1000.0);
                        let x2 = (cx + 140.0).clamp(0.0, 1000.0);
                        let y2 = (cy + 70.0).clamp(0.0, 1000.0);
                        if x2 > x1 && y2 > y1 {
                            resolved_action.params.insert(
                                "verify_crop_rect".into(),
                                serde_json::json!([x1, y1, x2, y2]),
                            );
                        }
                    }
                }
                if resolved_action.action == ActionType::OpenApp {
                    if let Some(target_raw) = resolved_action
                        .params
                        .get("open_target")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                    {
                        let matched_bundle = crate::router::cached_list_apps(exec.bridge())
                            .await
                            .ok()
                            .and_then(|apps| crate::router::match_installed_app(&target_raw, &apps))
                            .map(|app| app.bundle_id);
                        if let Some(bundle_id) = matched_bundle {
                            println!(
                                "[Open] Matched installed app '{}' -> {}",
                                target_raw, bundle_id
                            );
                            resolved_action.target = crate::schema::ActionTarget::App { bundle_id };
                            resolved_action.params.remove("open_target");
                        } else if let Some(direct_url) = crate::router::extract_web_url(&target_raw)
                        {
                            println!(
                                "[Open] Matched direct URL '{}' -> {}",
                                target_raw, direct_url
                            );
                            resolved_action.action = ActionType::OpenUrl;
                            resolved_action.target = crate::schema::ActionTarget::App {
                                bundle_id: "com.apple.Safari".into(),
                            };
                            resolved_action.params.remove("open_target");
                            resolved_action
                                .params
                                .insert("url".into(), serde_json::json!(direct_url));
                        }
                    }
                }
                if let Some(snapshot) = exec.cache().current() {
                    if let Err(error) = validate_and_rebind_press_target(
                        &mut resolved_action,
                        snapshot,
                        &initial_labels,
                    ) {
                        return ScriptOutcome {
                            completed_steps,
                            stop_reason: ScriptStopReason::ActionFailed { error },
                            stopped_at_line: Some(item.line_number),
                            remaining_lines: remaining(idx),
                        };
                    }
                }
                let mut resolved_action = resolved_action;
                crate::risk_gate::annotate_if_risky(&mut resolved_action, exec.cache().current())
                    .await;
                if item.raw.trim().eq_ignore_ascii_case("key escape") {
                    let has_focused_input = exec
                        .cache()
                        .current()
                        .map(|snap| {
                            snap.elements.iter().any(|el| {
                                let role = el.role.to_ascii_lowercase();
                                el.focused
                                    && (role.contains("textfield")
                                        || role.contains("textarea")
                                        || role.contains("textbox")
                                        || role.contains("combobox")
                                        || role.contains("searchfield"))
                            })
                        })
                        .unwrap_or(false);
                    if !has_focused_input {
                        println!("[KeyGuard] Skipping key escape: no text input focused");
                        completed_steps.push(format!("{} (skipped: no text input focused)", item.raw));
                        continue;
                    }
                }
                let ax_before = snapshot_ax_state(exec.cache().current());
                let has_marked_frame = marked_frame
                    .as_deref()
                    .and_then(|slot| slot.as_ref())
                    .is_some();
                let rule_input = build_verification_rule_input(
                    &resolved_action,
                    exec.cache().current(),
                    has_marked_frame,
                );
                let decision = crate::verification_resolver::resolve_contract(&rule_input);
                let action_id = resolved_action.id.clone();
                let result = exec.execute(resolved_action).await;
                let ax_after = snapshot_ax_state(exec.cache().current());
                last_ax_delta = format_ax_delta(&ax_before, &ax_after);

                let error_text = result.error.as_deref().unwrap_or("");
                let dispatch = if result.success
                    || error_text.contains("No accessibility or visual screen change")
                    || error_text.contains("No target field contains")
                {
                    crate::action_verification::DispatchStatus::Accepted
                } else {
                    crate::action_verification::DispatchStatus::Failed
                };

                let action_outcome = if let Some(contract) = &decision.contract {
                    crate::verification_resolver::evaluate_contract(
                        contract,
                        dispatch,
                        result.execution_ms,
                        result.verification_ms,
                        exec.cache().current(),
                        None,
                    )
                } else {
                    let verification = match decision.availability {
                        crate::action_verification::VerificationAvailability::NotApplicable => {
                            crate::action_verification::ActionVerificationStatus::NotApplicable
                        }
                        _ => crate::action_verification::ActionVerificationStatus::Unavailable,
                    };
                    crate::action_verification::ActionOutcome {
                        action_id,
                        dispatch,
                        verification,
                        execution_ms: result.execution_ms,
                        verification_ms: result.verification_ms,
                    }
                };

                let feedback_label =
                    crate::verification_resolver::format_outcome_for_model(&item.raw, &action_outcome);

                if action_outcome.dispatch == crate::action_verification::DispatchStatus::Failed {
                    let error = result
                        .error
                        .unwrap_or_else(|| "action dispatch failed".into());
                    return ScriptOutcome {
                        completed_steps,
                        stop_reason: ScriptStopReason::ActionFailed { error },
                        stopped_at_line: Some(item.line_number),
                        remaining_lines: remaining(idx),
                    };
                }

                if !result.success || !result.verified {
                    let has_later_visual_check = script.lines[idx + 1..].iter().any(|l| {
                        matches!(
                            l.stmt,
                            ScriptStmt::Check {
                                capability: CheckCapability::Visual,
                                ..
                            }
                        )
                    });
                    let next_is_escape = script
                        .lines
                        .get(idx + 1)
                        .is_some_and(|l| l.raw.trim().eq_ignore_ascii_case("key escape"));
                    let allow_continue = matches!(
                        action_outcome.verification,
                        crate::action_verification::ActionVerificationStatus::Confirmed
                            | crate::action_verification::ActionVerificationStatus::EffectObserved
                            | crate::action_verification::ActionVerificationStatus::NotObserved
                            | crate::action_verification::ActionVerificationStatus::Indeterminate
                            | crate::action_verification::ActionVerificationStatus::Unavailable
                            | crate::action_verification::ActionVerificationStatus::NotApplicable
                    ) || (action.action == ActionType::TypeText
                        && next_is_escape
                        && has_later_visual_check);
                    if allow_continue {
                        last_action_changed = action_outcome.is_semantically_confirmed();
                        completed_steps.push(format!("{feedback_label} [{last_ax_delta}]"));
                        continue;
                    }
                    let error = result
                        .error
                        .unwrap_or_else(|| "action produced no verified change".into());
                    return ScriptOutcome {
                        completed_steps,
                        stop_reason: ScriptStopReason::ActionFailed { error },
                        stopped_at_line: Some(item.line_number),
                        remaining_lines: remaining(idx),
                    };
                }
                last_action_changed = result.verified;
                completed_steps.push(format!("{feedback_label} [{last_ax_delta}]"));
            }
        }
    }

    ScriptOutcome {
        completed_steps,
        stop_reason: ScriptStopReason::Completed,
        stopped_at_line: None,
        remaining_lines: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capture() -> VisionCapture {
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
    fn screenshot_commands_select_capture_scope_and_padded_region() {
        let full = parse_script("screenshot full_screen", &capture(), &[]).unwrap();
        assert!(matches!(
            &full.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_mode__:full_screen"
        ));

        let focused = parse_script("screenshot focused_app", &capture(), &[]).unwrap();
        assert!(matches!(
            &focused.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_mode__:focused_app"
        ));

        let region = parse_script("screenshot coordinates 200 300 400 500 20", &capture(), &[]).unwrap();
        assert!(matches!(
            &region.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_crop__:180.0,280.0,420.0,520.0:padding=20.0"
        ));

        let dom = parse_script("screenshot dom item ax_123 48", &capture(), &[]).unwrap();
        assert!(matches!(
            &dom.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_dom__:ax_123:padding=48.0"
        ));

        assert!(parse_script("screenshot", &capture(), &[]).is_err());

        let canonical_region = parse_script("screenshot region 200 300 400 500 20", &capture(), &[]).unwrap();
        assert!(matches!(
            &canonical_region.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_crop__:180.0,280.0,420.0,520.0:padding=20.0"
        ));

        let canonical_element = parse_script("screenshot element ax_123 48", &capture(), &[]).unwrap();
        assert!(matches!(
            &canonical_element.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_dom__:ax_123:padding=48.0"
        ));

        let mixed_case = parse_script("Screenshot COORDINATES 200 300 400 500 Padding 16", &capture(), &[]).unwrap();
        assert!(matches!(
            &mixed_case.lines[0].stmt,
            ScriptStmt::Check { expectation, .. } if expectation == "__capture_crop__:184.0,284.0,416.0,516.0:padding=16.0"
        ));

        assert!(parse_script(
            "screenshot coordinates 200 300 400 500 invalid",
            &capture(),
            &[]
        ).is_err());
    }

    #[test]
    fn parses_multiline_script_with_comments_fences_and_check() {
        let raw = r#"```
# Draw Client box
press ax_rect
drag 150,300 320,420
click 200,350
type Client
check visual "Client box with label is visible"
done
```"#;
        let script = parse_script(raw, &capture(), &[]).unwrap();
        assert_eq!(script.lines.len(), 6);
        assert!(matches!(
            script.lines[0].stmt,
            ScriptStmt::Action(ref a) if a.action == ActionType::PressElement
        ));
        assert!(matches!(
            script.lines[1].stmt,
            ScriptStmt::Action(ref a) if a.action == ActionType::MouseDrag
        ));
        assert!(matches!(
            script.lines[4].stmt,
            ScriptStmt::Check {
                capability: CheckCapability::Visual,
                ref expectation,
            } if expectation == "Client box with label is visible"
        ));
        assert!(matches!(script.lines[5].stmt, ScriptStmt::Done));
    }

    #[test]
    fn rejects_empty_oversized_and_invalid_scripts() {
        assert!(parse_script("# only comment\n\n", &capture(), &[]).is_err());

        let too_long = (0..=MAX_SCRIPT_STEPS)
            .map(|_| "wait 0.2")
            .collect::<Vec<_>>()
            .join("\n");
        assert!(parse_script(&too_long, &capture(), &[]).is_err());

        let err = parse_script("click 100 100\ncheck bogus thing", &capture(), &[]).unwrap_err();
        assert!(err.contains("line 2"));
    }

    #[test]
    fn rejects_one_shot_decisions_inside_scripts() {
        for raw in [
            "reply The diagram is complete",
            "ask Which app?",
            "watch the page changes",
            "tier1 return to text planner",
        ] {
            let error = parse_script(raw, &capture(), &[]).unwrap_err();
            assert!(
                error.contains("not a SkydiveScript statement"),
                "{raw}: {error}"
            );
        }
    }

    #[test]
    fn configured_script_ceiling_is_ten_thousand() {
        assert_eq!(MAX_SCRIPT_STEPS, 10_000);
    }

    #[test]
    fn formats_partial_outcome_feedback_with_remaining_lines() {
        let outcome = ScriptOutcome {
            completed_steps: vec!["press ax_rect".into()],
            stop_reason: ScriptStopReason::ActionFailed {
                error: "no visual change".into(),
            },
            stopped_at_line: Some(2),
            remaining_lines: vec!["drag 150 300 320 420".into(), "type Client".into()],
        };
        let fb = outcome.format_feedback();
        assert!(fb.contains("Completed 1 step(s)"));
        assert!(fb.contains("Stopped at line 2: no visual change"));
        assert!(fb.contains("Remaining unexecuted lines: [drag 150 300 320 420; type Client]"));
    }

    #[test]
    fn splits_inline_pipe_chained_script_but_not_reply() {
        let raw = "press ax_rect | drag 150 300 300 400 | type Client | done";
        assert_eq!(count_script_lines(raw), 4);
        let script = parse_script(raw, &capture(), &[]).unwrap();
        assert_eq!(script.lines.len(), 4);
        assert!(matches!(script.lines[3].stmt, ScriptStmt::Done));

        let reply = "reply A | B | C";
        assert_eq!(count_script_lines(reply), 1);
    }

    #[test]
    fn parses_screenshot_statement_as_visual_checkpoint() {
        let raw = "click 100 100\nscreenshot verify dialog opened\nwait 0.2";
        let script = parse_script(raw, &capture(), &[]).unwrap();
        assert_eq!(script.lines.len(), 3);
        assert!(matches!(
            script.lines[1].stmt,
            ScriptStmt::Check {
                capability: CheckCapability::Visual,
                ref expectation,
            } if expectation == "__capture_reason__:verify dialog opened"
        ));

        assert!(is_special_screenshot_command("screenshot verify dialog opened"));

        assert!(parse_script("screenshot", &capture(), &[]).is_err());
        assert!(!is_special_screenshot_command("screenshot"));
    }
}
