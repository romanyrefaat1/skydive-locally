use crate::bridge::NativeBridge;
use crate::executor::AgentExecutor;
use crate::schema::{Action, ActionTarget, ActionType, UiSnapshot, VisionCapture};
use crate::ui_tars::{parse_ui_tars_response, UiTarsDecision, VisualTarget};
use std::time::Duration;

pub const MAX_SCRIPT_STEPS: usize = 12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckCapability {
    Visual,
    Ax,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScriptStmt {
    Action(Action),
    Wait(Duration),
    Check {
        capability: CheckCapability,
        expectation: String,
    },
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScriptStopReason {
    Completed,
    Done,
    CheckPoint {
        capability: CheckCapability,
        expectation: String,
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
            parts.push(format!(
                "Completed {} step(s): [{}]",
                self.completed_steps.len(),
                self.completed_steps.join("; ")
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
                self.remaining_lines.join(" | ")
            ));
        }
        parts.join(" | ")
    }
}

/// Parses and statically validates a SkydiveScript v1 program.
///
/// Reuses `ui_tars::parse_ui_tars_response` for action lines so coordinate
/// normalization, comma handling, and action construction stay in one place.
pub fn parse_script(
    raw: &str,
    capture: &VisionCapture,
    targets: &[VisualTarget],
) -> Result<SkydiveScript, String> {
    let mut lines = Vec::new();
    for (idx, original_line) in raw.lines().enumerate() {
        let trimmed = original_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with("```") {
            continue;
        }
        let line_number = idx + 1;
        let stmt = parse_script_line(trimmed, capture, targets)
            .map_err(|err| format!("line {line_number} (`{trimmed}`): {err}"))?;
        lines.push(ScriptLine {
            line_number,
            raw: trimmed.to_string(),
            stmt,
        });
    }
    if lines.is_empty() {
        return Err("script is empty".into());
    }
    if lines.len() > MAX_SCRIPT_STEPS {
        return Err(format!(
            "script has {} steps (max {MAX_SCRIPT_STEPS})",
            lines.len()
        ));
    }
    Ok(SkydiveScript { lines })
}

fn parse_script_line(
    line: &str,
    capture: &VisionCapture,
    targets: &[VisualTarget],
) -> Result<ScriptStmt, String> {
    let lower = line.to_ascii_lowercase();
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

    match parse_ui_tars_response(line, capture, targets)? {
        UiTarsDecision::Execute(action) => Ok(ScriptStmt::Action(action)),
        UiTarsDecision::Wait(duration) => Ok(ScriptStmt::Wait(duration)),
        UiTarsDecision::Finished(_) => Ok(ScriptStmt::Done),
        UiTarsDecision::Watch(_) | UiTarsDecision::HandBack(_) => {
            Err("unsupported statement inside script; use `check visual|ax \"...\"`".into())
        }
    }
}

/// Validates a `press <element_id>` target against the latest observed snapshot.
fn validate_press_target(action: &Action, snapshot: &UiSnapshot) -> Result<(), String> {
    if action.action != ActionType::PressElement {
        return Ok(());
    }
    let ActionTarget::ElementId { id } = &action.target else {
        return Ok(());
    };
    let Some(el) = snapshot.elements.iter().find(|e| e.id == *id) else {
        return Err(format!("element `{id}` not found in current AX snapshot"));
    };
    if !el.enabled {
        return Err(format!("element `{id}` is disabled"));
    }
    Ok(())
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
    let mut completed_steps = Vec::new();
    let total = script.lines.len();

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
                stop_reason: ScriptStopReason::Interrupted { reason: reason.to_string() },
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
            ScriptStmt::Wait(duration) => {
                tokio::time::sleep(*duration).await;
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
            ScriptStmt::Action(action) => {
                if let Some(snapshot) = exec.cache().current() {
                    if let Err(error) = validate_press_target(action, snapshot) {
                        return ScriptOutcome {
                            completed_steps,
                            stop_reason: ScriptStopReason::ActionFailed { error },
                            stopped_at_line: Some(item.line_number),
                            remaining_lines: remaining(idx),
                        };
                    }
                }
                let result = exec.execute(action.clone()).await;
                if !result.success || !result.verified {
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
                completed_steps.push(item.raw.clone());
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
        assert!(fb.contains("Remaining unexecuted lines: [drag 150 300 320 420 | type Client]"));
    }
}
