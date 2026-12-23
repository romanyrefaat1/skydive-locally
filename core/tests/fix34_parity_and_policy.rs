//! Regression tests for Fixes 3+4: `check ax|visual` compact parser parity and
//! trailing-DSL recovery when a planner emits brief prose before valid commands.

use agent_core::planner::parse_plan_json;
use agent_core::schema::VisionCapture;
use agent_core::ui_tars::{parse_ui_tars_response, UiTarsDecision};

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

#[test]
fn compact_ui_tars_parser_accepts_check_ax_and_check_visual() {
    let cap = empty_capture();
    let ax_res = parse_ui_tars_response("check ax \"Appearance\"", &cap, &[])
        .expect("check ax should not fail as unsupported compact action");
    assert!(matches!(ax_res, UiTarsDecision::HandBack(msg) if msg.contains("ax") && msg.contains("Appearance")));

    let vis_res = parse_ui_tars_response("check visual \"button visible\"", &cap, &[])
        .expect("check visual should not fail as unsupported compact action");
    assert!(matches!(vis_res, UiTarsDecision::HandBack(msg) if msg.contains("visual") && msg.contains("button visible")));

    assert!(parse_ui_tars_response("check bogus \"x\"", &cap, &[]).is_err());
}

#[test]
fn planner_recovers_valid_trailing_dsl_after_brief_prose() {
    let raw = "I need to open a new tab in Safari.\n\nkey command+t";
    let plan = parse_plan_json(raw).expect("trailing valid DSL should parse");
    assert_eq!(plan.actions.len(), 1);
}

#[test]
fn planner_still_rejects_pure_prose_without_dsl() {
    let raw = "I can see that a new tab has been opened.\nLet me think about what to do next.";
    assert!(parse_plan_json(raw).is_err());
}
