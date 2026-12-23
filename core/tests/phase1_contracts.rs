use agent_core::action_verification::{
    AccessibilityCapabilities, ActionOutcome, ActionVerificationStatus, CoordinateFrame,
    CoordinateFrameKind, DispatchStatus, ExpectedPostcondition, ObservationKind,
    ObservationReference, TargetIdentity, VerificationAvailability, VerificationBoundaryPolicy,
    VerificationContract, VerificationMethod, VerificationRuleInput, WaitOutcome, WaitSpec,
    WindowIdentity, FIXED_WAIT_MAX_SECS, FIXED_WAIT_MIN_SECS, REGION_WAIT_DEFAULT_SECS,
    REGION_WAIT_MAX_SECS, REGION_WAIT_MIN_SECS,
};
use agent_core::command_spec::{
    canonical_command_names, coordinate_grammar_rule, is_script_command, is_valid_coordinate,
    CANONICAL_COMMANDS, CANONICAL_SCREENSHOT_SCOPES, COORDINATE_MAX, COORDINATE_MIN,
};
use agent_core::llm::VlmToolCall;
use agent_core::schema::{
    Action, ActionResult, ActionTarget, ActionType, Rect, UiElement, UiSnapshot, VisionCapture,
};
use agent_core::script::{parse_script, ScriptStmt};
use agent_core::ui_tars::{
    build_action_grammar, build_action_tools, build_system_prompt, parse_ui_tars_response,
    tool_calls_to_output, UiTarsActionConstraints, VisualTarget,
};
use std::collections::BTreeMap;
use std::time::Duration;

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

fn sample_window() -> WindowIdentity {
    WindowIdentity {
        app_name: "TestApp".into(),
        bundle_id: "com.example.TestApp".into(),
        pid: 42,
        window_title: Some("Main".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 800.0,
        }),
    }
}

fn sample_baseline() -> ObservationReference {
    ObservationReference {
        generation: 7,
        timestamp_ms: 123_456,
        kind: ObservationKind::AccessibilitySnapshot,
    }
}

fn sample_constraints() -> UiTarsActionConstraints {
    UiTarsActionConstraints {
        ax_ids: vec!["ax_submit".into(), "ax_box".into()],
        text_input_ids: vec!["dom_input".into()],
        target_numbers: vec![1, 2],
    }
}

#[test]
fn verification_types_round_trip_through_serde() {
    for avail in [
        VerificationAvailability::Semantic,
        VerificationAvailability::EffectOnly,
        VerificationAvailability::Unavailable,
        VerificationAvailability::NotApplicable,
    ] {
        let json = serde_json::to_string(&avail).unwrap();
        let back: VerificationAvailability = serde_json::from_str(&json).unwrap();
        assert_eq!(back, avail);
    }

    for status in [
        ActionVerificationStatus::Confirmed,
        ActionVerificationStatus::EffectObserved,
        ActionVerificationStatus::NotObserved,
        ActionVerificationStatus::Unavailable,
        ActionVerificationStatus::Indeterminate,
        ActionVerificationStatus::NotApplicable,
    ] {
        let json = serde_json::to_string(&status).unwrap();
        let back: ActionVerificationStatus = serde_json::from_str(&json).unwrap();
        assert_eq!(back, status);
    }

    for dispatch in [
        DispatchStatus::NotAttempted,
        DispatchStatus::Accepted,
        DispatchStatus::Failed,
        DispatchStatus::Unknown,
    ] {
        let json = serde_json::to_string(&dispatch).unwrap();
        let back: DispatchStatus = serde_json::from_str(&json).unwrap();
        assert_eq!(back, dispatch);
    }

    let contract = VerificationContract {
        action_id: "act_1".into(),
        method: VerificationMethod::AccessibilityProperty,
        target: TargetIdentity::AxElement {
            element_id: "ax_field".into(),
            role: "AXTextField".into(),
            bounds: Some(Rect {
                x: 10.0,
                y: 20.0,
                width: 200.0,
                height: 30.0,
            }),
            owning_window: sample_window(),
        },
        expected: ExpectedPostcondition::TextValueEquals {
            expected_text: "hello".into(),
        },
        baseline: sample_baseline(),
        max_wait_ms: 1500,
    };
    assert!(contract.validate().is_ok());
    let json = serde_json::to_string(&contract).unwrap();
    let back: VerificationContract = serde_json::from_str(&json).unwrap();
    assert_eq!(back, contract);
}

#[test]
fn verification_contract_enforces_valid_and_invalid_combinations() {
    // ScreenshotRegionDiff + RegionDiff is valid, but caps at EffectObserved.
    let visual_contract = VerificationContract {
        action_id: "act_drag".into(),
        method: VerificationMethod::ScreenshotRegionDiff,
        target: TargetIdentity::OpaqueCanvas {
            region: Some(Rect {
                x: 100.0,
                y: 100.0,
                width: 300.0,
                height: 200.0,
            }),
            frame: CoordinateFrame::normalized_window(1000.0, 800.0),
        },
        expected: ExpectedPostcondition::RegionDiff {
            rect: [100.0, 100.0, 400.0, 300.0],
            frame: CoordinateFrame::normalized_window(1000.0, 800.0),
        },
        baseline: ObservationReference {
            generation: 1,
            timestamp_ms: 1000,
            kind: ObservationKind::Screenshot,
        },
        max_wait_ms: 2000,
    };
    assert!(visual_contract.validate().is_ok());
    assert_eq!(
        visual_contract.max_supported_status(),
        ActionVerificationStatus::EffectObserved
    );

    // ScreenshotRegionDiff cannot claim a semantic postcondition.
    let invalid_semantic_diff = VerificationContract {
        expected: ExpectedPostcondition::TextValueEquals {
            expected_text: "API".into(),
        },
        ..visual_contract.clone()
    };
    assert!(invalid_semantic_diff.validate().is_err());

    // Opaque canvas cannot claim an AccessibilityProperty contract.
    let invalid_opaque_ax = VerificationContract {
        method: VerificationMethod::AccessibilityProperty,
        expected: ExpectedPostcondition::EnabledEquals {
            expected_enabled: true,
        },
        ..visual_contract.clone()
    };
    assert!(invalid_opaque_ax.validate().is_err());

    // RegionDiff coordinates outside 0..=1000 are rejected for normalized frames.
    let invalid_region_bounds = VerificationContract {
        expected: ExpectedPostcondition::RegionDiff {
            rect: [0.0, 0.0, 1001.0, 500.0],
            frame: CoordinateFrame {
                kind: CoordinateFrameKind::NormalizedWindow1000,
                origin_x: 0.0,
                origin_y: 0.0,
                width: 1000.0,
                height: 800.0,
            },
        },
        ..visual_contract
    };
    assert!(invalid_region_bounds.validate().is_err());
}

#[test]
fn dispatch_and_verification_outcomes_remain_distinct() {
    let accepted_unobserved = ActionOutcome {
        action_id: "act_2".into(),
        dispatch: DispatchStatus::Accepted,
        verification: ActionVerificationStatus::NotObserved,
        execution_ms: 15,
        verification_ms: 300,
    };
    assert!(!accepted_unobserved.is_dispatch_failure());
    assert!(!accepted_unobserved.is_semantically_confirmed());
    assert!(!accepted_unobserved.has_observed_effect());
    assert!(!accepted_unobserved.should_auto_retry());

    let accepted_effect_only = ActionOutcome {
        action_id: "act_3".into(),
        dispatch: DispatchStatus::Accepted,
        verification: ActionVerificationStatus::EffectObserved,
        execution_ms: 20,
        verification_ms: 120,
    };
    assert!(!accepted_effect_only.is_semantically_confirmed());
    assert!(accepted_effect_only.has_observed_effect());

    assert!(!VerificationBoundaryPolicy::NOT_OBSERVED_IS_DISPATCH_FAILURE);
    assert!(!VerificationBoundaryPolicy::MISSING_CONTRACT_IS_FAILURE);
    assert!(!VerificationBoundaryPolicy::GENERIC_DIFF_IS_SEMANTIC_CONFIRMATION);
    assert!(!VerificationBoundaryPolicy::AUTO_RETRY_ON_MISSING_EVIDENCE);
    assert!(!VerificationBoundaryPolicy::REQUIRES_LLM_CALL);
}

#[test]
fn resolver_input_reuses_existing_action_and_ui_element_types() {
    let el = UiElement {
        id: "ax_btn".into(),
        role: "AXButton".into(),
        subrole: None,
        title: Some("Submit".into()),
        label: Some("Submit".into()),
        value: None,
        identifier: Some("submit_btn".into()),
        bounds: Some(Rect {
            x: 50.0,
            y: 60.0,
            width: 80.0,
            height: 28.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: Some("form".into()),
        is_checked: None,
        is_selected: None,
    };
    let snap = UiSnapshot {
        timestamp_ms: 999,
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 100,
        window_title: Some("Window".into()),
        window_bounds: None,
        elements: vec![el.clone()],
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    };
    let input = VerificationRuleInput {
        action: Action {
            id: "a1".into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId {
                id: el.id.clone(),
            },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::AxElement {
            element_id: el.id.clone(),
            role: el.role.clone(),
            bounds: el.bounds,
            owning_window: WindowIdentity::from(&snap),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(&el)),
        baseline_observation: Some(sample_baseline()),
        owning_window: WindowIdentity::from(&snap),
        coordinate_frame: None,
        visual_region: None,
    };
    let json = serde_json::to_string(&input).unwrap();
    let back: VerificationRuleInput = serde_json::from_str(&json).unwrap();
    assert_eq!(back, input);
}

#[test]
fn legacy_action_result_serialization_is_unchanged() {
    let result = ActionResult {
        action_id: "act_legacy".into(),
        success: true,
        verified: false,
        execution_ms: 12,
        verification_ms: 34,
        observed_value: Some("ok".into()),
        error: None,
    };
    let val = serde_json::to_value(&result).unwrap();
    assert_eq!(val["action_id"], "act_legacy");
    assert_eq!(val["success"], true);
    assert_eq!(val["verified"], false);
    assert_eq!(val["execution_ms"], 12);
    assert_eq!(val["verification_ms"], 34);
    assert_eq!(val["observed_value"], "ok");
    assert!(val.get("error").is_none());
    assert!(val.get("dispatch").is_none());
    assert!(val.get("verification").is_none());

    let back: ActionResult = serde_json::from_value(val).unwrap();
    assert_eq!(back, result);
}

#[test]
fn command_catalogue_grammar_and_hosted_tools_agree_and_exclude_verify() {
    let names = canonical_command_names();
    assert!(!names.contains(&"verify"));
    assert!(!is_script_command("verify"));
    assert!(parse_script("verify", &sample_capture(), &[]).is_err());

    let constraints = sample_constraints();
    let grammar = build_action_grammar(&constraints);
    assert!(!grammar.contains("\"verify"));

    let tools_val = build_action_tools(&constraints);
    let tools = tools_val.as_array().unwrap();
    let tool_names: Vec<&str> = tools
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert!(!tool_names.contains(&"verify"));

    // Every hosted tool declared in CANONICAL_COMMANDS must be present in build_action_tools.
    for spec in CANONICAL_COMMANDS {
        assert!(is_script_command(spec.name), "missing {}", spec.name);
        for hosted in spec.hosted_tools {
            assert!(
                tool_names.contains(hosted),
                "hosted tool `{hosted}` for command `{}` missing from build_action_tools",
                spec.name
            );
        }
    }

    // Prompt must not instruct the model to emit `verify`.
    let prompt = build_system_prompt(false);
    assert!(!prompt.contains("Always use `verify`"));
    assert!(prompt.contains("collected automatically"));
}

#[test]
fn screenshot_contracts_reject_bare_and_accept_canonical_scopes() {
    let capture = sample_capture();
    let targets = vec![VisualTarget {
        index: 1,
        label: "Btn".into(),
        bounds: Some([10, 10, 50, 50]),
    }];

    // Bare screenshot rejected by parser and hosted-tool decoder.
    assert!(parse_script("screenshot", &capture, &targets).is_err());
    assert!(tool_calls_to_output(&[VlmToolCall {
        name: "screenshot".into(),
        arguments: "{}".into(),
    }])
    .is_err());

    // Canonical script scopes accepted.
    for raw in [
        "screenshot full_screen",
        "screenshot focused_app",
        "screenshot region 100 100 400 300",
        "screenshot region 100 100 400 300 20",
        "screenshot element ax_submit",
        "screenshot element ax_submit 16",
        "screenshot mark",
        "screenshot diff",
    ] {
        assert!(parse_script(raw, &capture, &targets).is_ok(), "failed: {raw}");
    }

    // Invalid combinations rejected.
    for bad in [
        "screenshot region 500 500 100 100",
        "screenshot region 0 0 1001 500",
        "screenshot region 0 0 100 100 999",
        "screenshot element",
    ] {
        assert!(parse_script(bad, &capture, &targets).is_err(), "expected err: {bad}");
    }

    // Hosted screenshot schema requires `scope` with canonical enum values.
    let tools_val = build_action_tools(&sample_constraints());
    let tools = tools_val.as_array().unwrap();
    let ss_tool = tools
        .iter()
        .find(|t| t["function"]["name"] == "screenshot")
        .unwrap();
    assert_eq!(
        ss_tool["function"]["parameters"]["required"],
        serde_json::json!(["scope"])
    );
    assert_eq!(
        ss_tool["function"]["parameters"]["properties"]["scope"]["enum"],
        serde_json::json!(CANONICAL_SCREENSHOT_SCOPES)
    );

    // Grammar does not permit bare `screenshot` (requires trailing space + scope).
    let grammar = build_action_grammar(&sample_constraints());
    assert!(grammar.contains(r#"screenshot_command ::= "screenshot " ("#));
    assert!(!grammar.contains(r#"screenshot_command ::= "screenshot" ("#));
}

#[test]
fn coordinate_bounds_enforce_zero_to_thousand_everywhere() {
    assert_eq!(COORDINATE_MIN, 0);
    assert_eq!(COORDINATE_MAX, 1000);

    let capture = sample_capture();
    for valid in [0.0, 1000.0] {
        assert!(is_valid_coordinate(valid));
    }
    for invalid in [1001.0, 9999.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(!is_valid_coordinate(invalid));
    }

    assert!(parse_ui_tars_response("click 0 0", &capture, &[]).is_ok());
    assert!(parse_ui_tars_response("click 1000 1000", &capture, &[]).is_ok());
    assert!(parse_ui_tars_response("click 1001 500", &capture, &[]).is_err());
    assert!(parse_ui_tars_response("click 9999 500", &capture, &[]).is_err());

    let rule = coordinate_grammar_rule();
    assert!(rule.contains("\"1000\""));
    assert!(rule.contains("[0-9]{0,2}"));
    assert!(!rule.contains("[0-9]{0,3}"));

    let grammar = build_action_grammar(&sample_constraints());
    assert!(grammar.contains(rule));

    let tools_val = build_action_tools(&sample_constraints());
    let tools = tools_val.as_array().unwrap();
    let click = tools
        .iter()
        .find(|t| t["function"]["name"] == "click_coordinates")
        .unwrap();
    assert_eq!(click["function"]["parameters"]["properties"]["x"]["minimum"], 0);
    assert_eq!(
        click["function"]["parameters"]["properties"]["x"]["maximum"],
        1000
    );
    assert_eq!(click["function"]["parameters"]["properties"]["y"]["minimum"], 0);
    assert_eq!(
        click["function"]["parameters"]["properties"]["y"]["maximum"],
        1000
    );
}

#[test]
fn wait_contracts_validate_bounds_and_distinguish_timeout_from_interruption() {
    assert_eq!(FIXED_WAIT_MIN_SECS, 0.1);
    assert_eq!(FIXED_WAIT_MAX_SECS, 2.0);
    assert_eq!(REGION_WAIT_DEFAULT_SECS, 30.0);
    assert_eq!(REGION_WAIT_MIN_SECS, 1.0);
    assert_eq!(REGION_WAIT_MAX_SECS, 120.0);

    assert!(WaitSpec::fixed_secs(0.1).is_ok());
    assert!(WaitSpec::fixed_secs(2.0).is_ok());
    assert!(WaitSpec::fixed_secs(0.05).is_err());
    assert!(WaitSpec::fixed_secs(2.5).is_err());

    let default_region = WaitSpec::region_change([10.0, 20.0, 200.0, 300.0], None).unwrap();
    assert_eq!(
        default_region,
        WaitSpec::RegionChange {
            rect: [10.0, 20.0, 200.0, 300.0],
            timeout_ms: 30_000,
        }
    );
    assert!(WaitSpec::region_change([10.0, 20.0, 200.0, 300.0], Some(1.0)).is_ok());
    assert!(WaitSpec::region_change([10.0, 20.0, 200.0, 300.0], Some(120.0)).is_ok());
    assert!(WaitSpec::region_change([10.0, 20.0, 200.0, 300.0], Some(0.5)).is_err());
    assert!(WaitSpec::region_change([10.0, 20.0, 200.0, 300.0], Some(121.0)).is_err());

    // Script parser enforces wait bounds directly.
    let capture = sample_capture();
    let parsed_wait = parse_script("wait 0.5", &capture, &[]).unwrap();
    assert!(matches!(
        parsed_wait.lines[0].stmt,
        ScriptStmt::Wait(WaitSpec::Fixed { duration_ms }) if duration_ms == 500
    ));
    assert!(parse_script("wait 5", &capture, &[]).is_err());
    assert!(parse_script("wait diff 10 10 200 200 121", &capture, &[]).is_err());

    let parsed_diff = parse_script("wait diff 10 10 200 200", &capture, &[]).unwrap();
    assert!(matches!(
        parsed_diff.lines[0].stmt,
        ScriptStmt::Wait(WaitSpec::RegionChange { timeout_ms, .. }) if timeout_ms == 30_000
    ));

    // Distinct wait outcomes.
    let timed_out = WaitOutcome::TimedOut { elapsed_ms: 30_000 };
    let interrupted = WaitOutcome::Interrupted {
        elapsed_ms: 4200,
        reason: "user cancelled".into(),
    };
    let wakeup = WaitOutcome::ScreenChangedWakeup { elapsed_ms: 850 };

    assert!(timed_out.is_timed_out() && !timed_out.is_interrupted());
    assert!(interrupted.is_interrupted() && !interrupted.is_timed_out());
    assert!(!wakeup.is_timed_out() && !wakeup.is_interrupted());
    assert_ne!(
        serde_json::to_value(&timed_out).unwrap()["kind"],
        serde_json::to_value(&interrupted).unwrap()["kind"]
    );
}
