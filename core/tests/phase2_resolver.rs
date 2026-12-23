use agent_core::action_verification::{
    AccessibilityCapabilities, ActionOutcome, ActionVerificationStatus, CoordinateFrame,
    DispatchStatus, ObservationKind, ObservationReference, TargetIdentity,
    VerificationAvailability, VerificationMethod, VerificationRuleInput, WindowIdentity,
};
use agent_core::schema::{Action, ActionTarget, ActionType, Rect, UiElement, UiSnapshot};
use agent_core::verification_resolver::{
    evaluate_contract, format_outcome_for_model, hit_test_ax_element, resolve_contract,
};
use std::collections::BTreeMap;

fn window() -> WindowIdentity {
    WindowIdentity {
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 10,
        window_title: Some("Main".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 800.0,
        }),
    }
}

fn snapshot_with(elements: Vec<UiElement>) -> UiSnapshot {
    UiSnapshot {
        timestamp_ms: 1000,
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 10,
        window_title: Some("Main".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 800.0,
        }),
        elements,
        from_notification: true,
        visible_windows: vec![],
        page_ready_state: None,
    }
}

fn make_el(id: &str, role: &str, value: Option<&str>, bounds: Rect) -> UiElement {
    UiElement {
        id: id.into(),
        role: role.into(),
        subrole: None,
        title: Some(id.into()),
        label: Some(id.into()),
        value: value.map(str::to_string),
        identifier: None,
        bounds: Some(bounds),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: None,
        is_checked: None,
        is_selected: None,
    }
}

#[test]
fn same_click_differs_for_accessible_checkbox_vs_opaque_canvas() {
    let rect = Rect {
        x: 50.0,
        y: 50.0,
        width: 24.0,
        height: 24.0,
    };
    let checkbox = make_el("cb_1", "AXCheckBox", Some("0"), rect);
    let checkbox_input = VerificationRuleInput {
        action: Action {
            id: "a1".into(),
            action: ActionType::MouseClick,
            target: ActionTarget::ElementId {
                id: checkbox.id.clone(),
            },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::AxElement {
            element_id: checkbox.id.clone(),
            role: checkbox.role.clone(),
            bounds: checkbox.bounds,
            owning_window: window(),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(&checkbox)),
        baseline_observation: None,
        owning_window: window(),
        coordinate_frame: None,
        visual_region: None,
    };
    let cb_decision = resolve_contract(&checkbox_input);
    assert_eq!(cb_decision.availability, VerificationAvailability::Semantic);
    let contract = cb_decision.contract.unwrap();
    assert_eq!(contract.method, VerificationMethod::AccessibilityProperty);

    let after_checked = snapshot_with(vec![make_el("cb_1", "AXCheckBox", Some("1"), rect)]);
    let outcome = evaluate_contract(
        &contract,
        DispatchStatus::Accepted,
        12,
        4,
        Some(&after_checked),
        None,
    );
    assert_eq!(outcome.verification, ActionVerificationStatus::Confirmed);
    assert!(!outcome.should_auto_retry());

    let opaque_input = VerificationRuleInput {
        action: Action {
            id: "a2".into(),
            action: ActionType::MouseClick,
            target: ActionTarget::Coordinates { x: 400.0, y: 400.0 },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::OpaqueCanvas {
            region: Some(rect),
            frame: CoordinateFrame::normalized_window(1000.0, 800.0),
        },
        ax_capabilities: None,
        baseline_observation: None, // No existing baseline -> zero new captures requested.
        owning_window: window(),
        coordinate_frame: Some(CoordinateFrame::normalized_window(1000.0, 800.0)),
        visual_region: Some(rect),
    };
    let opaque_decision = resolve_contract(&opaque_input);
    assert_eq!(
        opaque_decision.availability,
        VerificationAvailability::Unavailable
    );
    assert!(opaque_decision.contract.is_none());
}

#[test]
fn typing_verifies_accessible_field_and_skips_secure_field() {
    let rect = Rect {
        x: 20.0,
        y: 20.0,
        width: 240.0,
        height: 32.0,
    };
    let field = make_el("tf_1", "AXTextField", Some(""), rect);
    let mut params = BTreeMap::new();
    params.insert("text".into(), serde_json::json!("API"));

    let input = VerificationRuleInput {
        action: Action {
            id: "t1".into(),
            action: ActionType::TypeText,
            target: ActionTarget::ElementId {
                id: field.id.clone(),
            },
            params: params.clone(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::AxElement {
            element_id: field.id.clone(),
            role: field.role.clone(),
            bounds: field.bounds,
            owning_window: window(),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(&field)),
        baseline_observation: None,
        owning_window: window(),
        coordinate_frame: None,
        visual_region: None,
    };
    let contract = resolve_contract(&input).contract.unwrap();
    let ok = evaluate_contract(
        &contract,
        DispatchStatus::Accepted,
        10,
        2,
        Some(&snapshot_with(vec![make_el(
            "tf_1",
            "AXTextField",
            Some("API"),
            rect,
        )])),
        None,
    );
    assert_eq!(ok.verification, ActionVerificationStatus::Confirmed);

    let miss = evaluate_contract(
        &contract,
        DispatchStatus::Accepted,
        10,
        2,
        Some(&snapshot_with(vec![make_el(
            "tf_1",
            "AXTextField",
            Some("wrong"),
            rect,
        )])),
        None,
    );
    assert_eq!(miss.verification, ActionVerificationStatus::NotObserved);
    assert!(!miss.is_dispatch_failure());
    assert!(!miss.should_auto_retry());

    let mut secure = field;
    secure.subrole = Some("AXSecureTextField".into());
    let secure_input = VerificationRuleInput {
        ax_capabilities: Some(AccessibilityCapabilities::from(&secure)),
        ..input
    };
    assert_eq!(
        resolve_contract(&secure_input).availability,
        VerificationAvailability::Unavailable
    );
}

#[test]
fn generic_button_and_already_selected_radio_do_not_invent_contracts() {
    let rect = Rect {
        x: 10.0,
        y: 10.0,
        width: 80.0,
        height: 30.0,
    };
    let btn = make_el("btn_1", "AXButton", None, rect);
    let btn_input = VerificationRuleInput {
        action: Action {
            id: "b1".into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId { id: btn.id.clone() },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::AxElement {
            element_id: btn.id.clone(),
            role: btn.role.clone(),
            bounds: btn.bounds,
            owning_window: window(),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(&btn)),
        baseline_observation: None,
        owning_window: window(),
        coordinate_frame: None,
        visual_region: None,
    };
    assert_eq!(
        resolve_contract(&btn_input).availability,
        VerificationAvailability::Unavailable
    );

    let radio = make_el("r_1", "AXRadioButton", Some("1"), rect);
    let radio_input = VerificationRuleInput {
        target_identity: TargetIdentity::AxElement {
            element_id: radio.id.clone(),
            role: radio.role.clone(),
            bounds: radio.bounds,
            owning_window: window(),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(&radio)),
        ..btn_input
    };
    assert_eq!(
        resolve_contract(&radio_input).availability,
        VerificationAvailability::Unavailable
    );
}

#[test]
fn drag_uses_geometry_for_ax_element_and_effect_only_for_canvas_with_baseline() {
    let start = Rect {
        x: 100.0,
        y: 100.0,
        width: 60.0,
        height: 60.0,
    };
    let moved = Rect {
        x: 220.0,
        y: 140.0,
        width: 60.0,
        height: 60.0,
    };
    let box_el = make_el("box_1", "AXGroup", None, start);
    let ax_drag = VerificationRuleInput {
        action: Action {
            id: "d1".into(),
            action: ActionType::MouseDrag,
            target: ActionTarget::ElementId {
                id: box_el.id.clone(),
            },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::AxElement {
            element_id: box_el.id.clone(),
            role: box_el.role.clone(),
            bounds: Some(start),
            owning_window: window(),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(&box_el)),
        baseline_observation: None,
        owning_window: window(),
        coordinate_frame: None,
        visual_region: None,
    };
    let ax_contract = resolve_contract(&ax_drag).contract.unwrap();
    assert_eq!(ax_contract.method, VerificationMethod::AccessibilityGeometry);
    assert_eq!(
        evaluate_contract(
            &ax_contract,
            DispatchStatus::Accepted,
            30,
            2,
            Some(&snapshot_with(vec![make_el(
                "box_1",
                "AXGroup",
                None,
                moved
            )])),
            None,
        )
        .verification,
        ActionVerificationStatus::Confirmed
    );

    let canvas_drag = VerificationRuleInput {
        action: Action {
            id: "d2".into(),
            action: ActionType::MouseDrag,
            target: ActionTarget::Coordinates { x: 100.0, y: 100.0 },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::OpaqueCanvas {
            region: Some(start),
            frame: CoordinateFrame::normalized_window(1000.0, 800.0),
        },
        ax_capabilities: None,
        baseline_observation: Some(ObservationReference {
            generation: 5,
            timestamp_ms: 500,
            kind: ObservationKind::Screenshot,
        }),
        owning_window: window(),
        coordinate_frame: Some(CoordinateFrame::normalized_window(1000.0, 800.0)),
        visual_region: Some(start),
    };
    let decision = resolve_contract(&canvas_drag);
    assert_eq!(decision.availability, VerificationAvailability::EffectOnly);
    let visual_contract = decision.contract.unwrap();
    let outcome = evaluate_contract(
        &visual_contract,
        DispatchStatus::Accepted,
        40,
        5,
        None,
        Some(true),
    );
    assert_eq!(outcome.verification, ActionVerificationStatus::EffectObserved);
    assert!(!outcome.is_semantically_confirmed());
}

#[test]
fn hit_test_picks_deepest_enabled_element_and_never_invents_canvas_hits() {
    let outer = make_el(
        "outer",
        "AXGroup",
        None,
        Rect {
            x: 0.0,
            y: 0.0,
            width: 500.0,
            height: 500.0,
        },
    );
    let inner = make_el(
        "inner",
        "AXButton",
        None,
        Rect {
            x: 100.0,
            y: 100.0,
            width: 80.0,
            height: 40.0,
        },
    );
    let mut disabled = make_el(
        "disabled_small",
        "AXButton",
        None,
        Rect {
            x: 110.0,
            y: 110.0,
            width: 10.0,
            height: 10.0,
        },
    );
    disabled.enabled = false;
    let snap = snapshot_with(vec![outer, inner, disabled]);

    assert_eq!(
        hit_test_ax_element(&snap, 115.0, 115.0).map(|e| e.id.as_str()),
        Some("inner")
    );
    assert!(hit_test_ax_element(&snap, 900.0, 700.0).is_none());
}

#[test]
fn model_feedback_is_terse_and_hides_internal_enum_jargon() {
    for (status, dispatch, expected_contains) in [
        (ActionVerificationStatus::Confirmed, DispatchStatus::Accepted, "(confirmed)"),
        (
            ActionVerificationStatus::EffectObserved,
            DispatchStatus::Accepted,
            "(visual change observed)",
        ),
        (
            ActionVerificationStatus::NotObserved,
            DispatchStatus::Accepted,
            "(no change observed)",
        ),
        (
            ActionVerificationStatus::Indeterminate,
            DispatchStatus::Accepted,
            "(result unclear)",
        ),
        (
            ActionVerificationStatus::Unavailable,
            DispatchStatus::Failed,
            "(failed to dispatch)",
        ),
    ] {
        let out = format_outcome_for_model(
            "clicked button",
            &ActionOutcome {
                action_id: "x".into(),
                dispatch,
                verification: status,
                execution_ms: 5,
                verification_ms: 1,
            },
        );
        assert!(out.contains(expected_contains), "{out}");
        assert!(!out.contains("ActionVerificationStatus"));
        assert!(!out.contains("DispatchStatus"));
    }

    let unavailable = format_outcome_for_model(
        "dragged canvas",
        &ActionOutcome {
            action_id: "y".into(),
            dispatch: DispatchStatus::Accepted,
            verification: ActionVerificationStatus::Unavailable,
            execution_ms: 5,
            verification_ms: 0,
        },
    );
    assert_eq!(unavailable, "dragged canvas");
}

#[test]
fn non_ui_actions_are_not_applicable() {
    let input = VerificationRuleInput {
        action: Action {
            id: "r1".into(),
            action: ActionType::Reply,
            target: ActionTarget::None,
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::None,
        ax_capabilities: None,
        baseline_observation: None,
        owning_window: window(),
        coordinate_frame: None,
        visual_region: None,
    };
    let decision = resolve_contract(&input);
    assert_eq!(
        decision.availability,
        VerificationAvailability::NotApplicable
    );
    assert!(decision.contract.is_none());
}
