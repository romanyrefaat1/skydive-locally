//! Phase 4 tests verifying `is_checked` and `is_selected` AX state flows from
//! `UiElement` -> `AccessibilityCapabilities` -> `resolve_contract` -> `evaluate_contract`.

use agent_core::action_verification::{
    AccessibilityCapabilities, ActionVerificationStatus, DispatchStatus, ExpectedPostcondition,
    TargetIdentity, VerificationAvailability, VerificationRuleInput, WindowIdentity,
};
use agent_core::schema::{Action, ActionTarget, ActionType, Rect, UiElement, UiSnapshot};
use agent_core::verification_resolver::{evaluate_contract, resolve_contract};
use std::collections::BTreeMap;

fn window() -> WindowIdentity {
    WindowIdentity {
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 100,
        window_title: Some("Canvas".into()),
        window_bounds: Some(Rect {
            x: 0.0,
            y: 0.0,
            width: 1000.0,
            height: 800.0,
        }),
    }
}

fn make_el(
    id: &str,
    role: &str,
    is_checked: Option<bool>,
    is_selected: Option<bool>,
) -> UiElement {
    UiElement {
        id: id.into(),
        role: role.into(),
        subrole: None,
        title: Some("Rectangle".into()),
        label: Some("Rectangle".into()),
        value: None,
        identifier: None,
        bounds: Some(Rect {
            x: 100.0,
            y: 40.0,
            width: 32.0,
            height: 32.0,
        }),
        enabled: true,
        focused: false,
        actions: vec!["AXPress".into()],
        parent_context: Some("toolbar".into()),
        is_checked,
        is_selected,
    }
}

fn make_snapshot(elements: Vec<UiElement>) -> UiSnapshot {
    UiSnapshot {
        timestamp_ms: 1000,
        app_name: "Demo".into(),
        bundle_id: "com.example.Demo".into(),
        pid: 100,
        window_title: Some("Canvas".into()),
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

fn press_input(el: &UiElement) -> VerificationRuleInput {
    VerificationRuleInput {
        action: Action {
            id: "act_press_1".into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId { id: el.id.clone() },
            params: BTreeMap::new(),
            preconditions: Default::default(),
            expected_result: Default::default(),
        },
        target_identity: TargetIdentity::AxElement {
            element_id: el.id.clone(),
            role: el.role.clone(),
            bounds: el.bounds,
            owning_window: window(),
        },
        ax_capabilities: Some(AccessibilityCapabilities::from(el)),
        baseline_observation: None,
        owning_window: window(),
        coordinate_frame: None,
        visual_region: None,
    }
}

#[test]
fn ax_state_fields_copy_and_omit_when_none() {
    let empty = make_el("ax_1", "AXCheckBox", None, None);
    let json = serde_json::to_string(&empty).unwrap();
    assert!(!json.contains("is_checked"));
    assert!(!json.contains("is_selected"));

    let caps_empty = AccessibilityCapabilities::from(&empty);
    assert_eq!(caps_empty.is_checked, None);
    assert_eq!(caps_empty.is_selected, None);

    let populated = make_el("ax_2", "AXCheckBox", Some(true), Some(false));
    let caps = AccessibilityCapabilities::from(&populated);
    assert_eq!(caps.is_checked, Some(true));
    assert_eq!(caps.is_selected, Some(false));
}

#[test]
fn checkbox_without_value_confirms_via_is_checked_transition() {
    let before_el = make_el("ax_rect", "AXCheckBox", Some(false), None);
    let decision = resolve_contract(&press_input(&before_el));
    assert_eq!(decision.availability, VerificationAvailability::Semantic);
    let contract = decision.contract.expect("expected contract for checkbox");
    assert_eq!(
        contract.expected,
        ExpectedPostcondition::PropertyValueEquals {
            property: "is_checked".into(),
            expected_value: "true".into(),
        }
    );

    let after_confirmed = make_snapshot(vec![make_el("ax_rect", "AXCheckBox", Some(true), None)]);
    let outcome = evaluate_contract(
        &contract,
        DispatchStatus::Accepted,
        5,
        1,
        Some(&after_confirmed),
        None,
    );
    assert_eq!(outcome.verification, ActionVerificationStatus::Confirmed);

    let after_unchanged = make_snapshot(vec![make_el("ax_rect", "AXCheckBox", Some(false), None)]);
    let unchanged = evaluate_contract(
        &contract,
        DispatchStatus::Accepted,
        5,
        1,
        Some(&after_unchanged),
        None,
    );
    assert_eq!(unchanged.verification, ActionVerificationStatus::NotObserved);
}

#[test]
fn tab_uses_is_selected_and_skips_when_already_selected() {
    let unselected_tab = make_el("ax_tab_2", "AXTab", None, Some(false));
    let decision = resolve_contract(&press_input(&unselected_tab));
    assert_eq!(decision.availability, VerificationAvailability::Semantic);
    let contract = decision.contract.expect("expected contract for unselected tab");
    assert_eq!(
        contract.expected,
        ExpectedPostcondition::PropertyValueEquals {
            property: "is_selected".into(),
            expected_value: "true".into(),
        }
    );

    let after = make_snapshot(vec![make_el("ax_tab_2", "AXTab", None, Some(true))]);
    let outcome = evaluate_contract(
        &contract,
        DispatchStatus::Accepted,
        5,
        1,
        Some(&after),
        None,
    );
    assert_eq!(outcome.verification, ActionVerificationStatus::Confirmed);

    let selected_tab = make_el("ax_tab_1", "AXTab", None, Some(true));
    let already_selected = resolve_contract(&press_input(&selected_tab));
    assert_eq!(
        already_selected.availability,
        VerificationAvailability::Unavailable
    );
    assert!(already_selected.contract.is_none());
}