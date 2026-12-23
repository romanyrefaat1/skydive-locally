//! Phase 2 pure, deterministic action verifiability resolver and contract evaluator.
//!
//! Hard zero-redundancy rule:
//! - Pure functions only: zero I/O, zero `capture_ocr` calls, zero extra `GetSnapshot` polls, zero LLM calls.
//! - Uses only existing snapshots and already-captured baseline frames.
//! - Keeps model-facing feedback terse and free of internal enum jargon.

use crate::action_verification::{
    AccessibilityCapabilities, ActionOutcome, ActionVerificationStatus, CoordinateFrameKind,
    DispatchStatus, ExpectedPostcondition, ObservationKind, ObservationReference, TargetIdentity,
    VerificationAvailability, VerificationContract, VerificationMethod, VerificationRuleInput,
};
use crate::schema::{ActionTarget, ActionType, Rect, UiElement, UiSnapshot};

/// Result of classifying a single action in its current UI context.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolverDecision {
    pub availability: VerificationAvailability,
    pub contract: Option<VerificationContract>,
    pub reason: String,
}

impl ResolverDecision {
    fn not_applicable(reason: &str) -> Self {
        Self {
            availability: VerificationAvailability::NotApplicable,
            contract: None,
            reason: reason.to_string(),
        }
    }

    fn unavailable(reason: &str) -> Self {
        Self {
            availability: VerificationAvailability::Unavailable,
            contract: None,
            reason: reason.to_string(),
        }
    }

    fn semantic(contract: VerificationContract, reason: &str) -> Self {
        Self {
            availability: VerificationAvailability::Semantic,
            contract: Some(contract),
            reason: reason.to_string(),
        }
    }

    fn effect_only(contract: VerificationContract, reason: &str) -> Self {
        Self {
            availability: VerificationAvailability::EffectOnly,
            contract: Some(contract),
            reason: reason.to_string(),
        }
    }
}

/// Default bounded evaluation window (ms) for semantic contracts.
pub const DEFAULT_CONTRACT_MAX_WAIT_MS: u64 = 1500;

/// Minimum geometry delta (in logical screen points) required to count an AX element as moved.
pub const MIN_GEOMETRY_DELTA_POINTS: f64 = 2.0;

fn default_baseline(input: &VerificationRuleInput) -> ObservationReference {
    input
        .baseline_observation
        .clone()
        .unwrap_or(ObservationReference {
            generation: 0,
            timestamp_ms: 0,
            kind: ObservationKind::AccessibilitySnapshot,
        })
}

fn has_existing_visual_baseline(input: &VerificationRuleInput) -> bool {
    matches!(
        input.baseline_observation.as_ref().map(|b| &b.kind),
        Some(ObservationKind::Screenshot | ObservationKind::CroppedRegion { .. })
    )
}

fn is_editable_role(role: &str) -> bool {
    matches!(
        role,
        "AXTextField"
            | "AXTextArea"
            | "AXComboBox"
            | "AXSearchField"
            | "DOM:input"
            | "DOM:textarea"
            | "DOM:textbox"
            | "DOM:searchbox"
            | "DOM:combobox"
    )
}

fn is_secure_field(caps: &AccessibilityCapabilities) -> bool {
    caps.subrole
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("secure"))
        || caps.role.to_ascii_lowercase().contains("password")
}

fn is_checkbox_like_role(role: &str) -> bool {
    matches!(
        role,
        "AXCheckBox" | "AXSwitch" | "DOM:checkbox" | "DOM:switch"
    )
}

fn is_radio_role(role: &str) -> bool {
    matches!(role, "AXRadioButton" | "DOM:radio")
}

fn is_selectable_tab_role(role: &str) -> bool {
    matches!(role, "AXTab" | "DOM:tab")
}

fn expected_binary_toggle(current: &str) -> Option<String> {
    match current.trim().to_ascii_lowercase().as_str() {
        "0" => Some("1".to_string()),
        "1" => Some("0".to_string()),
        "false" => Some("true".to_string()),
        "true" => Some("false".to_string()),
        "unchecked" => Some("checked".to_string()),
        "checked" => Some("unchecked".to_string()),
        _ => None,
    }
}

fn build_explicit_expected_contract(
    input: &VerificationRuleInput,
) -> Option<VerificationContract> {
    let exp = &input.action.expected_result;
    let baseline = default_baseline(input);
    if let Some(bundle_id) = &exp.active_bundle_id {
        return Some(VerificationContract {
            action_id: input.action.id.clone(),
            method: VerificationMethod::NativeState,
            target: input.target_identity.clone(),
            expected: ExpectedPostcondition::ActiveBundleEquals {
                bundle_id: bundle_id.clone(),
            },
            baseline,
            max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
        });
    }
    if let Some(substring) = &exp.window_title_contains {
        return Some(VerificationContract {
            action_id: input.action.id.clone(),
            method: VerificationMethod::NativeState,
            target: input.target_identity.clone(),
            expected: ExpectedPostcondition::WindowTitleContains {
                substring: substring.clone(),
            },
            baseline,
            max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
        });
    }
    if let Some(element_id) = &exp.element_exists {
        return Some(VerificationContract {
            action_id: input.action.id.clone(),
            method: VerificationMethod::AccessibilityProperty,
            target: input.target_identity.clone(),
            expected: ExpectedPostcondition::ElementPresent {
                element_id: element_id.clone(),
            },
            baseline,
            max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
        });
    }
    if let Some(element_id) = &exp.element_gone {
        return Some(VerificationContract {
            action_id: input.action.id.clone(),
            method: VerificationMethod::AccessibilityProperty,
            target: input.target_identity.clone(),
            expected: ExpectedPostcondition::ElementAbsent {
                element_id: element_id.clone(),
            },
            baseline,
            max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
        });
    }
    if let Some(substring) = &exp.field_contains {
        if matches!(input.target_identity, TargetIdentity::AxElement { .. }) {
            return Some(VerificationContract {
                action_id: input.action.id.clone(),
                method: VerificationMethod::AccessibilityProperty,
                target: input.target_identity.clone(),
                expected: ExpectedPostcondition::PropertyValueContains {
                    property: "value".to_string(),
                    substring: substring.clone(),
                },
                baseline,
                max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
            });
        }
    }
    None
}

fn try_effect_only_region_contract(input: &VerificationRuleInput) -> Option<VerificationContract> {
    if !has_existing_visual_baseline(input) {
        return None;
    }
    let frame = input.coordinate_frame.clone()?;
    let rect_obj = input.visual_region?;
    let rect = [
        rect_obj.x,
        rect_obj.y,
        rect_obj.x + rect_obj.width,
        rect_obj.y + rect_obj.height,
    ];
    let contract = VerificationContract {
        action_id: input.action.id.clone(),
        method: VerificationMethod::ScreenshotRegionDiff,
        target: input.target_identity.clone(),
        expected: ExpectedPostcondition::RegionDiff { rect, frame },
        baseline: input.baseline_observation.clone()?,
        max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
    };
    if contract.validate().is_ok() {
        Some(contract)
    } else {
        None
    }
}

/// Purely resolves whether a proposed action has a reliable verification contract
/// in its current UI context. Never captures screenshots, polls AX, or calls an LLM.
pub fn resolve_contract(input: &VerificationRuleInput) -> ResolverDecision {
    match input.action.action {
        ActionType::Reply | ActionType::AskUser | ActionType::ObserveUi | ActionType::ReadElement => {
            return ResolverDecision::not_applicable("action does not mutate UI state");
        }
        ActionType::OpenApp | ActionType::FocusWindow => {
            if let ActionTarget::App { bundle_id } = &input.action.target {
                let contract = VerificationContract {
                    action_id: input.action.id.clone(),
                    method: VerificationMethod::NativeState,
                    target: input.target_identity.clone(),
                    expected: ExpectedPostcondition::ActiveBundleEquals {
                        bundle_id: bundle_id.clone(),
                    },
                    baseline: default_baseline(input),
                    max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                };
                return ResolverDecision::semantic(
                    contract,
                    "active bundle identity can confirm app focus/launch",
                );
            }
            if let Some(contract) = build_explicit_expected_contract(input) {
                return ResolverDecision::semantic(
                    contract,
                    "explicit native state expectation provided",
                );
            }
            return ResolverDecision::unavailable("no target bundle identity exposed");
        }
        ActionType::OpenUrl => {
            if let Some(contract) = build_explicit_expected_contract(input) {
                return ResolverDecision::semantic(
                    contract,
                    "explicit window/bundle expectation provided for URL navigation",
                );
            }
            return ResolverDecision::unavailable(
                "no explicit URL/window postcondition available without extra polling",
            );
        }
        ActionType::TypeText => {
            let expected_text = input
                .action
                .params
                .get("text")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            if let (
                Some(text),
                TargetIdentity::AxElement { .. },
                Some(caps),
            ) = (expected_text, &input.target_identity, &input.ax_capabilities)
            {
                if is_secure_field(caps) {
                    return ResolverDecision::unavailable(
                        "secure text fields are never verified by retaining or comparing value",
                    );
                }
                if is_editable_role(&caps.role) {
                    let contract = VerificationContract {
                        action_id: input.action.id.clone(),
                        method: VerificationMethod::AccessibilityProperty,
                        target: input.target_identity.clone(),
                        expected: ExpectedPostcondition::TextValueEquals {
                            expected_text: text,
                        },
                        baseline: default_baseline(input),
                        max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                    };
                    return ResolverDecision::semantic(
                        contract,
                        "editable AX field exposes value for semantic text confirmation",
                    );
                }
            }
            if let Some(contract) = build_explicit_expected_contract(input) {
                return ResolverDecision::semantic(
                    contract,
                    "explicit postcondition provided for text entry",
                );
            }
            if let Some(contract) = try_effect_only_region_contract(input) {
                return ResolverDecision::effect_only(
                    contract,
                    "existing visual baseline can detect a region effect only",
                );
            }
            return ResolverDecision::unavailable(
                "text entry target lacks readable AX value and no visual baseline exists",
            );
        }
        ActionType::PressElement | ActionType::MouseClick => {
            if let (TargetIdentity::AxElement { .. }, Some(caps)) =
                (&input.target_identity, &input.ax_capabilities)
            {
                if is_checkbox_like_role(&caps.role) {
                    if let Some(checked) = caps.is_checked {
                        let contract = VerificationContract {
                            action_id: input.action.id.clone(),
                            method: VerificationMethod::AccessibilityProperty,
                            target: input.target_identity.clone(),
                            expected: ExpectedPostcondition::PropertyValueEquals {
                                property: "is_checked".to_string(),
                                expected_value: (!checked).to_string(),
                            },
                            baseline: default_baseline(input),
                            max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                        };
                        return ResolverDecision::semantic(
                            contract,
                            "accessible checkbox/switch exposes is_checked transition",
                        );
                    }
                    if let Some(selected) = caps.is_selected {
                        let contract = VerificationContract {
                            action_id: input.action.id.clone(),
                            method: VerificationMethod::AccessibilityProperty,
                            target: input.target_identity.clone(),
                            expected: ExpectedPostcondition::PropertyValueEquals {
                                property: "is_selected".to_string(),
                                expected_value: (!selected).to_string(),
                            },
                            baseline: default_baseline(input),
                            max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                        };
                        return ResolverDecision::semantic(
                            contract,
                            "accessible checkbox/switch exposes is_selected transition",
                        );
                    }
                    if let Some(current_val) = caps.value.as_deref() {
                        if let Some(expected_value) = expected_binary_toggle(current_val) {
                            let contract = VerificationContract {
                                action_id: input.action.id.clone(),
                                method: VerificationMethod::AccessibilityProperty,
                                target: input.target_identity.clone(),
                                expected: ExpectedPostcondition::PropertyValueEquals {
                                    property: "value".to_string(),
                                    expected_value,
                                },
                                baseline: default_baseline(input),
                                max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                            };
                            return ResolverDecision::semantic(
                                contract,
                                "accessible checkbox/switch exposes binary state transition",
                            );
                        }
                    }
                    return ResolverDecision::unavailable(
                        "checkbox/switch does not expose a readable binary value yet",
                    );
                }
                if is_radio_role(&caps.role) || is_selectable_tab_role(&caps.role) {
                    if let Some(selected) = caps.is_selected {
                        if !selected {
                            let contract = VerificationContract {
                                action_id: input.action.id.clone(),
                                method: VerificationMethod::AccessibilityProperty,
                                target: input.target_identity.clone(),
                                expected: ExpectedPostcondition::PropertyValueEquals {
                                    property: "is_selected".to_string(),
                                    expected_value: "true".to_string(),
                                },
                                baseline: default_baseline(input),
                                max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                            };
                            return ResolverDecision::semantic(
                                contract,
                                "unselected radio/tab exposes is_selected transition",
                            );
                        }
                        return ResolverDecision::unavailable(
                            "radio/tab appears already selected; click may be a no-op",
                        );
                    }
                    if let Some(checked) = caps.is_checked {
                        if !checked {
                            let contract = VerificationContract {
                                action_id: input.action.id.clone(),
                                method: VerificationMethod::AccessibilityProperty,
                                target: input.target_identity.clone(),
                                expected: ExpectedPostcondition::PropertyValueEquals {
                                    property: "is_checked".to_string(),
                                    expected_value: "true".to_string(),
                                },
                                baseline: default_baseline(input),
                                max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                            };
                            return ResolverDecision::semantic(
                                contract,
                                "unselected radio/tab exposes is_checked transition",
                            );
                        }
                        return ResolverDecision::unavailable(
                            "radio/tab appears already checked; click may be a no-op",
                        );
                    }
                    if is_radio_role(&caps.role) {
                        if let Some(current_val) = caps.value.as_deref() {
                            let lower = current_val.trim().to_ascii_lowercase();
                            if matches!(lower.as_str(), "0" | "false" | "unchecked") {
                                let expected_value = if lower == "0" {
                                    "1".to_string()
                                } else {
                                    "true".to_string()
                                };
                                let contract = VerificationContract {
                                    action_id: input.action.id.clone(),
                                    method: VerificationMethod::AccessibilityProperty,
                                    target: input.target_identity.clone(),
                                    expected: ExpectedPostcondition::PropertyValueEquals {
                                        property: "value".to_string(),
                                        expected_value,
                                    },
                                    baseline: default_baseline(input),
                                    max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                                };
                                return ResolverDecision::semantic(
                                    contract,
                                    "unselected radio button exposes state transition",
                                );
                            }
                            return ResolverDecision::unavailable(
                                "radio button appears already selected; click may be a no-op",
                            );
                        }
                    }
                }
            }
            if let Some(contract) = build_explicit_expected_contract(input) {
                return ResolverDecision::semantic(
                    contract,
                    "explicit expected postcondition provided",
                );
            }
            if matches!(
                input.target_identity,
                TargetIdentity::OpaqueCanvas { .. } | TargetIdentity::Coordinates { .. }
            ) {
                if let Some(contract) = try_effect_only_region_contract(input) {
                    return ResolverDecision::effect_only(
                        contract,
                        "opaque/coordinate target can only be checked via existing baseline region diff",
                    );
                }
                return ResolverDecision::unavailable(
                    "opaque/coordinate click has no semantic contract and no existing visual baseline",
                );
            }
            return ResolverDecision::unavailable(
                "generic control exposes no predictable semantic postcondition",
            );
        }
        ActionType::MouseDrag => {
            if let (TargetIdentity::AxElement { bounds: Some(_), .. }, Some(_)) =
                (&input.target_identity, &input.ax_capabilities)
            {
                let contract = VerificationContract {
                    action_id: input.action.id.clone(),
                    method: VerificationMethod::AccessibilityGeometry,
                    target: input.target_identity.clone(),
                    expected: ExpectedPostcondition::GeometryChanged {
                        expected_bounds: None,
                        min_delta: MIN_GEOMETRY_DELTA_POINTS,
                    },
                    baseline: default_baseline(input),
                    max_wait_ms: DEFAULT_CONTRACT_MAX_WAIT_MS,
                };
                return ResolverDecision::semantic(
                    contract,
                    "accessible element exposes stable identity and bounds for geometry check",
                );
            }
            if let Some(contract) = try_effect_only_region_contract(input) {
                return ResolverDecision::effect_only(
                    contract,
                    "canvas/coordinate drag with existing baseline supports effect-only region diff",
                );
            }
            return ResolverDecision::unavailable(
                "drag target lacks accessible geometry and no existing visual baseline is present",
            );
        }
        _ => {
            if let Some(contract) = build_explicit_expected_contract(input) {
                return ResolverDecision::semantic(
                    contract,
                    "explicit expected postcondition provided",
                );
            }
            if let Some(contract) = try_effect_only_region_contract(input) {
                return ResolverDecision::effect_only(
                    contract,
                    "existing visual baseline supports effect-only region diff",
                );
            }
            ResolverDecision::unavailable("no reliable action-level verification contract available")
        }
    }
}

/// Finds the deepest (smallest-area) enabled accessibility element whose bounds contain `(x, y)`
/// in logical screen points. Never invents an element identity for opaque canvas hits.
pub fn hit_test_ax_element(snapshot: &UiSnapshot, x: f64, y: f64) -> Option<&UiElement> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    snapshot
        .elements
        .iter()
        .filter(|el| el.enabled)
        .filter_map(|el| {
            let b = el.bounds?;
            if b.width <= 0.0 || b.height <= 0.0 {
                return None;
            }
            if x >= b.x && x <= b.x + b.width && y >= b.y && y <= b.y + b.height {
                Some((b.width * b.height, el))
            } else {
                None
            }
        })
        .min_by(|(area_a, _), (area_b, _)| area_a.total_cmp(area_b))
        .map(|(_, el)| el)
}

fn rect_moved_by(before: Rect, after: Rect, min_delta: f64) -> bool {
    let dx = (after.x - before.x).abs();
    let dy = (after.y - before.y).abs();
    let dw = (after.width - before.width).abs();
    let dh = (after.height - before.height).abs();
    dx >= min_delta || dy >= min_delta || dw >= min_delta || dh >= min_delta
}

/// Evaluates a [`VerificationContract`] against already-collected post-action evidence.
///
/// Guarantees:
/// - Dispatch failure is never masked as verification failure (and vice versa).
/// - `ScreenshotRegionDiff` is strictly capped at `ActionVerificationStatus::EffectObserved`.
/// - Missing evidence yields `Indeterminate` or `NotObserved`, never a false `Confirmed`.
pub fn evaluate_contract(
    contract: &VerificationContract,
    dispatch: DispatchStatus,
    execution_ms: u64,
    verification_ms: u64,
    after_snapshot: Option<&UiSnapshot>,
    region_diff_observed: Option<bool>,
) -> ActionOutcome {
    if dispatch == DispatchStatus::Failed || dispatch == DispatchStatus::NotAttempted {
        return ActionOutcome {
            action_id: contract.action_id.clone(),
            dispatch,
            verification: ActionVerificationStatus::NotApplicable,
            execution_ms,
            verification_ms,
        };
    }

    if contract.validate().is_err() {
        return ActionOutcome {
            action_id: contract.action_id.clone(),
            dispatch,
            verification: ActionVerificationStatus::Indeterminate,
            execution_ms,
            verification_ms,
        };
    }

    let verification = match &contract.expected {
        ExpectedPostcondition::RegionDiff { frame, .. } => {
            if !matches!(
                frame.kind,
                CoordinateFrameKind::NormalizedWindow1000
                    | CoordinateFrameKind::CroppedRegionNormalized1000
                    | CoordinateFrameKind::LogicalScreenPoints
            ) {
                ActionVerificationStatus::Indeterminate
            } else {
                match region_diff_observed {
                    Some(true) => ActionVerificationStatus::EffectObserved,
                    Some(false) => ActionVerificationStatus::NotObserved,
                    None => ActionVerificationStatus::Indeterminate,
                }
            }
        }
        ExpectedPostcondition::ActiveBundleEquals { bundle_id } => match after_snapshot {
            Some(snap) if snap.bundle_id.eq_ignore_ascii_case(bundle_id) => {
                ActionVerificationStatus::Confirmed
            }
            Some(_) => ActionVerificationStatus::NotObserved,
            None => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::WindowTitleContains { substring } => match after_snapshot {
            Some(snap) => {
                let needle = substring.to_ascii_lowercase();
                if snap
                    .window_title
                    .as_deref()
                    .is_some_and(|t| t.to_ascii_lowercase().contains(&needle))
                {
                    ActionVerificationStatus::Confirmed
                } else {
                    ActionVerificationStatus::NotObserved
                }
            }
            None => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::ElementPresent { element_id } => match after_snapshot {
            Some(snap) => {
                if snap.elements.iter().any(|e| e.id == *element_id) {
                    ActionVerificationStatus::Confirmed
                } else {
                    ActionVerificationStatus::NotObserved
                }
            }
            None => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::ElementAbsent { element_id } => match after_snapshot {
            Some(snap) => {
                if snap.elements.iter().all(|e| e.id != *element_id) {
                    ActionVerificationStatus::Confirmed
                } else {
                    ActionVerificationStatus::NotObserved
                }
            }
            None => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::TextValueEquals { expected_text } => match (
            after_snapshot,
            &contract.target,
        ) {
            (Some(snap), TargetIdentity::AxElement { element_id, .. }) => {
                match snap.elements.iter().find(|e| e.id == *element_id) {
                    Some(el) => {
                        let actual = el.value.as_deref().unwrap_or("");
                        if actual == expected_text.as_str() {
                            ActionVerificationStatus::Confirmed
                        } else {
                            ActionVerificationStatus::NotObserved
                        }
                    }
                    None => ActionVerificationStatus::Indeterminate,
                }
            }
            _ => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::PropertyValueEquals {
            property,
            expected_value,
        } => match (after_snapshot, &contract.target) {
            (Some(snap), TargetIdentity::AxElement { element_id, .. }) => {
                match snap.elements.iter().find(|e| e.id == *element_id) {
                    Some(el) if property == "value" => {
                        if el.value.as_deref() == Some(expected_value.as_str()) {
                            ActionVerificationStatus::Confirmed
                        } else {
                            ActionVerificationStatus::NotObserved
                        }
                    }
                    Some(el) if property == "is_checked" => match el.is_checked {
                        Some(actual) if actual.to_string() == *expected_value => {
                            ActionVerificationStatus::Confirmed
                        }
                        Some(_) => ActionVerificationStatus::NotObserved,
                        None => ActionVerificationStatus::Indeterminate,
                    },
                    Some(el) if property == "is_selected" => match el.is_selected {
                        Some(actual) if actual.to_string() == *expected_value => {
                            ActionVerificationStatus::Confirmed
                        }
                        Some(_) => ActionVerificationStatus::NotObserved,
                        None => ActionVerificationStatus::Indeterminate,
                    },
                    Some(_) | None => ActionVerificationStatus::Indeterminate,
                }
            }
            _ => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::PropertyValueContains {
            property,
            substring,
        } => match (after_snapshot, &contract.target) {
            (Some(snap), TargetIdentity::AxElement { element_id, .. }) => {
                match snap.elements.iter().find(|e| e.id == *element_id) {
                    Some(el) if property == "value" => {
                        let needle = substring.to_ascii_lowercase();
                        if el
                            .value
                            .as_deref()
                            .is_some_and(|v| v.to_ascii_lowercase().contains(&needle))
                        {
                            ActionVerificationStatus::Confirmed
                        } else {
                            ActionVerificationStatus::NotObserved
                        }
                    }
                    Some(_) | None => ActionVerificationStatus::Indeterminate,
                }
            }
            _ => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::FocusedEquals { expected_focused } => match (
            after_snapshot,
            &contract.target,
        ) {
            (Some(snap), TargetIdentity::AxElement { element_id, .. }) => {
                match snap.elements.iter().find(|e| e.id == *element_id) {
                    Some(el) if el.focused == *expected_focused => {
                        ActionVerificationStatus::Confirmed
                    }
                    Some(_) => ActionVerificationStatus::NotObserved,
                    None => ActionVerificationStatus::Indeterminate,
                }
            }
            _ => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::EnabledEquals { expected_enabled } => match (
            after_snapshot,
            &contract.target,
        ) {
            (Some(snap), TargetIdentity::AxElement { element_id, .. }) => {
                match snap.elements.iter().find(|e| e.id == *element_id) {
                    Some(el) if el.enabled == *expected_enabled => {
                        ActionVerificationStatus::Confirmed
                    }
                    Some(_) => ActionVerificationStatus::NotObserved,
                    None => ActionVerificationStatus::Indeterminate,
                }
            }
            _ => ActionVerificationStatus::Indeterminate,
        },
        ExpectedPostcondition::GeometryChanged {
            expected_bounds,
            min_delta,
        } => match (after_snapshot, &contract.target) {
            (
                Some(snap),
                TargetIdentity::AxElement {
                    element_id,
                    bounds: Some(before_bounds),
                    ..
                },
            ) => match snap.elements.iter().find(|e| e.id == *element_id) {
                Some(el) => match el.bounds {
                    Some(after_bounds) => {
                        if let Some(target_rect) = expected_bounds {
                            if after_bounds.approx_eq(target_rect, *min_delta) {
                                ActionVerificationStatus::Confirmed
                            } else {
                                ActionVerificationStatus::NotObserved
                            }
                        } else if rect_moved_by(*before_bounds, after_bounds, *min_delta) {
                            ActionVerificationStatus::Confirmed
                        } else {
                            ActionVerificationStatus::NotObserved
                        }
                    }
                    None => ActionVerificationStatus::Indeterminate,
                },
                None => ActionVerificationStatus::Indeterminate,
            },
            _ => ActionVerificationStatus::Indeterminate,
        },
    };

    ActionOutcome {
        action_id: contract.action_id.clone(),
        dispatch,
        verification,
        execution_ms,
        verification_ms,
    }
}

/// Formats an [`ActionOutcome`] into terse, action-oriented feedback for the model
/// without leaking internal enum names.
pub fn format_outcome_for_model(action_summary: &str, outcome: &ActionOutcome) -> String {
    if outcome.dispatch == DispatchStatus::Failed {
        return format!("{action_summary} (failed to dispatch)");
    }
    match outcome.verification {
        ActionVerificationStatus::Confirmed => format!("{action_summary} (confirmed)"),
        ActionVerificationStatus::EffectObserved => {
            format!("{action_summary} (visual change observed)")
        }
        ActionVerificationStatus::NotObserved => format!("{action_summary} (no change observed)"),
        ActionVerificationStatus::Indeterminate => format!("{action_summary} (result unclear)"),
        ActionVerificationStatus::Unavailable | ActionVerificationStatus::NotApplicable => {
            action_summary.to_string()
        }
    }
}
