//! Phase 1 internal verification data contracts and wait contracts.
//!
//! These types define what Phase 2's action-verification resolver and Phase 3's
//! wait coordinator will consume and produce. No resolver or post-action capture
//! behavior is implemented in this module.

use crate::schema::{Action, Rect, UiElement, UiSnapshot};
use serde::{Deserialize, Serialize};

/// Whether and how strongly a post-action effect can be verified in a given context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationAvailability {
    /// Target exposes reliable semantic state that can prove the specific expected effect.
    Semantic,
    /// Only an unattributed visual or generic screen effect can be observed.
    EffectOnly,
    /// Action could have an effect, but this context lacks a suitable observation channel.
    Unavailable,
    /// Action does not produce a UI effect (for example, replying to the user).
    NotApplicable,
}

/// Observation mechanism referenced by a [`VerificationContract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationMethod {
    AccessibilityProperty,
    AccessibilityGeometry,
    NativeState,
    ScreenshotRegionDiff,
}

/// Verification outcome for a single action, separate from dispatch status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionVerificationStatus {
    /// Specific expected postcondition was established by suitable evidence.
    Confirmed,
    /// A generic effect (such as a pixel diff) was observed, without semantic proof.
    EffectObserved,
    /// Evidence was collected, but the expected effect was not observed.
    NotObserved,
    /// No suitable verification contract/channel was available for this context.
    Unavailable,
    /// Evidence was ambiguous, partial, or interrupted before reaching a conclusion.
    Indeterminate,
    /// Action does not produce a verifiable UI effect.
    NotApplicable,
}

/// Whether the action dispatch itself was sent/accepted, independent of verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DispatchStatus {
    NotAttempted,
    Accepted,
    Failed,
    Unknown,
}

/// Coordinate system identifying how numeric bounds or pointer positions are interpreted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoordinateFrameKind {
    NormalizedWindow1000,
    LogicalScreenPoints,
    CroppedRegionNormalized1000,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinateFrame {
    pub kind: CoordinateFrameKind,
    pub origin_x: f64,
    pub origin_y: f64,
    pub width: f64,
    pub height: f64,
}

impl CoordinateFrame {
    pub fn normalized_window(width: f64, height: f64) -> Self {
        Self {
            kind: CoordinateFrameKind::NormalizedWindow1000,
            origin_x: 0.0,
            origin_y: 0.0,
            width,
            height,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.origin_x.is_finite()
            && self.origin_y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }
}

/// Owning application and window identity for a verification observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowIdentity {
    pub app_name: String,
    pub bundle_id: String,
    pub pid: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_bounds: Option<Rect>,
}

impl From<&UiSnapshot> for WindowIdentity {
    fn from(snapshot: &UiSnapshot) -> Self {
        Self {
            app_name: snapshot.app_name.clone(),
            bundle_id: snapshot.bundle_id.clone(),
            pid: snapshot.pid,
            window_title: snapshot.window_title.clone(),
            window_bounds: snapshot.window_bounds,
        }
    }
}

/// Currently exposed accessibility capabilities drawn directly from [`UiElement`].
///
/// Intentionally omits properties that `UiElement` does not expose today (such as
/// dedicated `is_checked`, `is_selected`, or parent/child element identities).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AccessibilityCapabilities {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subrole: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifier: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Rect>,
    pub enabled: bool,
    pub focused: bool,
    #[serde(default)]
    pub actions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_checked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_selected: Option<bool>,
}

impl From<&UiElement> for AccessibilityCapabilities {
    fn from(el: &UiElement) -> Self {
        Self {
            role: el.role.clone(),
            subrole: el.subrole.clone(),
            title: el.title.clone(),
            label: el.label.clone(),
            value: el.value.clone(),
            identifier: el.identifier.clone(),
            bounds: el.bounds,
            enabled: el.enabled,
            focused: el.focused,
            actions: el.actions.clone(),
            is_checked: el.is_checked,
            is_selected: el.is_selected,
        }
    }
}

/// Resolved identity of an action's target, modeled separately from its capabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TargetIdentity {
    AxElement {
        element_id: String,
        role: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds: Option<Rect>,
        owning_window: WindowIdentity,
    },
    VisualTarget {
        target_number: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bounds: Option<Rect>,
        observation_generation: u64,
    },
    Coordinates {
        x: f64,
        y: f64,
        frame: CoordinateFrame,
    },
    OpaqueCanvas {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        region: Option<Rect>,
        frame: CoordinateFrame,
    },
    None,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObservationKind {
    AccessibilitySnapshot,
    Screenshot,
    CroppedRegion { rect: [f64; 4] },
    NativeState,
}

/// Reference to a baseline or comparison observation captured at a specific generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationReference {
    pub generation: u64,
    pub timestamp_ms: u64,
    pub kind: ObservationKind,
}

/// Specific expected postcondition that a [`VerificationContract`] tests.
///
/// A contract represents a specific expected effect rather than a generic request
/// to detect any change.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExpectedPostcondition {
    PropertyValueEquals {
        property: String,
        expected_value: String,
    },
    PropertyValueContains {
        property: String,
        substring: String,
    },
    TextValueEquals {
        expected_text: String,
    },
    FocusedEquals {
        expected_focused: bool,
    },
    EnabledEquals {
        expected_enabled: bool,
    },
    GeometryChanged {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expected_bounds: Option<Rect>,
        min_delta: f64,
    },
    ElementPresent {
        element_id: String,
    },
    ElementAbsent {
        element_id: String,
    },
    ActiveBundleEquals {
        bundle_id: String,
    },
    WindowTitleContains {
        substring: String,
    },
    /// Visual-only diff contract; can establish `EffectObserved`, never semantic confirmation.
    RegionDiff {
        rect: [f64; 4],
        frame: CoordinateFrame,
    },
}

impl ExpectedPostcondition {
    pub fn can_establish_semantic_confirmation(&self) -> bool {
        !matches!(self, Self::RegionDiff { .. })
    }
}

/// Contract describing how Phase 2 should verify one action's specific expected effect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationContract {
    pub action_id: String,
    pub method: VerificationMethod,
    pub target: TargetIdentity,
    pub expected: ExpectedPostcondition,
    pub baseline: ObservationReference,
    pub max_wait_ms: u64,
}

impl VerificationContract {
    /// Validates internal consistency invariants on a verification contract.
    pub fn validate(&self) -> Result<(), String> {
        if self.action_id.trim().is_empty() {
            return Err("verification contract action_id cannot be empty".into());
        }
        if self.max_wait_ms == 0 {
            return Err("verification contract max_wait_ms must be greater than 0".into());
        }
        match (&self.method, &self.expected) {
            (VerificationMethod::ScreenshotRegionDiff, ExpectedPostcondition::RegionDiff { rect, frame }) => {
                if !frame.is_valid() {
                    return Err("region diff coordinate frame must have positive finite dimensions".into());
                }
                if matches!(
                    frame.kind,
                    CoordinateFrameKind::NormalizedWindow1000
                        | CoordinateFrameKind::CroppedRegionNormalized1000
                ) && !rect.iter().all(|v| v.is_finite() && (0.0..=1000.0).contains(v))
                {
                    return Err("normalized region diff coordinates must be within 0..=1000".into());
                }
                if rect[2] <= rect[0] || rect[3] <= rect[1] {
                    return Err("region diff rect must have x2 > x1 and y2 > y1".into());
                }
            }
            (VerificationMethod::ScreenshotRegionDiff, _) => {
                return Err(
                    "ScreenshotRegionDiff can only pair with ExpectedPostcondition::RegionDiff; it cannot establish semantic postconditions"
                        .into(),
                );
            }
            (_, ExpectedPostcondition::RegionDiff { .. }) => {
                return Err(
                    "ExpectedPostcondition::RegionDiff requires VerificationMethod::ScreenshotRegionDiff"
                        .into(),
                );
            }
            (
                VerificationMethod::AccessibilityProperty | VerificationMethod::AccessibilityGeometry,
                _,
            ) => {
                if matches!(self.target, TargetIdentity::OpaqueCanvas { .. }) {
                    return Err(
                        "opaque canvas targets cannot use accessibility verification methods without an AX element identity"
                            .into(),
                    );
                }
                if matches!(self.target, TargetIdentity::Coordinates { .. }) {
                    return Err(
                        "raw coordinate targets cannot use accessibility verification methods without an AX element identity"
                            .into(),
                    );
                }
            }
            (VerificationMethod::NativeState, _) => {}
        }
        if let ExpectedPostcondition::GeometryChanged { min_delta, .. } = &self.expected {
            if !min_delta.is_finite() || *min_delta <= 0.0 {
                return Err("GeometryChanged min_delta must be finite and greater than 0".into());
            }
        }
        Ok(())
    }

    /// Maximum verification status this contract can legitimately produce.
    pub fn max_supported_status(&self) -> ActionVerificationStatus {
        if self.expected.can_establish_semantic_confirmation()
            && self.method != VerificationMethod::ScreenshotRegionDiff
        {
            ActionVerificationStatus::Confirmed
        } else {
            ActionVerificationStatus::EffectObserved
        }
    }
}

/// Read-only input bundle that Phase 2's verifiability resolver will receive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationRuleInput {
    /// Existing repository action definition; no duplicate action model is introduced.
    pub action: Action,
    pub target_identity: TargetIdentity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ax_capabilities: Option<AccessibilityCapabilities>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_observation: Option<ObservationReference>,
    pub owning_window: WindowIdentity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinate_frame: Option<CoordinateFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visual_region: Option<Rect>,
}

/// Expressive action outcome model separating dispatch from verification evidence.
///
/// Legacy `crate::schema::ActionResult` remains unchanged in Phase 1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionOutcome {
    pub action_id: String,
    pub dispatch: DispatchStatus,
    pub verification: ActionVerificationStatus,
    pub execution_ms: u64,
    pub verification_ms: u64,
}

impl ActionOutcome {
    pub fn is_dispatch_failure(&self) -> bool {
        self.dispatch == DispatchStatus::Failed
    }

    pub fn is_semantically_confirmed(&self) -> bool {
        self.verification == ActionVerificationStatus::Confirmed
    }

    pub fn has_observed_effect(&self) -> bool {
        matches!(
            self.verification,
            ActionVerificationStatus::Confirmed | ActionVerificationStatus::EffectObserved
        )
    }

    /// Missing or unconfirmed verification evidence never triggers an automatic retry.
    pub fn should_auto_retry(&self) -> bool {
        let _ = VerificationBoundaryPolicy::AUTO_RETRY_ON_MISSING_EVIDENCE;
        false
    }
}

/// Explicit behavioral boundaries that Phase 2's resolver must obey.
pub struct VerificationBoundaryPolicy;

impl VerificationBoundaryPolicy {
    pub const NOT_OBSERVED_IS_DISPATCH_FAILURE: bool = false;
    pub const MISSING_CONTRACT_IS_FAILURE: bool = false;
    pub const GENERIC_DIFF_IS_SEMANTIC_CONFIRMATION: bool = false;
    pub const AUTO_RETRY_ON_MISSING_EVIDENCE: bool = false;
    pub const REQUIRES_LLM_CALL: bool = false;
}

/// Fixed wait duration bounds (in seconds), preserving existing behavior.
pub const FIXED_WAIT_MIN_SECS: f64 = 0.1;
pub const FIXED_WAIT_MAX_SECS: f64 = 2.0;

/// Region wait timeout bounds (in seconds), preserving existing behavior.
pub const REGION_WAIT_DEFAULT_SECS: f64 = 30.0;
pub const REGION_WAIT_MIN_SECS: f64 = 1.0;
pub const REGION_WAIT_MAX_SECS: f64 = 120.0;

/// Typed wait specification shared between parsing and Phase 3's wait coordinator.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WaitSpec {
    Fixed { duration_ms: u64 },
    FullScreen { timeout_ms: Option<u64> },
    FocusedApp { timeout_ms: Option<u64> },
    RegionChange { rect: [f64; 4], timeout_ms: u64 },
    RegionTextChange { rect: [f64; 4], timeout_ms: u64 },
}

impl WaitSpec {
    pub fn fixed_secs(seconds: f64) -> Result<Self, String> {
        if !seconds.is_finite() {
            return Err("wait duration must be a finite number of seconds".into());
        }
        if !(FIXED_WAIT_MIN_SECS..=FIXED_WAIT_MAX_SECS).contains(&seconds) {
            return Err(format!(
                "wait duration {seconds} must be between {FIXED_WAIT_MIN_SECS} and {FIXED_WAIT_MAX_SECS} seconds"
            ));
        }
        Ok(Self::Fixed {
            duration_ms: (seconds * 1000.0).round() as u64,
        })
    }

    pub fn region_text_change(rect: [f64; 4], timeout_secs: Option<f64>) -> Result<Self, String> {
        let Self::RegionChange { rect, timeout_ms } = Self::region_change(rect, timeout_secs)? else {
            unreachable!()
        };
        Ok(Self::RegionTextChange { rect, timeout_ms })
    }

    pub fn region_change(rect: [f64; 4], timeout_secs: Option<f64>) -> Result<Self, String> {
        if !rect
            .iter()
            .all(|v| v.is_finite() && (0.0..=1000.0).contains(v))
        {
            return Err("wait diff expects 4 normalized coordinates in 0..=1000".into());
        }
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            return Err("wait diff region must have x2 > x1 and y2 > y1".into());
        }
        let secs = match timeout_secs {
            Some(v) => {
                if !v.is_finite() {
                    return Err("wait diff timeout must be a finite number of seconds".into());
                }
                if !(REGION_WAIT_MIN_SECS..=REGION_WAIT_MAX_SECS).contains(&v) {
                    return Err(format!(
                        "wait diff timeout {v} must be between {REGION_WAIT_MIN_SECS} and {REGION_WAIT_MAX_SECS} seconds"
                    ));
                }
                v
            }
            None => REGION_WAIT_DEFAULT_SECS,
        };
        Ok(Self::RegionChange {
            rect,
            timeout_ms: (secs * 1000.0).round() as u64,
        })
    }

    pub fn full_screen(timeout_secs: Option<f64>) -> Result<Self, String> {
        let timeout_ms = parse_optional_event_timeout_ms("wait full_screen", timeout_secs)?;
        Ok(Self::FullScreen { timeout_ms })
    }

    pub fn focused_app(timeout_secs: Option<f64>) -> Result<Self, String> {
        let timeout_ms = parse_optional_event_timeout_ms("wait focused_app", timeout_secs)?;
        Ok(Self::FocusedApp { timeout_ms })
    }

    pub fn validate(&self) -> Result<(), String> {
        match *self {
            Self::Fixed { duration_ms } => {
                let min_ms = (FIXED_WAIT_MIN_SECS * 1000.0).round() as u64;
                let max_ms = (FIXED_WAIT_MAX_SECS * 1000.0).round() as u64;
                if !(min_ms..=max_ms).contains(&duration_ms) {
                    return Err(format!(
                        "fixed wait duration_ms {duration_ms} must be between {min_ms} and {max_ms}"
                    ));
                }
                Ok(())
            }
            Self::FullScreen { timeout_ms } => {
                parse_optional_event_timeout_ms(
                    "wait full_screen",
                    timeout_ms.map(|ms| ms as f64 / 1000.0),
                )
                .map(|_| ())
            }
            Self::FocusedApp { timeout_ms } => {
                parse_optional_event_timeout_ms(
                    "wait focused_app",
                    timeout_ms.map(|ms| ms as f64 / 1000.0),
                )
                .map(|_| ())
            }
            Self::RegionChange { rect, timeout_ms } => {
                Self::region_change(rect, Some(timeout_ms as f64 / 1000.0)).map(|_| ())
            }
            Self::RegionTextChange { rect, timeout_ms } => {
                Self::region_text_change(rect, Some(timeout_ms as f64 / 1000.0)).map(|_| ())
            }
        }
    }

    pub fn is_event_driven(&self) -> bool {
        !matches!(self, Self::Fixed { .. })
    }
}

fn parse_optional_event_timeout_ms(
    label: &str,
    timeout_secs: Option<f64>,
) -> Result<Option<u64>, String> {
    let Some(secs) = timeout_secs else {
        return Ok(None);
    };
    if !secs.is_finite() {
        return Err(format!("{label} timeout must be a finite number of seconds"));
    }
    if !(REGION_WAIT_MIN_SECS..=REGION_WAIT_MAX_SECS).contains(&secs) {
        return Err(format!(
            "{label} timeout {secs} must be between {REGION_WAIT_MIN_SECS} and {REGION_WAIT_MAX_SECS} seconds"
        ));
    }
    Ok(Some((secs * 1000.0).round() as u64))
}

/// Typed wait result distinguishing wake-up, timeout, and interruption.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WaitOutcome {
    /// Fixed wait elapsed normally.
    Completed { elapsed_ms: u64 },
    /// Screen changed inside the watched region; this is a wake-up signal, not proof
    /// that the underlying transition finished.
    ScreenChangedWakeup { elapsed_ms: u64 },
    /// Timeout expired before a wake-up signal arrived. Does NOT assert nothing happened.
    TimedOut { elapsed_ms: u64 },
    /// Wait was stopped by an explicit interruption before completing or timing out.
    Interrupted { elapsed_ms: u64, reason: String },
}

impl WaitOutcome {
    pub fn is_timed_out(&self) -> bool {
        matches!(self, Self::TimedOut { .. })
    }

    pub fn is_interrupted(&self) -> bool {
        matches!(self, Self::Interrupted { .. })
    }

    pub fn format_terse(&self) -> String {
        match self {
            Self::Completed { elapsed_ms } => format!("waited {elapsed_ms}ms"),
            Self::ScreenChangedWakeup { elapsed_ms } => {
                format!("screen changed after {elapsed_ms}ms")
            }
            Self::TimedOut { elapsed_ms } => {
                format!("wait timed out after {elapsed_ms}ms (no wake-up signal observed)")
            }
            Self::Interrupted { elapsed_ms, reason } => {
                format!("wait interrupted after {elapsed_ms}ms: {reason}")
            }
        }
    }
}
