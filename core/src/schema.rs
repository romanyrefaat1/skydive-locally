use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Bounding rectangle in logical screen points (top-left origin).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    pub fn center(&self) -> (f64, f64) {
        (self.x + self.width / 2.0, self.y + self.height / 2.0)
    }

    pub fn approx_eq(&self, other: &Rect, eps: f64) -> bool {
        (self.x - other.x).abs() <= eps
            && (self.y - other.y).abs() <= eps
            && (self.width - other.width).abs() <= eps
            && (self.height - other.height).abs() <= eps
    }
}

/// Compact representation of a single macOS Accessibility UI element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiElement {
    /// Stable deterministic identifier (e.g. hash of pid + role + identifier/title + structural path).
    pub id: String,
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
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub focused: bool,
    /// Optional state exposed by the accessibility provider. None means unknown, not false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expanded: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressed: Option<bool>,
    #[serde(default)]
    pub actions: Vec<String>,
    /// Nearest meaningful semantic parent/landmark (e.g. "toolbar", "sidebar", "webpage > search").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_context: Option<String>,
}

/// Summary of another visible on-screen window (e.g. tiled beside the focused app).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisibleWindow {
    pub app_name: String,
    pub bundle_id: String,
    pub window_title: String,
}

/// Snapshot of the currently focused application and window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiSnapshot {
    pub timestamp_ms: u64,
    pub app_name: String,
    pub bundle_id: String,
    pub pid: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_bounds: Option<Rect>,
    /// Compact list of visible, interactable, or semantically relevant elements.
    pub elements: Vec<UiElement>,
    /// True if the snapshot was obtained via AX notifications vs fallback poll.
    #[serde(default)]
    pub from_notification: bool,
    /// Other visible on-screen windows (from CGWindowListCopyWindowInfo).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub visible_windows: Vec<VisibleWindow>,
    /// Native browser load state ("loading", "interactive", "complete") from AXLoaded / document.readyState.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_ready_state: Option<String>,
}

/// Incremental state difference between two snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiDiff {
    pub timestamp_ms: u64,
    pub app_changed: bool,
    pub window_changed: bool,
    pub app_name: String,
    pub bundle_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    pub added: Vec<UiElement>,
    pub removed_ids: Vec<String>,
    pub updated: Vec<ElementChange>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementChange {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<Option<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focused: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected: Option<Option<bool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checked: Option<Option<bool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expanded: Option<Option<bool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pressed: Option<Option<bool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<Option<Rect>>,
}

/// Target for an agent action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionTarget {
    ElementId { id: String },
    Som { index: usize },
    App { bundle_id: String },
    MenuPath { path: Vec<String> },
    Shortcut { keys: Vec<String> },
    Coordinates { x: f64, y: f64 },
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionType {
    // Read-only
    ObserveUi,
    ReadElement,
    Reply,
    AskUser,
    // Reversible
    OpenApp,
    OpenUrl,
    OpenSpotlight,
    OpenFolder,
    WindowControl,
    MediaControl,
    FocusWindow,
    PressElement,
    TypeText,
    PressShortcut,
    Scroll,
    SelectMenuItem,
    MouseClick,
    MouseDrag,
    // Sensitive or irreversible
    SubmitForm,
    SendMessage,
    DeleteToTrash,
    PermanentDelete,
    ChangeSystemSetting,
    CredentialInput,
    Purchase,
    ShellCommand,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Precondition {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_must_exist: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_must_be_enabled: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ExpectedResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_bundle_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title_contains: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_contains: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element_exists: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub element_gone: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    pub id: String,
    pub action: ActionType,
    pub target: ActionTarget,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub preconditions: Precondition,
    #[serde(default)]
    pub expected_result: ExpectedResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationOutcome {
    /// The intended postcondition was observed.
    Verified,
    /// The action was rejected or could not be dispatched.
    Failed,
    /// The native input was dispatched, but the resulting UI effect is not yet known.
    Indeterminate,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionResult {
    pub action_id: String,
    /// True means the native action was dispatched successfully.
    /// It can be true while `verified` is false, which means indeterminate rather than failure.
    pub success: bool,
    /// True only when the intended postcondition was independently observed.
    pub verified: bool,
    pub execution_ms: u64,
    pub verification_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_value: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl ActionResult {
    pub fn verification_outcome(&self) -> VerificationOutcome {
        if self.verified {
            VerificationOutcome::Verified
        } else if self.success {
            VerificationOutcome::Indeterminate
        } else {
            VerificationOutcome::Failed
        }
    }
}

/// NDJSON IPC messages between Rust core and Swift native daemon.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IpcRequest {
    Ping {
        id: String,
    },
    CheckPermissions {
        id: String,
    },
    ListApps {
        id: String,
    },
    ListMenuItems {
        id: String,
    },
    GetSnapshot {
        id: String,
        force_refresh: bool,
    },
    ExecuteNativeAction {
        id: String,
        action: Action,
    },
    ShowConfirmation {
        id: String,
        title: String,
        detail: String,
        delay_ms: u64,
    },
    SetAgentStatus {
        id: String,
        status: String,
    },
    RequestUserInput {
        id: String,
        question: String,
    },
    StartVoice {
        id: String,
    },
    StopVoice {
        id: String,
    },
    TranscribeAudio {
        id: String,
        audio_path: String,
    },
    CaptureOcr {
        id: String,
        include_image: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_pid: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        capture_mode: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_window_title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        target_window_bounds: Option<[f64; 4]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        crop_rect: Option<[f64; 4]>,
    },
    CancelCapture {
        id: String,
        request_id: String,
    },
    WaitForScreenSettle {
        id: String,
        quiet_ms: u64,
        timeout_ms: u64,
    },
    GetScreenChangeGeneration {
        id: String,
    },
    WaitForScreenChange {
        id: String,
        #[serde(default)]
        since_generation: Option<u64>,
        timeout_ms: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IpcMessage {
    Response {
        id: String,
        ok: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        payload: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    Event {
        event: NativeEvent,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NativeEvent {
    AccessibilityChanged {
        snapshot: UiSnapshot,
    },
    UserInputDetected {
        input_kind: String,
        timestamp_ms: u64,
    },
    EmergencyStopPressed {
        timestamp_ms: u64,
    },
    VoicePartial {
        text: String,
        duration_ms: u64,
    },
    VoiceFinal {
        text: String,
        duration_ms: u64,
    },
    VoiceStatus {
        state: String,
        #[serde(default)]
        detail: Option<String>,
    },
    TaskSubmitted {
        text: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppEntry {
    pub name: String,
    pub bundle_id: String,
    pub path: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuItemEntry {
    pub title: String,
    pub path: Vec<String>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrElement {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionCapture {
    pub ocr_elements: Vec<OcrElement>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_base64: Option<String>,
    pub window_width: f64,
    pub window_height: f64,
    #[serde(default)]
    pub window_x: f64,
    #[serde(default)]
    pub window_y: f64,
    #[serde(default)]
    pub image_pixel_width: f64,
    #[serde(default)]
    pub image_pixel_height: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ScreenSettleStatus {
    pub settled: bool,
    pub last_diff: f64,
    pub quiet_for_ms: u64,
    pub elapsed_ms: u64,
}
