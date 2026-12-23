//! Canonical command specification shared across the script parser, model-facing
//! syntax reference, local XGrammar, and hosted function tool schemas.

use serde::{Deserialize, Serialize};

pub const COORDINATE_MIN: u16 = 0;
pub const COORDINATE_MAX: u16 = 1000;

pub const SCREENSHOT_PADDING_DEFAULT: f64 = 32.0;
pub const SCREENSHOT_PADDING_MIN: f64 = 0.0;
pub const SCREENSHOT_PADDING_MAX: f64 = 250.0;

pub const SUPPORTED_FOLDERS: &[&str] = &[
    "downloads",
    "desktop",
    "documents",
    "pictures",
    "music",
    "movies",
    "applications",
];

pub const CANONICAL_SCREENSHOT_SCOPES: &[&str] = &[
    "full_screen",
    "focused_app",
    "region",
    "element",
    "mark",
    "diff",
];

/// Canonical identifier for every valid SkydiveScript command.
///
/// There is intentionally no agent-facing `verify` command; action outcomes are
/// collected automatically by the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandId {
    Press,
    Click,
    Double,
    Right,
    Drag,
    Circle,
    Scroll,
    Key,
    Type,
    Wait,
    Check,
    Remember,
    Watch,
    Assert,
    Open,
    OpenFolder,
    Screenshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandArgKind {
    AxId,
    TargetNumber,
    Coordinate,
    Text,
    QuotedText,
    DurationSeconds,
    TimeoutSeconds,
    FolderName,
    ScrollDirection,
    ScreenshotScope,
}

#[derive(Debug, Clone, Copy)]
pub struct CommandSpec {
    pub id: CommandId,
    pub name: &'static str,
    pub syntax: &'static str,
    pub args: &'static [CommandArgKind],
    pub hosted_tools: &'static [&'static str],
}

/// Single canonical command catalogue driving allowlist validation, syntax
/// references, grammar generation, and hosted-tool parity checks.
pub const CANONICAL_COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        id: CommandId::Press,
        name: "press",
        syntax: "press AX_ID",
        args: &[CommandArgKind::AxId],
        hosted_tools: &["press"],
    },
    CommandSpec {
        id: CommandId::Click,
        name: "click",
        syntax: "click N or click X Y",
        args: &[CommandArgKind::TargetNumber, CommandArgKind::Coordinate],
        hosted_tools: &["click_target", "click_coordinates"],
    },
    CommandSpec {
        id: CommandId::Double,
        name: "double",
        syntax: "double N or double X Y",
        args: &[CommandArgKind::TargetNumber, CommandArgKind::Coordinate],
        hosted_tools: &["click_target", "click_coordinates"],
    },
    CommandSpec {
        id: CommandId::Right,
        name: "right",
        syntax: "right N or right X Y",
        args: &[CommandArgKind::TargetNumber, CommandArgKind::Coordinate],
        hosted_tools: &["click_target", "click_coordinates"],
    },
    CommandSpec {
        id: CommandId::Drag,
        name: "drag",
        syntax: "drag N M or drag X1 Y1 X2 Y2",
        args: &[CommandArgKind::TargetNumber, CommandArgKind::Coordinate],
        hosted_tools: &["drag_targets", "drag_coordinates"],
    },
    CommandSpec {
        id: CommandId::Circle,
        name: "circle",
        syntax: "circle X1 Y1 X2 Y2",
        args: &[CommandArgKind::Coordinate],
        hosted_tools: &["circle"],
    },
    CommandSpec {
        id: CommandId::Scroll,
        name: "scroll",
        syntax: "scroll up or scroll down",
        args: &[CommandArgKind::ScrollDirection],
        hosted_tools: &["scroll"],
    },
    CommandSpec {
        id: CommandId::Key,
        name: "key",
        syntax: "key KEYS",
        args: &[CommandArgKind::Text],
        hosted_tools: &["key"],
    },
    CommandSpec {
        id: CommandId::Type,
        name: "type",
        syntax: "type PLACE TEXT (PLACE is a listed AX/DOM input ID or focused)",
        args: &[CommandArgKind::AxId, CommandArgKind::Text],
        hosted_tools: &["type"],
    },
    CommandSpec {
        id: CommandId::Wait,
        name: "wait",
        syntax: "wait SECONDS | wait full_screen [TIMEOUT] | wait focused_app [TIMEOUT] | wait region X1 Y1 X2 Y2 [TIMEOUT] | wait region_text X1 Y1 X2 Y2 [TIMEOUT]",
        args: &[
            CommandArgKind::DurationSeconds,
            CommandArgKind::Coordinate,
            CommandArgKind::TimeoutSeconds,
        ],
        hosted_tools: &["wait", "wait_region", "wait_region_text", "wait_diff"],
    },
    CommandSpec {
        id: CommandId::Check,
        name: "check",
        syntax: "check visual \"EXPECTATION\" or check ax \"EXPECTATION\"",
        args: &[CommandArgKind::QuotedText],
        hosted_tools: &["check_visual", "check_ax"],
    },
    CommandSpec {
        id: CommandId::Remember,
        name: "remember",
        syntax: "remember \"APP_OR_URL: LESSON\" (save a reusable note shown every turn, e.g. tool quirks or active region X1 Y1 X2 Y2)",
        args: &[CommandArgKind::QuotedText],
        hosted_tools: &[],
    },
    CommandSpec {
        id: CommandId::Watch,
        name: "watch",
        syntax: "watch \"CONDITION\" (pause script here and wait for screen change with zero VLM calls)",
        args: &[CommandArgKind::QuotedText],
        hosted_tools: &["watch"],
    },
    CommandSpec {
        id: CommandId::Assert,
        name: "assert",
        syntax: "assert changed | assert focused | assert has \"TEXT\" | assert diff X1 Y1 X2 Y2 (fast local check, no VLM; use freely inside multi-step scripts)",
        args: &[CommandArgKind::QuotedText, CommandArgKind::Coordinate],
        hosted_tools: &[],
    },
    CommandSpec {
        id: CommandId::Open,
        name: "open",
        syntax: "open APP_OR_WEBSITE",
        args: &[CommandArgKind::Text],
        hosted_tools: &[],
    },
    CommandSpec {
        id: CommandId::OpenFolder,
        name: "open_folder",
        syntax: "open_folder FOLDER (downloads|desktop|documents|pictures|music|movies|applications)",
        args: &[CommandArgKind::FolderName],
        hosted_tools: &["open_folder"],
    },
    CommandSpec {
        id: CommandId::Screenshot,
        name: "screenshot",
        syntax: "screenshot full_screen | focused_app | region X1 Y1 X2 Y2 [PADDING] | element AX_ID [PADDING] | mark | diff",
        args: &[
            CommandArgKind::ScreenshotScope,
            CommandArgKind::Coordinate,
            CommandArgKind::AxId,
        ],
        hosted_tools: &["screenshot"],
    },
];

/// Canonical screenshot scopes for both script parsing and hosted tool schemas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "scope", rename_all = "snake_case")]
pub enum ScreenshotScope {
    FullScreen,
    FocusedApp,
    Region { rect: [f64; 4], padding: f64 },
    Element { id: String, padding: f64 },
    Mark,
    Diff,
}

pub fn is_valid_coordinate(value: f64) -> bool {
    value.is_finite() && (COORDINATE_MIN as f64..=COORDINATE_MAX as f64).contains(&value)
}

pub fn supported_folder_name(value: &str) -> Option<&'static str> {
    SUPPORTED_FOLDERS
        .iter()
        .copied()
        .find(|folder| folder.eq_ignore_ascii_case(value.trim()))
}

pub fn is_script_command(name: &str) -> bool {
    CANONICAL_COMMANDS
        .iter()
        .any(|command| command.name.eq_ignore_ascii_case(name))
}

pub fn find_command(name: &str) -> Option<&'static CommandSpec> {
    CANONICAL_COMMANDS
        .iter()
        .find(|command| command.name.eq_ignore_ascii_case(name))
}

pub fn script_command_reference() -> String {
    CANONICAL_COMMANDS
        .iter()
        .map(|command| command.syntax)
        .collect::<Vec<_>>()
        .join("; ")
}

pub fn canonical_command_names() -> Vec<&'static str> {
    CANONICAL_COMMANDS.iter().map(|command| command.name).collect()
}

pub fn hosted_tool_names_for_command(id: CommandId) -> &'static [&'static str] {
    CANONICAL_COMMANDS
        .iter()
        .find(|command| command.id == id)
        .map(|command| command.hosted_tools)
        .unwrap_or(&[])
}

/// EBNF rule enforcing `0 <= coordinate <= 1000`, matching hosted tool schemas.
pub fn coordinate_grammar_rule() -> &'static str {
    r#"coordinate ::= "0" | "1000" | [1-9] [0-9]{0,2}"#
}

/// EBNF rule for canonical `screenshot` scopes (bare `screenshot` is disallowed).
pub fn screenshot_grammar_rule(has_ax_ids: bool, has_target_numbers: bool) -> String {
    let mut scopes = vec![
        "\"full_screen\"".to_string(),
        "\"focused_app\"".to_string(),
        "\"region \" coordinate \" \" coordinate \" \" coordinate \" \" coordinate (\" \" unsigned_number)?".to_string(),
        "\"mark\"".to_string(),
        "\"diff\"".to_string(),
    ];
    if has_ax_ids {
        scopes.push("\"element \" ax_id (\" \" unsigned_number)?".to_string());
    }
    if has_target_numbers {
        scopes.push("\"element \" target_number (\" \" unsigned_number)?".to_string());
    }
    format!("screenshot_command ::= \"screenshot \" ({})", scopes.join(" | "))
}
