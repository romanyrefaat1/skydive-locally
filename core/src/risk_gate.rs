use crate::router::{Embedder, OpenAiEmbedder};
use crate::schema::{Action, ActionTarget, ActionType, UiSnapshot};
use serde_json::json;
use std::sync::OnceLock;
use tokio::sync::OnceCell;

const DEFAULT_THRESHOLD: f32 = 0.08;

const RISKY_PROTOTYPES: &[&str] = &[
    "publish a social media post, comment, or reply publicly for others to see",
    "send an email, chat message, or direct message to another person",
    "complete a financial transaction, buy, checkout, pay, or transfer money",
    "permanently delete, trash, remove, erase, or destroy files or data",
    "confirm an irreversible account, security, password, or subscription change",
];

const SAFE_PROTOTYPES: &[&str] = &[
    "open a new post composer, blank draft dialog, or write area without publishing",
    "navigate, switch tabs, open a sidebar menu, or browse content",
    "close, cancel, dismiss a modal dialog, or go back",
    "save a draft, bookmark, copy text, or toggle a view option",
    "focus or click into a text input box to start typing",
];

struct RiskGateState {
    embedder: OpenAiEmbedder,
    risky_vecs: Vec<Vec<f32>>,
    safe_vecs: Vec<Vec<f32>>,
}

static STATE: OnceCell<Option<RiskGateState>> = OnceCell::const_new();
static ENABLED: OnceLock<bool> = OnceLock::new();
static THRESHOLD: OnceLock<f32> = OnceLock::new();

fn is_enabled() -> bool {
    *ENABLED.get_or_init(|| {
        std::env::var("RISK_GATE")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "off"
                )
            })
            .unwrap_or(true)
    })
}

fn threshold() -> f32 {
    *THRESHOLD.get_or_init(|| {
        std::env::var("RISK_GATE_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(DEFAULT_THRESHOLD)
    })
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 0.0 {
        dot / denom
    } else {
        0.0
    }
}

async fn init_state() -> Option<RiskGateState> {
    let base_url = std::env::var("PLANNER_URL")
        .or_else(|_| std::env::var("OMLX_URL"))
        .unwrap_or_else(|_| "http://127.0.0.1:8000".to_string());
    let model = match std::env::var("EMBED_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
        Some(m) => m,
        None => OpenAiEmbedder::discover_model(&base_url).await?,
    };
    let embedder = OpenAiEmbedder::new(&base_url, &model);
    let mut texts: Vec<String> = RISKY_PROTOTYPES.iter().map(|s| (*s).to_string()).collect();
    texts.extend(SAFE_PROTOTYPES.iter().map(|s| (*s).to_string()));
    let vecs = embedder.embed(&texts).await.ok()?;
    if vecs.len() != texts.len() {
        return None;
    }
    let split = RISKY_PROTOTYPES.len();
    Some(RiskGateState {
        embedder,
        risky_vecs: vecs[..split].to_vec(),
        safe_vecs: vecs[split..].to_vec(),
    })
}

fn is_commit_key(action: &Action) -> bool {
    let Some(keys) = action.params.get("text").and_then(|v| v.as_str()) else {
        return false;
    };
    let lower = keys.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "enter" | "return" | "cmd+enter" | "cmd+return" | "command+enter" | "command+return"
    )
}

fn describe_candidate(action: &Action, snapshot: Option<&UiSnapshot>) -> Option<String> {
    let candidate = match action.action {
        ActionType::PressElement | ActionType::MouseClick => true,
        ActionType::PressShortcut => is_commit_key(action),
        _ => false,
    };
    if !candidate {
        return None;
    }
    let app = snapshot
        .map(|s| s.app_name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown app");
    let window = snapshot
        .and_then(|s| s.window_title.as_deref())
        .filter(|s| !s.is_empty())
        .unwrap_or("untitled");

    let target_desc = match (&action.target, snapshot) {
        (ActionTarget::ElementId { id }, Some(snap)) => snap
            .elements
            .iter()
            .find(|e| e.id == *id)
            .map(|e| {
                let label = e
                    .title
                    .as_deref()
                    .or(e.label.as_deref())
                    .or(e.value.as_deref())
                    .unwrap_or("");
                format!("role={} label={}", e.role, label.trim())
            })
            .unwrap_or_else(|| format!("element={id}")),
        (ActionTarget::Coordinates { x, y }, Some(snap)) => snap
            .elements
            .iter()
            .find(|e| {
                e.bounds.is_some_and(|b| {
                    *x >= b.x - 12.0
                        && *x <= b.x + b.width + 12.0
                        && *y >= b.y - 12.0
                        && *y <= b.y + b.height + 12.0
                })
            })
            .map(|e| {
                let label = e
                    .title
                    .as_deref()
                    .or(e.label.as_deref())
                    .or(e.value.as_deref())
                    .unwrap_or("");
                format!("role={} label={}", e.role, label.trim())
            })
            .unwrap_or_else(|| format!("click at ({x:.0}, {y:.0})")),
        _ => action
            .params
            .get("text")
            .and_then(|v| v.as_str())
            .map(|k| format!("shortcut={k}"))
            .unwrap_or_else(|| format!("{:?}", action.action)),
    };

    Some(format!(
        "App: {app} | Window: {window} | Action: {:?} | Target: {target_desc}",
        action.action
    ))
}

/// Checks commit-like actions semantically using the local embedding model.
/// Skips actions already flagged with `requires_confirmation`.
pub async fn annotate_if_risky(action: &mut Action, snapshot: Option<&UiSnapshot>) {
    if !is_enabled() {
        return;
    }
    if action
        .params
        .get("requires_confirmation")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return;
    }
    let Some(desc) = describe_candidate(action, snapshot) else {
        return;
    };
    let Some(state) = STATE.get_or_init(init_state).await.as_ref() else {
        return;
    };
    let Ok(vecs) = state.embedder.embed(&[desc.clone()]).await else {
        return;
    };
    let Some(query) = vecs.first() else {
        return;
    };
    let max_risky = state
        .risky_vecs
        .iter()
        .map(|v| cosine(query, v))
        .fold(f32::NEG_INFINITY, f32::max);
    let max_safe = state
        .safe_vecs
        .iter()
        .map(|v| cosine(query, v))
        .fold(f32::NEG_INFINITY, f32::max);
    let score = max_risky - max_safe;
    if score >= threshold() {
        println!("[RiskGate] Confirmation required (score={score:.3}): {desc}");
        action
            .params
            .insert("requires_confirmation".into(), json!(true));
        action.params.insert(
            "confirmation_reason".into(),
            json!(format!("Semantic risk check ({score:.2}): {desc}")),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_basic() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[0.0, 1.0]) - 0.0).abs() < 1e-6);
    }
}
