use crate::bridge::NativeBridge;
use crate::schema::{
    Action, ActionTarget, ActionType, AppEntry, ExpectedResult, MenuItemEntry, Precondition,
    UiElement, UiSnapshot,
};
use crate::trace::TimingSpan;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastIntent {
    OpenTarget,
    OpenFolder,
    ScrollDown,
    ScrollUp,
    FocusWindow,
    WindowMinimize,
    WindowMaximize,
    WindowTileLeft,
    WindowTileRight,
    WindowFullscreen,
    WindowClose,
    MediaPlayPause,
    MediaNext,
    MediaPrev,
    MediaMute,
    MediaVolUp,
    MediaVolDown,
    ShortcutNewTab,
    ShortcutCloseTab,
    ShortcutCopy,
    ShortcutPaste,
    ShortcutUndo,
    ShortcutSave,
    ClickElement,
    SelectMenu,
    WriteFocused,
}

#[derive(Debug, Clone)]
pub struct RouteMatch {
    pub intent: FastIntent,
    pub action: Action,
    pub confidence: f32,
}

pub trait Embedder: Send + Sync {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> crate::llm::BoxFuture<'a, Result<Vec<Vec<f32>>, crate::llm::LlmError>>;
}

fn default_tree_search_top_k() -> usize {
    10
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TreeSearchRequest {
    pub query: String,
    #[serde(default = "default_tree_search_top_k")]
    pub top_k: usize,
}

#[derive(Debug, Clone)]
pub struct TreeSearchHit {
    pub id: String,
    pub score: f32,
    pub role: String,
    pub title: Option<String>,
    pub label: Option<String>,
    pub value: Option<String>,
    pub identifier: Option<String>,
    pub parent_context: Option<String>,
    pub enabled: bool,
    pub actions: Vec<String>,
    pub bounds: Option<crate::schema::Rect>,
}

#[derive(Debug, Clone)]
pub struct TreeSearchResult {
    pub query: String,
    pub requested_top_k: usize,
    pub snapshot_timestamp_ms: u64,
    pub app_name: String,
    pub bundle_id: String,
    pub window_title: Option<String>,
    pub indexed_elements: usize,
    pub total_elements: usize,
    pub truncated_elements: usize,
    pub hits: Vec<TreeSearchHit>,
}

pub struct OllamaEmbedder {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl OllamaEmbedder {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            http: reqwest::Client::new(),
        }
    }
}

impl Embedder for OllamaEmbedder {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> crate::llm::BoxFuture<'a, Result<Vec<Vec<f32>>, crate::llm::LlmError>> {
        Box::pin(async move {
            let _timing = TimingSpan::start(
                None,
                "model.embedding",
                serde_json::json!({"provider": "ollama", "model": self.model, "input_count": texts.len()}),
            );
            let url = format!("{}/api/embed", self.base_url);
            let body = serde_json::json!({
                "model": self.model,
                "input": texts,
            });
            let mut req_builder = self.http.post(&url).json(&body);
            if let Some(key) = crate::llm::resolve_omlx_api_key() {
                req_builder = req_builder.bearer_auth(key);
            }
            let resp = req_builder.send().await?;
            let status = resp.status();
            let val: serde_json::Value = resp.json().await?;
            if !status.is_success() {
                return Err(crate::llm::LlmError::Provider(format!(
                    "HTTP {status}: {val}"
                )));
            }
            let arr = val
                .get("embeddings")
                .and_then(|e| e.as_array())
                .ok_or_else(|| crate::llm::LlmError::InvalidJson("Missing embeddings".into()))?;
            let mut out = Vec::with_capacity(arr.len());
            for row in arr {
                let vec: Vec<f32> = serde_json::from_value(row.clone())
                    .map_err(|e| crate::llm::LlmError::InvalidJson(e.to_string()))?;
                out.push(vec);
            }
            Ok(out)
        })
    }
}

pub struct OpenAiEmbedder {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl OpenAiEmbedder {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            http: reqwest::Client::new(),
        }
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Queries `/v1/models` on an OpenAI-compatible server (e.g. oMLX) and picks
    /// the best available embedding model (preferring Qwen3-Embedding-0.6B,
    /// BGE/ModernBERT/EmbeddingGemma, or Qwen3-VL-Embedding).
    pub async fn discover_model(base_url: &str) -> Option<String> {
        let base = base_url.trim_end_matches('/');
        let url = format!("{base}/v1/models");
        let mut req_builder = reqwest::Client::new().get(&url);
        if let Some(key) = crate::llm::resolve_omlx_api_key() {
            req_builder = req_builder.bearer_auth(key);
        }
        let resp = req_builder.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: serde_json::Value = resp.json().await.ok()?;
        let data = val.get("data")?.as_array()?;
        let ids: Vec<String> = data
            .iter()
            .filter_map(|m| m.get("id").and_then(|v| v.as_str()).map(String::from))
            .collect();

        for needle in [
            "qwen3-embedding-0.6b",
            "qwen3-embedding",
            "bge-",
            "modernbert",
            "embeddinggemma",
            "qwen3-vl-embedding",
            "embed",
        ] {
            if let Some(found) = ids.iter().find(|id| id.to_lowercase().contains(needle)) {
                return Some(found.clone());
            }
        }
        None
    }
}

impl Embedder for OpenAiEmbedder {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> crate::llm::BoxFuture<'a, Result<Vec<Vec<f32>>, crate::llm::LlmError>> {
        Box::pin(async move {
            let _timing = TimingSpan::start(
                None,
                "model.embedding",
                serde_json::json!({"provider": "openai-compatible", "model": self.model, "input_count": texts.len()}),
            );
            let url = format!("{}/v1/embeddings", self.base_url);
            let body = serde_json::json!({
                "model": self.model,
                "input": texts,
            });
            let mut req_builder = self.http.post(&url).json(&body);
            if let Some(key) = crate::llm::resolve_omlx_api_key() {
                req_builder = req_builder.bearer_auth(key);
            }
            let resp = req_builder.send().await?;
            let status = resp.status();
            let val: serde_json::Value = resp.json().await?;
            if !status.is_success() {
                return Err(crate::llm::LlmError::Provider(format!(
                    "HTTP {status}: {val}"
                )));
            }
            let data = val
                .get("data")
                .and_then(|d| d.as_array())
                .ok_or_else(|| crate::llm::LlmError::InvalidJson("Missing data array".into()))?;
            let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
            for (fallback_idx, item) in data.iter().enumerate() {
                let idx = item
                    .get("index")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(fallback_idx);
                let emb_val = item.get("embedding").ok_or_else(|| {
                    crate::llm::LlmError::InvalidJson("Missing embedding field".into())
                })?;
                let vec: Vec<f32> = serde_json::from_value(emb_val.clone())
                    .map_err(|e| crate::llm::LlmError::InvalidJson(e.to_string()))?;
                indexed.push((idx, vec));
            }
            indexed.sort_by_key(|(idx, _)| *idx);
            Ok(indexed.into_iter().map(|(_, v)| v).collect())
        })
    }
}

pub enum AnyEmbedder {
    OpenAi(OpenAiEmbedder),
    Ollama(OllamaEmbedder),
}

impl Embedder for AnyEmbedder {
    fn embed<'a>(
        &'a self,
        texts: &'a [String],
    ) -> crate::llm::BoxFuture<'a, Result<Vec<Vec<f32>>, crate::llm::LlmError>> {
        match self {
            AnyEmbedder::OpenAi(e) => e.embed(texts),
            AnyEmbedder::Ollama(e) => e.embed(texts),
        }
    }
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

/// Embedding-based deterministic fast-path router covering apps, URLs, folders,
/// window tiling, media keys, shortcuts, menu bar items, single-click AX targets,
/// and direct typing into the focused field.
pub struct SemanticRouter<E: Embedder> {
    embedder: E,
    prototypes: Vec<(FastIntent, Vec<f32>)>,
    min_confidence: f32,
    label_cache: std::sync::Mutex<std::collections::HashMap<String, Vec<f32>>>,
    // Reuse accessibility-node embeddings across multiple searches and replans.
    // Keys include the semantic text, so changed labels/values naturally invalidate entries.
    tree_embedding_cache: std::sync::Mutex<std::collections::HashMap<String, Vec<f32>>>,
}

impl<E: Embedder> SemanticRouter<E> {
    pub async fn init(embedder: E) -> Result<Self, crate::llm::LlmError> {
        let pairs: Vec<(FastIntent, &str)> = vec![
            (FastIntent::OpenTarget, "open app"),
            (FastIntent::OpenTarget, "launch application"),
            (FastIntent::OpenTarget, "switch to program"),
            (FastIntent::OpenTarget, "open website"),
            (FastIntent::OpenFolder, "open downloads folder"),
            (FastIntent::OpenFolder, "show desktop folder in finder"),
            (FastIntent::OpenFolder, "open documents directory"),
            (FastIntent::ScrollDown, "scroll down"),
            (FastIntent::ScrollUp, "scroll up"),
            (FastIntent::FocusWindow, "focus window"),
            (FastIntent::WindowMinimize, "minimize window"),
            (FastIntent::WindowMaximize, "maximize window"),
            (FastIntent::WindowTileLeft, "snap window left"),
            (FastIntent::WindowTileRight, "tile window right"),
            (FastIntent::WindowFullscreen, "enter full screen"),
            (FastIntent::WindowClose, "close window"),
            (FastIntent::MediaPlayPause, "play or pause music"),
            (FastIntent::MediaNext, "next track skip song"),
            (FastIntent::MediaPrev, "previous track"),
            (FastIntent::MediaMute, "mute audio sound"),
            (FastIntent::MediaVolUp, "turn volume up"),
            (FastIntent::MediaVolDown, "turn volume down"),
            (FastIntent::ShortcutNewTab, "new tab"),
            (FastIntent::ShortcutCloseTab, "close tab"),
            (FastIntent::ShortcutCopy, "copy selection"),
            (FastIntent::ShortcutPaste, "paste clipboard"),
            (FastIntent::ShortcutUndo, "undo last action"),
            (FastIntent::ShortcutSave, "save file"),
            (FastIntent::ClickElement, "click button on screen"),
            (FastIntent::ClickElement, "press button"),
            (FastIntent::SelectMenu, "click menu bar item"),
            (FastIntent::WriteFocused, "write text into focused field"),
            (FastIntent::WriteFocused, "type message here"),
        ];

        let texts: Vec<String> = pairs.iter().map(|(_, t)| (*t).to_string()).collect();
        let vecs = embedder.embed(&texts).await?;
        let prototypes = pairs.into_iter().map(|(i, _)| i).zip(vecs).collect();
        Ok(Self {
            embedder,
            prototypes,
            min_confidence: 0.62,
            label_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            tree_embedding_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        })
    }

    /// Searches the complete element set in the current accessibility snapshot.
    /// All requested queries are embedded in one batch, while element vectors are cached
    /// across replans so a second search on the same tree only embeds the new query text.
    pub async fn search_accessibility_tree(
        &self,
        snapshot: &UiSnapshot,
        requests: &[TreeSearchRequest],
    ) -> Result<Vec<TreeSearchResult>, crate::llm::LlmError> {
        const MAX_REQUESTS: usize = 4;
        const MAX_INDEX_ELEMENTS: usize = 2_000;
        const MAX_CACHE_ENTRIES: usize = 4_096;
        const EMBED_BATCH_SIZE: usize = 128;

        let mut seen_queries = std::collections::HashSet::new();
        let mut clean_requests: Vec<TreeSearchRequest> = requests
            .iter()
            .take(MAX_REQUESTS)
            .filter_map(|request| {
                let query = request.query.trim();
                if query.is_empty() {
                    return None;
                }
                let normalized = query.to_ascii_lowercase();
                if !seen_queries.insert(normalized) {
                    return None;
                }
                Some(TreeSearchRequest {
                    query: query.chars().take(240).collect(),
                    top_k: request.top_k.clamp(1, 20),
                })
            })
            .collect();
        if clean_requests.is_empty() {
            return Ok(Vec::new());
        }

        let elements: Vec<&UiElement> = snapshot.elements.iter().take(MAX_INDEX_ELEMENTS).collect();
        let descriptions: Vec<String> = elements.iter().map(|element| {
            let clip = |value: Option<&str>, max_chars: usize| -> String {
                value.unwrap_or_default().trim().chars().take(max_chars).collect()
            };
            let title = clip(element.title.as_deref(), 120);
            let label = clip(element.label.as_deref(), 120);
            let identifier = clip(element.identifier.as_deref(), 100);
            let parent = clip(element.parent_context.as_deref(), 120);
            let role_lower = element.role.to_ascii_lowercase();
            let sensitive_role = role_lower.contains("secure")
                || role_lower.contains("password")
                || matches!(role_lower.as_str(), "axtextfield" | "axtextarea" | "axsearchfield" | "axcombobox");
            let value = if sensitive_role { String::new() } else {
                clip(element.value.as_deref(), 120)
            };
            format!(
                "App: {}. Window: {}. Role: {}. Title: {}. Label: {}. Value: {}. Identifier: {}. Parent: {}.",
                snapshot.app_name,
                snapshot.window_title.as_deref().unwrap_or(""),
                element.role,
                title,
                label,
                value,
                identifier,
                parent
            )
        }).collect();

        let cache_keys: Vec<String> = elements
            .iter()
            .zip(descriptions.iter())
            .map(|(element, description)| {
                format!(
                    "{}:{}:{}:{}",
                    snapshot.bundle_id, snapshot.pid, element.id, description
                )
            })
            .collect();
        let mut element_vectors: Vec<Option<Vec<f32>>> = vec![None; elements.len()];
        let mut missing: Vec<(usize, String, String)> = Vec::new();
        {
            let cache = self
                .tree_embedding_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for (index, key) in cache_keys.iter().enumerate() {
                if let Some(vector) = cache.get(key) {
                    element_vectors[index] = Some(vector.clone());
                } else {
                    missing.push((index, key.clone(), descriptions[index].clone()));
                }
            }
        }

        for batch in missing.chunks(EMBED_BATCH_SIZE) {
            let texts: Vec<String> = batch.iter().map(|(_, _, text)| text.clone()).collect();
            let vectors = self.embedder.embed(&texts).await?;
            if vectors.len() != batch.len() {
                return Err(crate::llm::LlmError::Provider(format!(
                    "Embedding count mismatch: expected {}, received {}",
                    batch.len(),
                    vectors.len()
                )));
            }
            let mut cache = self
                .tree_embedding_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if cache.len().saturating_add(vectors.len()) > MAX_CACHE_ENTRIES {
                cache.clear();
            }
            for ((index, key, _), vector) in batch.iter().zip(vectors.into_iter()) {
                cache.insert(key.clone(), vector.clone());
                element_vectors[*index] = Some(vector);
            }
        }

        let query_texts: Vec<String> = clean_requests
            .iter()
            .map(|request| request.query.clone())
            .collect();
        let query_vectors = self.embedder.embed(&query_texts).await?;
        if query_vectors.len() != clean_requests.len() {
            return Err(crate::llm::LlmError::Provider(format!(
                "Query embedding count mismatch: expected {}, received {}",
                clean_requests.len(),
                query_vectors.len()
            )));
        }

        let indexed_vectors: Vec<(usize, Vec<f32>)> = element_vectors
            .into_iter()
            .enumerate()
            .filter_map(|(index, vector)| vector.map(|vector| (index, vector)))
            .collect();
        let mut results = Vec::with_capacity(clean_requests.len());
        for (request, query_vector) in clean_requests.drain(..).zip(query_vectors.into_iter()) {
            let mut ranked: Vec<(usize, f32)> = indexed_vectors
                .iter()
                .map(|(index, vector)| (*index, cosine_similarity(&query_vector, vector)))
                .collect();
            ranked.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            let hits = ranked
                .into_iter()
                .take(request.top_k)
                .map(|(index, score)| {
                    let element = elements[index];
                    TreeSearchHit {
                        id: element.id.clone(),
                        score,
                        role: element.role.clone(),
                        title: element.title.clone(),
                        label: element.label.clone(),
                        value: element.value.clone().filter(|_| {
                            let role = element.role.to_ascii_lowercase();
                            !role.contains("secure")
                                && !role.contains("password")
                                && !matches!(
                                    role.as_str(),
                                    "axtextfield" | "axtextarea" | "axsearchfield" | "axcombobox"
                                )
                        }),
                        identifier: element.identifier.clone(),
                        parent_context: element.parent_context.clone(),
                        enabled: element.enabled,
                        actions: element.actions.clone(),
                        bounds: element.bounds.clone(),
                    }
                })
                .collect();
            results.push(TreeSearchResult {
                query: request.query,
                requested_top_k: request.top_k,
                snapshot_timestamp_ms: snapshot.timestamp_ms,
                app_name: snapshot.app_name.clone(),
                bundle_id: snapshot.bundle_id.clone(),
                window_title: snapshot.window_title.clone(),
                indexed_elements: elements.len(),
                total_elements: snapshot.elements.len(),
                truncated_elements: snapshot.elements.len().saturating_sub(elements.len()),
                hits,
            });
        }
        Ok(results)
    }

    pub async fn try_route<B: NativeBridge>(
        &self,
        instruction: &str,
        bridge: &B,
    ) -> Option<RouteMatch> {
        let lower = instruction.to_lowercase();
        // Multi-step instructions (e.g. "Open TextEdit and type Hello") belong to the LLM planner,
        // but ignore ASR "and <app>" artifacts (e.g. "and notion" for "in notion") unless followed by another action verb.
        if lower.contains(" then ") {
            return None;
        }
        if let Some((_, after_and)) = lower.split_once(" and ") {
            let has_second_verb = after_and.split(|c: char| !c.is_alphanumeric()).any(|w| {
                matches!(
                    w,
                    "type"
                        | "write"
                        | "click"
                        | "press"
                        | "open"
                        | "close"
                        | "scroll"
                        | "create"
                        | "send"
                        | "draw"
                        | "save"
                        | "delete"
                        | "find"
                        | "fill"
                        | "complete"
                        | "submit"
                        | "sign"
                        | "summarize"
                        | "rewrite"
                        | "edit"
                        | "remove"
                        | "clear"
                        | "reply"
                        | "answer"
                )
            });
            if has_second_verb {
                return None;
            }
        }

        // Pure app-launch/switch check first so short commands like "Open Notion"
        // never misroute to a shortcut prototype.
        let words: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        if words.len() <= 5
            && words
                .iter()
                .any(|w| matches!(*w, "open" | "launch" | "start" | "switch"))
            && !words.iter().any(|w| {
                matches!(
                    *w,
                    "tab" | "page" | "new" | "create" | "type" | "write" | "click" | "folder"
                )
            })
        {
            if let Ok(apps) = cached_list_apps(bridge).await {
                if let Some(app) = match_installed_app(instruction, &apps) {
                    return Some(RouteMatch {
                        intent: FastIntent::OpenTarget,
                        action: Action {
                            id: "fast_open_app".into(),
                            action: ActionType::OpenApp,
                            target: ActionTarget::App {
                                bundle_id: app.bundle_id.clone(),
                            },
                            params: BTreeMap::new(),
                            preconditions: Precondition::default(),
                            expected_result: ExpectedResult {
                                active_bundle_id: Some(app.bundle_id),
                                ..Default::default()
                            },
                        },
                        confidence: 0.95,
                    });
                }
            }
        }

        if let Some(hit) = try_deterministic_route(instruction, bridge).await {
            return Some(hit);
        }

        let vecs = self.embedder.embed(&[instruction.to_string()]).await.ok()?;
        let query_vec = vecs.first()?;

        let mut best: Option<(FastIntent, f32)> = None;
        for (intent, pvec) in &self.prototypes {
            let sim = cosine_similarity(query_vec, pvec);
            if best.map(|(_, b)| sim > b).unwrap_or(true) {
                best = Some((*intent, sim));
            }
        }

        let (intent, confidence) = best?;
        if confidence < self.min_confidence {
            return None;
        }
        self.execute_intent(intent, confidence, instruction, query_vec, bridge)
            .await
    }

    async fn execute_intent<B: NativeBridge>(
        &self,
        intent: FastIntent,
        confidence: f32,
        instruction: &str,
        query_vec: &[f32],
        bridge: &B,
    ) -> Option<RouteMatch> {
        let lower = instruction.to_lowercase();
        let words: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        let wrap = |action: Action| {
            Some(RouteMatch {
                intent,
                action,
                confidence,
            })
        };

        match intent {
            FastIntent::ScrollDown => wrap(simple_action(
                "fast_scroll_down",
                ActionType::Scroll,
                [("dy", "-8")],
            )),
            FastIntent::ScrollUp => wrap(simple_action(
                "fast_scroll_up",
                ActionType::Scroll,
                [("dy", "8")],
            )),
            FastIntent::FocusWindow => wrap(simple_action(
                "fast_focus_window",
                ActionType::FocusWindow,
                [],
            )),
            FastIntent::WindowMinimize => wrap(simple_action(
                "fast_win_min",
                ActionType::WindowControl,
                [("op", "minimize")],
            )),
            FastIntent::WindowMaximize => wrap(simple_action(
                "fast_win_max",
                ActionType::WindowControl,
                [("op", "maximize")],
            )),
            FastIntent::WindowTileLeft => wrap(simple_action(
                "fast_win_left",
                ActionType::WindowControl,
                [("op", "tile_left")],
            )),
            FastIntent::WindowTileRight => wrap(simple_action(
                "fast_win_right",
                ActionType::WindowControl,
                [("op", "tile_right")],
            )),
            FastIntent::WindowFullscreen => wrap(simple_action(
                "fast_win_fs",
                ActionType::WindowControl,
                [("op", "fullscreen")],
            )),
            FastIntent::WindowClose => {
                if confidence < 0.72 || !lower.contains("close") {
                    return None;
                }
                wrap(simple_action(
                    "fast_win_close",
                    ActionType::WindowControl,
                    [("op", "close")],
                ))
            }
            FastIntent::MediaPlayPause => {
                if !lower.contains("play")
                    && !lower.contains("pause")
                    && !lower.contains("music")
                    && !lower.contains("song")
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_media_play",
                    ActionType::MediaControl,
                    [("op", "play_pause")],
                ))
            }
            FastIntent::MediaNext => {
                if !lower.contains("next")
                    && !lower.contains("skip")
                    && !lower.contains("track")
                    && !lower.contains("song")
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_media_next",
                    ActionType::MediaControl,
                    [("op", "next")],
                ))
            }
            FastIntent::MediaPrev => {
                if !lower.contains("prev")
                    && !lower.contains("back")
                    && !lower.contains("track")
                    && !lower.contains("song")
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_media_prev",
                    ActionType::MediaControl,
                    [("op", "previous")],
                ))
            }
            FastIntent::MediaMute => {
                if !lower.contains("mute") && !lower.contains("silent") {
                    return None;
                }
                wrap(simple_action(
                    "fast_media_mute",
                    ActionType::MediaControl,
                    [("op", "mute")],
                ))
            }
            FastIntent::MediaVolUp => {
                if !lower.contains("volume")
                    && !lower.contains("louder")
                    && !lower.contains("sound")
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_media_vol_up",
                    ActionType::MediaControl,
                    [("op", "volume_up")],
                ))
            }
            FastIntent::MediaVolDown => {
                if !lower.contains("volume")
                    && !lower.contains("quieter")
                    && !lower.contains("sound")
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_media_vol_down",
                    ActionType::MediaControl,
                    [("op", "volume_down")],
                ))
            }
            FastIntent::ShortcutNewTab => {
                if !lower.contains("tab") {
                    return None;
                }
                let snap = bridge.get_snapshot(false).await.ok()?;
                if crate::policy::validate_app_shortcut("command+t", Some(&snap.bundle_id))
                    .is_some()
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_new_tab",
                    ActionType::PressShortcut,
                    [("text", "command+t")],
                ))
            }
            FastIntent::ShortcutCloseTab => {
                if confidence < 0.72 || !lower.contains("close") || !lower.contains("tab") {
                    return None;
                }
                wrap(simple_action(
                    "fast_close_tab",
                    ActionType::PressShortcut,
                    [("text", "command+w")],
                ))
            }
            FastIntent::ShortcutCopy => {
                if !lower.contains("copy") {
                    return None;
                }
                wrap(simple_action(
                    "fast_copy",
                    ActionType::PressShortcut,
                    [("text", "command+c")],
                ))
            }
            FastIntent::ShortcutPaste => {
                if !lower.contains("paste") {
                    return None;
                }
                wrap(simple_action(
                    "fast_paste",
                    ActionType::PressShortcut,
                    [("text", "command+v")],
                ))
            }
            FastIntent::ShortcutUndo => {
                if !lower.contains("undo") {
                    return None;
                }
                wrap(simple_action(
                    "fast_undo",
                    ActionType::PressShortcut,
                    [("text", "command+z")],
                ))
            }
            FastIntent::ShortcutSave => {
                if !lower.contains("save") {
                    return None;
                }
                let snap = bridge.get_snapshot(false).await.ok()?;
                if crate::policy::validate_app_shortcut("command+s", Some(&snap.bundle_id))
                    .is_some()
                {
                    return None;
                }
                wrap(simple_action(
                    "fast_save",
                    ActionType::PressShortcut,
                    [("text", "command+s")],
                ))
            }
            FastIntent::OpenFolder => {
                let folder = detect_folder(instruction).unwrap_or("downloads");
                wrap(simple_action(
                    "fast_open_folder",
                    ActionType::OpenFolder,
                    [("folder", folder)],
                ))
            }
            FastIntent::OpenTarget => {
                if let Some(folder) = detect_folder(instruction) {
                    return wrap(simple_action(
                        "fast_open_folder",
                        ActionType::OpenFolder,
                        [("folder", folder)],
                    ));
                }
                let apps = bridge.list_apps().await.ok()?;
                if let Some(app) = match_installed_app(instruction, &apps) {
                    return wrap(Action {
                        id: "fast_open_app".into(),
                        action: ActionType::OpenApp,
                        target: ActionTarget::App {
                            bundle_id: app.bundle_id.clone(),
                        },
                        params: BTreeMap::new(),
                        preconditions: Precondition::default(),
                        expected_result: ExpectedResult {
                            active_bundle_id: Some(app.bundle_id),
                            ..Default::default()
                        },
                    });
                }
                let has_action_verb = words.iter().any(|w| {
                    matches!(
                        *w,
                        "create"
                            | "post"
                            | "write"
                            | "type"
                            | "click"
                            | "scroll"
                            | "make"
                            | "send"
                            | "draw"
                            | "delete"
                            | "close"
                    )
                });
                if !has_action_verb {
                    if let Some(url) = extract_web_url(instruction) {
                        return wrap(simple_action(
                            "fast_open_url",
                            ActionType::OpenUrl,
                            [("url", url.as_str())],
                        ));
                    }
                }
                None
            }
            FastIntent::SelectMenu => {
                let items = bridge.list_menu_items().await.ok()?;
                let item = self.match_menu_item(query_vec, &items).await?;
                wrap(Action {
                    id: "fast_select_menu".into(),
                    action: ActionType::SelectMenuItem,
                    target: ActionTarget::MenuPath { path: item.path },
                    params: BTreeMap::new(),
                    preconditions: Precondition::default(),
                    expected_result: ExpectedResult::default(),
                })
            }
            FastIntent::ClickElement => {
                let has_click_verb = words.iter().any(|w| {
                    matches!(
                        *w,
                        "click" | "press" | "tap" | "hit" | "select" | "choose" | "open"
                    )
                });
                if !has_click_verb {
                    return None;
                }
                let snap = bridge.get_snapshot(false).await.ok()?;
                let (el, sim) = self
                    .match_ax_element(instruction, query_vec, &snap.elements, false)
                    .await?;
                let target_terms: Vec<&str> = words
                    .iter()
                    .copied()
                    .filter(|w| {
                        w.len() >= 3
                            && !matches!(
                                *w,
                                "click"
                                    | "press"
                                    | "tap"
                                    | "hit"
                                    | "select"
                                    | "choose"
                                    | "open"
                                    | "the"
                                    | "and"
                                    | "for"
                                    | "with"
                                    | "from"
                                    | "into"
                                    | "button"
                                    | "link"
                                    | "icon"
                                    | "tab"
                                    | "what"
                                    | "your"
                                    | "this"
                                    | "that"
                                    | "facebook"
                                    | "safari"
                                    | "notion"
                                    | "youtube"
                                    | "google"
                                    | "gmail"
                                    | "chrome"
                                    | "finder"
                                    | "page"
                                    | "site"
                            )
                    })
                    .collect();
                if !target_terms.is_empty() {
                    let el_text = format!(
                        "{} {}",
                        el.title.as_deref().unwrap_or(""),
                        el.label.as_deref().unwrap_or("")
                    )
                    .to_lowercase();
                    let shares_term = target_terms.iter().any(|t| el_text.contains(t));
                    if !shares_term && sim < 0.72 {
                        return None;
                    }
                }
                Some(RouteMatch {
                    intent,
                    action: element_click_action("fast_click_el", &el),
                    confidence: sim,
                })
            }
            FastIntent::WriteFocused => {
                let text = extract_write_payload(instruction)?;
                let snap = bridge.get_snapshot(true).await.ok()?;
                let target = snap
                    .elements
                    .iter()
                    .find(|e| {
                        e.focused
                            && matches!(
                                e.role.as_str(),
                                "AXTextArea" | "AXTextField" | "AXComboBox"
                            )
                    })
                    .or_else(|| {
                        snap.elements
                            .iter()
                            .find(|e| matches!(e.role.as_str(), "AXTextArea" | "AXTextField"))
                    });

                let mut params = BTreeMap::new();
                params.insert("text".into(), serde_json::json!(text));
                let (action_target, preconditions, expected_result) = match target {
                    Some(el) => (
                        ActionTarget::ElementId { id: el.id.clone() },
                        Precondition {
                            target_must_exist: Some(true),
                            target_must_be_enabled: Some(true),
                            ..Default::default()
                        },
                        ExpectedResult {
                            field_contains: Some(text),
                            ..Default::default()
                        },
                    ),
                    None => (
                        ActionTarget::None,
                        Precondition::default(),
                        ExpectedResult::default(),
                    ),
                };
                wrap(Action {
                    id: "fast_write_focused".into(),
                    action: ActionType::TypeText,
                    target: action_target,
                    params,
                    preconditions,
                    expected_result,
                })
            }
        }
    }

    pub async fn match_ax_element_for_step(
        &self,
        instruction: &str,
        elements: &[UiElement],
    ) -> Option<RouteMatch> {
        let q = clean_click_query(instruction);
        let query_text = if q.is_empty() {
            instruction.trim().to_string()
        } else {
            q
        };
        if query_text.is_empty() {
            return None;
        }
        let instructed_query = format!(
            "Instruct: Given a UI element request in any language, retrieve the matching on-screen UI control\nQuery: {query_text}"
        );
        let vecs = self.embedder.embed(&[instructed_query]).await.ok()?;
        let qvec = vecs.first()?;
        let (el, sim) = self
            .match_ax_element(instruction, qvec, elements, true)
            .await?;
        if sim < 0.68 {
            return None;
        }
        Some(RouteMatch {
            intent: FastIntent::ClickElement,
            action: element_click_action("fast_embed_ax_click", &el),
            confidence: sim,
        })
    }

    async fn match_ax_element(
        &self,
        instruction: &str,
        fallback_query_vec: &[f32],
        elements: &[UiElement],
        use_provided_query_vec: bool,
    ) -> Option<(UiElement, f32)> {
        // Deduplicate by normalized label, preferring dom_* elements over ax_* twins.
        let mut seen: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        let mut candidates: Vec<&UiElement> = Vec::new();
        for el in elements {
            if !el.enabled || !el.actions.iter().any(|a| a == "AXPress") {
                continue;
            }
            let raw = el
                .title
                .as_deref()
                .or(el.label.as_deref())
                .unwrap_or("")
                .trim();
            if raw.is_empty() {
                continue;
            }
            let key = raw.to_lowercase();
            if let Some(&existing_idx) = seen.get(&key) {
                if el.id.starts_with("dom_") && !candidates[existing_idx].id.starts_with("dom_") {
                    candidates[existing_idx] = el;
                }
            } else {
                seen.insert(key, candidates.len());
                candidates.push(el);
                if candidates.len() >= 48 {
                    break;
                }
            }
        }
        if candidates.is_empty() {
            return None;
        }

        let clean_query = clean_click_query(instruction);
        let labels: Vec<String> = candidates
            .iter()
            .map(|e| {
                let text = e
                    .title
                    .as_deref()
                    .or(e.label.as_deref())
                    .unwrap_or("")
                    .trim();
                match e.parent_context.as_deref().filter(|c| !c.is_empty()) {
                    Some(ctx) => format!("{text} ({ctx})"),
                    None => text.to_string(),
                }
            })
            .collect();

        // Collect uncached labels + cleaned query into a single batched embed() call
        let mut to_embed: Vec<String> = Vec::new();
        let need_clean_query = !use_provided_query_vec
            && !clean_query.is_empty()
            && !clean_query.eq_ignore_ascii_case(instruction);
        if need_clean_query {
            to_embed.push(clean_query.clone());
        }
        let mut uncached_labels: Vec<String> = Vec::new();
        {
            let cache = self.label_cache.lock().unwrap();
            for lbl in &labels {
                if !cache.contains_key(lbl) && !uncached_labels.contains(lbl) {
                    uncached_labels.push(lbl.clone());
                }
            }
        }
        to_embed.extend(uncached_labels.iter().cloned());

        let mut clean_query_vec: Option<Vec<f32>> = None;
        if !to_embed.is_empty() {
            let vecs = self.embedder.embed(&to_embed).await.ok()?;
            let mut idx_offset = 0;
            if need_clean_query {
                clean_query_vec = vecs.first().cloned();
                idx_offset = 1;
            }
            let mut cache = self.label_cache.lock().unwrap();
            if cache.len() > 512 {
                cache.clear();
            }
            for (lbl, vec) in uncached_labels
                .into_iter()
                .zip(vecs.into_iter().skip(idx_offset))
            {
                cache.insert(lbl, vec);
            }
        }

        let instr_lower = instruction.to_lowercase();
        let wants_search = instr_lower.contains("search") || instr_lower.contains("find");
        let wants_compose = [
            "post", "create", "write", "compose", "comment", "message", "reply", "mind",
        ]
        .iter()
        .any(|kw| instr_lower.contains(kw));

        let qvec: &[f32] = clean_query_vec.as_deref().unwrap_or(fallback_query_vec);
        let cache = self.label_cache.lock().unwrap();
        let mut best: Option<(usize, f32)> = None;
        let mut second_best: f32 = f32::NEG_INFINITY;
        for (idx, lbl) in labels.iter().enumerate() {
            if let Some(v) = cache.get(lbl) {
                let mut sim = cosine_similarity(qvec, v);
                let el = candidates[idx];
                let lbl_lower = lbl.to_lowercase();
                if !wants_search
                    && (el.role == "AXSearchField"
                        || el.role == "AXComboBox"
                        || lbl_lower.starts_with("search "))
                {
                    sim -= 0.12;
                }
                if wants_compose
                    && matches!(
                        el.role.as_str(),
                        "AXButton"
                            | "DOM:button"
                            | "DOM:menuitem"
                            | "DOM:tab"
                            | "DOM:select"
                            | "DOM:combobox"
                            | "DOM:option"
                            | "AXTextField"
                            | "AXTextArea"
                            | "DOM:input"
                            | "DOM:textarea"
                            | "DOM:textbox"
                            | "DOM:searchbox"
                    )
                {
                    sim += 0.04;
                }
                if best.map(|(_, b)| sim > b).unwrap_or(true) {
                    if let Some((_, prev)) = best {
                        second_best = prev;
                    }
                    best = Some((idx, sim));
                } else if sim > second_best {
                    second_best = sim;
                }
            }
        }
        let (idx, sim) = best?;
        // Require a clear margin over the runner-up when multiple controls exist
        // so ambiguous or non-click steps on dense UIs fall back to the planner/VLM.
        const MIN_AMBIGUITY_MARGIN: f32 = 0.06;
        let ambiguous = second_best.is_finite() && (sim - second_best) < MIN_AMBIGUITY_MARGIN;
        if sim >= 0.65 && !ambiguous {
            Some((candidates[idx].clone(), sim))
        } else {
            None
        }
    }

    /// Target-scope resolution + `Instruct:` embedding tie-breaker for competing controls.
    /// Returns `Some(better)` only when 2+ competing elements exist on screen and a
    /// different element clearly matches the intended scope/operation better than `selected_id`.
    #[allow(clippy::too_many_arguments)]
    pub async fn disambiguate_element_with_instruct(
        &self,
        instruction: &str,
        action_type: &ActionType,
        selected_id: &str,
        elements: &[UiElement],
        app_name: &str,
        window_title: Option<&str>,
        text_payload: Option<&str>,
    ) -> Option<UiElement> {
        let selected = elements.iter().find(|e| e.id == selected_id)?;
        let is_input_action = matches!(action_type, ActionType::TypeText);
        if !is_input_action && !matches!(action_type, ActionType::PressElement) {
            return None;
        }

        fn elem_label(e: &UiElement) -> &str {
            e.title
                .as_deref()
                .or(e.label.as_deref())
                .unwrap_or("")
                .trim()
        }
        let is_input_role = |role: &str| -> bool {
            matches!(
                role,
                "AXTextField"
                    | "AXTextArea"
                    | "AXSearchField"
                    | "AXComboBox"
                    | "DOM:input"
                    | "DOM:textarea"
                    | "DOM:textbox"
                    | "DOM:searchbox"
                    | "DOM:combobox"
            )
        };
        let is_browser_chrome = |e: &UiElement| -> bool {
            let lbl = elem_label(e).to_ascii_lowercase();
            let ctx = e
                .parent_context
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase();
            lbl == "smart search field"
                || e.identifier.as_deref() == Some("WEB_BROWSER_ADDRESS_AND_SEARCH_FIELD")
                || ctx == "toolbar"
                || ctx.starts_with("toolbar:")
                || ctx.starts_with("toolbar ")
        };
        let is_webpage_control = |e: &UiElement| -> bool {
            let ctx = e
                .parent_context
                .as_deref()
                .unwrap_or("")
                .to_ascii_lowercase();
            e.id.starts_with("dom_") || ctx.contains("webpage")
        };

        let sel_label = elem_label(selected).to_ascii_lowercase();
        // Collect competing candidates (no AXPress requirement for input actions).
        let mut pool: Vec<&UiElement> = Vec::new();
        for el in elements {
            if !el.enabled {
                continue;
            }
            let lbl = elem_label(el);
            if lbl.is_empty() {
                continue;
            }
            if is_input_action {
                if !is_input_role(&el.role) {
                    continue;
                }
                pool.push(el);
            } else {
                if !el.actions.iter().any(|a| a == "AXPress") {
                    continue;
                }
                // Only disambiguate PressElement when controls share the exact same label
                // (e.g. two "Search" or "Post" buttons in different parent contexts).
                // Loose word overlap would hijack distinct video/link clicks.
                if lbl.to_ascii_lowercase() == sel_label {
                    pool.push(el);
                }
            }
        }
        // Zero embedding calls when there is no ambiguity.
        if pool.len() < 2 {
            return None;
        }

        // Deterministic target-scope resolution (browser chrome vs. webpage content).
        let instr_lower = instruction.to_ascii_lowercase();
        let text_trimmed = text_payload.unwrap_or("").trim();
        let looks_like_url = text_trimmed.starts_with("http://")
            || text_trimmed.starts_with("https://")
            || (!text_trimmed.is_empty()
                && !text_trimmed.contains(' ')
                && text_trimmed.contains('.')
                && !text_trimmed.starts_with('.')
                && !text_trimmed.ends_with('.'));
        let wants_chrome = looks_like_url
            || [
                "address bar",
                "url bar",
                "location bar",
                "new tab",
                "reload",
                "refresh",
                "go back",
                "go forward",
                "bookmark",
                "reading list",
                "downloads",
                "tab group",
            ]
            .iter()
            .any(|kw| instr_lower.contains(kw));

        let has_chrome = pool.iter().any(|e| is_browser_chrome(e));
        let has_webpage = pool.iter().any(|e| is_webpage_control(e));
        let (mut scoped_pool, scope_label, scope_filtered_selected) = if has_chrome && has_webpage {
            if wants_chrome {
                let filtered: Vec<&UiElement> = pool
                    .iter()
                    .copied()
                    .filter(|e| is_browser_chrome(e))
                    .collect();
                let filtered_out_sel = !filtered.iter().any(|e| e.id == selected_id);
                (filtered, "browser chrome", filtered_out_sel)
            } else {
                let filtered: Vec<&UiElement> = pool
                    .iter()
                    .copied()
                    .filter(|e| is_webpage_control(e))
                    .collect();
                let filtered_out_sel = !filtered.iter().any(|e| e.id == selected_id);
                (filtered, "webpage content", filtered_out_sel)
            }
        } else {
            (pool, "current app", false)
        };
        if scoped_pool.len() > 24 {
            scoped_pool.truncate(24);
            if !scope_filtered_selected && !scoped_pool.iter().any(|e| e.id == selected_id) {
                scoped_pool.push(selected);
            }
        }
        if scoped_pool.is_empty() {
            return None;
        }

        // Single-candidate scope resolution: no embedding call needed.
        if scoped_pool.len() == 1 && scope_filtered_selected {
            return Some(scoped_pool[0].clone());
        }
        if scoped_pool.len() == 1 {
            return None;
        }

        // Rank competing candidates with `Instruct:` embeddings + semantic parent context.
        let page_ctx = window_title
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| format!(" ({t})"))
            .unwrap_or_default();
        let instructed_query = format!(
            "Instruct: Given the user's requested operation and the current application context, retrieve the UI element that performs the operation in the intended application or webpage. Distinguish webpage controls from browser chrome controls.\nQuery: {instruction}\nApp: {app_name}{page_ctx}\nScope: {scope_label}"
        );
        let labels: Vec<String> = scoped_pool
            .iter()
            .map(|e| {
                let text = elem_label(e);
                match e.parent_context.as_deref().filter(|c| !c.is_empty()) {
                    Some(ctx) => format!("{text} ({ctx})"),
                    None => text.to_string(),
                }
            })
            .collect();

        let mut to_embed: Vec<String> = vec![instructed_query];
        let mut uncached_labels: Vec<String> = Vec::new();
        {
            let cache = self.label_cache.lock().unwrap();
            for lbl in &labels {
                if !cache.contains_key(lbl) && !uncached_labels.contains(lbl) {
                    uncached_labels.push(lbl.clone());
                }
            }
        }
        to_embed.extend(uncached_labels.iter().cloned());

        let vecs = self.embedder.embed(&to_embed).await.ok()?;
        let qvec = vecs.first()?.clone();
        if !uncached_labels.is_empty() {
            let mut cache = self.label_cache.lock().unwrap();
            if cache.len() > 512 {
                cache.clear();
            }
            for (lbl, vec) in uncached_labels.into_iter().zip(vecs.into_iter().skip(1)) {
                cache.insert(lbl, vec);
            }
        }

        let cache = self.label_cache.lock().unwrap();
        let mut best: Option<(usize, f32)> = None;
        let mut selected_sim: Option<f32> = None;
        for (idx, lbl) in labels.iter().enumerate() {
            if let Some(v) = cache.get(lbl) {
                let sim = cosine_similarity(&qvec, v);
                if scoped_pool[idx].id == selected_id {
                    selected_sim = Some(sim);
                }
                if best.map(|(_, b)| sim > b).unwrap_or(true) {
                    best = Some((idx, sim));
                }
            }
        }
        let (best_idx, best_sim) = best?;
        let best_el = scoped_pool[best_idx];
        if best_el.id == selected_id {
            return None;
        }
        if scope_filtered_selected {
            println!(
                "[ScopeEmbed] scope={} filtered out {}; best={} ({:?}) sim={:.3}",
                scope_label,
                selected_id,
                best_el.id,
                elem_label(best_el),
                best_sim
            );
            Some(best_el.clone())
        } else if let Some(sel_sim) = selected_sim {
            if best_sim >= sel_sim + 0.03 {
                Some(best_el.clone())
            } else {
                None
            }
        } else {
            None
        }
    }

    async fn match_menu_item(
        &self,
        query_vec: &[f32],
        items: &[MenuItemEntry],
    ) -> Option<MenuItemEntry> {
        let enabled: Vec<&MenuItemEntry> = items.iter().filter(|i| i.enabled).take(60).collect();
        if enabled.is_empty() {
            return None;
        }
        let labels: Vec<String> = enabled.iter().map(|i| i.title.clone()).collect();
        let vecs = self.embedder.embed(&labels).await.ok()?;
        let mut best: Option<(usize, f32)> = None;
        for (idx, v) in vecs.iter().enumerate() {
            let sim = cosine_similarity(query_vec, v);
            if best.map(|(_, b)| sim > b).unwrap_or(true) {
                best = Some((idx, sim));
            }
        }
        let (idx, sim) = best?;
        if sim >= 0.58 {
            Some(enabled[idx].clone())
        } else {
            None
        }
    }
}

fn clean_click_query(instruction: &str) -> String {
    let mut s = instruction.trim().to_lowercase();
    for suffix in [
        " on facebook",
        " in facebook",
        " on safari",
        " in safari",
        " on notion",
        " in notion",
        " on youtube",
        " in youtube",
        " on google",
        " in google",
        " on gmail",
        " in gmail",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_string();
        } else if let Some(idx) = s.find(suffix) {
            let after = &s[idx + suffix.len()..];
            if after
                .trim()
                .trim_matches(|c: char| !c.is_alphanumeric())
                .is_empty()
            {
                s = s[..idx].to_string();
            }
        }
    }
    for prefix in [
        "please ",
        "can you ",
        "let's ",
        "lets ",
        "i want you to ",
        "click on the ",
        "click on ",
        "click the ",
        "click ",
        "press on the ",
        "press on ",
        "press the ",
        "press ",
        "tap on the ",
        "tap on ",
        "tap the ",
        "tap ",
        "hit the ",
        "hit ",
        "select the ",
        "select ",
        "choose the ",
        "choose ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_string();
        }
    }
    s.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’')
        .to_string()
}

fn simple_action<const N: usize>(id: &str, action: ActionType, kvs: [(&str, &str); N]) -> Action {
    let mut params = BTreeMap::new();
    for (k, v) in kvs {
        params.insert(k.to_string(), serde_json::json!(v));
    }
    Action {
        id: id.to_string(),
        action,
        target: ActionTarget::None,
        params,
        preconditions: Precondition::default(),
        expected_result: ExpectedResult::default(),
    }
}

pub fn detect_folder(instruction: &str) -> Option<&'static str> {
    let lower = instruction.to_lowercase();
    for (kw, name) in [
        ("downloads", "downloads"),
        ("desktop", "desktop"),
        ("documents", "documents"),
        ("pictures", "pictures"),
        ("music", "music"),
        ("movies", "movies"),
        ("applications", "applications"),
    ] {
        if lower.contains(kw) {
            return Some(name);
        }
    }
    None
}

/// Normalizes common Parakeet voice ASR homophones before routing/planning
/// (e.g. leading "Right hello in notion" -> "Write hello in notion").
static PHONETIC_LM: std::sync::OnceLock<crate::phonetic_lm::PhoneticLm> =
    std::sync::OnceLock::new();

pub fn prewarm_command_normalizer() {
    PHONETIC_LM.get_or_init(crate::phonetic_lm::PhoneticLm::new);
}

pub fn normalize_asr_command_with_screen(instruction: &str, screen_words: &[String]) -> String {
    let lm = PHONETIC_LM.get_or_init(crate::phonetic_lm::PhoneticLm::new);
    let disambiguated = lm.disambiguate(instruction, screen_words);
    let trimmed = disambiguated.trim();
    let lower = trimmed.to_lowercase();
    for prefix in ["right, ", "right "] {
        if lower.starts_with(prefix) && trimmed.len() > prefix.len() {
            let rest = trimmed[prefix.len()..].trim();
            let first_next = rest
                .split(|c: char| !c.is_alphanumeric())
                .find(|w| !w.is_empty())
                .map(|w| w.to_lowercase())
                .unwrap_or_default();
            if !matches!(
                first_next.as_str(),
                "arrow" | "click" | "side" | "half" | "now" | "away" | "here" | "there"
            ) {
                return format!("write {rest}");
            }
        }
    }
    trimmed.to_string()
}

pub fn normalize_asr_command(instruction: &str) -> String {
    normalize_asr_command_with_screen(instruction, &[])
}

pub fn extract_write_payload(instruction: &str) -> Option<String> {
    let normalized = normalize_asr_command(instruction);
    let trimmed = normalized.trim();
    let lower = trimmed.to_lowercase();

    for verb in ["write ", "type ", "enter ", "dictate ", "insert "] {
        if lower.starts_with(verb) && trimmed.len() > verb.len() {
            let mut rest = trimmed[verb.len()..].trim();
            for prefix in [
                "in the search bar ",
                "into the search bar ",
                "in search bar ",
                "in the address bar ",
                "into the address bar ",
                "in the url bar ",
                "in the text box ",
                "in the input ",
            ] {
                if rest.to_lowercase().starts_with(prefix) && rest.len() > prefix.len() {
                    rest = rest[prefix.len()..].trim();
                    break;
                }
            }
            if rest.to_lowercase().starts_with("in ") {
                if let Some((_, tail)) = rest[3..].split_once(' ') {
                    let tail = tail.trim_start_matches(|c: char| c == ',' || c.is_whitespace());
                    if !tail.is_empty() {
                        rest = tail;
                    }
                }
            }
            let cleaned = strip_trailing_app_phrase(rest);
            if !cleaned.is_empty() {
                return Some(cleaned);
            }
        }
        if let Some(pos) = lower.find(&format!(" {verb}")) {
            let after = strip_trailing_app_phrase(trimmed[pos + 1 + verb.len()..].trim());
            if !after.is_empty() {
                return Some(after);
            }
        }
    }

    // ASR may normalize "right, hello" to "write, hello"; accept punctuation
    // immediately after the command verb as well as the usual whitespace separator.
    for marker in [
        " write, ", " write: ", " write; ", " right, ", " right: ", " right ",
    ] {
        if let Some(pos) = lower.find(marker) {
            let after = strip_trailing_app_phrase(trimmed[pos + marker.len()..].trim());
            if !after.is_empty() {
                return Some(after);
            }
        }
    }

    None
}

pub fn match_installed_app(instruction: &str, apps: &[AppEntry]) -> Option<AppEntry> {
    // If the user explicitly gave a web URL / domain (e.g. "facebook.com" or "flooper dot app"),
    // never hijack it as a local app name.
    let lower = instruction.to_lowercase().replace(" dot ", ".");
    if lower.split_whitespace().any(|w| {
        let c = w.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '.');
        c.ends_with(".com")
            || c.ends_with(".org")
            || c.ends_with(".net")
            || c.ends_with(".io")
            || c.ends_with(".app")
            || c.ends_with(".dev")
    }) {
        return None;
    }

    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    // 1. Exact full app name match on word boundaries (prefer longer app names first).
    let mut by_len: Vec<&AppEntry> = apps.iter().collect();
    by_len.sort_by(|a, b| b.name.len().cmp(&a.name.len()));
    let spaceless = tokens.join("");
    for app in &by_len {
        let app_spaceless: String = app
            .name
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        if app_spaceless.len() >= 5 && spaceless.contains(&app_spaceless) {
            return Some((*app).clone());
        }
        let app_words: Vec<String> = app
            .name
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect();
        if !app_words.is_empty()
            && tokens
                .windows(app_words.len())
                .any(|win| win.iter().zip(app_words.iter()).all(|(a, b)| *a == b))
        {
            return Some((*app).clone());
        }
    }

    // 2. Whole-word match on a distinctive token (>= 4 chars, not common English/command words).
    for tok in &tokens {
        if tok.len() < 4
            || matches!(
                *tok,
                "open"
                    | "launch"
                    | "start"
                    | "run"
                    | "switch"
                    | "this"
                    | "that"
                    | "with"
                    | "from"
                    | "into"
                    | "page"
                    | "site"
                    | "website"
                    | "scroll"
                    | "down"
                    | "little"
                    | "more"
                    | "create"
                    | "make"
                    | "name"
                    | "click"
                    | "button"
                    | "window"
                    | "just"
                    | "want"
            )
        {
            continue;
        }
        if let Some(app) = by_len.iter().find(|a| {
            a.name
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .any(|w| w == *tok)
        }) {
            return Some((*app).clone());
        }
    }
    None
}

fn famous_website_url(name: &str) -> Option<&'static str> {
    match name.to_lowercase().as_str() {
        "google" => Some("https://www.google.com"),
        "youtube" => Some("https://www.youtube.com"),
        "facebook" => Some("https://www.facebook.com"),
        "instagram" => Some("https://www.instagram.com"),
        "twitter" | "x" => Some("https://x.com"),
        "reddit" => Some("https://www.reddit.com"),
        "github" => Some("https://github.com"),
        "gmail" => Some("https://mail.google.com"),
        "outlook" => Some("https://outlook.live.com"),
        "linkedin" => Some("https://www.linkedin.com"),
        "netflix" => Some("https://www.netflix.com"),
        "amazon" => Some("https://www.amazon.com"),
        "wikipedia" => Some("https://en.wikipedia.org"),
        "chatgpt" => Some("https://chatgpt.com"),
        "claude" => Some("https://claude.ai"),
        "gemini" => Some("https://gemini.google.com"),
        "notion" => Some("https://www.notion.so"),
        "figma" => Some("https://www.figma.com"),
        "excalidraw" => Some("https://excalidraw.com"),
        "spotify" => Some("https://open.spotify.com"),
        "discord" => Some("https://discord.com"),
        "twitch" => Some("https://www.twitch.tv"),
        "whatsapp" => Some("https://web.whatsapp.com"),
        "apple" => Some("https://www.apple.com"),
        _ => None,
    }
}

pub fn extract_explicit_url(instruction: &str) -> Option<String> {
    let normalized = instruction.replace(" dot ", ".").replace(" Dot ", ".");
    for word in normalized.split_whitespace() {
        let clean =
            word.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != ':' && c != '/');
        if clean.starts_with("http://") || clean.starts_with("https://") {
            return Some(clean.to_string());
        }
        if clean.contains('.') && !clean.starts_with('.') && !clean.ends_with('.') {
            return Some(format!("https://{clean}"));
        }
    }
    None
}

pub fn extract_spotlight_query(instruction: &str) -> Option<String> {
    let lower = instruction.trim().to_lowercase();
    let padded = format!(" {lower} ");
    if [
        " and ", " then ", " after ", " before ", " in ", " on ", " for ", " from ", " inside ",
        " of ", " the ",
    ]
    .iter()
    .any(|sep| padded.contains(sep))
    {
        return None;
    }
    let nouns: Vec<String> = instruction
        .split(|c: char| !c.is_alphanumeric() && c != '.' && c != '-')
        .map(|t| t.trim_matches('.'))
        .filter(|t| !t.is_empty())
        .filter(|t| {
            !matches!(
                t.to_lowercase().as_str(),
                "open"
                    | "launch"
                    | "start"
                    | "switch"
                    | "to"
                    | "the"
                    | "app"
                    | "application"
                    | "website"
                    | "site"
                    | "please"
            )
        })
        .map(|s| s.to_string())
        .collect();
    if nouns.is_empty() || nouns.len() > 3 {
        None
    } else {
        Some(nouns.join(" "))
    }
}

pub fn extract_web_url(instruction: &str) -> Option<String> {
    let normalized = instruction.replace(" dot ", ".").replace(" Dot ", ".");
    for word in normalized.split_whitespace() {
        let clean =
            word.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != ':' && c != '/');
        if clean.starts_with("http://") || clean.starts_with("https://") {
            return Some(clean.to_string());
        }
        if clean.contains('.') && !clean.starts_with('.') && !clean.ends_with('.') {
            return Some(format!("https://{clean}"));
        }
    }
    let nouns: Vec<&str> = instruction
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .filter(|t| {
            !matches!(
                t.to_lowercase().as_str(),
                "open"
                    | "launch"
                    | "start"
                    | "go"
                    | "to"
                    | "visit"
                    | "pull"
                    | "up"
                    | "the"
                    | "app"
                    | "website"
                    | "switch"
            )
        })
        .collect();
    if nouns.len() == 1 {
        famous_website_url(nouns[0]).map(str::to_string)
    } else {
        None
    }
}

/// For unknown "open <name>" or "switch to <name>" commands that didn't match an installed
/// macOS app, folder, explicit domain, or famous website, return the query to search in Safari.
pub fn extract_safari_search_query(instruction: &str) -> Option<String> {
    let lower = instruction.trim().to_lowercase();
    let padded = format!(" {lower} ");
    if [" and ", " then ", " after ", " before "]
        .iter()
        .any(|sep| padded.contains(sep))
    {
        return None;
    }
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let first = *words.first()?;
    if !matches!(
        first,
        "open" | "launch" | "switch" | "go" | "visit" | "start"
    ) {
        return None;
    }
    if extract_web_url(instruction).is_some() {
        return None;
    }
    let query_words: Vec<&str> = words
        .iter()
        .copied()
        .filter(|w| {
            !matches!(
                *w,
                "open"
                    | "launch"
                    | "switch"
                    | "go"
                    | "to"
                    | "visit"
                    | "start"
                    | "the"
                    | "app"
                    | "website"
                    | "site"
                    | "page"
                    | "in"
                    | "safari"
            )
        })
        .collect();
    if query_words.is_empty() || query_words.len() > 4 {
        return None;
    }
    Some(query_words.join(" "))
}

fn strip_trailing_app_phrase(text: &str) -> String {
    let trimmed = text
        .trim()
        .trim_end_matches(|c: char| c == '.' || c == '!' || c == ',');
    let lower = trimmed.to_lowercase();
    for prep in [" in ", " on ", " into "] {
        if let Some(pos) = lower.rfind(prep) {
            let tail = lower[pos + prep.len()..].trim();
            if matches!(
                tail,
                "notion"
                    | "textedit"
                    | "text edit"
                    | "notes"
                    | "safari"
                    | "chrome"
                    | "google chrome"
                    | "slack"
                    | "discord"
                    | "messages"
            ) {
                return trimmed[..pos].trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

/// Zero-HTTP deterministic fast-path router for unambiguous 1-step commands.
/// Runs even when the embedding/LLM server is offline.
fn element_click_action(id: &str, el: &UiElement) -> Action {
    if el.id.starts_with("dom_") {
        if let Some(b) = el.bounds {
            let (cx, cy) = b.center();
            return Action {
                id: id.into(),
                action: ActionType::MouseClick,
                target: ActionTarget::Coordinates { x: cx, y: cy },
                params: BTreeMap::new(),
                preconditions: Precondition::default(),
                expected_result: ExpectedResult::default(),
            };
        }
    }
    if el.actions.iter().any(|a| a == "AXPress") {
        Action {
            id: id.into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId { id: el.id.clone() },
            params: BTreeMap::new(),
            preconditions: Precondition {
                target_must_exist: Some(true),
                target_must_be_enabled: Some(true),
                ..Default::default()
            },
            expected_result: ExpectedResult::default(),
        }
    } else if let Some(b) = el.bounds {
        let (cx, cy) = b.center();
        Action {
            id: id.into(),
            action: ActionType::MouseClick,
            target: ActionTarget::Coordinates { x: cx, y: cy },
            params: BTreeMap::new(),
            preconditions: Precondition::default(),
            expected_result: ExpectedResult::default(),
        }
    } else {
        Action {
            id: id.into(),
            action: ActionType::PressElement,
            target: ActionTarget::ElementId { id: el.id.clone() },
            params: BTreeMap::new(),
            preconditions: Precondition {
                target_must_exist: Some(true),
                target_must_be_enabled: Some(true),
                ..Default::default()
            },
            expected_result: ExpectedResult::default(),
        }
    }
}

/// Fast, zero-VLM deterministic ranker over AX + Safari DOM elements for single-clause click requests.
pub fn try_ax_dom_click_route(
    instruction: &str,
    snap: &crate::schema::UiSnapshot,
) -> Option<RouteMatch> {
    let lower = instruction.to_lowercase();
    let padded = format!(" {lower} ");
    if [" and ", " then ", " after ", " before "]
        .iter()
        .any(|sep| padded.contains(sep))
    {
        return None;
    }

    let mut cleaned_lower = lower.replace("'s", "").replace("’s", "");
    for suffix in [
        " on facebook",
        " in facebook",
        " on safari",
        " in safari",
        " on notion",
        " in notion",
        " on youtube",
        " in youtube",
        " on google",
        " in google",
        " on gmail",
        " in gmail",
    ] {
        if let Some(stripped) = cleaned_lower.strip_suffix(suffix) {
            cleaned_lower = stripped.to_string();
        } else if let Some(idx) = cleaned_lower.find(suffix) {
            let after = &cleaned_lower[idx + suffix.len()..];
            if after
                .trim()
                .trim_matches(|c: char| !c.is_alphanumeric())
                .is_empty()
            {
                cleaned_lower = cleaned_lower[..idx].to_string();
            }
        }
    }
    let words: Vec<String> = cleaned_lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    let has_click_verb = words.iter().any(|w| {
        matches!(
            w.as_str(),
            "click" | "press" | "tap" | "hit" | "select" | "choose"
        )
    });
    if !has_click_verb {
        let first_word = words.first().map(|s| s.as_str()).unwrap_or("");
        let is_non_click_verb = matches!(
            first_word,
            "open"
                | "launch"
                | "visit"
                | "go"
                | "type"
                | "write"
                | "enter"
                | "scroll"
                | "search"
                | "find"
                | "close"
                | "quit"
                | "minimize"
                | "maximize"
                | "draw"
                | "drag"
                | "copy"
                | "paste"
                | "undo"
                | "save"
                | "reply"
                | "ask"
        );
        if is_non_click_verb || words.len() > 6 {
            return None;
        }
    }

    let target_words: Vec<String> = words
        .iter()
        .filter(|w| {
            w.len() >= 2
                && !matches!(
                    w.as_str(),
                    "click"
                        | "press"
                        | "tap"
                        | "hit"
                        | "select"
                        | "choose"
                        | "on"
                        | "the"
                        | "a"
                        | "an"
                        | "to"
                        | "in"
                        | "at"
                        | "my"
                        | "your"
                        | "button"
                        | "link"
                        | "icon"
                        | "field"
                        | "box"
                        | "bar"
                        | "left"
                        | "right"
                        | "top"
                        | "bottom"
                        | "sidebar"
                        | "toolbar"
                        | "panel"
                        | "window"
                        | "screen"
                        | "page"
                )
        })
        .cloned()
        .collect();
    if target_words.is_empty() {
        return None;
    }
    let target_phrase = target_words.join(" ");

    let mut scored: Vec<(f32, &UiElement, String)> = Vec::new();
    for el in &snap.elements {
        if !el.enabled {
            continue;
        }
        let raw_text = [
            el.label.as_deref(),
            el.title.as_deref(),
            el.value.as_deref(),
            el.identifier.as_deref(),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
        .replace("'s", "")
        .replace("’s", "");
        if raw_text.trim().is_empty() {
            continue;
        }
        let el_words: Vec<String> = raw_text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect();
        let el_phrase = el_words.join(" ");

        let exact_eq = el_phrase == target_phrase;
        let exact_phrase = exact_eq
            || (target_phrase.len() >= 4
                && (el_phrase.contains(&target_phrase) || target_phrase.contains(&el_phrase)));
        let matched = target_words
            .iter()
            .filter(|tw| el_words.iter().any(|ew| ew == *tw))
            .count();

        if !exact_phrase {
            if target_words.len() == 1 && matched == 0 {
                continue;
            }
            if target_words.len() >= 2
                && (matched < 2 || (matched as f32 / target_words.len() as f32) < 0.65)
            {
                continue;
            }
        }

        let ratio = matched as f32 / target_words.len() as f32;
        let role_bonus = if el.id.starts_with("dom_") {
            0.04
        } else if matches!(
            el.role.as_str(),
            "AXButton" | "AXLink" | "AXTextField" | "AXTextArea" | "AXRadioButton" | "AXMenuItem"
        ) {
            0.03
        } else {
            0.0
        };
        let score = if exact_eq {
            0.96 + role_bonus
        } else if exact_phrase {
            let len_fit = (target_words.len() as f32 / el_words.len().max(1) as f32).min(1.0);
            0.88 + 0.05 * len_fit + role_bonus
        } else {
            0.60 + 0.28 * ratio + role_bonus
        };
        scored.push((score.min(0.99), el, el_phrase));
    }

    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let (best_score, best_el, best_phrase) = scored.first()?.clone();
    let min_score = if has_click_verb { 0.85 } else { 0.90 };
    if best_score < min_score {
        return None;
    }
    // Only reject for ambiguity if a *different* element (not the AX/DOM twin) has a near-tie score
    if let Some((second_score, _, _)) = scored.iter().find(|(_, _, p)| p != &best_phrase) {
        if best_score < 0.92 && (best_score - second_score) < 0.08 {
            return None;
        }
    }

    Some(RouteMatch {
        intent: FastIntent::ClickElement,
        action: element_click_action("fast_ax_dom_click", best_el),
        confidence: best_score,
    })
}

pub async fn try_deterministic_route<B: NativeBridge>(
    instruction: &str,
    bridge: &B,
) -> Option<RouteMatch> {
    let lower = instruction.to_lowercase();
    if lower.contains(" then ") {
        return None;
    }
    if let Some((_, after_and)) = lower.split_once(" and ") {
        let has_second_verb = after_and.split(|c: char| !c.is_alphanumeric()).any(|w| {
            matches!(
                w,
                "type"
                    | "write"
                    | "click"
                    | "press"
                    | "open"
                    | "close"
                    | "scroll"
                    | "create"
                    | "send"
                    | "draw"
                    | "save"
                    | "delete"
                    | "find"
                    | "hit"
                    | "enter"
                    | "return"
                    | "submit"
                    | "fill"
                    | "complete"
                    | "sign"
                    | "summarize"
                    | "rewrite"
                    | "edit"
                    | "remove"
                    | "clear"
                    | "reply"
                    | "answer"
            )
        });
        if has_second_verb {
            return None;
        }
    }

    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();

    // -1. Fast window tiling ("tile left", "tilt right", "snap window left", "tilt")
    if words.len() <= 5
        && words.iter().any(|w| matches!(*w, "tile" | "tilt" | "snap"))
        && (words
            .iter()
            .any(|w| matches!(*w, "left" | "right" | "window"))
            || words.len() == 1)
    {
        let is_right = words.iter().any(|w| *w == "right");
        let (intent, id, op) = if is_right {
            (FastIntent::WindowTileRight, "fast_win_right", "tile_right")
        } else {
            (FastIntent::WindowTileLeft, "fast_win_left", "tile_left")
        };
        return Some(RouteMatch {
            intent,
            action: simple_action(id, ActionType::WindowControl, [("op", op)]),
            confidence: 0.96,
        });
    }

    // 0. Explicit URL / domain open (only when instruction literally contains a domain or http(s)://)
    if words.len() <= 5
        && words
            .iter()
            .any(|w| matches!(*w, "open" | "visit" | "go" | "launch" | "pull"))
    {
        if let Some(url) = extract_explicit_url(instruction) {
            return Some(RouteMatch {
                intent: FastIntent::OpenTarget,
                action: simple_action(
                    "fast_open_url",
                    ActionType::OpenUrl,
                    [("url", url.as_str())],
                ),
                confidence: 0.97,
            });
        }
    }

    // 1. App open/launch/switch: check installed apps first, then well-known websites, otherwise Google search
    if words.len() <= 5
        && words
            .iter()
            .any(|w| matches!(*w, "open" | "launch" | "start" | "switch" | "visit" | "go"))
        && !words.iter().any(|w| {
            matches!(
                *w,
                "tab" | "page" | "new" | "create" | "type" | "write" | "click" | "folder"
            )
        })
    {
        if words.len() <= 4 {
            if let Some(folder) = detect_folder(instruction) {
                return Some(RouteMatch {
                    intent: FastIntent::OpenFolder,
                    action: simple_action(
                        "fast_open_folder",
                        ActionType::OpenFolder,
                        [("folder", folder)],
                    ),
                    confidence: 0.96,
                });
            }
        }
        if let Ok(apps) = bridge.list_apps().await {
            if let Some(app) = match_installed_app(instruction, &apps) {
                return Some(RouteMatch {
                    intent: FastIntent::OpenTarget,
                    action: Action {
                        id: "fast_open_app".into(),
                        action: ActionType::OpenApp,
                        target: ActionTarget::App {
                            bundle_id: app.bundle_id.clone(),
                        },
                        params: BTreeMap::new(),
                        preconditions: Precondition::default(),
                        expected_result: ExpectedResult {
                            active_bundle_id: Some(app.bundle_id),
                            ..Default::default()
                        },
                    },
                    confidence: 0.96,
                });
            }
        }
        if let Some(url) = extract_web_url(instruction) {
            return Some(RouteMatch {
                intent: FastIntent::OpenTarget,
                action: simple_action(
                    "fast_open_url",
                    ActionType::OpenUrl,
                    [("url", url.as_str())],
                ),
                confidence: 0.95,
            });
        }
        if let Some(query) = extract_spotlight_query(instruction) {
            return Some(RouteMatch {
                intent: FastIntent::OpenTarget,
                action: simple_action(
                    "fast_open_spotlight",
                    ActionType::OpenSpotlight,
                    [("query", query.as_str())],
                ),
                confidence: 0.94,
            });
        }
    }

    // 2. Write/type into focused or named field (e.g. "I want the subject ... to be Hi")
    if let Some((field_hint, text)) = extract_write_with_field(instruction) {
        let snap = bridge.get_snapshot(true).await.ok()?;
        let target = if let Some(hint) = field_hint.as_deref() {
            snap.elements
                .iter()
                .find(|e| {
                    matches!(
                        e.role.as_str(),
                        "AXTextArea" | "AXTextField" | "AXComboBox" | "AXSearchField"
                    ) && [
                        e.title.as_deref(),
                        e.label.as_deref(),
                        e.identifier.as_deref(),
                    ]
                    .into_iter()
                    .flatten()
                    .any(|s| s.to_lowercase().contains(hint))
                })
                .or_else(|| {
                    snap.elements.iter().find(|e| {
                        e.focused
                            && matches!(
                                e.role.as_str(),
                                "AXTextArea" | "AXTextField" | "AXComboBox"
                            )
                    })
                })
        } else {
            snap.elements.iter().find(|e| {
                e.focused
                    && matches!(
                        e.role.as_str(),
                        "AXTextArea"
                            | "AXTextField"
                            | "AXComboBox"
                            | "DOM:input"
                            | "DOM:textarea"
                            | "DOM:textbox"
                            | "DOM:searchbox"
                            | "DOM:combobox"
                    )
            })
        };
        if target.is_none() {
            return None;
        }
        let mut params = BTreeMap::new();
        params.insert("text".into(), serde_json::json!(text));
        let (action_target, preconditions, expected_result) = match target {
            Some(el) => (
                ActionTarget::ElementId { id: el.id.clone() },
                Precondition {
                    target_must_exist: Some(true),
                    target_must_be_enabled: Some(true),
                    ..Default::default()
                },
                if snap.bundle_id.starts_with("com.apple.") {
                    ExpectedResult {
                        field_contains: Some(text),
                        ..Default::default()
                    }
                } else {
                    ExpectedResult::default()
                },
            ),
            None => (
                ActionTarget::None,
                Precondition::default(),
                ExpectedResult::default(),
            ),
        };
        return Some(RouteMatch {
            intent: FastIntent::WriteFocused,
            action: Action {
                id: "fast_write_focused".into(),
                action: ActionType::TypeText,
                target: action_target,
                params,
                preconditions,
                expected_result,
            },
            confidence: 0.96,
        });
    }

    // 3. Common shortcuts & scroll
    if (lower.contains("new tab")
        || lower.contains("open a new tab")
        || lower.contains("open new tab")
        || lower.contains("create tab"))
        && !lower.contains("close")
    {
        return Some(RouteMatch {
            intent: FastIntent::ShortcutNewTab,
            action: simple_action(
                "fast_new_tab",
                ActionType::PressShortcut,
                [("text", "command+t")],
            ),
            confidence: 0.96,
        });
    }
    if lower.contains("close tab") || lower.contains("close this tab") {
        return Some(RouteMatch {
            intent: FastIntent::ShortcutCloseTab,
            action: simple_action(
                "fast_close_tab",
                ActionType::PressShortcut,
                [("text", "command+w")],
            ),
            confidence: 0.96,
        });
    }
    if lower.trim_matches(|c: char| !c.is_alphanumeric() && c != ' ') == "scroll down" {
        return Some(RouteMatch {
            intent: FastIntent::ScrollDown,
            action: simple_action("fast_scroll_down", ActionType::Scroll, [("dy", "-8")]),
            confidence: 0.96,
        });
    }
    if lower.trim_matches(|c: char| !c.is_alphanumeric() && c != ' ') == "scroll up" {
        return Some(RouteMatch {
            intent: FastIntent::ScrollUp,
            action: simple_action("fast_scroll_up", ActionType::Scroll, [("dy", "8")]),
            confidence: 0.96,
        });
    }

    None
}

/// Extracts `(optional_field_hint, payload_text)` from both imperative commands
/// ("write hello") and natural phrasing ("I want the subject of the new message to be Hi").
pub fn extract_write_with_field(instruction: &str) -> Option<(Option<String>, String)> {
    let trimmed = instruction.trim();
    let lower = trimmed.to_lowercase();
    if let Some(idx) = lower.rfind(" to be ") {
        let head = &lower[..idx];
        let payload = trimmed[idx + " to be ".len()..]
            .trim()
            .trim_end_matches(|c: char| c == '.' || c == '!')
            .trim();
        if !payload.is_empty() {
            let field_hint = [
                "subject",
                "title",
                "body",
                "message",
                "recipient",
                "to",
                "email",
                "name",
                "search",
                "query",
                "password",
                "username",
                "comment",
                "note",
            ]
            .iter()
            .find(|&&kw| head.split(|c: char| !c.is_alphanumeric()).any(|w| w == kw))
            .map(|&s| s.to_string());
            return Some((field_hint, payload.to_string()));
        }
    }
    extract_write_payload(instruction).map(|text| (None, text))
}

pub async fn cached_list_apps<B: NativeBridge>(
    bridge: &B,
) -> Result<Vec<AppEntry>, crate::bridge::BridgeError> {
    static APP_CACHE: std::sync::OnceLock<
        tokio::sync::Mutex<Option<(std::time::Instant, Vec<AppEntry>)>>,
    > = std::sync::OnceLock::new();
    let cache = APP_CACHE.get_or_init(|| tokio::sync::Mutex::new(None));
    {
        let guard = cache.lock().await;
        if let Some((ts, apps)) = guard.as_ref() {
            if ts.elapsed() < std::time::Duration::from_secs(30) {
                return Ok(apps.clone());
            }
        }
    }
    let apps = bridge.list_apps().await?;
    *cache.lock().await = Some((std::time::Instant::now(), apps.clone()));
    Ok(apps)
}
