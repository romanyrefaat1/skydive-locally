use crate::trace::TimingSpan;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request failed: {0}")]
    Http(#[from] reqwest::Error),
    #[error("Model returned invalid JSON: {0}")]
    InvalidJson(String),
    #[error("Provider returned error: {0}")]
    Provider(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct LlmRequest {
    pub system_prompt: String,
    pub messages: Vec<LlmMessage>,
    pub temperature: f32,
}

#[derive(Debug, Clone)]
pub struct LlmResponse {
    pub raw_text: String,
    pub inference_ms: u64,
}

#[derive(Debug, Clone)]
pub struct VlmActionResponse {
    pub raw_text: String,
    pub inference_ms: u64,
    pub prompt_tokens: Option<u64>,
    pub cached_prompt_tokens: Option<u64>,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

fn format_llm_input(system_prompt: &str, messages: &[LlmMessage]) -> String {
    let mut input = format!("system:\n{system_prompt}");
    for message in messages {
        input.push_str(&format!("\n{}:\n{}", message.role, message.content));
    }
    input
}

fn log_llm_request(task: &str, model: &str, input: &str) {
    println!("\n[LLM][{task}] model={model} thinking=off\n[LLM][{task}] input:\n{input}");
}

fn log_llm_response(task: &str, model: &str, output: &str, elapsed_ms: u64) {
    println!("[LLM][{task}] response ({elapsed_ms} ms):\n{output}");
    println!("[LLM][{task}] finished model={model}");
}

fn log_llm_error(task: &str, model: &str, error: impl std::fmt::Display) {
    eprintln!("[LLM][{task}] failed model={model}: {error}");
}

/// Provider-agnostic local inference interface (Ollama, oMLX, or mock).
pub trait LlmClient: Send + Sync {
    fn model_name(&self) -> &str;
    fn complete(&self, req: LlmRequest) -> BoxFuture<'_, Result<LlmResponse, LlmError>>;
}

/// Ollama `/api/chat` client with `think: false` for fast, low-latency routine planning
/// and JSON-constrained output.
pub struct OllamaClient {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl OllamaClient {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            http: reqwest::Client::new(),
        }
    }
}

impl LlmClient for OllamaClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn complete(&self, req: LlmRequest) -> BoxFuture<'_, Result<LlmResponse, LlmError>> {
        Box::pin(async move {
            let _timing = TimingSpan::start(
                None,
                "llm.planner",
                serde_json::json!({"provider": "ollama", "model": self.model}),
            );
            let debug_input = format_llm_input(&req.system_prompt, &req.messages);
            log_llm_request("planner", &self.model, &debug_input);
            let mut messages = Vec::with_capacity(req.messages.len() + 1);
            messages.push(serde_json::json!({
                "role": "system",
                "content": req.system_prompt,
            }));
            for m in req.messages {
                messages.push(serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                }));
            }

            let body = serde_json::json!({
                "model": self.model,
                "messages": messages,
                "stream": false,
                "think": false,
                "format": "json",
                "options": {
                    "temperature": req.temperature,
                }
            });

            let url = format!("{}/api/chat", self.base_url);
            let start = Instant::now();
            let mut req_builder = self.http.post(&url).json(&body);
            if let Some(key) = resolve_omlx_api_key() {
                req_builder = req_builder.bearer_auth(key);
            }
            let resp = req_builder.send().await.map_err(|error| {
                log_llm_error("planner", &self.model, &error);
                LlmError::Http(error)
            })?;
            let status = resp.status();
            let val: serde_json::Value = resp.json().await?;
            let inference_ms = start.elapsed().as_millis() as u64;

            if !status.is_success() {
                log_llm_error("planner", &self.model, format!("HTTP {status}: {val}"));
                return Err(LlmError::Provider(format!("HTTP {status}: {val}")));
            }
            if let Some(err) = val.get("error").and_then(|e| e.as_str()) {
                log_llm_error("planner", &self.model, err);
                return Err(LlmError::Provider(err.to_string()));
            }

            let raw_text = val
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(|c| c.as_str())
                .ok_or_else(|| {
                    LlmError::InvalidJson("Missing message.content in Ollama response".into())
                })?
                .to_string();

            log_llm_response("planner", &self.model, &raw_text, inference_ms);
            Ok(LlmResponse {
                raw_text,
                inference_ms,
            })
        })
    }
}

/// OpenAI-compatible `/v1/chat/completions` client for oMLX (e.g. Qwen3.5-4B / Qwen4-35B-A3B).

pub fn resolve_omlx_api_key() -> Option<String> {
    if let Ok(k) = std::env::var("OMLX_API_KEY") {
        if !k.trim().is_empty() {
            return Some(k);
        }
    }
    if let Ok(k) = std::env::var("OPENAI_API_KEY") {
        if !k.trim().is_empty() {
            return Some(k);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let path = std::path::PathBuf::from(home)
            .join(".omlx")
            .join("settings.json");
        if let Ok(raw) = std::fs::read_to_string(path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                for key_name in ["api_key", "apiKey", "auth_token"] {
                    if let Some(k) = val.get(key_name).and_then(|v| v.as_str()) {
                        if !k.trim().is_empty() {
                            return Some(k.to_string());
                        }
                    }
                }
                for key_name in ["api_key", "apiKey", "auth_token"] {
                    if let Some(k) = val
                        .get("auth")
                        .and_then(|auth| auth.get(key_name))
                        .and_then(|value| value.as_str())
                    {
                        if !k.trim().is_empty() {
                            return Some(k.to_string());
                        }
                    }
                }
            }
        }
    }
    None
}

pub struct OpenAiCompatClient {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl OpenAiCompatClient {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            model: model.into(),
            http: reqwest::Client::new(),
        }
    }
}

impl LlmClient for OpenAiCompatClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn complete(&self, req: LlmRequest) -> BoxFuture<'_, Result<LlmResponse, LlmError>> {
        Box::pin(async move {
            let _timing = TimingSpan::start(
                None,
                "llm.planner",
                serde_json::json!({"provider": "openai-compatible", "model": self.model}),
            );
            let debug_input = format_llm_input(&req.system_prompt, &req.messages);
            log_llm_request("planner", &self.model, &debug_input);
            let mut messages = Vec::with_capacity(req.messages.len() + 1);
            messages.push(serde_json::json!({
                "role": "system",
                "content": req.system_prompt,
            }));
            for m in req.messages {
                messages.push(serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                }));
            }

            let user_lower = messages
                .iter()
                .rev()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                .unwrap_or("")
                .to_lowercase();
            let is_write_task = [
                "write ", "type ", "draft ", "compose ", "reply ", "essay", "story", "email",
                "message", "note", "post ", "text ",
            ]
            .iter()
            .any(|kw| user_lower.contains(kw));
            let max_tokens = if is_write_task { 512 } else { 120 };

            let body = serde_json::json!({
                "model": self.model,
                "messages": messages,
                "temperature": req.temperature,
                "max_tokens": max_tokens,
                "stream": true,
                "chat_template_kwargs": { "enable_thinking": false },
                "response_format": { "type": "json_object" }
            });

            let url = format!("{}/v1/chat/completions", self.base_url);
            let start = Instant::now();
            let mut req_builder = self.http.post(&url).json(&body);
            if let Some(key) = crate::llm::resolve_omlx_api_key() {
                req_builder = req_builder.bearer_auth(key);
            }
            let mut resp = req_builder.send().await.map_err(|error| {
                log_llm_error("planner", &self.model, &error);
                LlmError::Http(error)
            })?;
            let status = resp.status();
            if !status.is_success() {
                let err_body = resp.text().await.unwrap_or_default();
                log_llm_error("planner", &self.model, format!("HTTP {status}: {err_body}"));
                return Err(LlmError::Provider(format!("HTTP {status}: {err_body}")));
            }

            let mut raw_text = String::new();
            let mut line_buf: Vec<u8> = Vec::new();
            let mut done = false;

            while !done {
                let Some(chunk) = resp.chunk().await.map_err(|error| {
                    log_llm_error("planner", &self.model, &error);
                    LlmError::Http(error)
                })?
                else {
                    break;
                };
                line_buf.extend_from_slice(&chunk);
                while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                    let line_bytes: Vec<u8> = line_buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&line_bytes);
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
                        continue;
                    };
                    if data == "[DONE]" {
                        done = true;
                        break;
                    }
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
                        if let Some(err) = val.get("error") {
                            let msg = err.to_string();
                            log_llm_error("planner", &self.model, &msg);
                            return Err(LlmError::Provider(msg));
                        }
                        if let Some(delta) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("delta"))
                            .and_then(|d| d.get("content"))
                            .and_then(|c| c.as_str())
                        {
                            raw_text.push_str(delta);
                        }
                    }
                }
            }
            if !done && !line_buf.is_empty() {
                let tail = String::from_utf8_lossy(&line_buf);
                let trimmed = tail.trim();
                if let Some(data) = trimmed.strip_prefix("data:").map(str::trim) {
                    if data != "[DONE]" {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
                            if let Some(delta) = val
                                .get("choices")
                                .and_then(|c| c.get(0))
                                .and_then(|c| c.get("delta"))
                                .and_then(|d| d.get("content"))
                                .and_then(|c| c.as_str())
                            {
                                raw_text.push_str(delta);
                            }
                        }
                    }
                }
            }

            let inference_ms = start.elapsed().as_millis() as u64;
            if raw_text.is_empty() {
                return Err(LlmError::InvalidJson(
                    "Empty streaming response from model".into(),
                ));
            }

            log_llm_response("planner", &self.model, &raw_text, inference_ms);
            Ok(LlmResponse {
                raw_text,
                inference_ms,
            })
        })
    }
}

/// Ultra-fast small-LLM ASR transcript corrector (uses ASR_FIX_MODEL or auto-discovers
/// a sub-2B model like Qwen3.5-0.8B / Qwen3-0.6B on oMLX when available).
pub struct AsrCorrector {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl AsrCorrector {
    pub async fn discover_omlx(base_url: &str) -> Option<Self> {
        let base = base_url.trim_end_matches('/');
        if let Ok(explicit) = std::env::var("ASR_FIX_MODEL") {
            let m = explicit.trim();
            if !m.is_empty() {
                return Some(Self {
                    base_url: base.to_string(),
                    model: m.to_string(),
                    http: reqwest::Client::new(),
                });
            }
        }
        let http = reqwest::Client::new();
        let mut req = http.get(format!("{base}/v1/models"));
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.ok()?;
        let val: serde_json::Value = resp.json().await.ok()?;
        let data = val.get("data")?.as_array()?;
        for item in data {
            let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let lower = id.to_lowercase();
            if !lower.contains("embed")
                && (lower.contains("0.5b")
                    || lower.contains("0.6b")
                    || lower.contains("0.8b")
                    || lower.contains("1.5b")
                    || lower.contains("1.7b")
                    || lower.contains("350m"))
            {
                return Some(Self {
                    base_url: base.to_string(),
                    model: id.to_string(),
                    http,
                });
            }
        }
        None
    }

    pub fn model_name(&self) -> &str {
        &self.model
    }

    pub async fn correct(
        &self,
        transcript: &str,
        active_app: &str,
        screen_labels: &[String],
    ) -> Option<String> {
        let _timing = TimingSpan::start(
            None,
            "llm.asr_correction",
            serde_json::json!({"provider": "openai-compatible", "model": self.model}),
        );
        let context_labels = if screen_labels.is_empty() {
            String::new()
        } else {
            format!("\nVisible UI labels: {}", screen_labels.join(", "))
        };
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Fix voice speech-to-text homophones in macOS commands (e.g. 'right'->'write', 'and notion'->'in Notion'). Output ONLY the corrected command, nothing else."
                },
                {
                    "role": "user",
                    "content": format!("Active app: {active_app}{context_labels}\nTranscript: {transcript}")
                }
            ],
            "temperature": 0.0,
            "max_tokens": 48,
            "chat_template_kwargs": { "enable_thinking": false }
        });
        let debug_input = format!(
            "system: Fix voice speech-to-text homophones in macOS commands. Output ONLY the corrected command.\nuser: Active app: {active_app}{context_labels}\nTranscript: {transcript}"
        );
        log_llm_request("asr-correction", &self.model, &debug_input);
        let start = Instant::now();
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let resp = match req.send().await {
            Ok(resp) => resp,
            Err(error) => {
                log_llm_error("asr-correction", &self.model, error);
                return None;
            }
        };
        if !resp.status().is_success() {
            log_llm_error(
                "asr-correction",
                &self.model,
                format!("HTTP {}", resp.status()),
            );
            return None;
        }
        let val: serde_json::Value = match resp.json().await {
            Ok(val) => val,
            Err(error) => {
                log_llm_error("asr-correction", &self.model, error);
                return None;
            }
        };
        let fixed = val
            .get("choices")?
            .get(0)?
            .get("message")?
            .get("content")?
            .as_str()?
            .trim()
            .trim_matches('"')
            .to_string();
        if fixed.is_empty() || fixed.len() > transcript.len() * 3 + 32 {
            log_llm_error(
                "asr-correction",
                &self.model,
                "empty or implausibly long response",
            );
            None
        } else {
            log_llm_response(
                "asr-correction",
                &self.model,
                &fixed,
                start.elapsed().as_millis() as u64,
            );
            Some(fixed)
        }
    }
}

/// Multimodal VLM client for direct screenshot-grounded actions and fallback grounding.
pub const DEFAULT_VLM_MODEL: &str = "wi-fi2/ui_tars_2b_mlx_4bit";

pub struct VlmClient {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

impl VlmClient {
    pub fn model_name(&self) -> &str {
        &self.model
    }

    pub fn from_env() -> Option<Self> {
        let model = std::env::var("VLM_MODEL")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_VLM_MODEL.to_string());
        let base_url = std::env::var("OMLX_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8000".into())
            .trim_end_matches('/')
            .to_string();
        Some(Self {
            base_url,
            model,
            http: reqwest::Client::new(),
        })
    }

    /// Returns `VLM_MODEL` if set, or auto-discovers a loaded vision/icon grounding
    /// model (e.g. UI-TARS-1.5-2B-4bit, ShowUI-2B, Qwen2.5-VL) from oMLX `/v1/models`.
    pub async fn discover_omlx(base_url: &str) -> Option<Self> {
        if let Some(explicit) = Self::from_env() {
            return Some(explicit);
        }
        static DISCOVERED: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        let base = base_url.trim_end_matches('/');
        if let Some(cached) = DISCOVERED.get() {
            return cached.as_ref().map(|model| Self {
                base_url: base.to_string(),
                model: model.clone(),
                http: reqwest::Client::new(),
            });
        }
        let http = reqwest::Client::new();
        let mut req = http.get(format!("{base}/v1/models"));
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let found = async {
            let resp = req.send().await.ok()?;
            let val: serde_json::Value = resp.json().await.ok()?;
            let data = val.get("data")?.as_array()?;
            let mut candidates: Vec<String> = Vec::new();
            for item in data {
                let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let lower = id.to_lowercase();
                if lower.contains("embed") {
                    continue;
                }
                if lower.contains("qwen3.5")
                    || lower.contains("qwen3-vl")
                    || lower.contains("qwen2.5-vl")
                    || lower.contains("qwen-vl")
                    || lower.contains("ui-tars")
                    || lower.contains("ui_tars")
                    || lower.contains("showui")
                    || lower.contains("vl-")
                    || lower.contains("-vl")
                    || lower.contains("vision")
                {
                    candidates.push(id.to_string());
                }
            }
            let prefer_ui_tars = std::env::var("VISUAL_GROUNDER")
                .map(|v| v.to_lowercase().contains("tars"))
                .unwrap_or(false);
            candidates.sort_by_key(|id| {
                let l = id.to_lowercase();
                if prefer_ui_tars {
                    if l.contains("ui-tars") || l.contains("ui_tars") || l.contains("showui") {
                        0
                    } else {
                        1
                    }
                } else if l.contains("qwen3.5") || l.contains("qwen3-vl") || l.contains("qwen2.5-vl") {
                    0
                } else if l.contains("ui-tars") || l.contains("ui_tars") || l.contains("showui") {
                    2
                } else {
                    1
                }
            });
            candidates.into_iter().next()
        }
        .await;
        if let Some(ref m) = found {
            println!("[VLM] Auto-discovered icon/vision model: {m}");
        }
        let _ = DISCOVERED.set(found.clone());
        found.map(|model| Self {
            base_url: base.to_string(),
            model,
            http,
        })
    }

    pub async fn complete_with_image(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        image_base64: &str,
    ) -> Result<LlmResponse, LlmError> {
        let _timing = TimingSpan::start(
            None,
            "llm.visual_grounding",
            serde_json::json!({"provider": "openai-compatible", "model": self.model}),
        );
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": user_prompt },
                        {
                            "type": "image_url",
                            "image_url": { "url": format!("data:image/jpeg;base64,{image_base64}") }
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "max_tokens": 512,
            "chat_template_kwargs": { "enable_thinking": false },
            "response_format": { "type": "json_object" }
        });

        log_llm_request(
            "visual-grounding",
            &self.model,
            &format!(
                "system:\n{system_prompt}\nuser:\n{user_prompt}\n[annotated screenshot attached; {} bytes of base64 image omitted]",
                image_base64.len()
            ),
        );
        let start = Instant::now();
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(|error| {
            log_llm_error("visual-grounding", &self.model, &error);
            LlmError::Http(error)
        })?;
        let status = resp.status();
        let val: serde_json::Value = resp.json().await?;
        let inference_ms = start.elapsed().as_millis() as u64;
        if !status.is_success() {
            log_llm_error(
                "visual-grounding",
                &self.model,
                format!("HTTP {status}: {val}"),
            );
            return Err(LlmError::Provider(format!("HTTP {status}: {val}")));
        }
        let raw_text = val
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .ok_or_else(|| {
                LlmError::InvalidJson("Missing choices[0].message.content in VLM response".into())
            })?
            .to_string();
        log_llm_response("visual-grounding", &self.model, &raw_text, inference_ms);
        Ok(LlmResponse {
            raw_text,
            inference_ms,
        })
    }

    /// Performs one compact UI-TARS action call with a stable system prefix.
    pub async fn complete_ui_tars_action(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        image_base64: &str,
    ) -> Result<VlmActionResponse, LlmError> {
        let _timing = TimingSpan::start(
            None,
            "llm.ui_tars_action",
            serde_json::json!({"provider": "openai-compatible", "model": self.model}),
        );
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": user_prompt },
                        {
                            "type": "image_url",
                            "image_url": { "url": format!("data:image/jpeg;base64,{image_base64}") }
                        }
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": 32,
            "stream": false,
            "chat_template_kwargs": { "enable_thinking": false }
        });

        log_llm_request(
            "ui-tars",
            &self.model,
            &format!(
                "system:\n{system_prompt}\nuser:\n{user_prompt}\n[annotated screenshot attached; {} bytes of base64 image omitted]",
                image_base64.len()
            ),
        );
        let start = Instant::now();
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(|error| {
            log_llm_error("ui-tars", &self.model, &error);
            LlmError::Http(error)
        })?;
        let status = resp.status();
        let val: serde_json::Value = resp.json().await?;
        let inference_ms = start.elapsed().as_millis() as u64;
        if !status.is_success() {
            log_llm_error("ui-tars", &self.model, format!("HTTP {status}: {val}"));
            return Err(LlmError::Provider(format!("HTTP {status}: {val}")));
        }
        let raw_text = val
            .get("choices")
            .and_then(|choices| choices.get(0))
            .and_then(|choice| choice.get("message"))
            .and_then(|message| message.get("content"))
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                LlmError::InvalidJson("Missing choices[0].message.content in oMLX response".into())
            })?
            .trim()
            .to_string();
        let usage = val.get("usage");
        let prompt_tokens = usage
            .and_then(|value| value.get("prompt_tokens"))
            .and_then(serde_json::Value::as_u64);
        let cached_prompt_tokens = usage.and_then(cached_prompt_tokens);
        log_llm_response("ui-tars", &self.model, &raw_text, inference_ms);
        match (prompt_tokens, cached_prompt_tokens) {
            (Some(total), Some(cached)) => println!(
                "[VLM][prompt-cache] server reports {cached}/{total} prompt tokens reused"
            ),
            _ => println!(
                "[VLM][prompt-cache] server did not report cached prompt-token usage; reuse is unverified"
            ),
        }
        Ok(VlmActionResponse {
            raw_text,
            inference_ms,
            prompt_tokens,
            cached_prompt_tokens,
        })
    }

    /// Lightweight coordinate-only grounding for dedicated GUI models (e.g. UI-TARS / ShowUI).
    /// Sends a ~25-token prompt and requests up to 24 tokens so grounding completes in ~1-3s.
    pub async fn ground_target(
        &self,
        target_description: &str,
        image_base64: &str,
    ) -> Result<(f64, f64, u64), LlmError> {
        let _timing = TimingSpan::start(
            None,
            "llm.visual_grounding",
            serde_json::json!({
                "provider": "openai-compatible",
                "model": self.model,
                "mode": "point"
            }),
        );
        let system_prompt = "You are a macOS GUI grounding model. Locate the requested UI element or region in the screenshot and reply ONLY with its center coordinates as [x, y] in 0..1000 normalized coordinates.";
        let user_prompt = format!("Locate: {target_description}");
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                {
                    "role": "user",
                    "content": [
                        { "type": "text", "text": user_prompt },
                        {
                            "type": "image_url",
                            "image_url": { "url": format!("data:image/jpeg;base64,{image_base64}") }
                        }
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": 24,
            "chat_template_kwargs": { "enable_thinking": false }
        });

        log_llm_request(
            "visual-grounding-point",
            &self.model,
            &format!("target={target_description:?} [image {} bytes]", image_base64.len()),
        );
        let start = Instant::now();
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(|error| {
            log_llm_error("visual-grounding-point", &self.model, &error);
            LlmError::Http(error)
        })?;
        let status = resp.status();
        let val: serde_json::Value = resp.json().await?;
        let inference_ms = start.elapsed().as_millis() as u64;
        if !status.is_success() {
            log_llm_error(
                "visual-grounding-point",
                &self.model,
                format!("HTTP {status}: {val}"),
            );
            return Err(LlmError::Provider(format!("HTTP {status}: {val}")));
        }
        let raw_text = val
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .ok_or_else(|| {
                LlmError::InvalidJson("Missing choices[0].message.content in VLM response".into())
            })?
            .to_string();
        log_llm_response("visual-grounding-point", &self.model, &raw_text, inference_ms);
        let (x, y) = parse_point_response(&raw_text).ok_or_else(|| {
            LlmError::InvalidJson(format!(
                "VLM point grounding returned unparseable coordinates: {raw_text}"
            ))
        })?;
        Ok((x, y, inference_ms))
    }
}

fn cached_prompt_tokens(usage: &serde_json::Value) -> Option<u64> {
    [
        usage.pointer("/prompt_tokens_details/cached_tokens"),
        usage.pointer("/prompt_tokens_details/cache_read_input_tokens"),
        usage.get("cached_tokens"),
        usage.get("cache_read_input_tokens"),
    ]
    .into_iter()
    .flatten()
    .find_map(serde_json::Value::as_u64)
}

#[cfg(test)]
mod tests {
    use super::cached_prompt_tokens;

    #[test]
    fn reads_omlx_cached_prompt_token_usage() {
        let usage = serde_json::json!({
            "prompt_tokens": 344,
            "prompt_tokens_details": {"cached_tokens": 256}
        });
        assert_eq!(cached_prompt_tokens(&usage), Some(256));
    }

    #[test]
    fn accepts_missing_cache_usage_without_faking_a_hit() {
        assert_eq!(
            cached_prompt_tokens(&serde_json::json!({"prompt_tokens": 100})),
            None
        );
    }
}

/// Parses `[x, y]`, `(x, y)`, or `x, y` from a grounding model response.
pub fn parse_point_response(raw: &str) -> Option<(f64, f64)> {
    let mut nums = Vec::new();
    let mut current = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_digit() || (ch == '.' && !current.is_empty() && !current.contains('.')) {
            current.push(ch);
        } else if !current.is_empty() {
            if let Ok(v) = current.parse::<f64>() {
                nums.push(v);
                if nums.len() == 2 {
                    return Some((nums[0], nums[1]));
                }
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        if let Ok(v) = current.parse::<f64>() {
            nums.push(v);
        }
    }
    if nums.len() >= 2 {
        Some((nums[0], nums[1]))
    } else {
        None
    }
}

/// Compact sub-2B step planner (`SPLIT_MODEL` or auto-discovered on oMLX).
/// Classifies each atomic step for direct functions, AX/text planning, or visual grounding.
pub struct CommandSplitter {
    base_url: String,
    model: String,
    http: reqwest::Client,
}

#[derive(Debug, Deserialize)]
struct SplitResponse {
    #[serde(default)]
    can_split: bool,
    #[serde(default)]
    steps: Vec<SplitStepInput>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CommandStepStrategy {
    Function,
    Planner,
    Visual,
}

#[derive(Debug, Clone)]
pub struct CommandStep {
    pub instruction: String,
    pub strategy: CommandStepStrategy,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum SplitStepInput {
    Text(String),
    Detailed {
        instruction: String,
        #[serde(default = "default_split_strategy")]
        strategy: CommandStepStrategy,
    },
}

fn default_split_strategy() -> CommandStepStrategy {
    CommandStepStrategy::Planner
}

impl CommandSplitter {
    pub fn model_name(&self) -> &str {
        &self.model
    }

    pub async fn discover_omlx(base_url: &str) -> Option<Self> {
        let base = base_url.trim_end_matches('/');
        if let Ok(explicit) = std::env::var("SPLIT_MODEL") {
            let m = explicit.trim();
            if !m.is_empty() {
                return Some(Self {
                    base_url: base.to_string(),
                    model: m.to_string(),
                    http: reqwest::Client::new(),
                });
            }
        }
        static DISCOVERED: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        if let Some(cached) = DISCOVERED.get() {
            return cached.as_ref().map(|model| Self {
                base_url: base.to_string(),
                model: model.clone(),
                http: reqwest::Client::new(),
            });
        }
        let http = reqwest::Client::new();
        let mut req = http.get(format!("{base}/v1/models"));
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let found = async {
            let resp = req.send().await.ok()?;
            let val: serde_json::Value = resp.json().await.ok()?;
            let data = val.get("data")?.as_array()?;
            for item in data {
                let id = item.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let lower = id.to_lowercase();
                if !lower.contains("embed")
                    && (lower.contains("0.5b")
                        || lower.contains("0.6b")
                        || lower.contains("0.8b")
                        || lower.contains("1.5b")
                        || lower.contains("1.7b")
                        || lower.contains("350m"))
                {
                    return Some(id.to_string());
                }
            }
            None
        }
        .await;
        if let Some(ref m) = found {
            println!("[Splitter] Auto-discovered fast sub-2B splitter: {m}");
        }
        let _ = DISCOVERED.set(found.clone());
        found.map(|model| Self {
            base_url: base.to_string(),
            model,
            http,
        })
    }

    pub fn parse_split_json(raw: &str) -> Option<Vec<String>> {
        Self::parse_split_plan_json(raw)
            .map(|steps| steps.into_iter().map(|step| step.instruction).collect())
    }

    pub fn parse_split_plan_json(raw: &str) -> Option<Vec<CommandStep>> {
        let trimmed = raw.trim();
        let json_slice = if trimmed.starts_with("```") {
            trimmed
                .trim_start_matches("```json")
                .trim_start_matches("```")
                .trim_end_matches("```")
                .trim()
        } else {
            trimmed
        };
        let parsed: SplitResponse = serde_json::from_str(json_slice).ok()?;
        if !parsed.can_split {
            return None;
        }
        let steps: Vec<CommandStep> = parsed
            .steps
            .into_iter()
            .take(5)
            .map(|step| match step {
                SplitStepInput::Text(instruction) => CommandStep {
                    instruction,
                    strategy: CommandStepStrategy::Planner,
                },
                SplitStepInput::Detailed {
                    instruction,
                    strategy,
                } => CommandStep {
                    instruction,
                    strategy,
                },
            })
            .map(|step| CommandStep {
                instruction: step.instruction.trim().to_string(),
                strategy: step.strategy,
            })
            .filter(|step| !step.instruction.is_empty())
            .collect();
        if steps.len() >= 2 {
            Some(steps)
        } else {
            None
        }
    }

    pub async fn split(&self, instruction: &str) -> Option<Vec<String>> {
        self.split_plan(instruction)
            .await
            .map(|steps| steps.into_iter().map(|step| step.instruction).collect())
    }

    pub async fn split_plan(&self, instruction: &str) -> Option<Vec<CommandStep>> {
        let _timing = TimingSpan::start(
            None,
            "llm.command_splitting",
            serde_json::json!({"provider": "openai-compatible", "model": self.model}),
        );
        log_llm_request("command-splitting", &self.model, instruction);
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Decompose a multi-step macOS task into 2-5 ordered, atomic steps. For each step choose strategy: function for an existing direct action (open app/URL, supported shortcut/scroll, focused typing, or exact-label AX action); planner for an ordinary UI action that needs AX/text planning; visual only when locating the target needs screenshot/spatial/icon reasoning. Preserve order and user intent. Do not invent coordinates, element IDs, or URLs. A navigation step must come before interacting with its destination. If the task is already one atomic step or cannot be safely decomposed, return {\"can_split\": false, \"steps\": []}. Output ONLY JSON: {\"can_split\":true,\"steps\":[{\"instruction\":\"...\",\"strategy\":\"function|planner|visual\"},...]}"
                },
                {
                    "role": "user",
                    "content": instruction
                }
            ],
            "temperature": 0.0,
            "max_tokens": 192,
            "chat_template_kwargs": { "enable_thinking": false },
            "response_format": { "type": "json_object" }
        });
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let start = Instant::now();
        let resp = match req.send().await {
            Ok(resp) => resp,
            Err(error) => {
                log_llm_error("command-splitting", &self.model, error);
                return None;
            }
        };
        if !resp.status().is_success() {
            log_llm_error(
                "command-splitting",
                &self.model,
                format!("HTTP {}", resp.status()),
            );
            return None;
        }
        let val: serde_json::Value = match resp.json().await {
            Ok(val) => val,
            Err(error) => {
                log_llm_error("command-splitting", &self.model, error);
                return None;
            }
        };
        let content = val
            .get("choices")?
            .get(0)?
            .get("message")?
            .get("content")?
            .as_str()?;
        log_llm_response(
            "command-splitting",
            &self.model,
            content,
            start.elapsed().as_millis() as u64,
        );
        Self::parse_split_plan_json(content)
    }
}
