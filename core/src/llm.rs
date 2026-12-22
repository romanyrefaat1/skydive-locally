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
pub struct VlmToolCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct VlmActionResponse {
    pub raw_text: String,
    pub tool_calls: Vec<VlmToolCall>,
    pub inference_ms: u64,
    pub prompt_tokens: Option<u64>,
    pub cached_prompt_tokens: Option<u64>,
    pub finish_reason: Option<String>,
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
    let trimmed = if input.starts_with("system:") {
        if let Some(idx) = input.find("\nuser:") {
            &input[idx + 1..]
        } else {
            input
        }
    } else {
        input
    };
    println!("\n[LLM][{task}] model={model} thinking=off\n[LLM][{task}] input:\n{trimmed}");
}

fn log_llm_response(task: &str, model: &str, output: &str, elapsed_ms: u64) {
    println!("[LLM][{task}] response ({elapsed_ms} ms):\n{output}");
    println!("[LLM][{task}] finished model={model}");
}

fn log_llm_error(task: &str, model: &str, error: impl std::fmt::Display) {
    eprintln!("[LLM][{task}] failed model={model}: {error}");
}

/// Qwen3's tokenizer recognizes /no_think as a prompt-level mode switch.
/// Keep it at the very beginning of the first/system prompt for this exact model.
fn prefix_qwen3_no_think(model: &str, prompt: &str) -> String {
    let normalized = model.to_ascii_lowercase().replace('_', "-");
    if normalized.contains("qwen3-1.7b-mlx-4bit") && !prompt.trim_start().starts_with("/no_think") {
        format!("/no_think\n{prompt}")
    } else {
        prompt.to_string()
    }
}

/// Provider-agnostic local inference interface (Ollama, oMLX, or mock).
pub trait LlmClient: Send + Sync {
    fn model_name(&self) -> &str;
    fn complete(&self, req: LlmRequest) -> BoxFuture<'_, Result<LlmResponse, LlmError>>;
    fn complete_streaming(
        &self,
        req: LlmRequest,
        action_tx: tokio::sync::mpsc::UnboundedSender<crate::schema::Action>,
    ) -> BoxFuture<'_, Result<LlmResponse, LlmError>> {
        Box::pin(async move {
            let resp = self.complete(req).await?;
            let mut extractor = StreamingActionExtractor::new();
            for action in extractor.push(&resp.raw_text) {
                let _ = action_tx.send(action);
            }
            Ok(resp)
        })
    }
}

/// Incrementally extracts completed JSON objects from `"actions":[{...}, ...]`
/// as SSE tokens arrive so the runner can execute action[0] while action[1] is still decoding.
pub struct StreamingActionExtractor {
    buf: String,
    in_actions_array: bool,
    finished_array: bool,
    scan_pos: usize,
    in_string: bool,
    escaped: bool,
    depth: usize,
    obj_start: Option<usize>,
}

impl StreamingActionExtractor {
    pub fn new() -> Self {
        Self {
            buf: String::new(),
            in_actions_array: false,
            finished_array: false,
            scan_pos: 0,
            in_string: false,
            escaped: false,
            depth: 0,
            obj_start: None,
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<crate::schema::Action> {
        let mut out = Vec::new();
        if self.finished_array || delta.is_empty() {
            return out;
        }
        self.buf.push_str(delta);

        let trimmed_start = self.buf.trim_start();
        if !self.in_actions_array
            && !trimmed_start.starts_with('{')
            && !trimmed_start.starts_with("```")
        {
            let trimmed_lower = trimmed_start.to_lowercase();
            // Do not stream-execute multi-line escalate/writing_llm blocks line-by-line; wait for completion.
            if trimmed_lower.starts_with("escalate")
                || trimmed_lower.starts_with("writing_llm")
                || trimmed_lower.starts_with("delegate")
            {
                return out;
            }
            while let Some(nl_rel) = self.buf[self.scan_pos..].find('\n') {
                let abs_nl = self.scan_pos + nl_rel;
                let line = self.buf[self.scan_pos..abs_nl].trim();
                self.scan_pos = abs_nl + 1;
                if line.is_empty() {
                    continue;
                }
                let line_lower = line.to_lowercase();
                if line_lower.starts_with("escalate")
                    || line_lower.starts_with("writing_llm")
                    || line_lower.starts_with("delegate")
                {
                    self.finished_array = true;
                    break;
                }
                if line_lower.starts_with("search ") || line_lower.starts_with("verify_search ") {
                    // Search turns are read-only. Do not stream-execute any later action
                    // line from the same response, even if the model mixes formats.
                    self.finished_array = true;
                    break;
                }
                if line.eq_ignore_ascii_case("done") || line_lower.starts_with("done ") {
                    self.finished_array = true;
                    break;
                }
                if let Some(plan) = crate::planner::parse_line_dsl_plan(line) {
                    out.extend(plan.actions);
                }
            }
            return out;
        }

        if !self.in_actions_array {
            if let Some(search_idx) = self.buf.find("\"searches\"") {
                if let Some(actions_idx) = self.buf.find("\"actions\"") {
                    if search_idx < actions_idx {
                        self.finished_array = true;
                        return out;
                    }
                }
            }
            if let Some(key_idx) = self.buf.find("\"actions\"") {
                let rest = &self.buf[key_idx + 9..];
                if let Some(colon_rel) = rest.find(':') {
                    let after_colon = &rest[colon_rel + 1..];
                    for (rel_idx, ch) in after_colon.char_indices() {
                        if ch.is_whitespace() {
                            continue;
                        }
                        if ch == '[' {
                            self.in_actions_array = true;
                            self.scan_pos = key_idx + 9 + colon_rel + 1 + rel_idx + 1;
                        }
                        break;
                    }
                }
            }
            if !self.in_actions_array {
                return out;
            }
        }

        let mut next_pos = self.scan_pos;
        let tail = &self.buf[self.scan_pos..];
        for (rel_idx, ch) in tail.char_indices() {
            let abs_idx = self.scan_pos + rel_idx;
            next_pos = abs_idx + ch.len_utf8();
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if ch == '\\' {
                    self.escaped = true;
                } else if ch == '"' {
                    self.in_string = false;
                }
                continue;
            }
            match ch {
                '"' => self.in_string = true,
                '{' => {
                    if self.depth == 0 {
                        self.obj_start = Some(abs_idx);
                    }
                    self.depth += 1;
                }
                '}' => {
                    if self.depth > 0 {
                        self.depth -= 1;
                        if self.depth == 0 {
                            if let Some(start) = self.obj_start.take() {
                                let slice = &self.buf[start..=abs_idx];
                                if let Ok(action) =
                                    serde_json::from_str::<crate::schema::Action>(slice)
                                {
                                    out.push(action);
                                }
                            }
                        }
                    }
                }
                ']' if self.depth == 0 => {
                    self.finished_array = true;
                    break;
                }
                _ => {}
            }
        }
        self.scan_pos = next_pos;
        out
    }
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
            let system_prompt = prefix_qwen3_no_think(&self.model, &req.system_prompt);
            let debug_input = format_llm_input(&system_prompt, &req.messages);
            log_llm_request("planner", &self.model, &debug_input);
            let mut messages = Vec::with_capacity(req.messages.len() + 1);
            messages.push(serde_json::json!({
                "role": "system",
                "content": system_prompt,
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

fn chat_completions_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if base.ends_with("/openai") || base.ends_with("/v1") || base.ends_with("/v1beta") {
        format!("{base}/chat/completions")
    } else {
        format!("{base}/v1/chat/completions")
    }
}

fn is_local_omlx_url(base_url: &str) -> bool {
    base_url.contains("127.0.0.1") || base_url.contains("localhost")
}

fn resolve_non_empty_env(names: &[&str]) -> Option<String> {
    for name in names {
        if let Ok(value) = std::env::var(name) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn resolve_endpoint_api_key(base_url: &str, primary_envs: &[&str]) -> Option<String> {
    // Role-specific keys always win (e.g. PLANNER_API_KEY / VLM_API_KEY).
    if let Some(key) = resolve_non_empty_env(primary_envs) {
        return Some(key);
    }

    // Preserve Google's native key convention for Gemini's OpenAI-compatible endpoint.
    if base_url.contains("generativelanguage.googleapis.com") {
        if let Some(key) = resolve_non_empty_env(&["GEMINI_API_KEY", "GOOGLE_API_KEY"]) {
            return Some(key);
        }
    }

    // Keep existing local oMLX credentials/settings ahead of the generic fallback.
    if is_local_omlx_url(base_url) {
        if let Some(key) = resolve_omlx_api_key() {
            return Some(key);
        }
    }

    // GEMINI_API_KEY can also be used as a generic Bearer token for any
    // OpenAI-compatible endpoint (hosted or local), not just Google's hostname.
    resolve_non_empty_env(&["GEMINI_API_KEY"])
}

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
    api_key: Option<String>,
    http: reqwest::Client,
}

impl OpenAiCompatClient {
    pub fn new(base_url: impl Into<String>, model: impl Into<String>) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(5))
            .timeout(std::time::Duration::from_secs(45))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let base_url = base_url.into().trim_end_matches('/').to_string();
        let api_key = resolve_endpoint_api_key(&base_url, &[]);
        Self {
            base_url,
            model: model.into(),
            api_key,
            http,
        }
    }

    pub fn planner_from_env(fallback_base_url: &str, model: impl Into<String>) -> Self {
        let base_url = resolve_non_empty_env(&["PLANNER_URL", "OMLX_BASE_URL", "OMLX_URL"])
            .unwrap_or_else(|| fallback_base_url.to_string())
            .trim_end_matches('/')
            .to_string();
        let api_key = resolve_endpoint_api_key(&base_url, &["PLANNER_API_KEY"]);
        let mut client = Self::new(base_url, model);
        client.api_key = api_key;
        client
    }
}

impl LlmClient for OpenAiCompatClient {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn complete(&self, req: LlmRequest) -> BoxFuture<'_, Result<LlmResponse, LlmError>> {
        self.complete_inner(req, None)
    }

    fn complete_streaming(
        &self,
        req: LlmRequest,
        action_tx: tokio::sync::mpsc::UnboundedSender<crate::schema::Action>,
    ) -> BoxFuture<'_, Result<LlmResponse, LlmError>> {
        self.complete_inner(req, Some(action_tx))
    }
}

impl OpenAiCompatClient {
    fn complete_inner(
        &self,
        req: LlmRequest,
        action_tx: Option<tokio::sync::mpsc::UnboundedSender<crate::schema::Action>>,
    ) -> BoxFuture<'_, Result<LlmResponse, LlmError>> {
        Box::pin(async move {
            let _timing = TimingSpan::start(
                None,
                "llm.planner",
                serde_json::json!({"provider": "openai-compatible", "model": self.model}),
            );
            let system_prompt = prefix_qwen3_no_think(&self.model, &req.system_prompt);
            let debug_input = format_llm_input(&system_prompt, &req.messages);
            log_llm_request("planner", &self.model, &debug_input);
            let mut messages = Vec::with_capacity(req.messages.len() + 1);
            messages.push(serde_json::json!({
                "role": "system",
                "content": system_prompt,
            }));
            for m in req.messages {
                messages.push(serde_json::json!({
                    "role": m.role,
                    "content": m.content,
                }));
            }

            let user_raw = messages
                .iter()
                .rev()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                .and_then(|m| m.get("content").and_then(|c| c.as_str()))
                .unwrap_or("");
            let instr_slice = if let (Some(s), Some(e)) = (
                user_raw.find("<USER_INSTRUCTION>"),
                user_raw.find("</USER_INSTRUCTION>"),
            ) {
                &user_raw[s..e]
            } else {
                user_raw
            };
            let instr_lower = instr_slice.to_lowercase();
            let is_writing_assist = req
                .system_prompt
                .contains("You are a concise writing assistant.");
            let has_writing_result = user_raw.contains("<WRITING_LLM_RESULT>");
            let is_write_task = [
                "write ", "type ", "draft ", "compose ", "reply", "essay", "story", "email",
                "message", "note", "post ", "text ", "fill ", "summar", "rewrite", "report",
                "document",
            ]
            .iter()
            .any(|kw| instr_lower.contains(kw));
            let max_tokens = if is_writing_assist || has_writing_result || is_write_task {
                1024
            } else {
                256
            };

            let mut body = serde_json::json!({
                "model": self.model,
                "messages": messages,
                "temperature": req.temperature,
                "max_tokens": max_tokens,
                "stream": true
            });
            if is_local_omlx_url(&self.base_url) {
                body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": false });
            }

            let url = chat_completions_url(&self.base_url);
            let start = Instant::now();
            let mut req_builder = self.http.post(&url).json(&body);
            if let Some(key) = self.api_key.as_deref() {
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
            let mut raw_reasoning = String::new();
            let mut finish_reason: Option<String> = None;
            let mut raw_sse_log: Vec<String> = Vec::new();
            let mut extractor = action_tx.as_ref().map(|_| StreamingActionExtractor::new());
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
                    if raw_sse_log.len() < 40 {
                        raw_sse_log.push(trimmed.to_string());
                    }
                    let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
                        continue;
                    };
                    if data == "[DONE]" {
                        done = true;
                        break;
                    }
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
                        if let Some(reason) = val
                            .get("choices")
                            .and_then(|choices| choices.get(0))
                            .and_then(|choice| choice.get("finish_reason"))
                            .and_then(serde_json::Value::as_str)
                        {
                            finish_reason = Some(reason.to_string());
                        }
                        if let Some(err) = val.get("error") {
                            let msg = err.to_string();
                            log_llm_error("planner", &self.model, &msg);
                            return Err(LlmError::Provider(msg));
                        }
                        if let Some(r_delta) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("delta"))
                            .and_then(|d| d.get("reasoning_content").or_else(|| d.get("reasoning")))
                            .and_then(|c| c.as_str())
                        {
                            raw_reasoning.push_str(r_delta);
                        }
                        if let Some(delta) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("delta"))
                            .and_then(|d| d.get("content"))
                            .and_then(|c| c.as_str())
                        {
                            raw_text.push_str(delta);
                            if let (Some(ext), Some(tx)) = (extractor.as_mut(), action_tx.as_ref())
                            {
                                for action in ext.push(delta) {
                                    let _ = tx.send(action);
                                }
                            }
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
                                if let (Some(ext), Some(tx)) =
                                    (extractor.as_mut(), action_tx.as_ref())
                                {
                                    for action in ext.push(delta) {
                                        let _ = tx.send(action);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let inference_ms = start.elapsed().as_millis() as u64;
            if raw_text.is_empty() {
                eprintln!(
                    "[LLM][planner] Empty assistant content after {}ms (model={}); finish_reason={:?}; reasoning_chars={}; raw SSE chunks ({}):\n{}",
                    inference_ms,
                    self.model,
                    finish_reason,
                    raw_reasoning.chars().count(),
                    raw_sse_log.len(),
                    raw_sse_log.join("\n")
                );
                let message = if finish_reason.as_deref() == Some("length") {
                    format!("Model exhausted its output budget (max_tokens={max_tokens}) before producing assistant content")
                } else {
                    format!(
                        "Model returned no assistant content (finish_reason={:?})",
                        finish_reason
                    )
                };
                return Err(LlmError::Provider(message));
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
        let system_prompt = prefix_qwen3_no_think(
            &self.model,
            "Fix voice speech-to-text homophones in macOS commands (e.g. 'right'->'write', 'and notion'->'in Notion'). Output ONLY the corrected command, nothing else.",
        );
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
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
            "system: {system_prompt}\nuser: Active app: {active_app}{context_labels}\nTranscript: {transcript}"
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
        let fixed_lower = fixed.to_lowercase();
        let echoed_prompt = fixed.contains('\n')
            || fixed_lower.contains("active app:")
            || fixed_lower.contains("visible ui labels:")
            || fixed_lower.contains("transcript:")
            || (!active_app.trim().is_empty()
                && fixed_lower.starts_with(&format!("{}:", active_app.trim().to_lowercase())));
        let app_prefix = format!("{} -", active_app.to_lowercase());
        if !transcript.contains(" - ") && fixed.to_lowercase().starts_with(&app_prefix) {
            log_llm_error(
                "asr-correction",
                &self.model,
                "rejected active-app prefix hallucination",
            );
            return None;
        }
        if fixed.is_empty() || echoed_prompt || fixed.len() > transcript.len() * 3 + 32 {
            log_llm_error(
                "asr-correction",
                &self.model,
                if echoed_prompt {
                    "echoed prompt context"
                } else {
                    "empty or implausibly long response"
                },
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
    api_key: Option<String>,
    http: reqwest::Client,
}

impl VlmClient {
    pub fn model_name(&self) -> &str {
        &self.model
    }

    /// Local loopback endpoints default to oMLX grammar mode. VLM_PROVIDER
    /// can explicitly select omlx or hosted/tools when endpoint inference is wrong.
    pub fn uses_omlx_grammar(&self) -> bool {
        match std::env::var("VLM_PROVIDER")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "omlx" => true,
            "hosted" | "tools" => false,
            _ => is_local_omlx_url(&self.base_url),
        }
    }

    pub fn from_env() -> Option<Self> {
        let model = std::env::var("VLM_MODEL")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())?;
        let base_url = resolve_non_empty_env(&["VLM_URL", "PLANNER_URL", "OMLX_URL"])
            .unwrap_or_else(|| "http://127.0.0.1:8000".into())
            .trim_end_matches('/')
            .to_string();
        let api_key = resolve_endpoint_api_key(&base_url, &["VLM_API_KEY", "PLANNER_API_KEY"]);
        let http = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(5))
            .timeout(std::time::Duration::from_secs(45))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Some(Self {
            base_url,
            model,
            api_key,
            http,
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
                api_key: resolve_endpoint_api_key(base, &[]),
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
                } else if l.contains("qwen3.5")
                    || l.contains("qwen3-vl")
                    || l.contains("qwen2.5-vl")
                {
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
            api_key: resolve_endpoint_api_key(base, &[]),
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
        let system_prompt = prefix_qwen3_no_think(&self.model, &system_prompt);
        let mut body = serde_json::json!({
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
            "response_format": { "type": "json_object" }
        });
        if is_local_omlx_url(&self.base_url) {
            body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": false });
        }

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
            .post(chat_completions_url(&self.base_url))
            .json(&body);
        if let Some(key) = self.api_key.as_deref() {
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

    /// Configurable output token budget for UI-TARS / VLM turns (`VLM_MAX_TOKENS`, default 1536).
    fn vlm_max_tokens() -> u32 {
        std::env::var("VLM_MAX_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map(|n| n.clamp(128, 8192))
            .unwrap_or(1536)
    }

    /// Performs one compact UI-TARS action call with a stable system prefix.
    pub async fn complete_ui_tars_action(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        image_base64: Option<&str>,
        constraints: &crate::ui_tars::UiTarsActionConstraints,
    ) -> Result<VlmActionResponse, LlmError> {
        self.complete_ui_tars_action_streaming(
            system_prompt,
            user_prompt,
            image_base64,
            constraints,
            None,
        )
        .await
    }

    /// Performs one compact UI-TARS action call, optionally streaming each completed
    /// script line over `line_tx` as soon as a newline arrives from SSE.
    pub async fn complete_ui_tars_action_streaming(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        image_base64: Option<&str>,
        constraints: &crate::ui_tars::UiTarsActionConstraints,
        line_tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    ) -> Result<VlmActionResponse, LlmError> {
        let _timing = TimingSpan::start(
            None,
            "llm.ui_tars_action",
            serde_json::json!({"provider": "openai-compatible", "model": self.model}),
        );
        let system_prompt = prefix_qwen3_no_think(&self.model, &system_prompt);
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                {
                    "role": "user",
                    "content": match image_base64 {
                        Some(img) => serde_json::json!([
                            { "type": "text", "text": user_prompt },
                            {
                                "type": "image_url",
                                "image_url": { "url": format!("data:image/jpeg;base64,{img}") }
                            }
                        ]),
                        None => serde_json::json!(user_prompt),
                    }
                }
            ],
            "temperature": 0.0,
            "max_tokens": Self::vlm_max_tokens(),
            "stream": self.uses_omlx_grammar()
                && std::env::var("VLM_STREAM").map(|v| v != "0").unwrap_or(true)
        });
        let grammar_enabled = self.uses_omlx_grammar()
            && std::env::var("VLM_GRAMMAR")
                .map(|v| v != "0")
                .unwrap_or(true);
        if self.uses_omlx_grammar() {
            if grammar_enabled {
                body["structured_outputs"] = serde_json::json!({
                    "grammar": crate::ui_tars::build_action_grammar(constraints)
                });
            }
            println!("[VLM][grammar] enabled={grammar_enabled}");
        } else {
            body["tools"] = crate::ui_tars::build_action_tools(constraints);
            body["tool_choice"] = serde_json::json!("required");
        }
        if self.uses_omlx_grammar() {
            body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": false });
            if body["stream"] == serde_json::json!(true) {
                body["stream_options"] = serde_json::json!({ "include_usage": true });
            }
        }

        log_llm_request(
            "ui-tars",
            &self.model,
            &format!(
                "system:\n{system_prompt}\nuser:\n{user_prompt}\n{}",
                match image_base64 {
                    Some(img) => format!(
                        "[annotated screenshot attached; {} bytes of base64 image omitted]",
                        img.len()
                    ),
                    None => "[no screenshot attached; lazy AX-only turn]".to_string(),
                }
            ),
        );
        let start = Instant::now();
        let mut req = self
            .http
            .post(chat_completions_url(&self.base_url))
            .json(&body);
        if let Some(key) = self.api_key.as_deref() {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.map_err(|error| {
            log_llm_error("ui-tars", &self.model, &error);
            LlmError::Http(error)
        })?;
        let status = resp.status();
        if !status.is_success() {
            let err_text = resp.text().await.unwrap_or_default();
            let inference_ms = start.elapsed().as_millis() as u64;
            let _ = inference_ms;
            log_llm_error("ui-tars", &self.model, format!("HTTP {status}: {err_text}"));
            return Err(LlmError::Provider(format!("HTTP {status}: {err_text}")));
        }
        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.contains("text/event-stream"));
        if is_sse {
            let mut resp = resp;
            let mut raw_text = String::new();
            let mut pending_line = String::new();
            let mut line_buf: Vec<u8> = Vec::new();
            let mut finish_reason = "unknown".to_string();
            let mut prompt_tokens: Option<u64> = None;
            let mut cached_prompt_tokens_val: Option<u64> = None;
            let mut first_line_ms: Option<u64> = None;
            let mut lines_emitted: usize = 0;
            let mut done = false;

            while !done {
                let Some(chunk) = resp.chunk().await.map_err(|error| {
                    log_llm_error("ui-tars", &self.model, &error);
                    LlmError::Http(error)
                })? else {
                    break;
                };
                line_buf.extend_from_slice(&chunk);
                while let Some(pos) = line_buf.iter().position(|&b| b == b'\n') {
                    let bytes: Vec<u8> = line_buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&bytes);
                    let trimmed = line.trim();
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
                            log_llm_error("ui-tars", &self.model, &msg);
                            return Err(LlmError::Provider(msg));
                        }
                        if let Some(reason) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("finish_reason"))
                            .and_then(serde_json::Value::as_str)
                        {
                            finish_reason = reason.to_string();
                        }
                        if let Some(delta) = val
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("delta"))
                            .and_then(|d| d.get("content"))
                            .and_then(serde_json::Value::as_str)
                        {
                            raw_text.push_str(delta);
                            pending_line.push_str(delta);
                            while let Some(nl) = pending_line.find('\n') {
                                let completed = pending_line[..nl].trim().to_string();
                                pending_line.drain(..=nl);
                                if !completed.is_empty() {
                                    if first_line_ms.is_none() {
                                        first_line_ms = Some(start.elapsed().as_millis() as u64);
                                    }
                                    lines_emitted += 1;
                                    if let Some(tx) = &line_tx {
                                        let _ = tx.send(completed);
                                    }
                                }
                            }
                        }
                        if let Some(usage) = val.get("usage") {
                            if let Some(pt) = usage.get("prompt_tokens").and_then(serde_json::Value::as_u64) {
                                prompt_tokens = Some(pt);
                            }
                            if let Some(ct) = cached_prompt_tokens(usage) {
                                cached_prompt_tokens_val = Some(ct);
                            }
                        }
                    }
                }
            }
            let tail = pending_line.trim().to_string();
            if !tail.is_empty() {
                if first_line_ms.is_none() {
                    first_line_ms = Some(start.elapsed().as_millis() as u64);
                }
                lines_emitted += 1;
                if let Some(tx) = &line_tx {
                    let _ = tx.send(tail);
                }
            }
            let raw_text = raw_text.trim().to_string();
            if raw_text.is_empty() {
                return Err(LlmError::InvalidJson(
                    "VLM SSE stream contained no assistant text".into(),
                ));
            }
            let inference_ms = start.elapsed().as_millis() as u64;
            println!(
                "[VLM][stream] first_line_ms={} total_ms={inference_ms} lines={lines_emitted}",
                first_line_ms.unwrap_or(inference_ms)
            );
            println!("[VLM][grammar] finish_reason={finish_reason}");
            log_llm_response("ui-tars", &self.model, &raw_text, inference_ms);
            match (prompt_tokens, cached_prompt_tokens_val) {
                (Some(total), Some(cached)) => println!(
                    "[VLM][prompt-cache] server reports {cached}/{total} prompt tokens reused"
                ),
                _ => println!(
                    "[VLM][prompt-cache] server did not report cached prompt-token usage; reuse is unverified"
                ),
            }
            return Ok(VlmActionResponse {
                raw_text,
                tool_calls: Vec::new(),
                inference_ms,
                prompt_tokens,
                cached_prompt_tokens: cached_prompt_tokens_val,
                finish_reason: Some(finish_reason),
            });
        }
        let val: serde_json::Value = resp.json().await?;
        let inference_ms = start.elapsed().as_millis() as u64;
        let choice = val
            .get("choices")
            .and_then(|choices| choices.get(0))
            .ok_or_else(|| LlmError::InvalidJson("Missing choices[0] in VLM response".into()))?;
        let finish_reason = choice
            .get("finish_reason")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("unknown");
        println!("[VLM][grammar] finish_reason={finish_reason}");
        let message = choice.get("message").ok_or_else(|| {
            LlmError::InvalidJson("Missing choices[0].message in VLM response".into())
        })?;
        let raw_text = message
            .get("content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        let tool_calls = message
            .get("tool_calls")
            .and_then(serde_json::Value::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| {
                        let function = call.get("function").ok_or_else(|| {
                            LlmError::InvalidJson("Tool call is missing function metadata".into())
                        })?;
                        let name = function
                            .get("name")
                            .and_then(serde_json::Value::as_str)
                            .ok_or_else(|| {
                                LlmError::InvalidJson("Tool call is missing function name".into())
                            })?
                            .to_string();
                        let args = function.get("arguments").ok_or_else(|| {
                            LlmError::InvalidJson(format!("Tool call {name} is missing arguments"))
                        })?;
                        let arguments = match args {
                            serde_json::Value::String(value) => value.clone(),
                            value => serde_json::to_string(value).map_err(|error| {
                                LlmError::InvalidJson(format!(
                                    "Could not serialize tool arguments: {error}"
                                ))
                            })?,
                        };
                        Ok(VlmToolCall { name, arguments })
                    })
                    .collect::<Result<Vec<_>, LlmError>>()
            })
            .transpose()?
            .unwrap_or_default();
        if raw_text.is_empty() && tool_calls.is_empty() {
            return Err(LlmError::InvalidJson(
                "VLM response contained neither assistant text nor function tool calls".into(),
            ));
        }
        let usage = val.get("usage");
        let prompt_tokens = usage
            .and_then(|value| value.get("prompt_tokens"))
            .and_then(serde_json::Value::as_u64);
        let cached_prompt_tokens = usage.and_then(cached_prompt_tokens);
        if tool_calls.is_empty() {
            log_llm_response("ui-tars", &self.model, &raw_text, inference_ms);
        } else {
            let calls = tool_calls
                .iter()
                .map(|call| format!("{}({})", call.name, call.arguments))
                .collect::<Vec<_>>()
                .join("; ");
            log_llm_response("ui-tars-tools", &self.model, &calls, inference_ms);
        }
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
            tool_calls,
            inference_ms,
            prompt_tokens,
            cached_prompt_tokens,
            finish_reason: Some(finish_reason.to_string()),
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
        let system_prompt = prefix_qwen3_no_think(
            &self.model,
            "You are a macOS GUI grounding model. Locate the requested UI element or region in the screenshot and reply ONLY with its center coordinates as [x, y] in 0..1000 normalized coordinates.",
        );
        let user_prompt = format!("Locate: {target_description}");
        let system_prompt = prefix_qwen3_no_think(&self.model, &system_prompt);
        let mut body = serde_json::json!({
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
            "max_tokens": 512
        });
        if is_local_omlx_url(&self.base_url) {
            body["chat_template_kwargs"] = serde_json::json!({ "enable_thinking": false });
        }

        log_llm_request(
            "visual-grounding-point",
            &self.model,
            &format!(
                "target={target_description:?} [image {} bytes]",
                image_base64.len()
            ),
        );
        let start = Instant::now();
        let mut req = self
            .http
            .post(chat_completions_url(&self.base_url))
            .json(&body);
        if let Some(key) = self.api_key.as_deref() {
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
        log_llm_response(
            "visual-grounding-point",
            &self.model,
            &raw_text,
            inference_ms,
        );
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
        #[serde(default)]
        strategy: Option<CommandStepStrategy>,
    },
}

/// Classifies an already-separated step using its complete meaning rather than
/// only its first verb. Spatial/canvas intent takes priority over verbs such as
/// "create", "edit", or "make".
fn classify_step_strategy(instruction: &str) -> CommandStepStrategy {
    let lower = instruction.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .collect();

    let contains_any = |terms: &[&str]| {
        words
            .iter()
            .any(|word| terms.iter().any(|term| word == term))
    };

    let spatial_intent = contains_any(&[
        "draw",
        "drawing",
        "drag",
        "resize",
        "reposition",
        "sketch",
        "canvas",
        "whiteboard",
        "diagram",
        "flowchart",
        "shape",
        "shapes",
        "connector",
        "connectors",
        "chart",
        "graph",
        "mindmap",
    ]);
    if spatial_intent {
        return CommandStepStrategy::Visual;
    }

    let first = words.first().copied().unwrap_or("");
    if matches!(
        first,
        "open" | "launch" | "visit" | "navigate" | "switch" | "scroll" | "minimize" | "maximize"
    ) {
        CommandStepStrategy::Function
    } else {
        CommandStepStrategy::Planner
    }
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
                SplitStepInput::Text(instruction) => {
                    let strategy = classify_step_strategy(&instruction);
                    CommandStep {
                        instruction,
                        strategy,
                    }
                }
                SplitStepInput::Detailed {
                    instruction,
                    strategy,
                } => {
                    let strategy = strategy.unwrap_or_else(|| classify_step_strategy(&instruction));
                    CommandStep {
                        instruction,
                        strategy,
                    }
                }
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

    pub fn deterministic_split_clauses(instruction: &str) -> Option<Vec<CommandStep>> {
        let lower = instruction.to_lowercase();
        if lower.contains('"') || lower.contains('\'') {
            return None;
        }
        let normalized = instruction
            .replace(" and then ", " | ")
            .replace(" then ", " | ")
            .replace(" and ", " | ");
        let parts: Vec<&str> = normalized
            .split(" | ")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() < 2 || parts.len() > 5 {
            return None;
        }
        let action_verbs = [
            "open",
            "launch",
            "go",
            "visit",
            "click",
            "press",
            "tap",
            "create",
            "type",
            "write",
            "enter",
            "scroll",
            "select",
            "search",
            "close",
            "minimize",
            "maximize",
            "draw",
            "drag",
            "fill",
            "complete",
            "submit",
            "sign",
            "log",
            "login",
            "authenticate",
            "summarize",
            "rewrite",
            "edit",
            "delete",
            "remove",
            "clear",
            "reply",
            "check",
            "find",
        ];
        let all_clauses_start_with_verb = parts.iter().all(|part| {
            part.split_whitespace()
                .next()
                .map(|w| action_verbs.contains(&w.to_lowercase().as_str()))
                .unwrap_or(false)
        });
        if !all_clauses_start_with_verb {
            return None;
        }
        let mut parts: Vec<String> = parts.into_iter().map(str::to_string).collect();
        // If clause 0 is a bare nav verb ("open", "visit", "go to") and a later clause ends with a URL,
        // move that shared URL onto clause 0 so Step 1 opens it directly.
        let bare_nav = matches!(
            parts[0].to_lowercase().as_str(),
            "open" | "launch" | "visit" | "go" | "go to"
        );
        if bare_nav {
            for idx in 1..parts.len() {
                if let Some((head, url)) = parts[idx].rsplit_once(' ') {
                    if url.starts_with("http://") || url.starts_with("https://") {
                        let url_owned = url.to_string();
                        let head_owned = head.trim().to_string();
                        parts[0] = format!("{} {}", parts[0], url_owned);
                        parts[idx] = head_owned;
                        break;
                    }
                }
            }
        }
        let steps = parts
            .into_iter()
            .map(|part| {
                let strategy = classify_step_strategy(&part);
                CommandStep {
                    instruction: part,
                    strategy,
                }
            })
            .collect();
        Some(steps)
    }

    pub fn parse_split_plan_lines(raw: &str) -> Option<Vec<CommandStep>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("SINGLE") {
            return None;
        }
        if trimmed.starts_with('{') || trimmed.starts_with("```") {
            return Self::parse_split_plan_json(trimmed);
        }
        let mut steps = Vec::new();
        for line in trimmed.lines() {
            let mut s = line.trim();
            if s.is_empty() {
                continue;
            }
            // Strip optional list prefixes like "1. ", "1) ", "- ", "* "
            if let Some(rest) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
                s = rest.trim();
            } else if s.len() >= 3
                && s.as_bytes()[0].is_ascii_digit()
                && (s.as_bytes()[1] == b'.' || s.as_bytes()[1] == b')')
            {
                s = s[2..].trim();
            }
            s = s.trim_matches('`').trim();
            if s.is_empty() || s.eq_ignore_ascii_case("SINGLE") {
                continue;
            }
            let lower = s.to_lowercase();
            if lower.contains("you are a helpful assistant")
                || lower.contains("only respond with")
                || lower == "open macos"
                || lower == "open os"
            {
                return None;
            }
            let first = lower.split_whitespace().next().unwrap_or("").to_string();
            if first == "delegate" {
                let goal = s["delegate".len()..].trim();
                if !goal.is_empty() {
                    steps.push(CommandStep {
                        instruction: goal.to_string(),
                        strategy: CommandStepStrategy::Planner,
                    });
                }
                break;
            }
            if first == "visual" {
                let goal = s["visual".len()..].trim();
                if !goal.is_empty() {
                    steps.push(CommandStep {
                        instruction: goal.to_string(),
                        strategy: CommandStepStrategy::Visual,
                    });
                }
                break;
            }
            let strategy = classify_step_strategy(s);
            steps.push(CommandStep {
                instruction: s.to_string(),
                strategy,
            });
            if steps.len() >= 5 {
                break;
            }
        }
        if steps.len() >= 2 {
            Some(steps)
        } else {
            None
        }
    }

    pub async fn split_plan(&self, instruction: &str) -> Option<Vec<CommandStep>> {
        let current = instruction
            .rsplit("<CURRENT_REQUEST>")
            .next()
            .unwrap_or(instruction)
            .split("</CURRENT_REQUEST>")
            .next()
            .unwrap_or(instruction)
            .trim();
        let current_lower = current.to_lowercase();
        if current_lower.ends_with('?')
            || current_lower.starts_with("what ")
            || current_lower.starts_with("why ")
            || current_lower.starts_with("how ")
            || current_lower.starts_with("if you ")
            || current_lower.starts_with("don't tell ")
            || current_lower.starts_with("dont tell ")
        {
            return None;
        }
        if let Some(steps) = Self::deterministic_split_clauses(instruction) {
            println!(
                "[Splitter] Deterministic clause split into {} steps",
                steps.len()
            );
            return Some(steps);
        }
        let _timing = TimingSpan::start(
            None,
            "llm.command_splitting",
            serde_json::json!({"provider": "openai-compatible", "model": self.model}),
        );
        let system_prompt = prefix_qwen3_no_think(
            &self.model,
            "Split a multi-step macOS command into short steps, one per line (NO JSON, NO numbering, NO explanation).\nUse direct forms only for simple deterministic steps:\nopen <app or website>\nclick <button or element>\ntype <exact text>\npress <shortcut or key>\nscroll up|down\nIf the remaining task requires reading page content, searching inside a site, filtering, or choosing between items, do NOT guess clicks/URLs—output it verbatim as the final line:\ndelegate <remaining goal verbatim>\nIf the remaining task requires visual inspection (canvas, drawing, drag, thumbnails, icon-only controls), output it verbatim as the final line:\nvisual <remaining goal verbatim>\nKeep exact text and constraints verbatim. If already 1 step or unsafe to split, output ONLY: SINGLE\n\nExample:\nUser: open amazon and buy the cheapest wireless mouse with 4+ stars\nOutput:\nopen amazon\ndelegate find and buy the cheapest wireless mouse with 4+ stars",
        );
        log_llm_request(
            "command-splitting",
            &self.model,
            &format!("system:\n{system_prompt}\nuser:\n{instruction}"),
        );
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": instruction
                }
            ],
            "temperature": 0.0,
            "max_tokens": 128,
            "repetition_penalty": 1.15,
            "chat_template_kwargs": { "enable_thinking": false }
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
        Self::parse_split_plan_lines(content)
    }

    /// Uses a lightweight local model (e.g. Qwen3-1.7B-MLX-4bit)
    /// to extract ONE safe immediate action from a partial voice transcript.
    pub async fn extract_fast_action(&self, partial_text: &str) -> Option<String> {
        let trimmed = partial_text.trim();
        if trimmed.len() < 6 {
            return None;
        }
        let system_prompt = prefix_qwen3_no_think(
            &self.model,
            "Extract ONE safe immediate macOS action from the partial voice command.\nOutput ONLY one line:\nopen <app or website>\nscroll up\nscroll down\nvolume up\nvolume down\nvolume mute\nNONE\nRules:\n- Output NONE if incomplete, ambiguous, or needs clicking, typing, or reading.",
        );
        let body = serde_json::json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": system_prompt },
                { "role": "user", "content": trimmed }
            ],
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": { "enable_thinking": false }
        });
        let start = Instant::now();
        let mut req = self
            .http
            .post(format!("{}/v1/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = resolve_omlx_api_key() {
            req = req.bearer_auth(key);
        }
        let resp = req.send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let val: serde_json::Value = resp.json().await.ok()?;
        let line = val
            .get("choices")?
            .get(0)?
            .get("message")?
            .get("content")?
            .as_str()?
            .lines()
            .next()?
            .trim()
            .trim_matches('`')
            .to_string();
        let lower = line.to_ascii_lowercase();
        let valid = (lower.starts_with("open ") && lower.len() > 5 && lower.len() < 64)
            || matches!(
                lower.as_str(),
                "scroll up" | "scroll down" | "volume up" | "volume down" | "volume mute"
            );
        if !valid {
            return None;
        }
        log_llm_response(
            "fastpath",
            &self.model,
            &line,
            start.elapsed().as_millis() as u64,
        );
        Some(line)
    }
}
