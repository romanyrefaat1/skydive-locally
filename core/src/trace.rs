use crate::schema::{Action, ActionResult, ActionType, UiSnapshot};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static NEXT_TIMING_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SPAN_ID: AtomicU64 = AtomicU64::new(1);
static TIMING_FILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
static RUN_ID: OnceLock<String> = OnceLock::new();

fn timing_run_id() -> &'static str {
    RUN_ID
        .get_or_init(|| {
            let elapsed = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default();
            format!(
                "run-{}-{}-{}",
                elapsed.as_secs(),
                elapsed.subsec_nanos(),
                std::process::id()
            )
        })
        .as_str()
}

#[derive(Debug, Serialize)]
struct TimingRecord<'a> {
    timestamp_unix_ms: u128,
    run_id: &'a str,
    span_id: &'a str,
    task_id: Option<&'a str>,
    operation: &'a str,
    phase: &'a str,
    elapsed_ms: Option<f64>,
    details: &'a serde_json::Value,
}

pub struct TimingScope {
    task_id: String,
    _span: TimingSpan,
}

impl TimingScope {
    pub fn new(operation: &str, details: serde_json::Value) -> Self {
        let timestamp = unix_time_ms();
        let sequence = NEXT_TIMING_ID.fetch_add(1, Ordering::Relaxed);
        let task_id = format!("{timestamp}-{sequence}");
        let span = TimingSpan::start_with_id(operation, Some(task_id.clone()), details);
        Self {
            task_id,
            _span: span,
        }
    }

    pub fn task_id(&self) -> &str {
        &self.task_id
    }
}

pub struct TimingSpan {
    span_id: String,
    task_id: Option<String>,
    operation: String,
    details: serde_json::Value,
    started_at: Instant,
    finished: bool,
}

impl TimingSpan {
    pub fn start(task_id: Option<&str>, operation: &str, details: serde_json::Value) -> Self {
        Self::start_with_id(operation, task_id.map(str::to_string), details)
    }

    fn start_with_id(operation: &str, task_id: Option<String>, details: serde_json::Value) -> Self {
        let span = Self {
            span_id: format!("rust-{}", NEXT_SPAN_ID.fetch_add(1, Ordering::Relaxed)),
            task_id,
            operation: operation.to_string(),
            details,
            started_at: Instant::now(),
            finished: false,
        };
        span.record("start", None);
        span
    }

    fn record(&self, phase: &'static str, elapsed_ms: Option<f64>) {
        let timestamp_unix_ms = unix_time_ms();
        let record = TimingRecord {
            timestamp_unix_ms,
            run_id: timing_run_id(),
            span_id: &self.span_id,
            task_id: self.task_id.as_deref(),
            operation: &self.operation,
            phase,
            elapsed_ms,
            details: &self.details,
        };
        let path = std::env::var_os("MAC_AGENT_TIMINGS")
            .filter(|value| !value.is_empty())
            .map(Into::into)
            .unwrap_or_else(|| Path::new("timings.jsonl").to_path_buf());
        let lock = TIMING_FILE_LOCK.get_or_init(|| Mutex::new(()));
        let _guard = match lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                eprintln!("[Timing] File lock was poisoned; continuing with recovered lock.");
                poisoned.into_inner()
            }
        };
        if let Err(error) = append_timing_record(&path, &record) {
            eprintln!("[Timing] Failed to write {}: {error}", path.display());
        }
    }

    pub fn finish(&mut self, phase: &'static str) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.record(
            phase,
            Some(self.started_at.elapsed().as_secs_f64() * 1000.0),
        );
    }
}

impl Drop for TimingSpan {
    fn drop(&mut self) {
        self.finish("end");
    }
}

fn unix_time_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .unwrap_or_default()
}

fn append_timing_record(path: &Path, record: &TimingRecord<'_>) -> std::io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let line = serde_json::to_string(record)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    writeln!(file, "{line}")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepLatency {
    pub ax_observation_ms: u64,
    pub serialization_ms: u64,
    pub inference_ms: u64,
    pub execution_ms: u64,
    pub verification_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEntry {
    pub step: usize,
    pub model: String,
    pub user_instruction: String,
    pub active_bundle_id: String,
    pub model_prompt: String,
    pub model_response: String,
    pub action: Action,
    pub result: ActionResult,
    pub latency: StepLatency,
}

/// Redacts sensitive UI values (e.g. AXSecureTextField) and credential action payloads
/// before writing opt-in replayable task traces.
pub fn redact_snapshot(snap: &UiSnapshot) -> UiSnapshot {
    let mut out = snap.clone();
    for el in &mut out.elements {
        if el.role == "AXSecureTextField"
            || el
                .subrole
                .as_deref()
                .map(|s| s == "AXSecureTextField")
                .unwrap_or(false)
        {
            el.value = Some("[REDACTED]".to_string());
        }
    }
    out
}

pub fn redact_action(action: &Action) -> Action {
    let mut out = action.clone();
    if out.action == ActionType::CredentialInput {
        if let Some(v) = out.params.get_mut("text") {
            *v = serde_json::Value::String("[REDACTED]".to_string());
        }
    }
    out
}

pub fn append_trace(path: &Path, entry: &TraceEntry) -> std::io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let line = serde_json::to_string(entry)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    writeln!(file, "{line}")
}

#[cfg(test)]
mod timing_tests {
    use super::{timing_run_id, TimingRecord};

    #[test]
    fn timing_run_id_is_stable_and_non_empty_within_a_process() {
        let first = timing_run_id();
        assert!(!first.is_empty());
        assert_eq!(first, timing_run_id());
    }

    #[test]
    fn serialized_timing_records_include_the_run_id() {
        let details = serde_json::json!({});
        let record = TimingRecord {
            timestamp_unix_ms: 1,
            run_id: timing_run_id(),
            span_id: "rust-1",
            task_id: None,
            operation: "test.operation",
            phase: "start",
            elapsed_ms: None,
            details: &details,
        };
        let encoded = serde_json::to_value(record).expect("timing record should serialize");
        assert_eq!(encoded["run_id"].as_str(), Some(timing_run_id()));
    }
}
