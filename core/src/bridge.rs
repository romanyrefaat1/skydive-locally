use crate::interrupt::InterruptController;
use crate::schema::{
    Action, AppEntry, IpcMessage, IpcRequest, MenuItemEntry, NativeEvent, ScreenSettleStatus,
    UiSnapshot, VisionCapture,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, oneshot, Mutex};

#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("IPC connection error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("Native daemon error: {0}")]
    Remote(String),
    #[error("Response channel closed")]
    ChannelClosed,
    #[error("Native request timed out after {0} ms")]
    Timeout(u64),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PermissionStatus {
    pub accessibility_trusted: bool,
    pub screen_recording_granted: bool,
    pub microphone_granted: bool,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Clean boundary between the Rust agent core and the Swift macOS integration.
pub trait NativeBridge: Send + Sync {
    fn check_permissions(&self) -> BoxFuture<'_, Result<PermissionStatus, BridgeError>>;
    fn list_apps(&self) -> BoxFuture<'_, Result<Vec<AppEntry>, BridgeError>>;
    fn list_menu_items(&self) -> BoxFuture<'_, Result<Vec<MenuItemEntry>, BridgeError>>;
    fn get_snapshot(&self, force_refresh: bool) -> BoxFuture<'_, Result<UiSnapshot, BridgeError>>;
    fn execute_native_action(
        &self,
        action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>>;
    fn show_confirmation(
        &self,
        title: String,
        detail: String,
        delay_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>>;
    fn set_agent_status(&self, status: String) -> BoxFuture<'_, Result<(), BridgeError>>;
    fn request_user_input(
        &self,
        _question: String,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        Box::pin(async {
            Err(BridgeError::Remote(
                "Text input is not supported by this bridge".into(),
            ))
        })
    }
    fn start_voice(&self) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async {
            Err(BridgeError::Remote(
                "Voice not supported on this bridge".into(),
            ))
        })
    }
    fn stop_voice(&self) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async { Ok(()) })
    }
    fn transcribe_audio(&self, _audio_path: String) -> BoxFuture<'_, Result<String, BridgeError>> {
        Box::pin(async {
            Err(BridgeError::Remote(
                "Audio transcription not supported on this bridge".into(),
            ))
        })
    }
    fn capture_ocr(&self) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_with_image(false)
    }
    fn capture_ocr_with_image(
        &self,
        _include_image: bool,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        Box::pin(async {
            Err(BridgeError::Remote(
                "OCR capture not supported on this bridge".into(),
            ))
        })
    }
    fn capture_ocr_with_image_timeout(
        &self,
        include_image: bool,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        Box::pin(async move {
            tokio::time::timeout(timeout, self.capture_ocr_with_image(include_image))
                .await
                .map_err(|_| BridgeError::Timeout(timeout.as_millis() as u64))?
        })
    }
    fn capture_ocr_for_pid_with_image_timeout(
        &self,
        include_image: bool,
        _target_pid: Option<i32>,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_with_image_timeout(include_image, timeout)
    }

    fn capture_ocr_region_timeout(
        &self,
        target_pid: Option<i32>,
        _crop_rect: [f64; 4],
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_for_pid_with_image_timeout(false, target_pid, timeout)
    }

    /// Captures the requested scope and optional normalized crop. The default keeps
    /// mock/third-party bridges source-compatible by falling back to the focused window.
    fn capture_ocr_scoped_timeout(
        &self,
        include_image: bool,
        target_pid: Option<i32>,
        _capture_mode: String,
        _target_window_title: Option<String>,
        _target_window_bounds: Option<[f64; 4]>,
        _crop_rect: Option<[f64; 4]>,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_for_pid_with_image_timeout(include_image, target_pid, timeout)
    }
    fn wait_for_screen_settle(
        &self,
        _quiet_ms: u64,
        _timeout_ms: u64,
    ) -> BoxFuture<'_, Result<ScreenSettleStatus, BridgeError>> {
        Box::pin(async {
            Ok(ScreenSettleStatus {
                settled: true,
                last_diff: 0.0,
                quiet_for_ms: 0,
                elapsed_ms: 0,
            })
        })
    }
    fn screen_change_generation(&self) -> BoxFuture<'_, Result<Option<u64>, BridgeError>> {
        Box::pin(async { Ok(None) })
    }
    fn wait_for_screen_change_since(
        &self,
        _since_generation: u64,
        timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        self.wait_for_screen_change(timeout_ms)
    }
    fn wait_for_screen_change(&self, timeout_ms: u64) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(timeout_ms)).await;
            Ok(false)
        })
    }
}

pub async fn publish_agent_status<B: NativeBridge>(bridge: &B, state: &str, detail: &str) {
    let status = format!("{state}|{detail}");
    if let Err(error) = bridge.set_agent_status(status).await {
        eprintln!("[Monitor] Failed to update activity: {error}");
    }
}

/// NDJSON over Unix Domain Socket bridge to the Swift `MacAgentNative` daemon.
pub struct UdsNativeBridge {
    writer: Arc<Mutex<tokio::net::unix::OwnedWriteHalf>>,
    pending:
        Arc<Mutex<HashMap<String, oneshot::Sender<Result<Option<serde_json::Value>, String>>>>>,
    next_id: AtomicU64,
}

impl UdsNativeBridge {
    pub async fn connect(
        socket_path: &str,
        interrupts: InterruptController,
        event_tx: Option<mpsc::Sender<NativeEvent>>,
    ) -> Result<Self, BridgeError> {
        let stream = UnixStream::connect(socket_path).await?;
        let (read_half, write_half) = stream.into_split();
        let pending: Arc<
            Mutex<HashMap<String, oneshot::Sender<Result<Option<serde_json::Value>, String>>>>,
        > = Arc::new(Mutex::new(HashMap::new()));
        let pending_reader = Arc::clone(&pending);

        tokio::spawn(async move {
            let mut lines = BufReader::new(read_half).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if line.trim().is_empty() {
                    continue;
                }
                match serde_json::from_str::<IpcMessage>(&line) {
                    Ok(IpcMessage::Response {
                        id,
                        ok,
                        payload,
                        error,
                    }) => {
                        if let Some(tx) = pending_reader.lock().await.remove(&id) {
                            let res = if ok {
                                Ok(payload)
                            } else {
                                Err(error.unwrap_or_else(|| "Unknown native error".to_string()))
                            };
                            let _ = tx.send(res);
                        }
                    }
                    Ok(IpcMessage::Event { event }) => {
                        match &event {
                            NativeEvent::UserInputDetected { .. } => {
                                interrupts.trigger_user_input_pause();
                            }
                            NativeEvent::EmergencyStopPressed { .. } => {
                                interrupts.trigger_emergency_stop();
                            }
                            NativeEvent::TaskSubmitted { .. } => {
                                interrupts.trigger_cancel_think();
                            }
                            NativeEvent::AccessibilityChanged { .. }
                            | NativeEvent::VoicePartial { .. }
                            | NativeEvent::VoiceFinal { .. }
                            | NativeEvent::VoiceStatus { .. } => {}
                        }
                        if let Some(tx) = &event_tx {
                            if matches!(&event, NativeEvent::AccessibilityChanged { .. }) {
                                let _ = tx.try_send(event);
                            } else {
                                let _ = tx.send(event).await;
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!("Failed to parse IPC message from Swift daemon: {err}");
                    }
                }
            }
        });

        Ok(Self {
            writer: Arc::new(Mutex::new(write_half)),
            pending,
            next_id: AtomicU64::new(1),
        })
    }

    fn alloc_id(&self) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed);
        format!("req_{n}")
    }

    async fn send_request(
        &self,
        id: String,
        req: IpcRequest,
    ) -> Result<Option<serde_json::Value>, BridgeError> {
        self.send_request_inner(id, req, None).await
    }

    async fn send_request_with_timeout(
        &self,
        id: String,
        req: IpcRequest,
        timeout: Duration,
    ) -> Result<Option<serde_json::Value>, BridgeError> {
        self.send_request_inner(id, req, Some(timeout)).await
    }

    async fn send_cancel_capture(&self, request_id: &str) -> Result<(), BridgeError> {
        let mut encoded = serde_json::to_string(&IpcRequest::CancelCapture {
            id: self.alloc_id(),
            request_id: request_id.to_string(),
        })?;
        encoded.push('\n');
        let mut writer = self.writer.lock().await;
        writer.write_all(encoded.as_bytes()).await?;
        writer.flush().await?;
        Ok(())
    }

    async fn send_request_inner(
        &self,
        id: String,
        req: IpcRequest,
        timeout: Option<Duration>,
    ) -> Result<Option<serde_json::Value>, BridgeError> {
        let cancel_capture_on_timeout = matches!(&req, IpcRequest::CaptureOcr { .. });
        let mut encoded = serde_json::to_string(&req)?;
        encoded.push('\n');
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id.clone(), tx);

        let write_result = async {
            let mut writer = self.writer.lock().await;
            writer.write_all(encoded.as_bytes()).await?;
            writer.flush().await?;
            Ok::<(), std::io::Error>(())
        }
        .await;
        if let Err(error) = write_result {
            self.pending.lock().await.remove(&id);
            return Err(BridgeError::Io(error));
        }

        let response = match timeout {
            Some(duration) => match tokio::time::timeout(duration, rx).await {
                Ok(response) => response.map_err(|_| BridgeError::ChannelClosed)?,
                Err(_) => {
                    self.pending.lock().await.remove(&id);
                    if cancel_capture_on_timeout {
                        if let Err(error) = self.send_cancel_capture(&id).await {
                            eprintln!(
                                "[IPC] Failed to cancel timed-out capture request {id}: {error}"
                            );
                        }
                    }
                    return Err(BridgeError::Timeout(duration.as_millis() as u64));
                }
            },
            None => rx.await.map_err(|_| BridgeError::ChannelClosed)?,
        };
        response.map_err(BridgeError::Remote)
    }
}

impl NativeBridge for UdsNativeBridge {
    fn check_permissions(&self) -> BoxFuture<'_, Result<PermissionStatus, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::CheckPermissions { id })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing permission payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn list_apps(&self) -> BoxFuture<'_, Result<Vec<AppEntry>, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::ListApps { id })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing app list payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn list_menu_items(&self) -> BoxFuture<'_, Result<Vec<MenuItemEntry>, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::ListMenuItems { id })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing menu items payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn get_snapshot(&self, force_refresh: bool) -> BoxFuture<'_, Result<UiSnapshot, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::GetSnapshot { id, force_refresh })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing snapshot payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn execute_native_action(
        &self,
        action: Action,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::ExecuteNativeAction { id, action })
                .await?;
            Ok(val.and_then(|v| {
                v.get("observed_value")
                    .and_then(|s| s.as_str())
                    .map(str::to_string)
            }))
        })
    }

    fn show_confirmation(
        &self,
        title: String,
        detail: String,
        delay_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(
                    id.clone(),
                    IpcRequest::ShowConfirmation {
                        id,
                        title,
                        detail,
                        delay_ms,
                    },
                )
                .await?;
            Ok(val
                .and_then(|v| v.get("approved").and_then(|b| b.as_bool()))
                .unwrap_or(false))
        })
    }

    fn set_agent_status(&self, status: String) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            self.send_request(id.clone(), IpcRequest::SetAgentStatus { id, status })
                .await?;
            Ok(())
        })
    }

    fn request_user_input(
        &self,
        question: String,
    ) -> BoxFuture<'_, Result<Option<String>, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let payload = self
                .send_request(id.clone(), IpcRequest::RequestUserInput { id, question })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing user input response".into()))?;
            if payload
                .get("cancelled")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false)
            {
                return Ok(None);
            }
            payload
                .get("answer")
                .and_then(serde_json::Value::as_str)
                .map(|answer| Some(answer.to_string()))
                .ok_or_else(|| BridgeError::Remote("Missing user answer".into()))
        })
    }

    fn start_voice(&self) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            self.send_request(id.clone(), IpcRequest::StartVoice { id })
                .await?;
            Ok(())
        })
    }

    fn stop_voice(&self) -> BoxFuture<'_, Result<(), BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            self.send_request(id.clone(), IpcRequest::StopVoice { id })
                .await?;
            Ok(())
        })
    }

    fn transcribe_audio(&self, audio_path: String) -> BoxFuture<'_, Result<String, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::TranscribeAudio { id, audio_path })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing transcription payload".into()))?;
            Ok(val
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string())
        })
    }

    fn capture_ocr_with_image(
        &self,
        include_image: bool,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_with_image_timeout(include_image, Duration::from_secs(3))
    }

    fn capture_ocr_with_image_timeout(
        &self,
        include_image: bool,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        self.capture_ocr_for_pid_with_image_timeout(include_image, None, timeout)
    }

    fn capture_ocr_for_pid_with_image_timeout(
        &self,
        include_image: bool,
        target_pid: Option<i32>,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request_with_timeout(
                    id.clone(),
                    IpcRequest::CaptureOcr {
                        id,
                        include_image,
                        target_pid,
                        capture_mode: Some("focused_app".into()),
                        target_window_title: None,
                        target_window_bounds: None,
                        crop_rect: None,
                    },
                    timeout,
                )
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing OCR payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn capture_ocr_scoped_timeout(
        &self,
        include_image: bool,
        target_pid: Option<i32>,
        capture_mode: String,
        target_window_title: Option<String>,
        target_window_bounds: Option<[f64; 4]>,
        crop_rect: Option<[f64; 4]>,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request_with_timeout(
                    id.clone(),
                    IpcRequest::CaptureOcr {
                        id,
                        include_image,
                        target_pid,
                        capture_mode: Some(capture_mode),
                        target_window_title,
                        target_window_bounds,
                        crop_rect,
                    },
                    timeout,
                )
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing scoped screenshot payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn capture_ocr_region_timeout(
        &self,
        target_pid: Option<i32>,
        crop_rect: [f64; 4],
        timeout: Duration,
    ) -> BoxFuture<'_, Result<VisionCapture, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request_with_timeout(
                    id.clone(),
                    IpcRequest::CaptureOcr {
                        id,
                        include_image: false,
                        target_pid,
                        capture_mode: Some("focused_app".into()),
                        target_window_title: None,
                        target_window_bounds: None,
                        crop_rect: Some(crop_rect),
                    },
                    timeout,
                )
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing OCR payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn wait_for_screen_settle(
        &self,
        quiet_ms: u64,
        timeout_ms: u64,
    ) -> BoxFuture<'_, Result<ScreenSettleStatus, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let timeout = Duration::from_millis(timeout_ms.saturating_add(500));
            let val = self
                .send_request_with_timeout(
                    id.clone(),
                    IpcRequest::WaitForScreenSettle {
                        id,
                        quiet_ms,
                        timeout_ms,
                    },
                    timeout,
                )
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing screen settle payload".into()))?;
            Ok(serde_json::from_value(val)?)
        })
    }

    fn screen_change_generation(&self) -> BoxFuture<'_, Result<Option<u64>, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let val = self
                .send_request(id.clone(), IpcRequest::GetScreenChangeGeneration { id })
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing screen generation payload".into()))?;
            Ok(val.get("generation").and_then(serde_json::Value::as_u64))
        })
    }

    fn wait_for_screen_change_since(
        &self,
        since_generation: u64,
        timeout_ms: u64,
    ) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let timeout = Duration::from_millis(timeout_ms.saturating_add(750));
            let val = self
                .send_request_with_timeout(
                    id.clone(),
                    IpcRequest::WaitForScreenChange {
                        id,
                        since_generation: Some(since_generation),
                        timeout_ms,
                    },
                    timeout,
                )
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing screen-change payload".into()))?;
            Ok(val
                .get("changed")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false))
        })
    }

    fn wait_for_screen_change(&self, timeout_ms: u64) -> BoxFuture<'_, Result<bool, BridgeError>> {
        Box::pin(async move {
            let id = self.alloc_id();
            let timeout = Duration::from_millis(timeout_ms.saturating_add(750));
            let val = self
                .send_request_with_timeout(
                    id.clone(),
                    IpcRequest::WaitForScreenChange {
                        id,
                        since_generation: None,
                        timeout_ms,
                    },
                    timeout,
                )
                .await?
                .ok_or_else(|| BridgeError::Remote("Missing screen-change payload".into()))?;
            Ok(val
                .get("changed")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false))
        })
    }
}
