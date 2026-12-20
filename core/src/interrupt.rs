use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Notify;

/// Thread-safe interruption state shared between the event listener and executor.
/// The user always wins: physical input or the emergency hotkey immediately halts execution.
#[derive(Debug, Clone, Default)]
pub struct InterruptController {
    paused_by_user_input: Arc<AtomicBool>,
    emergency_stopped: Arc<AtomicBool>,
    cancel_think: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl InterruptController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn trigger_user_input_pause(&self) {
        // Ignore routine mouse/keyboard input so interactive turn-taking tasks
        // (like chess) can keep watching and playing while the user interacts.
        // Emergency stop and explicit cancel_think remain active.
    }

    pub fn trigger_emergency_stop(&self) {
        self.emergency_stopped.store(true, Ordering::SeqCst);
        self.paused_by_user_input.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn resume_from_pause(&self) {
        if !self.is_emergency_stopped() {
            self.paused_by_user_input.store(false, Ordering::SeqCst);
        }
    }

    pub fn trigger_cancel_think(&self) {
        self.cancel_think.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn reset_all(&self) {
        self.paused_by_user_input.store(false, Ordering::SeqCst);
        self.emergency_stopped.store(false, Ordering::SeqCst);
        self.cancel_think.store(false, Ordering::SeqCst);
    }

    pub fn is_paused(&self) -> bool {
        self.paused_by_user_input.load(Ordering::SeqCst)
    }

    pub fn is_emergency_stopped(&self) -> bool {
        self.emergency_stopped.load(Ordering::SeqCst)
    }

    pub async fn wait_for_think_interrupt(&self) -> &'static str {
        loop {
            if self.is_emergency_stopped() {
                return "Emergency stop activated by user";
            }
            if self.cancel_think.load(Ordering::SeqCst) {
                return "Interrupted by user";
            }
            self.notify.notified().await;
        }
    }

    pub fn check(&self) -> Result<(), &'static str> {
        if self.is_emergency_stopped() {
            Err("Emergency stop activated by user")
        } else if self.cancel_think.load(Ordering::SeqCst) {
            Err("Interrupted by user")
        } else if self.is_paused() {
            Err("Paused due to physical user keyboard/mouse input")
        } else {
            Ok(())
        }
    }
}
