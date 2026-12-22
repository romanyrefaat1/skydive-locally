use std::collections::VecDeque;

/// Maximum number of recent completed/paused turns retained in session context.
pub const DEFAULT_MAX_SESSION_TURNS: usize = 8;
/// Maximum formatted character budget for `<SESSION_HISTORY>`.
pub const DEFAULT_MAX_SESSION_CHARS: usize = 6_000;
/// Maximum rolling executed action entries kept across turns.
pub const DEFAULT_MAX_ACTION_HISTORY: usize = 24;
/// Maximum rolling session memory facts kept across turns.
pub const DEFAULT_MAX_SESSION_MEMORIES: usize = 16;

/// A paused multi-turn interaction owned by the live session across all modes
/// (`--voice`, `--interactive`, and `--activity`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingInteraction {
    /// The agent asked the user a clarifying question and paused its workflow.
    Clarification {
        paused_step: String,
        question: String,
        original_goal: String,
        completed_goals: Vec<String>,
        remaining_steps: Vec<String>,
    },
    /// The agent is waiting for an external screen change or user wake event.
    Watch {
        condition: String,
        original_goal: String,
        completed_goals: Vec<String>,
        remaining_steps: Vec<String>,
    },
}

impl PendingInteraction {
    pub fn original_goal(&self) -> &str {
        match self {
            Self::Clarification { original_goal, .. } | Self::Watch { original_goal, .. } => {
                original_goal
            }
        }
    }

    pub fn completed_goals(&self) -> &[String] {
        match self {
            Self::Clarification {
                completed_goals, ..
            }
            | Self::Watch {
                completed_goals, ..
            } => completed_goals,
        }
    }

    pub fn remaining_steps(&self) -> &[String] {
        match self {
            Self::Clarification {
                remaining_steps, ..
            }
            | Self::Watch {
                remaining_steps, ..
            } => remaining_steps,
        }
    }

    pub fn prompt_text(&self) -> &str {
        match self {
            Self::Clarification { question, .. } => question,
            Self::Watch { condition, .. } => condition,
        }
    }
}

/// Classification of incoming user input while a task is paused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingInputIntent {
    /// Cancel/abort the paused task.
    Cancel,
    /// Unrelated request or side-question; handle it without dropping the paused task.
    SideQuery,
    /// Direct answer or continuation for the paused task.
    Resume,
}

/// Classifies whether an utterance arriving during a paused interaction cancels it,
/// asks an unrelated side-query, or answers/resumes the paused task.
pub fn classify_pending_input(input: &str, pending: &PendingInteraction) -> PendingInputIntent {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return PendingInputIntent::Resume;
    }

    let lower = trimmed.to_lowercase();
    let norm = lower
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    if matches!(
        norm.as_str(),
        "stop"
            | "stop it"
            | "stop now"
            | "cancel"
            | "cancel it"
            | "cancel that"
            | "abort"
            | "never mind"
            | "nevermind"
            | "forget it"
            | "forget that"
            | "quit"
            | "pause"
    ) {
        return PendingInputIntent::Cancel;
    }

    // Explicit side-question or topic-switch prefixes.
    let explicit_side_prefixes = [
        "before that",
        "quick question",
        "by the way",
        "btw",
        "wait ",
        "hold on ",
        "actually ",
        "instead ",
        "on a different note",
        "unrelated",
        "aside from that",
    ];
    if explicit_side_prefixes
        .iter()
        .any(|p| lower == p.trim() || lower.starts_with(p))
    {
        return PendingInputIntent::SideQuery;
    }

    // Commands that launch/navigate somewhere else are usually side tasks unless
    // the agent explicitly asked the user which app/site/link to open.
    let pending_prompt_lower = pending.prompt_text().to_lowercase();
    let pending_asks_for_target = [
        "which app",
        "what app",
        "which site",
        "what site",
        "which website",
        "what website",
        "which url",
        "what url",
        "which link",
        "where should i go",
        "where do you want",
        "open which",
    ]
    .iter()
    .any(|hint| pending_prompt_lower.contains(hint));

    if !pending_asks_for_target {
        let nav_prefixes = [
            "open ",
            "launch ",
            "switch to ",
            "go to ",
            "search for ",
            "look up ",
            "check my ",
            "tell me ",
            "what is ",
            "what's ",
            "whats ",
            "how do ",
            "who is ",
            "why is ",
            "can you open ",
            "can you check ",
            "can you search ",
            "could you open ",
            "could you check ",
        ];
        if nav_prefixes.iter().any(|p| lower.starts_with(p)) {
            return PendingInputIntent::SideQuery;
        }
    }

    // Long standalone questions ending in '?' are treated as side questions so they
    // don't accidentally get stuffed into a paused step as an answer.
    let word_count = norm.split_whitespace().count();
    if trimmed.ends_with('?') && word_count >= 4 {
        let short_confirm = matches!(
            norm.as_str(),
            "do you mean that" | "is that the one" | "that one right" | "you mean this one"
        );
        if !short_confirm {
            return PendingInputIntent::SideQuery;
        }
    }

    PendingInputIntent::Resume
}

/// Structured summary of one executed turn, replacing the lossy 160-char `Saw:` note.
#[derive(Debug, Clone)]
pub struct TurnRecord {
    pub instruction: String,
    pub app_name: Option<String>,
    pub window_title: Option<String>,
    pub completed: bool,
    pub summary: String,
    pub actions: Vec<String>,
    pub memories: Vec<String>,
    pub pending_question: Option<String>,
    pub watch_condition: Option<String>,
}

impl TurnRecord {
    pub fn format_compact(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        parts.push(format!("Request: {}", compact_one_line(&self.instruction, 240)));

        if let Some(app) = self.app_name.as_deref().filter(|s| !s.trim().is_empty()) {
            let app_clean = compact_one_line(app, 60);
            if let Some(title) = self
                .window_title
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                parts.push(format!(
                    "App: {} (\"{}\")",
                    app_clean,
                    compact_one_line(title, 80)
                ));
            } else {
                parts.push(format!("App: {app_clean}"));
            }
        }

        let status = if self.pending_question.is_some() {
            "paused_for_user"
        } else if self.watch_condition.is_some() {
            "watching"
        } else if self.completed {
            "completed"
        } else {
            "incomplete"
        };
        parts.push(format!("Status: {status}"));

        if !self.actions.is_empty() {
            let tail: Vec<&str> = self
                .actions
                .iter()
                .rev()
                .take(6)
                .rev()
                .map(String::as_str)
                .collect();
            parts.push(format!("Actions: [{}]", tail.join(", ")));
        }

        if !self.memories.is_empty() {
            let mem_tail: Vec<&str> = self
                .memories
                .iter()
                .rev()
                .take(4)
                .rev()
                .map(String::as_str)
                .collect();
            parts.push(format!("Facts: {}", mem_tail.join(" | ")));
        }

        if let Some(q) = self
            .pending_question
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            parts.push(format!("Pending question: {}", compact_one_line(q, 200)));
        }

        if let Some(cond) = self
            .watch_condition
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            parts.push(format!("Watching: {}", compact_one_line(cond, 160)));
        }

        if !self.summary.trim().is_empty() {
            parts.push(format!("Outcome: {}", compact_one_line(&self.summary, 320)));
        }

        parts.join(" | ")
    }
}

/// Shared multi-turn session state persisted across turns in `--voice`,
/// `--interactive`, and `--activity` modes.
#[derive(Debug, Clone)]
pub struct TaskState {
    pub turns: VecDeque<TurnRecord>,
    pub pending: Option<PendingInteraction>,
    pub executed_action_history: Vec<String>,
    pub session_memories: Vec<String>,
    max_turns: usize,
    max_history_chars: usize,
    max_actions: usize,
    max_memories: usize,
}

impl Default for TaskState {
    fn default() -> Self {
        Self::new()
    }
}

impl TaskState {
    pub fn new() -> Self {
        Self {
            turns: VecDeque::new(),
            pending: None,
            executed_action_history: Vec::new(),
            session_memories: Vec::new(),
            max_turns: DEFAULT_MAX_SESSION_TURNS,
            max_history_chars: DEFAULT_MAX_SESSION_CHARS,
            max_actions: DEFAULT_MAX_ACTION_HISTORY,
            max_memories: DEFAULT_MAX_SESSION_MEMORIES,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
            && self.pending.is_none()
            && self.executed_action_history.is_empty()
            && self.session_memories.is_empty()
    }

    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub fn pending(&self) -> Option<&PendingInteraction> {
        self.pending.as_ref()
    }

    pub fn pending_question(&self) -> Option<&str> {
        match self.pending.as_ref() {
            Some(PendingInteraction::Clarification { question, .. }) => Some(question.as_str()),
            _ => None,
        }
    }

    pub fn pending_watch_condition(&self) -> Option<&str> {
        match self.pending.as_ref() {
            Some(PendingInteraction::Watch { condition, .. }) => Some(condition.as_str()),
            _ => None,
        }
    }

    pub fn set_pending(&mut self, pending: Option<PendingInteraction>) {
        self.pending = pending;
    }

    pub fn take_pending(&mut self) -> Option<PendingInteraction> {
        self.pending.take()
    }

    pub fn clear_pending(&mut self) {
        self.pending = None;
    }

    pub fn push_memory(&mut self, fact: impl Into<String>) {
        let cleaned = compact_one_line(&fact.into(), 220);
        if cleaned.is_empty() {
            return;
        }
        if self.session_memories.iter().any(|existing| existing == &cleaned) {
            return;
        }
        self.session_memories.push(cleaned);
        if self.session_memories.len() > self.max_memories {
            let overflow = self.session_memories.len() - self.max_memories;
            self.session_memories.drain(0..overflow);
        }
    }

    pub fn merge_actions(&mut self, actions: &[String]) {
        for action in actions {
            let cleaned = compact_one_line(action, 120);
            if cleaned.is_empty() {
                continue;
            }
            if self.executed_action_history.last() == Some(&cleaned) {
                continue;
            }
            self.executed_action_history.push(cleaned);
        }
        if self.executed_action_history.len() > self.max_actions {
            let overflow = self.executed_action_history.len() - self.max_actions;
            self.executed_action_history.drain(0..overflow);
        }
    }

    pub fn record_turn(&mut self, mut record: TurnRecord) {
        let mut dedup_actions: Vec<String> = Vec::new();
        for action in &record.actions {
            let cleaned = compact_one_line(action, 120);
            if !cleaned.is_empty() && dedup_actions.last() != Some(&cleaned) {
                dedup_actions.push(cleaned);
            }
        }
        if !dedup_actions.is_empty() {
            self.merge_actions(&dedup_actions);
        }
        record.actions = dedup_actions;

        let mut dedup_memories: Vec<String> = Vec::new();
        for mem in &record.memories {
            let cleaned = compact_one_line(mem, 220);
            if !cleaned.is_empty() && !dedup_memories.contains(&cleaned) {
                dedup_memories.push(cleaned);
            }
        }
        for mem in &dedup_memories {
            self.push_memory(mem.clone());
        }
        record.memories = dedup_memories;

        self.turns.push_back(record);
        while self.turns.len() > self.max_turns {
            self.turns.pop_front();
        }
    }

    pub fn record_quick_turn(&mut self, instruction: &str, completed: bool, summary: &str) {
        self.record_turn(TurnRecord {
            instruction: instruction.to_string(),
            app_name: None,
            window_title: None,
            completed,
            summary: summary.to_string(),
            actions: Vec::new(),
            memories: Vec::new(),
            pending_question: None,
            watch_condition: None,
        });
    }

    /// Formats recent structured turn records for `<SESSION_HISTORY>`.
    pub fn format_session_history(&self) -> Option<String> {
        if self.turns.is_empty() {
            return None;
        }
        let mut selected: Vec<String> = Vec::new();
        let mut used_chars = 0usize;
        for record in self.turns.iter().rev() {
            let formatted = record.format_compact();
            if !selected.is_empty() && used_chars + formatted.len() > self.max_history_chars {
                break;
            }
            used_chars = used_chars.saturating_add(formatted.len());
            selected.push(formatted);
        }
        selected.reverse();
        Some(
            selected
                .iter()
                .enumerate()
                .map(|(idx, line)| format!("Turn {}: {}", idx + 1, line))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }

    /// Builds the resumed instruction string for a paused interaction.
    pub fn to_resumed_instruction(pending: &PendingInteraction, user_input: &str) -> String {
        let answer = user_input.trim();
        match pending {
            PendingInteraction::Clarification {
                paused_step,
                question,
                ..
            } => format!("{paused_step} (Agent asked: {question} | User answered: {answer})"),
            PendingInteraction::Watch {
                condition,
                original_goal,
                ..
            } => format!(
                "{original_goal} (Was watching: {condition} | User update: {answer})"
            ),
        }
    }
}

fn compact_one_line(text: &str, max_chars: usize) -> String {
    let flat = text
        .replace("**", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let count = flat.chars().count();
    if count <= max_chars {
        flat
    } else {
        let truncated: String = flat.chars().take(max_chars).collect();
        format!("{truncated}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_clarification(question: &str) -> PendingInteraction {
        PendingInteraction::Clarification {
            paused_step: "Continue the task".into(),
            question: question.into(),
            original_goal: "Complete workflow".into(),
            completed_goals: vec!["Open app".into()],
            remaining_steps: vec!["Finish".into()],
        }
    }

    #[test]
    fn classify_cancel_phrases() {
        let pending = sample_clarification("Which option should I pick?");
        assert_eq!(
            classify_pending_input("cancel", &pending),
            PendingInputIntent::Cancel
        );
        assert_eq!(
            classify_pending_input("never mind", &pending),
            PendingInputIntent::Cancel
        );
        assert_eq!(
            classify_pending_input("stop it", &pending),
            PendingInputIntent::Cancel
        );
    }

    #[test]
    fn classify_side_queries_and_topic_switches() {
        let pending = sample_clarification("Should I submit the form?");
        assert_eq!(
            classify_pending_input("quick question, what time is it?", &pending),
            PendingInputIntent::SideQuery
        );
        assert_eq!(
            classify_pending_input("open Safari and check the weather", &pending),
            PendingInputIntent::SideQuery
        );
        assert_eq!(
            classify_pending_input("wait, can you check something else first?", &pending),
            PendingInputIntent::SideQuery
        );
    }

    #[test]
    fn classify_direct_answers_as_resume() {
        let pending = sample_clarification("Which option should I pick?");
        assert_eq!(
            classify_pending_input("the second one", &pending),
            PendingInputIntent::Resume
        );
        assert_eq!(
            classify_pending_input("yes go ahead", &pending),
            PendingInputIntent::Resume
        );
    }

    #[test]
    fn classify_open_allowed_when_question_asks_which_app() {
        let pending = sample_clarification("Which app should I use?");
        assert_eq!(
            classify_pending_input("open Notes", &pending),
            PendingInputIntent::Resume
        );
    }

    #[test]
    fn task_state_formats_structured_history_and_dedups_memory() {
        let mut state = TaskState::new();
        state.record_turn(TurnRecord {
            instruction: "Make a move".into(),
            app_name: Some("Safari".into()),
            window_title: Some("Board Game".into()),
            completed: true,
            summary: "Dragged piece and confirmed board updated.".into(),
            actions: vec!["drag(500,700->500,500)".into(), "drag(500,700->500,500)".into()],
            memories: vec!["Playing as white".into(), "Playing as white".into()],
            pending_question: None,
            watch_condition: Some("opponent moves".into()),
        });

        assert_eq!(state.executed_action_history.len(), 1);
        assert_eq!(state.session_memories.len(), 1);
        let hist = state.format_session_history().unwrap();
        assert!(hist.contains("App: Safari (\"Board Game\")"));
        assert!(hist.contains("Status: watching"));
        assert!(hist.contains("Actions: [drag(500,700->500,500)]"));
        assert!(hist.contains("Facts: Playing as white"));
        assert!(hist.contains("Watching: opponent moves"));
    }
}
