use crate::AgentEvent;
use mink_vault::{MediaItem, MessageRole, TodoItem, TodoStatus, ToolCallRecord, TurnStep};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnPhase {
    Sending,
    Thinking,
    ToolRunning,
    AwaitingApproval,
    Working,
    Responding,
    Done,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingApprovalView {
    pub call_id: String,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnView {
    pub thread_id: String,
    pub phase: TurnPhase,
    pub steps: Vec<TurnStep>,
    pub response_text: String,
    pub pending_approvals: Vec<PendingApprovalView>,
    pub error: Option<String>,
    #[serde(default)]
    pub started_at_ms: u64,
    #[serde(default)]
    pub media: Vec<MediaItem>,
    #[serde(default)]
    pub todos: Vec<TodoItem>,
    #[serde(default)]
    pub focus: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TurnPresenter {
    view: TurnView,
    round_raw: String,
    structured_thought_raw: String,
    structured_thought_open: bool,
    structured_thought_step_idx: Option<usize>,
    thought_started_at_ms: Option<u64>,
    committed_thoughts_in_round: usize,
    current_round_has_thought: bool,
    current_round_has_response: bool,
    active_tool_group_open: bool,
}

pub fn extract_media_from_tool_record(record: &ToolCallRecord) -> Vec<MediaItem> {
    if !matches!(record.name.as_str(), "generate_image" | "render_html") || record.is_error {
        return Vec::new();
    }
    let Some(ref out) = record.output else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(out) else {
        return Vec::new();
    };
    serde_json::from_value::<Vec<MediaItem>>(v["media"].clone()).unwrap_or_default()
}

pub fn parse_todos_payload(raw: &str) -> Option<(Vec<TodoItem>, Option<String>)> {
    let v: serde_json::Value = serde_json::from_str(raw).ok()?;
    let arr = v["steps"].as_array()?;
    let mut todos = Vec::new();
    for item in arr.iter().take(12) {
        let title = item["title"].as_str().unwrap_or("").trim();
        if title.is_empty() {
            continue;
        }
        let status = match item["status"].as_str().unwrap_or("pending") {
            "in_progress" => TodoStatus::InProgress,
            "done" => TodoStatus::Done,
            "skipped" => TodoStatus::Skipped,
            "failed" => TodoStatus::Failed,
            _ => TodoStatus::Pending,
        };
        todos.push(TodoItem {
            title: title.to_string(),
            status,
        });
    }
    let focus = v["focus"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some((todos, focus))
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl TurnPresenter {
    pub fn new(thread_id: impl Into<String>) -> Self {
        Self {
            view: TurnView {
                thread_id: thread_id.into(),
                phase: TurnPhase::Sending,
                steps: Vec::new(),
                response_text: String::new(),
                pending_approvals: Vec::new(),
                error: None,
                started_at_ms: now_ms(),
                media: Vec::new(),
                todos: Vec::new(),
                focus: None,
            },
            round_raw: String::new(),
            structured_thought_raw: String::new(),
            structured_thought_open: false,
            structured_thought_step_idx: None,
            thought_started_at_ms: None,
            committed_thoughts_in_round: 0,
            current_round_has_thought: false,
            current_round_has_response: false,
            active_tool_group_open: false,
        }
    }

    pub fn view(&self) -> &TurnView {
        &self.view
    }

    pub fn into_view(self) -> TurnView {
        self.view
    }

    pub fn resolve_approval(&mut self, call_id: &str) {
        self.view
            .pending_approvals
            .retain(|p| p.call_id != call_id);
        if self.view.pending_approvals.is_empty()
            && self.view.phase == TurnPhase::AwaitingApproval
        {
            self.view.phase = TurnPhase::ToolRunning;
        }
    }

    pub fn apply_event(&mut self, event: &AgentEvent) {
        match event {
            AgentEvent::RoundStarted { .. } => {
                self.finalize_open_thought();
                self.round_raw.clear();
                self.structured_thought_raw.clear();
                self.structured_thought_open = false;
                self.structured_thought_step_idx = None;
                self.thought_started_at_ms = None;
                self.committed_thoughts_in_round = 0;
                self.current_round_has_thought = false;
                self.current_round_has_response = false;
                self.active_tool_group_open = false;
                self.view.phase = if self.view.steps.is_empty() {
                    TurnPhase::Sending
                } else {
                    TurnPhase::Working
                };
            }
            AgentEvent::Thinking { delta, .. } => {
                if !self.structured_thought_open {
                    self.structured_thought_open = true;
                    self.structured_thought_raw.clear();
                    self.thought_started_at_ms = Some(now_ms());
                    self.view.steps.push(TurnStep::Thought {
                        text: String::new(),
                        duration_ms: None,
                    });
                    self.structured_thought_step_idx = Some(self.view.steps.len() - 1);
                }
                self.structured_thought_raw.push_str(delta);
                if let Some(idx) = self.structured_thought_step_idx
                    && let Some(TurnStep::Thought { text, .. }) = self.view.steps.get_mut(idx)
                {
                    *text = self.structured_thought_raw.trim().to_string();
                }
                self.current_round_has_thought = true;
                self.view.phase = TurnPhase::Thinking;
            }
            AgentEvent::Token { delta, .. } => {
                if self.structured_thought_open {
                    self.finalize_open_thought();
                }
                self.round_raw.push_str(delta);
                self.reparse_round();
            }
            AgentEvent::ToolStart { call, .. } => {
                if call.name == "update_todos" {
                    if let Some((todos, focus)) = parse_todos_payload(&call.arguments.to_string()) {
                        self.view.todos = todos;
                        self.view.focus = focus;
                    }
                    return;
                }
                self.finalize_open_thought();
                let pre_tool = self.view.response_text.trim().to_string();
                if !pre_tool.is_empty() {
                    if self.current_round_has_thought
                        && let Some(TurnStep::Thought { text, .. }) = self.view.steps.last_mut()
                    {
                        if !text.is_empty() {
                            text.push_str("\n\n");
                        }
                        text.push_str(&pre_tool);
                    } else {
                        self.view.steps.push(TurnStep::Thought {
                            text: pre_tool,
                            duration_ms: Some(1),
                        });
                    }
                }
                self.view.response_text.clear();
                self.round_raw.clear();
                self.structured_thought_raw.clear();
                self.structured_thought_open = false;
                self.structured_thought_step_idx = None;
                self.thought_started_at_ms = None;
                self.committed_thoughts_in_round = 0;
                self.current_round_has_thought = false;
                self.current_round_has_response = false;
                self.view.phase = TurnPhase::ToolRunning;
                let record = ToolCallRecord {
                    id: call.id.clone(),
                    name: call.name.clone(),
                    arguments: call.arguments.to_string(),
                    output: None,
                    is_error: false,
                };
                let updated = if self.active_tool_group_open
                    && let Some(TurnStep::ToolGroup { calls }) = self.view.steps.last_mut()
                {
                    if let Some(existing) = calls.iter_mut().find(|r| r.id == call.id) {
                        existing.output = None;
                    } else {
                        calls.push(record.clone());
                    }
                    true
                } else {
                    false
                };
                if !updated {
                    self.view
                        .steps
                        .push(TurnStep::ToolGroup { calls: vec![record] });
                    self.active_tool_group_open = true;
                }
            }
            AgentEvent::ApprovalRequested {
                call_id, summary, ..
            } => {
                self.view.phase = TurnPhase::AwaitingApproval;
                if !self
                    .view
                    .pending_approvals
                    .iter()
                    .any(|p| p.call_id == *call_id)
                {
                    self.view.pending_approvals.push(PendingApprovalView {
                        call_id: call_id.clone(),
                        summary: summary.clone(),
                    });
                }
            }
            AgentEvent::ToolFinished { record, .. } => {
                self.view
                    .pending_approvals
                    .retain(|p| p.call_id != record.id);
                if record.name == "update_todos" {
                    if !record.is_error {
                        let raw = record.output.as_deref().unwrap_or(&record.arguments);
                        if let Some((todos, focus)) = parse_todos_payload(raw) {
                            self.view.todos = todos;
                            self.view.focus = focus;
                        }
                    }
                    let any_running = self.view.steps.iter().any(|s| match s {
                        TurnStep::ToolGroup { calls } => calls.iter().any(|r| r.output.is_none()),
                        _ => false,
                    });
                    if !any_running && self.view.pending_approvals.is_empty() {
                        self.view.phase = TurnPhase::Working;
                    }
                    return;
                }
                let mut updated = false;
                for s in self.view.steps.iter_mut().rev() {
                    if let TurnStep::ToolGroup { calls } = s
                        && let Some(existing) = calls
                            .iter_mut()
                            .find(|r| r.id == record.id && r.output.is_none())
                    {
                        *existing = record.clone();
                        updated = true;
                        break;
                    }
                }
                if !updated {
                    for s in self.view.steps.iter_mut().rev() {
                        if let TurnStep::ToolGroup { calls } = s
                            && let Some(existing) = calls.iter_mut().find(|r| r.id == record.id)
                        {
                            *existing = record.clone();
                            updated = true;
                            break;
                        }
                    }
                }
                if !updated {
                    if let Some(TurnStep::ToolGroup { calls }) = self.view.steps.last_mut() {
                        calls.push(record.clone());
                    } else {
                        self.view.steps.push(TurnStep::ToolGroup {
                            calls: vec![record.clone()],
                        });
                        self.active_tool_group_open = true;
                    }
                }
                for item in extract_media_from_tool_record(record) {
                    if !self.view.media.iter().any(|m| m.id == item.id) {
                        self.view.media.push(item);
                    }
                }
                let any_running = self.view.steps.iter().any(|s| match s {
                    TurnStep::ToolGroup { calls } => calls.iter().any(|r| r.output.is_none()),
                    _ => false,
                });
                self.view.phase = if !self.view.pending_approvals.is_empty() {
                    TurnPhase::AwaitingApproval
                } else if any_running {
                    TurnPhase::ToolRunning
                } else {
                    TurnPhase::Working
                };
            }
            AgentEvent::TurnFinished { thread, .. } => {
                self.finalize_open_thought();
                self.view.pending_approvals.clear();
                self.view.focus = None;
                self.view.phase = TurnPhase::Done;
                if self.view.response_text.is_empty()
                    && let Some(msg) = thread.messages.last()
                    && msg.role == MessageRole::Assistant
                    && !msg.content.trim().is_empty()
                {
                    self.view.response_text = msg.content.clone();
                    self.view.media = msg.media.clone();
                }
                if self.view.todos.is_empty()
                    && let Some(msg) = thread.messages.last()
                    && msg.role == MessageRole::Assistant
                    && !msg.todos.is_empty()
                {
                    self.view.todos = msg.todos.clone();
                }
            }
            AgentEvent::Steered { .. } => {
                self.finalize_open_thought();
                self.view.pending_approvals.clear();
                self.view.focus = None;
                self.view.phase = TurnPhase::Done;
            }
            AgentEvent::TurnError { error, .. } => {
                self.finalize_open_thought();
                self.view.pending_approvals.clear();
                self.view.focus = None;
                for item in &mut self.view.todos {
                    if item.status == TodoStatus::InProgress {
                        item.status = TodoStatus::Failed;
                    }
                }
                self.view.error = Some(error.clone());
                self.view.phase = TurnPhase::Error;
            }
            AgentEvent::ContextUpdated { .. } | AgentEvent::Usage { .. } => {}
        }
    }

    fn finalize_open_thought(&mut self) {
        if let Some(started) = self.thought_started_at_ms.take() {
            let elapsed = now_ms().saturating_sub(started).max(1);
            let target_idx = self
                .structured_thought_step_idx
                .take()
                .or_else(|| self.view.steps.len().checked_sub(1));
            if let Some(idx) = target_idx
                && let Some(TurnStep::Thought { duration_ms, .. }) = self.view.steps.get_mut(idx)
                && duration_ms.is_none()
            {
                *duration_ms = Some(elapsed);
            }
        } else {
            self.structured_thought_step_idx = None;
        }
        self.structured_thought_open = false;
    }

    fn reparse_round(&mut self) {
        let parsed = mink_llm::parse_think_tags(&self.round_raw, true);
        let closed_thoughts = parsed.closed_thoughts;
        let in_think = parsed.open_thought.is_some();
        let open_thought = parsed.open_thought.unwrap_or_default();
        let response = parsed.response;

        while self.committed_thoughts_in_round < closed_thoughts.len() {
            let text_val = closed_thoughts[self.committed_thoughts_in_round].clone();
            let elapsed = self
                .thought_started_at_ms
                .take()
                .map(|s| now_ms().saturating_sub(s).max(1))
                .unwrap_or(1);
            if matches!(
                self.view.steps.last(),
                Some(TurnStep::Thought {
                    duration_ms: None,
                    ..
                })
            ) {
                if let Some(TurnStep::Thought { text, duration_ms }) = self.view.steps.last_mut() {
                    *text = text_val;
                    *duration_ms = Some(elapsed);
                }
            } else {
                self.view.steps.push(TurnStep::Thought {
                    text: text_val,
                    duration_ms: Some(elapsed),
                });
            }
            self.committed_thoughts_in_round += 1;
            self.current_round_has_thought = true;
        }

        if in_think {
            if self.thought_started_at_ms.is_none() {
                self.thought_started_at_ms = Some(now_ms());
            }
            let open_trimmed = open_thought.trim().to_string();
            if matches!(
                self.view.steps.last(),
                Some(TurnStep::Thought {
                    duration_ms: None,
                    ..
                })
            ) {
                if let Some(TurnStep::Thought { text, .. }) = self.view.steps.last_mut() {
                    *text = open_trimmed;
                }
            } else {
                self.view.steps.push(TurnStep::Thought {
                    text: open_trimmed,
                    duration_ms: None,
                });
            }
            self.current_round_has_thought = true;
            self.view.phase = TurnPhase::Thinking;
        } else {
            let trimmed_resp = response.trim_start();
            if !trimmed_resp.is_empty() {
                self.finalize_open_thought();
                self.current_round_has_response = true;
                self.view.response_text = trimmed_resp.to_string();
                self.view.phase = TurnPhase::Responding;
            } else if self.committed_thoughts_in_round > 0 {
                self.view.phase = TurnPhase::Working;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mink_llm::ToolCall;
    use serde_json::json;

    #[test]
    fn update_todos_updates_view_and_is_hidden_from_steps() {
        let mut p = TurnPresenter::new("t1");
        let args = json!({
            "steps": [
                {"title": "Read file", "status": "done"},
                {"title": "Edit code", "status": "in_progress"},
                {"title": "Run tests", "status": "pending"}
            ],
            "focus": "Editing main.rs"
        });
        p.apply_event(&AgentEvent::ToolStart {
            thread_id: "t1".into(),
            call: ToolCall {
                id: "c1".into(),
                name: "update_todos".into(),
                arguments: args.to_string(),
            },
        });
        assert_eq!(p.view().todos.len(), 3);
        assert_eq!(p.view().todos[1].status, TodoStatus::InProgress);
        assert_eq!(p.view().focus.as_deref(), Some("Editing main.rs"));
        assert!(p.view().steps.is_empty());

        p.apply_event(&AgentEvent::ToolFinished {
            thread_id: "t1".into(),
            record: ToolCallRecord {
                id: "c1".into(),
                name: "update_todos".into(),
                arguments: args.to_string(),
                output: Some(json!({"ok": true, "steps": args["steps"], "focus": "Editing main.rs"}).to_string()),
                is_error: false,
            },
        });
        assert!(p.view().steps.is_empty());
        assert_eq!(p.view().phase, TurnPhase::Working);
    }

    #[test]
    fn turn_error_marks_in_progress_todo_failed_and_clears_focus() {
        let mut p = TurnPresenter::new("t1");
        p.apply_event(&AgentEvent::ToolStart {
            thread_id: "t1".into(),
            call: ToolCall {
                id: "c1".into(),
                name: "update_todos".into(),
                arguments: json!({
                    "steps": [
                        {"title": "Step 1", "status": "done"},
                        {"title": "Step 2", "status": "in_progress"}
                    ],
                    "focus": "Running tests"
                }).to_string(),
            },
        });
        p.apply_event(&AgentEvent::TurnError {
            thread_id: "t1".into(),
            error: "boom".into(),
        });
        assert_eq!(p.view().todos[0].status, TodoStatus::Done);
        assert_eq!(p.view().todos[1].status, TodoStatus::Failed);
        assert!(p.view().focus.is_none());
    }

    #[test]
    fn streaming_inline_code_think_tag_stays_in_response() {
        let mut p = TurnPresenter::new("t1");
        let chunks = [
            "Done — updated parser.\n- Added `sanitize()` (strips `",
            "<think>",
            "` blocks and quotes).\n- All tests pass.",
        ];
        for c in chunks {
            p.apply_event(&AgentEvent::Token {
                thread_id: "t1".into(),
                delta: c.into(),
            });
            assert_eq!(p.view().phase, TurnPhase::Responding);
            assert!(p.view().steps.is_empty());
        }
        assert_eq!(
            p.view().response_text,
            "Done — updated parser.\n- Added `sanitize()` (strips `<think>` blocks and quotes).\n- All tests pass."
        );
    }

    #[test]
    fn streaming_real_thought_and_thought_variant_work() {
        let mut p = TurnPresenter::new("t1");
        for c in ["<thought>plan", "ning</thought>", "Final answer."] {
            p.apply_event(&AgentEvent::Token {
                thread_id: "t1".into(),
                delta: c.into(),
            });
        }
        assert_eq!(p.view().steps.len(), 1);
        assert!(matches!(
            &p.view().steps[0],
            TurnStep::Thought { text, duration_ms: Some(_) } if text == "planning"
        ));
        assert_eq!(p.view().response_text, "Final answer.");
        assert_eq!(p.view().phase, TurnPhase::Responding);
    }

    #[test]
    fn structured_thinking_isolates_literal_tags_and_backticks() {
        let mut p = TurnPresenter::new("t1");
        p.apply_event(&AgentEvent::Thinking {
            thread_id: "t1".into(),
            delta: "Reason about `</think>` and unclosed ` backtick ".into(),
        });
        p.apply_event(&AgentEvent::Thinking {
            thread_id: "t1".into(),
            delta: "plus <tool_call>{\"name\":\"x\"}</tool_call>.".into(),
        });
        assert_eq!(p.view().phase, TurnPhase::Thinking);
        assert!(p.view().response_text.is_empty());

        p.apply_event(&AgentEvent::Token {
            thread_id: "t1".into(),
            delta: "Visible answer mentioning `</think>` and `<tool_call>`.".into(),
        });
        assert_eq!(p.view().steps.len(), 1);
        assert!(matches!(
            &p.view().steps[0],
            TurnStep::Thought { text, duration_ms: Some(_) }
                if text == "Reason about `</think>` and unclosed ` backtick plus <tool_call>{\"name\":\"x\"}</tool_call>."
        ));
        assert_eq!(
            p.view().response_text,
            "Visible answer mentioning `</think>` and `<tool_call>`."
        );
        assert_eq!(p.view().phase, TurnPhase::Responding);
    }
}
