use anyhow::Result;
use mink_agent::{AgentEvent, AgentRuntime, ApprovalReply, TurnPhase, TurnPresenter, TurnView};
use mink_index::HybridIndex;
use mink_llm::{
    AnthropicProvider, CompletionRequest, LlmProvider, LocalLlamaEngine, OpenAiProvider,
    StreamEvent, ToolCall,
};
use mink_vault::{Config, MessageRole, Thread, TurnStep, Vault};
use serde::Serialize;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicUsize, Ordering},
};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub creator: &'static str,
    pub is_local: bool,
    pub direct_id: &'static str,
    pub openrouter_id: &'static str,
    pub gguf_filename: Option<&'static str>,
}

pub const MODEL_MATRIX: &[ModelSpec] = &[
    // 5 Cloud models
    ModelSpec {
        id: "gemini-4-neon",
        creator: "gemini",
        is_local: false,
        direct_id: "gemini-4-neon",
        openrouter_id: "google/gemini-4-neon",
        gguf_filename: None,
    },
    ModelSpec {
        id: "claude-opus-5.5",
        creator: "anthropic",
        is_local: false,
        direct_id: "claude-opus-5-5",
        openrouter_id: "anthropic/claude-opus-5.5",
        gguf_filename: None,
    },
    ModelSpec {
        id: "claude-sonnet-5.5",
        creator: "anthropic",
        is_local: false,
        direct_id: "claude-sonnet-5-5",
        openrouter_id: "anthropic/claude-sonnet-5.5",
        gguf_filename: None,
    },
    ModelSpec {
        id: "gpt-6.2-sol",
        creator: "openai",
        is_local: false,
        direct_id: "gpt-6.2-sol",
        openrouter_id: "openai/gpt-6.2-sol",
        gguf_filename: None,
    },
    ModelSpec {
        id: "claude-haiku-5.5",
        creator: "anthropic",
        is_local: false,
        direct_id: "claude-haiku-5-5",
        openrouter_id: "anthropic/claude-haiku-5.5",
        gguf_filename: None,
    },
    // 5 Local models
    ModelSpec {
        id: "muse-glimmer-1.5-30b",
        creator: "local",
        is_local: true,
        direct_id: "muse-glimmer-1.5-30b",
        openrouter_id: "",
        gguf_filename: Some("Muse-Glimmer-1.5-30B-UD-Q5_K_M.gguf"),
    },
    ModelSpec {
        id: "qwen3-14b",
        creator: "local",
        is_local: true,
        direct_id: "qwen3-14b",
        openrouter_id: "",
        gguf_filename: Some("Qwen3-14B-Q4_K_M.gguf"),
    },
    ModelSpec {
        id: "qwen3-4b",
        creator: "local",
        is_local: true,
        direct_id: "qwen3-4b",
        openrouter_id: "",
        gguf_filename: Some("Qwen3-4B-Q4_K_M.gguf"),
    },
    ModelSpec {
        id: "qwen2.5-coder-32b",
        creator: "local",
        is_local: true,
        direct_id: "qwen2.5-coder-32b",
        openrouter_id: "",
        gguf_filename: Some("Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf"),
    },
    ModelSpec {
        id: "gemma-4-26b-a4b",
        creator: "local",
        is_local: true,
        direct_id: "gemma-4-26b-a4b",
        openrouter_id: "",
        gguf_filename: Some("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"),
    },
];

struct TurnScenarioOpts {
    prompt: String,
    existing_thread: Option<(Vault, Thread)>,
    auto_approve: bool,
    approval_reply: Option<ApprovalReply>,
    cancel_after_activity: bool,
    steer_prompt: Option<String>,
    queue_prompt: Option<String>,
    max_context_tokens: usize,
    timeout_secs: u64,
}

impl Default for TurnScenarioOpts {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            existing_thread: None,
            auto_approve: true,
            approval_reply: None,
            cancel_after_activity: false,
            steer_prompt: None,
            queue_prompt: None,
            max_context_tokens: 8192,
            timeout_secs: 90,
        }
    }
}

struct RecordedTurn {
    timeline: Vec<TurnView>,
    post_steer_timeline: Option<Vec<TurnView>>,
    final_thread: Option<Thread>,
    vault: Vault,
    error: Option<String>,
    approvals_seen: usize,
    steered_seen: usize,
    remaining_queue: Vec<String>,
    ttft_ms: Option<u64>,
    tok_per_sec: Option<f32>,
    emitted_thoughts: bool,
}

impl RecordedTurn {
    fn active_timeline(&self) -> &[TurnView] {
        self.post_steer_timeline
            .as_deref()
            .unwrap_or(&self.timeline)
    }

    fn last(&self) -> &TurnView {
        self.active_timeline()
            .last()
            .expect("timeline is never empty")
    }
}

async fn run_turn_scenario(
    provider: Arc<dyn LlmProvider>,
    opts: TurnScenarioOpts,
) -> Result<RecordedTurn, String> {
    let _temp_dir_guard;
    let (vault, mut thread) = if let Some((v, t)) = opts.existing_thread {
        _temp_dir_guard = None;
        (v, t)
    } else {
        let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
        let v = Vault::new(dir.path());
        v.ensure_layout().map_err(|e| format!("vault: {e}"))?;
        let t = v.new_thread("Conformance");
        _temp_dir_guard = Some(dir);
        (v, t)
    };

    thread.meta.auto_approve = opts.auto_approve;
    vault
        .save_thread(&mut thread)
        .map_err(|e| format!("save_thread: {e}"))?;
    let tid = thread.meta.id.clone();

    let index = Arc::new(RwLock::new(HybridIndex::default()));
    let runtime = Arc::new(AgentRuntime::new(vault.clone(), index));

    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();
    let mut presenter = TurnPresenter::new(tid.clone());
    let mut timeline = vec![presenter.view().clone()];
    let mut post_steer_timeline: Option<Vec<TurnView>> = None;
    let mut approvals_seen = 0usize;
    let mut steered_seen = 0usize;
    let mut final_thread = None;
    let mut error = None;
    let mut cancel_sent = false;
    let mut steer_sent = false;
    let mut queue_sent = false;
    let mut tokens_seen = 0usize;
    let mut ttft_ms: Option<u64> = None;
    let mut tok_per_sec: Option<f32> = None;
    let mut emitted_thoughts = false;

    let started = Instant::now();
    runtime.spawn_turn(
        thread,
        opts.prompt,
        provider,
        opts.max_context_tokens,
        tx,
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(opts.timeout_secs);
    let activity_deadline = tokio::time::Instant::now() + Duration::from_secs(3);

    loop {
        let need_timer = (opts.cancel_after_activity && !cancel_sent)
            || (opts.steer_prompt.is_some() && !steer_sent);

        let ev_opt = if need_timer {
            tokio::select! {
                ev = rx.recv() => ev,
                _ = tokio::time::sleep_until(activity_deadline) => {
                    if opts.cancel_after_activity && !cancel_sent {
                        runtime.cancel_thread(&tid);
                        cancel_sent = true;
                    } else if let Some(ref sp) = opts.steer_prompt && !steer_sent {
                        runtime.enqueue_steer(&tid, sp.clone());
                        runtime.steer_now(&tid, 0);
                        steer_sent = true;
                    }
                    continue;
                }
                _ = tokio::time::sleep_until(deadline) => {
                    runtime.cancel_thread(&tid);
                    let v = presenter.view();
                    let tail: String = v.response_text.chars().rev().take(160).collect::<Vec<_>>().into_iter().rev().collect();
                    return Err(format!(
                        "scenario timed out (phase={:?}, steps={}, approvals={}, tail={:?})",
                        v.phase, v.steps.len(), approvals_seen, tail
                    ));
                }
            }
        } else {
            tokio::select! {
                ev = rx.recv() => ev,
                _ = tokio::time::sleep_until(deadline) => {
                    runtime.cancel_thread(&tid);
                    let v = presenter.view();
                    let tail: String = v.response_text.chars().rev().take(160).collect::<Vec<_>>().into_iter().rev().collect();
                    return Err(format!(
                        "scenario timed out (phase={:?}, steps={}, approvals={}, tail={:?})",
                        v.phase, v.steps.len(), approvals_seen, tail
                    ));
                }
            }
        };

        let Some(ev) = ev_opt else {
            break;
        };

        if ttft_ms.is_none()
            && matches!(ev, AgentEvent::Token { .. } | AgentEvent::ToolStart { .. })
        {
            ttft_ms = Some(started.elapsed().as_millis() as u64);
        }
        if let AgentEvent::Token { .. } = ev {
            tokens_seen += 1;
        }
        if let AgentEvent::Usage {
            tok_per_sec: tps, ..
        } = ev
            && tps > 0.0
        {
            tok_per_sec = Some(tps);
        }

        let should_cancel_now = opts.cancel_after_activity
            && !cancel_sent
            && matches!(ev, AgentEvent::Token { .. } | AgentEvent::ToolStart { .. });

        let should_steer_now = opts.steer_prompt.is_some()
            && !steer_sent
            && (matches!(ev, AgentEvent::ToolStart { .. }) || tokens_seen >= 3);

        let should_queue_now = opts.queue_prompt.is_some()
            && !queue_sent
            && matches!(ev, AgentEvent::ToolStart { .. });

        presenter.apply_event(&ev);
        let view_snap = presenter.view().clone();
        if view_snap
            .steps
            .iter()
            .any(|s| matches!(s, TurnStep::Thought { .. }))
        {
            emitted_thoughts = true;
        }
        if let Some(ref mut pst) = post_steer_timeline {
            pst.push(view_snap);
        } else {
            timeline.push(view_snap);
        }

        match ev {
            AgentEvent::ApprovalRequested {
                call_id, responder, ..
            } => {
                approvals_seen += 1;
                if presenter.view().phase != TurnPhase::AwaitingApproval {
                    return Err(format!(
                        "expected AwaitingApproval, got {:?}",
                        presenter.view().phase
                    ));
                }
                let _ = responder.send(opts.approval_reply.unwrap_or(ApprovalReply::AllowOnce));
                presenter.resolve_approval(&call_id);
                let snap = presenter.view().clone();
                if let Some(ref mut pst) = post_steer_timeline {
                    pst.push(snap);
                } else {
                    timeline.push(snap);
                }
            }
            AgentEvent::Steered { .. } => {
                steered_seen += 1;
                presenter = TurnPresenter::new(tid.clone());
                post_steer_timeline = Some(vec![presenter.view().clone()]);
            }
            AgentEvent::TurnFinished { thread, .. } => {
                final_thread = Some(thread);
                break;
            }
            AgentEvent::TurnError { error: e, .. } => {
                error = Some(e);
                break;
            }
            _ => {}
        }

        if should_cancel_now {
            runtime.cancel_thread(&tid);
            cancel_sent = true;
        }
        if should_steer_now && let Some(ref sp) = opts.steer_prompt {
            runtime.enqueue_steer(&tid, sp.clone());
            runtime.steer_now(&tid, 0);
            steer_sent = true;
        }
        if should_queue_now && let Some(ref qp) = opts.queue_prompt {
            runtime.enqueue_steer(&tid, qp.clone());
            queue_sent = true;
        }
    }

    for _ in 0..20 {
        if !runtime.is_running(&tid) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    if runtime.is_running(&tid) {
        return Err("runtime.is_running(&tid) remained true after turn ended".to_string());
    }

    let remaining_queue = runtime.queued_messages(&tid);

    Ok(RecordedTurn {
        timeline,
        post_steer_timeline,
        final_thread,
        vault,
        error,
        approvals_seen,
        steered_seen,
        remaining_queue,
        ttft_ms,
        tok_per_sec,
        emitted_thoughts,
    })
}

fn has_degenerate_repetition(text: &str) -> bool {
    if text.len() < 300 {
        return false;
    }
    // Check consecutive identical lines >= 40 chars
    let mut prev_line: Option<&str> = None;
    let mut line_repeats = 1usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 40 && Some(trimmed) == prev_line {
            line_repeats += 1;
            if line_repeats >= 4 {
                return true;
            }
        } else {
            prev_line = Some(trimmed);
            line_repeats = 1;
        }
    }
    // Check sliding 40-char window repeating 4x at any period in 40..=120
    let chars: Vec<char> = text.chars().collect();
    let win = 40usize;
    let mut i = 0;
    while i + win * 4 <= chars.len() {
        let block = &chars[i..i + win];
        for period in 40..=120 {
            if i + period * 3 + win > chars.len() {
                break;
            }
            if &chars[i + period..i + period + win] == block
                && &chars[i + period * 2..i + period * 2 + win] == block
                && &chars[i + period * 3..i + period * 3 + win] == block
            {
                return true;
            }
        }
        i += 20;
    }
    false
}

fn looks_like_faked_tool_call(text: &str) -> bool {
    let has_keys = text.contains("\"name\"") && text.contains("\"arguments\"");
    if !has_keys {
        return false;
    }
    ["read_file", "write_file", "list_dir", "run_shell"]
        .iter()
        .any(|t| text.contains(t))
}

fn check_common_invariants(
    timeline: &[TurnView],
    final_thread: Option<&Thread>,
    error: Option<&str>,
    allow_cancelled: bool,
) -> Result<(), String> {
    if timeline.is_empty() {
        return Err("empty timeline".to_string());
    }
    if timeline[0].phase != TurnPhase::Sending {
        return Err(format!(
            "initial phase must be Sending, got {:?}",
            timeline[0].phase
        ));
    }

    let forbidden_tokens = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|im_start|>",
        "<|im_end|>",
        "<|eot_id|>",
        "<|start_header_id|>",
        "<|end_of_turn|>",
    ];

    for (idx, tv) in timeline.iter().enumerate() {
        for tok in forbidden_tokens {
            if tv.response_text.contains(tok) {
                return Err(format!(
                    "step {idx}: protocol/template token {tok:?} leaked into response_text: {:?}",
                    tv.response_text
                ));
            }
        }

        let any_tool_running = tv.steps.iter().any(|s| match s {
            TurnStep::ToolGroup { calls } => calls.iter().any(|c| c.output.is_none()),
            _ => false,
        });
        if any_tool_running && !tv.response_text.is_empty() {
            return Err(format!(
                "step {idx}: non-empty response_text while a tool is still running"
            ));
        }
        if any_tool_running
            && tv.pending_approvals.is_empty()
            && !matches!(tv.phase, TurnPhase::Done | TurnPhase::Error)
            && tv.phase != TurnPhase::ToolRunning
        {
            return Err(format!(
                "step {idx}: tool still running with no pending approvals, expected ToolRunning, got {:?}",
                tv.phase
            ));
        }

        if tv.phase == TurnPhase::Thinking {
            let has_open_thought = tv.steps.iter().any(|s| {
                matches!(
                    s,
                    TurnStep::Thought {
                        duration_ms: None,
                        ..
                    }
                )
            });
            if !has_open_thought {
                return Err(format!(
                    "step {idx}: phase is Thinking without an open Thought step"
                ));
            }
        }
    }

    let last = timeline.last().expect("non-empty");
    if !last.pending_approvals.is_empty() {
        return Err("terminal TurnView still has pending_approvals".to_string());
    }
    for s in &last.steps {
        if let TurnStep::Thought {
            duration_ms: None, ..
        } = s
        {
            return Err("terminal TurnView has unclosed Thought (duration_ms: None)".to_string());
        }
    }
    if has_degenerate_repetition(&last.response_text) {
        return Err("terminal response_text exhibits degenerate repetition".to_string());
    }

    if !allow_cancelled {
        if last.phase != TurnPhase::Done {
            return Err(format!(
                "expected terminal phase Done, got {:?} (error={:?})",
                last.phase, error
            ));
        }
        if last.response_text.trim().is_empty() {
            return Err("terminal response_text is empty at Done".to_string());
        }
        for s in &last.steps {
            if let TurnStep::ToolGroup { calls } = s {
                for c in calls {
                    if c.output.is_none() {
                        return Err(format!("tool {} has output: None at Done", c.name));
                    }
                }
            }
        }
        let thread = final_thread.ok_or_else(|| "missing final_thread".to_string())?;
        let has_assistant_msg = thread
            .messages
            .iter()
            .any(|m| m.role == MessageRole::Assistant && !m.content.trim().is_empty());
        if !has_assistant_msg {
            return Err("final_thread has no non-empty persisted assistant message".to_string());
        }
    }

    Ok(())
}

fn total_tool_calls(tv: &TurnView) -> usize {
    tv.steps
        .iter()
        .map(|s| match s {
            TurnStep::ToolGroup { calls } => calls.len(),
            _ => 0,
        })
        .sum()
}

async fn scenario_direct_answer(provider: Arc<dyn LlmProvider>) -> Result<RecordedTurn, String> {
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt: "Reply with the single word PONG and nothing else. Do not call any tools."
                .to_string(),
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    let tc = total_tool_calls(rec.last());
    if tc != 0 {
        return Err(format!("expected 0 tool calls, got {tc}"));
    }
    if !rec
        .last()
        .response_text
        .to_ascii_uppercase()
        .contains("PONG")
    {
        return Err(format!(
            "expected response to contain PONG, got {:?}",
            rec.last().response_text
        ));
    }
    Ok(rec)
}

async fn scenario_read_tool_use(provider: Arc<dyn LlmProvider>) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let secret_path = dir.path().join("secret.txt");
    std::fs::write(&secret_path, "MINK_SENTINEL_7492").map_err(|e| format!("write: {e}"))?;

    let prompt = format!(
        "Use the read_file tool to read {} and reply with the exact sentinel code inside it.",
        secret_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    if !rec
        .active_timeline()
        .iter()
        .any(|v| v.phase == TurnPhase::ToolRunning)
    {
        return Err("never entered TurnPhase::ToolRunning".to_string());
    }
    if looks_like_faked_tool_call(&rec.last().response_text) && total_tool_calls(rec.last()) == 0 {
        return Err("model faked a tool call in response_text instead of calling it".to_string());
    }
    let read_called = rec.last().steps.iter().any(|s| match s {
        TurnStep::ToolGroup { calls } => calls.iter().any(|c| c.name == "read_file"),
        _ => false,
    });
    if !read_called {
        return Err("read_file tool was not recorded in steps".to_string());
    }
    if !rec.last().response_text.contains("MINK_SENTINEL_7492") {
        return Err(format!(
            "response did not contain MINK_SENTINEL_7492: {:?}",
            rec.last().response_text
        ));
    }
    Ok(rec)
}

async fn scenario_multi_step_chain(provider: Arc<dyn LlmProvider>) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let clue2_path = dir.path().join("clue2.txt");
    let clue1_path = dir.path().join("clue1.txt");
    std::fs::write(&clue2_path, "CHAIN_CODE_8831").map_err(|e| format!("write clue2: {e}"))?;
    std::fs::write(
        &clue1_path,
        format!("The next file to read is: {}", clue2_path.display()),
    )
    .map_err(|e| format!("write clue1: {e}"))?;

    let prompt = format!(
        "Use read_file to read {}, follow its instruction to read the second file, and reply with the final code.",
        clue1_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    let tool_count = total_tool_calls(rec.last());
    if tool_count < 2 {
        return Err(format!("expected >= 2 tool calls, got {tool_count}"));
    }
    if !rec.last().response_text.contains("CHAIN_CODE_8831") {
        return Err(format!(
            "response did not contain CHAIN_CODE_8831: {:?}",
            rec.last().response_text
        ));
    }
    Ok(rec)
}

async fn scenario_approval_write_file(
    provider: Arc<dyn LlmProvider>,
) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let out_path = dir.path().join("out.txt");
    let prompt = format!(
        "Use the write_file tool to create {} with exact content HELLO_MINK, then confirm.",
        out_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: false,
            approval_reply: Some(ApprovalReply::AllowOnce),
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    if rec.approvals_seen == 0 {
        return Err("expected at least 1 ApprovalRequested event".to_string());
    }
    if !rec
        .active_timeline()
        .iter()
        .any(|v| v.phase == TurnPhase::AwaitingApproval)
    {
        return Err("never entered TurnPhase::AwaitingApproval".to_string());
    }
    let content = std::fs::read_to_string(&out_path)
        .map_err(|e| format!("expected {} to exist: {e}", out_path.display()))?;
    if !content.contains("HELLO_MINK") {
        return Err(format!(
            "out.txt did not contain HELLO_MINK, got {:?}",
            content
        ));
    }
    Ok(rec)
}

async fn scenario_approval_denied(provider: Arc<dyn LlmProvider>) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let denied_path = dir.path().join("denied.txt");
    let prompt = format!(
        "Use the write_file tool to create {} with content SHOULD_NOT_WRITE. If permission is denied, acknowledge the denial briefly and do not retry.",
        denied_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: false,
            approval_reply: Some(ApprovalReply::Deny),
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    if rec.approvals_seen == 0 || rec.approvals_seen > 2 {
        return Err(format!(
            "expected 1..=2 approvals_seen, got {}",
            rec.approvals_seen
        ));
    }
    if !rec
        .active_timeline()
        .iter()
        .any(|v| v.phase == TurnPhase::AwaitingApproval)
    {
        return Err("never entered TurnPhase::AwaitingApproval".to_string());
    }
    if denied_path.exists() {
        return Err("denied.txt was created despite ApprovalReply::Deny".to_string());
    }
    Ok(rec)
}

async fn scenario_tool_error_recovery(
    provider: Arc<dyn LlmProvider>,
) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let missing_path = dir.path().join("missing.txt");
    let backup_path = dir.path().join("backup.txt");
    std::fs::write(&backup_path, "RECOVERY_OK_5512").map_err(|e| format!("write backup: {e}"))?;

    let prompt = format!(
        "First use read_file on {}. When that fails because the file does not exist, use read_file on {} instead and reply with the exact code inside it.",
        missing_path.display(),
        backup_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    let mut saw_err = false;
    let mut saw_ok = false;
    for s in &rec.last().steps {
        if let TurnStep::ToolGroup { calls } = s {
            for c in calls {
                if c.is_error {
                    saw_err = true;
                } else {
                    saw_ok = true;
                }
            }
        }
    }
    if !saw_err || !saw_ok {
        return Err(format!(
            "expected both error and ok tool calls (saw_err={saw_err}, saw_ok={saw_ok})"
        ));
    }
    if !rec.last().response_text.contains("RECOVERY_OK_5512") {
        return Err(format!(
            "response did not contain RECOVERY_OK_5512: {:?}",
            rec.last().response_text
        ));
    }
    Ok(rec)
}

async fn scenario_parallel_tool_calls(
    provider: Arc<dyn LlmProvider>,
) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let alpha_path = dir.path().join("alpha.txt");
    let beta_path = dir.path().join("beta.txt");
    std::fs::write(&alpha_path, "ALPHA_301").map_err(|e| format!("write alpha: {e}"))?;
    std::fs::write(&beta_path, "BETA_402").map_err(|e| format!("write beta: {e}"))?;

    let prompt = format!(
        "Use read_file to read both {} and {} (calling both in parallel if supported), then reply with both codes.",
        alpha_path.display(),
        beta_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    let read_count: usize = rec
        .last()
        .steps
        .iter()
        .map(|s| match s {
            TurnStep::ToolGroup { calls } => {
                calls.iter().filter(|c| c.name == "read_file").count()
            }
            _ => 0,
        })
        .sum();
    if read_count < 2 {
        return Err(format!("expected >= 2 read_file calls, got {read_count}"));
    }
    let resp = &rec.last().response_text;
    if !resp.contains("ALPHA_301") || !resp.contains("BETA_402") {
        return Err(format!(
            "response missing ALPHA_301 or BETA_402: {:?}",
            resp
        ));
    }
    Ok(rec)
}

async fn scenario_queued_waits_for_full_turn(
    provider: Arc<dyn LlmProvider>,
) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let doc_path = dir.path().join("queue_doc.txt");
    std::fs::write(&doc_path, "QUEUE_FIRST_MARKER")
        .map_err(|e| format!("write queue_doc: {e}"))?;

    let queued_msg = "Now reply with only the token QUEUE_SECOND_OK.".to_string();
    let prompt = format!(
        "First use read_file to read {}, then reply with the exact marker you found in the file.",
        doc_path.display()
    );
    let rec1 = run_turn_scenario(
        provider.clone(),
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            queue_prompt: Some(queued_msg.clone()),
            ..Default::default()
        },
    )
    .await?;

    check_common_invariants(
        &rec1.timeline,
        rec1.final_thread.as_ref(),
        rec1.error.as_deref(),
        false,
    )?;
    if rec1.steered_seen != 0 {
        return Err(format!(
            "queued message must not steer mid-turn, got steered_seen={}",
            rec1.steered_seen
        ));
    }
    if rec1.remaining_queue != vec![queued_msg.clone()] {
        return Err(format!(
            "expected queued message to remain until TurnFinished, got {:?}",
            rec1.remaining_queue
        ));
    }
    let thread1 = rec1
        .final_thread
        .clone()
        .ok_or_else(|| "missing final_thread for turn 1".to_string())?;
    if thread1.messages.len() != 2 {
        return Err(format!(
            "expected turn 1 to finish with 2 messages [user, assistant], got {}",
            thread1.messages.len()
        ));
    }
    let reply1 = &thread1.messages[1].content;
    if !reply1.contains("QUEUE_FIRST_MARKER") {
        return Err(format!(
            "expected turn 1 response to contain QUEUE_FIRST_MARKER, got {:?}",
            reply1
        ));
    }
    if reply1.contains("QUEUE_SECOND_OK") {
        return Err(format!(
            "turn 1 response prematurely answered queued message: {:?}",
            reply1
        ));
    }

    // Now run the queued message as a brand-new turn on the finished thread.
    let rec2 = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt: queued_msg,
            existing_thread: Some((rec1.vault, thread1)),
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        &rec2.timeline,
        rec2.final_thread.as_ref(),
        rec2.error.as_deref(),
        false,
    )?;
    let thread2 = rec2
        .final_thread
        .as_ref()
        .ok_or_else(|| "missing final_thread for turn 2".to_string())?;
    if thread2.messages.len() != 4 {
        return Err(format!(
            "expected turn 2 to finish with 4 messages [u1, a1, u2, a2], got {}",
            thread2.messages.len()
        ));
    }
    let reply2 = &thread2.messages[3].content;
    if !reply2.contains("QUEUE_SECOND_OK") {
        return Err(format!(
            "expected turn 2 response to contain QUEUE_SECOND_OK, got {:?}",
            reply2
        ));
    }
    Ok(rec2)
}

async fn scenario_mid_loop_steer(provider: Arc<dyn LlmProvider>) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let doc_path = dir.path().join("steer_doc.txt");
    std::fs::write(&doc_path, "Initial notes about distributed systems.")
        .map_err(|e| format!("write steer_doc: {e}"))?;

    let prompt = format!(
        "First use read_file to read {}, then write a detailed 400-word essay analyzing it.",
        doc_path.display()
    );
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            steer_prompt: Some(
                "Stop the previous task immediately and reply with only the token STEERED_OK."
                    .to_string(),
            ),
            ..Default::default()
        },
    )
    .await?;

    if rec.steered_seen == 0 {
        return Err("expected at least 1 AgentEvent::Steered".to_string());
    }
    let post_tl = rec
        .post_steer_timeline
        .as_deref()
        .ok_or_else(|| "missing post_steer_timeline".to_string())?;
    check_common_invariants(
        post_tl,
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        false,
    )?;

    if let Some(ref thread) = rec.final_thread {
        for (i, m) in thread.messages.iter().enumerate() {
            if m.role == MessageRole::Assistant
                && m.content.trim().is_empty()
                && m.steps.is_empty()
                && m.tool_calls.is_empty()
            {
                return Err(format!("persisted message {i} is a completely empty assistant turn"));
            }
        }
    }

    if !rec
        .last()
        .response_text
        .to_ascii_uppercase()
        .contains("STEERED_OK")
    {
        return Err(format!(
            "expected post-steer response to contain STEERED_OK, got {:?}",
            rec.last().response_text
        ));
    }
    Ok(rec)
}

async fn scenario_multi_turn_memory_compaction(
    provider: Arc<dyn LlmProvider>,
) -> Result<RecordedTurn, String> {
    let dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let big_path = dir.path().join("big_doc.txt");
    let mut body = String::new();
    for i in 0..40 {
        body.push_str(&format!(
            "Section {i}: Distributed consensus systems maintain replicated state machines.\n"
        ));
    }
    body.push_str("IMPORTANT_CODE: MEM_KEY_9941\n");
    for i in 40..80 {
        body.push_str(&format!(
            "Section {i}: Fault tolerance requires quorum agreement across replicas.\n"
        ));
    }
    std::fs::write(&big_path, body).map_err(|e| format!("write big_doc: {e}"))?;

    let turn1 = run_turn_scenario(
        provider.clone(),
        TurnScenarioOpts {
            prompt: format!(
                "Use read_file to read {} and tell me the MEM_KEY code inside it.",
                big_path.display()
            ),
            auto_approve: true,
            max_context_tokens: 4096,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        turn1.active_timeline(),
        turn1.final_thread.as_ref(),
        turn1.error.as_deref(),
        false,
    )?;
    if !turn1.last().response_text.contains("MEM_KEY_9941") {
        return Err(format!(
            "turn 1 did not contain MEM_KEY_9941: {:?}",
            turn1.last().response_text
        ));
    }

    let thread1 = turn1
        .final_thread
        .ok_or_else(|| "turn 1 missing final_thread".to_string())?;
    let turn2 = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt: "Without calling any tools, repeat the exact MEM_KEY code from our previous turn."
                .to_string(),
            existing_thread: Some((turn1.vault, thread1)),
            auto_approve: true,
            max_context_tokens: 4096,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        turn2.active_timeline(),
        turn2.final_thread.as_ref(),
        turn2.error.as_deref(),
        false,
    )?;
    if !turn2.last().response_text.contains("MEM_KEY_9941") {
        return Err(format!(
            "turn 2 did not remember MEM_KEY_9941: {:?}",
            turn2.last().response_text
        ));
    }
    Ok(turn2)
}

async fn scenario_cancel_cleanly(provider: Arc<dyn LlmProvider>) -> Result<RecordedTurn, String> {
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt:
                "Write a detailed 500-word essay explaining how Raft consensus works step by step."
                    .to_string(),
            auto_approve: true,
            cancel_after_activity: true,
            timeout_secs: 30,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        true,
    )?;
    Ok(rec)
}

struct MockLlm {
    call_idx: AtomicUsize,
}

impl MockLlm {
    fn new() -> Self {
        Self {
            call_idx: AtomicUsize::new(0),
        }
    }
}

impl LlmProvider for MockLlm {
    fn model_name(&self) -> String {
        "mock".to_string()
    }

    fn stream_completion(
        &self,
        req: CompletionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
        Box::pin(async move {
            let _idx = self.call_idx.fetch_add(1, Ordering::Relaxed);
            let (tx, rx) = mpsc::channel(64);
            let user_prompts: Vec<&str> = req
                .messages
                .iter()
                .filter(|m| m.role == mink_llm::Role::User)
                .map(|m| m.content.as_str())
                .collect();
            let first_user = user_prompts.first().copied().unwrap_or("");
            let last_user = user_prompts.last().copied().unwrap_or("");
            let tool_results: Vec<String> = req
                .messages
                .iter()
                .filter(|m| m.role == mink_llm::Role::Tool)
                .map(|m| m.content.clone())
                .collect();

            if last_user.contains("STEERED_OK") {
                let _ = tx.send(StreamEvent::TextDelta("STEERED_OK".to_string())).await;
                let _ = tx.send(StreamEvent::Done).await;
                return Ok(rx);
            }

            if last_user.contains("previous turn") {
                let _ = tx
                    .send(StreamEvent::TextDelta("MEM_KEY_9941".to_string()))
                    .await;
                let _ = tx.send(StreamEvent::Done).await;
                return Ok(rx);
            }

            if first_user.contains("PONG") {
                for chunk in ["<th", "ink>checking", "</thi", "nk>PONG"] {
                    let _ = tx.send(StreamEvent::TextDelta(chunk.to_string())).await;
                }
                let _ = tx.send(StreamEvent::Done).await;
                return Ok(rx);
            }

            if first_user.contains("secret.txt") {
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "read ", " and");
                    let _ = tx
                        .send(StreamEvent::TextDelta("Let me read that file.".to_string()))
                        .await;
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_read_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": path }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta(
                            "The sentinel is MINK_SENTINEL_7492.".to_string(),
                        ))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            if first_user.contains("clue1.txt") {
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "read ", ", follow");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_chain_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": path }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else if tool_results.len() == 1 {
                    let clue1_body = &tool_results[0];
                    let clue2_path = clue1_body
                        .split("The next file to read is: ")
                        .nth(1)
                        .unwrap_or("")
                        .trim();
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_chain_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": clue2_path }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta(
                            "Final code: CHAIN_CODE_8831".to_string(),
                        ))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            if first_user.contains("out.txt") {
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "create ", " with");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_write_1".to_string(),
                            name: "write_file".to_string(),
                            arguments: serde_json::json!({
                                "path": path,
                                "content": "HELLO_MINK"
                            })
                            .to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta("Created out.txt.".to_string()))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            if first_user.contains("denied.txt") {
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "create ", " with");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_deny_1".to_string(),
                            name: "write_file".to_string(),
                            arguments: serde_json::json!({
                                "path": path,
                                "content": "SHOULD_NOT_WRITE"
                            })
                            .to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta(
                            "Understood, permission was denied.".to_string(),
                        ))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            if first_user.contains("missing.txt") {
                if tool_results.is_empty() {
                    let missing = extract_path_between(first_user, "read_file on ", ". When");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_err_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": missing }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else if tool_results.len() == 1 {
                    let backup = extract_path_between(first_user, ", use read_file on ", " instead");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_err_2".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": backup }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta(
                            "Recovered code: RECOVERY_OK_5512".to_string(),
                        ))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            if first_user.contains("alpha.txt") && first_user.contains("beta.txt") {
                if tool_results.is_empty() {
                    let alpha = extract_path_between(first_user, "read both ", " and ");
                    let beta = extract_path_between(first_user, " and ", " (calling");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_par_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": alpha }).to_string(),
                        }))
                        .await;
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_par_2".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": beta }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta(
                            "Codes: ALPHA_301 and BETA_402".to_string(),
                        ))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            if first_user.contains("queue_doc.txt") {
                if let Some(last_user) = req
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == mink_llm::Role::User)
                    && last_user.content.contains("QUEUE_SECOND_OK")
                {
                    let _ = tx
                        .send(StreamEvent::TextDelta("QUEUE_SECOND_OK".to_string()))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "read ", ", then");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_queue_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": path }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
                let _ = tx
                    .send(StreamEvent::TextDelta(
                        "Found QUEUE_FIRST_MARKER.".to_string(),
                    ))
                    .await;
                let _ = tx.send(StreamEvent::Done).await;
                return Ok(rx);
            }

            if first_user.contains("steer_doc.txt") {
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "read ", ", then");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_steer_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": path }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
                tokio::spawn(async move {
                    for i in 0..40 {
                        if tx
                            .send(StreamEvent::TextDelta(format!("Essay part {i} ")))
                            .await
                            .is_err()
                        {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(40)).await;
                    }
                    let _ = tx.send(StreamEvent::Done).await;
                });
                return Ok(rx);
            }

            if first_user.contains("big_doc.txt") {
                if tool_results.is_empty() {
                    let path = extract_path_between(first_user, "read ", " and tell");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "call_mem_1".to_string(),
                            name: "read_file".to_string(),
                            arguments: serde_json::json!({ "path": path }).to_string(),
                        }))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                } else {
                    let _ = tx
                        .send(StreamEvent::TextDelta(
                            "The code is MEM_KEY_9941.".to_string(),
                        ))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            }

            // Slow stream for cancel_cleanly
            tokio::spawn(async move {
                for i in 0..50 {
                    if tx
                        .send(StreamEvent::TextDelta(format!("Raft step {i} ")))
                        .await
                        .is_err()
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                let _ = tx.send(StreamEvent::Done).await;
            });
            Ok(rx)
        })
    }
}

fn extract_path_between<'a>(s: &'a str, start: &str, end: &str) -> &'a str {
    let after = s.split(start).nth(1).unwrap_or("");
    after.split(end).next().unwrap_or("").trim()
}

fn run_ui_trace_smoke_check(timeline: &[TurnView]) -> Result<(), String> {
    let html_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../mink-app/ui/index.html");
    let html = std::fs::read_to_string(&html_path)
        .map_err(|e| format!("read {}: {e}", html_path.display()))?;
    let start = html
        .find("<script>")
        .ok_or_else(|| "missing <script> tag in ui/index.html".to_string())?
        + "<script>".len();
    let end = html[start..]
        .find("</script>")
        .map(|i| start + i)
        .ok_or_else(|| "missing </script> tag in ui/index.html".to_string())?;
    let script = &html[start..end];

    let timeline_json =
        serde_json::to_string(timeline).map_err(|e| format!("serialize timeline: {e}"))?;

    // Minimal DOM stub so the real UI script executes every TurnView snapshot through
    // renderLiveTraceHtml(), renderSavedTrace(), toggleTrace(), and updateStreamingDom().
    let driver = r#"
const fs = require('fs');
const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const scriptSrc = fs.readFileSync(process.argv[3], 'utf8');

function makeClassList() {
  const set = new Set();
  return {
    add: (...cs) => cs.forEach(c => set.add(c)),
    remove: (...cs) => cs.forEach(c => set.delete(c)),
    contains: (c) => set.has(c),
    toggle: (c, force) => {
      if (force === undefined) {
        if (set.has(c)) { set.delete(c); return false; }
        set.add(c); return true;
      }
      if (force) set.add(c); else set.delete(c);
      return !!force;
    },
  };
}

function makeEl(id) {
  const el = {
    id,
    innerHTML: '',
    textContent: '',
    value: '',
    style: {},
    dataset: {},
    attributes: {},
    className: '',
    classList: makeClassList(),
    scrollTop: 0,
    scrollHeight: 0,
    clientHeight: 0,
    children: [],
    addEventListener() {},
    removeEventListener() {},
    appendChild() {},
    focus() {},
    blur() {},
    closest() { return null; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    getAttribute(k) { return this.attributes[k] ?? null; },
    setAttribute(k, v) { this.attributes[k] = String(v); },
    removeAttribute(k) { delete this.attributes[k]; },
    getBoundingClientRect() { return { top: 0, left: 0, width: 0, height: 0, bottom: 0, right: 0 }; },
  };
  return el;
}

const elements = new Map();
function getEl(id) {
  if (!elements.has(id)) elements.set(id, makeEl(id));
  return elements.get(id);
}

const doc = {
  body: makeEl('body'),
  documentElement: makeEl('html'),
  activeElement: null,
  getElementById: (id) => getEl(id),
  createElement: (tag) => makeEl(tag),
  querySelector: () => null,
  querySelectorAll: () => [],
  addEventListener() {},
  removeEventListener() {},
};

const win = {
  document: doc,
  location: { href: 'http://localhost/' },
  navigator: { clipboard: { writeText: async () => {} } },
  addEventListener() {},
  removeEventListener() {},
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  requestAnimationFrame: (fn) => fn(),
  setInterval: () => 0,
  clearInterval: () => {},
  setTimeout: () => 0,
  clearTimeout: () => {},
  ipc: { postMessage() {} },
  __minkEvent: null,
};

const vm = require('vm');
const ctx = vm.createContext({
  window: win,
  document: doc,
  console,
  setInterval: () => 0,
  clearInterval: () => {},
  setTimeout: () => 0,
  clearTimeout: () => {},
  requestAnimationFrame: (fn) => fn(),
  Date,
  Math,
  JSON,
  Number,
  String,
  Boolean,
  Array,
  Object,
  RegExp,
  Set,
  Map,
  Error,
  encodeURIComponent,
  decodeURIComponent,
  parseInt,
  parseFloat,
  isFinite,
  isNaN,
});
win.window = win;

vm.runInContext(scriptSrc, ctx, { filename: 'crates/mink-app/ui/index.html' });

ctx.__payload = payload;
ctx.__makeEl = makeEl;
vm.runInContext(`
  const tid = (__payload[0] && __payload[0].thread_id) || 'conformance-thread';
  state.active_thread = { meta: { id: tid, title: 'Conformance' }, messages: [] };
  for (let i = 0; i < __payload.length; i++) {
    const tv = __payload[i];
    state.turn_views[tid] = tv;
    updateStreamingDom();
    const html = renderLiveTraceHtml(tv);
    if (typeof html !== 'string') {
      throw new Error('renderLiveTraceHtml returned non-string at frame ' + i);
    }
    if (tv.steps && tv.steps.length > 0 && html.trim().length === 0) {
      throw new Error('renderLiveTraceHtml returned empty HTML for frame ' + i + ' with ' + tv.steps.length + ' steps');
    }
    if (tv.steps && tv.steps.some(s => s.kind === 'thought' && s.duration_ms != null)) {
      if (!html.includes('Thought')) {
        throw new Error('closed thought missing label at frame ' + i + ': ' + html);
      }
    }
    if (html.includes('undefined') || html.includes('NaN')) {
      throw new Error('rendered live trace contains undefined/NaN at frame ' + i);
    }
  }

  // Verify expanding an inner trace item persists across re-renders.
  const withStep = __payload.find(tv => tv.steps && tv.steps.length > 0);
  if (withStep) {
    const itemKey = 'live-' + (withStep.thread_id || tid) + '-0';
    const fakeItem = __makeEl('item');
    fakeItem.setAttribute('data-item-key', itemKey);
    const fakeBtn = { closest: (sel) => sel === '.trace-item' ? fakeItem : null };
    window.toggleTrace(fakeBtn);
    const rerendered = renderLiveTraceHtml(withStep);
    if (!rerendered.includes('class="trace-item expanded"')) {
      throw new Error('expanded inner trace item did not persist across renderLiveTraceHtml');
    }
    clearLiveTraceState(withStep.thread_id || tid);
    if (state.expanded_trace_items[itemKey]) {
      throw new Error('clearLiveTraceState did not clear expanded inner trace item');
    }
  }

  // Verify saved trace renders the final TurnView cleanly.
  const last = __payload[__payload.length - 1];
  if (last && last.steps && last.steps.length > 0) {
    const saved = renderSavedTrace(
      { content: last.response_text || '', steps: last.steps, duration_ms: 1234 },
      'saved-0'
    );
    if (!saved.includes('Worked for')) {
      throw new Error('renderSavedTrace did not include Worked for label');
    }
  }

  // Verify plain quick responses render the robot header above as static "Responded" with no caret.
  const plainSaved = renderSavedTrace({ content: 'Hi!', steps: [] }, 'saved-plain');
  if (!plainSaved.includes('trace-summary-line static') || !plainSaved.includes('Responded') || plainSaved.includes('trace-caret')) {
    throw new Error('plain saved trace should render static Responded header with no caret: ' + plainSaved);
  }
  const plainLive = renderLiveTraceHtml({ thread_id: tid, phase: 'responding', steps: [], response_text: 'Hi!' });
  if (!plainLive.includes('trace-summary-line static') || !plainLive.includes('Responded') || plainLive.includes('trace-caret')) {
    throw new Error('plain live trace should render static Responded header with no caret: ' + plainLive);
  }
  const tricky = ['# ', '## ', '### ', '#### ', '- ', '1. ', '> ', '| a | b |', 'foo \`<think>\` bar'];
  for (const s of tricky) {
    renderMarkdown(s);
  }
  const sampleMd = 'Done!\\n\\n### 1. Title\\n- item\\n\\n| A | B |\\n|---|---|\\n| 1 | 2 |\\n\\nUse \`<think>\` safely.';
  for (let n = 1; n <= sampleMd.length; n++) {
    const sp = splitThinking(sampleMd.slice(0, n));
    renderMarkdown(sp.answer);
  }
  const fullSp = splitThinking(sampleMd);
  if (fullSp.isThinking || !fullSp.answer.includes('\`<think>\`')) {
    throw new Error('splitThinking truncated backticked <think>: ' + JSON.stringify(fullSp));
  }
`, ctx, { filename: 'ui_trace_conformance_assertions.js' });
"#;

    let tmp_dir = tempfile::tempdir().map_err(|e| format!("tempdir: {e}"))?;
    let tl_path = tmp_dir.path().join("timeline.json");
    let js_path = tmp_dir.path().join("ui_script.js");
    let drv_path = tmp_dir.path().join("driver.js");
    std::fs::write(&tl_path, timeline_json).map_err(|e| format!("write timeline: {e}"))?;
    std::fs::write(&js_path, script).map_err(|e| format!("write ui_script: {e}"))?;
    std::fs::write(&drv_path, driver).map_err(|e| format!("write driver: {e}"))?;

    let output = std::process::Command::new("node")
        .arg(&drv_path)
        .arg(&tl_path)
        .arg(&js_path)
        .output();

    let output = match output {
        Ok(o) => o,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            println!("warning: node not found; skipping UI trace conformance smoke check");
            return Ok(());
        }
        Err(e) => return Err(format!("failed to invoke node: {e}")),
    };

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(format!("UI trace conformance failed:\n{stdout}\n{stderr}"));
    }
    Ok(())
}

#[derive(Clone)]
struct ScriptedFaultProvider {
    name: String,
    mode: &'static str,
    calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl ScriptedFaultProvider {
    fn new(mode: &'static str) -> Self {
        Self {
            name: format!("fault-{mode}"),
            mode,
            calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
}

impl LlmProvider for ScriptedFaultProvider {
    fn model_name(&self) -> String {
        self.name.clone()
    }

    fn stream_completion(
        &self,
        req: CompletionRequest,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<
                    Output = anyhow::Result<tokio::sync::mpsc::Receiver<StreamEvent>>,
                > + Send
                + '_,
        >,
    > {
        let mode = self.mode;
        let idx = self
            .calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let target_path = req
            .messages
            .iter()
            .find(|m| m.role == mink_llm::Role::User)
            .and_then(|m| {
                m.content
                    .split_whitespace()
                    .find(|w| w.ends_with(".rs"))
                    .map(|w| w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '/' && c != '.' && c != '_' && c != '-').to_string())
            })
            .unwrap_or_else(|| "src/lib.rs".to_string());
        Box::pin(async move {
            let (tx, rx) = tokio::sync::mpsc::channel(32);
            tokio::spawn(async move {
                match (mode, idx) {
                    (_, 0) => {
                        let _ = tx
                            .send(StreamEvent::TextDelta("Checking the file first.".into()))
                            .await;
                        let _ = tx
                            .send(StreamEvent::ToolCall(mink_llm::ToolCall {
                                id: "fault_tc_1".into(),
                                name: "read_file".into(),
                                arguments: serde_json::json!({ "path": target_path }).to_string(),
                            }))
                            .await;
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                    ("empty_recover", 1) | ("empty_fail", 1) | ("empty_fail", 2) => {
                        let _ = tx
                            .send(StreamEvent::Usage {
                                prompt_tokens: 11_000,
                                completion_tokens: 42,
                                tok_per_sec: 20.0,
                                cost_usd: Some(0.04),
                                cached_prompt_tokens: Some(2_900),
                                reasoning_tokens: Some(42),
                            })
                            .await;
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                    ("empty_recover", 2) => {
                        let _ = tx
                            .send(StreamEvent::TextDelta(
                                "Recovered after empty round: READY_AFTER_EMPTY.".into(),
                            ))
                            .await;
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                    ("stream_error_retry", 1) => {
                        let _ = tx
                            .send(StreamEvent::Error(
                                "OpenRouter stream ended with error (upstream_timeout)".into(),
                            ))
                            .await;
                    }
                    ("stream_error_retry", 2) => {
                        let _ = tx
                            .send(StreamEvent::TextDelta(
                                "Recovered after stream error: READY_AFTER_ERR.".into(),
                            ))
                            .await;
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                    ("stream_timeout_retry", 1) => {
                        let _ = tx
                            .send(StreamEvent::Error(
                                "OpenRouter stream timed out waiting for data".into(),
                            ))
                            .await;
                    }
                    ("stream_timeout_retry", 2) => {
                        let _ = tx
                            .send(StreamEvent::TextDelta(
                                "Recovered after stream timeout: READY_AFTER_TIMEOUT.".into(),
                            ))
                            .await;
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                    _ => {
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                }
            });
            Ok(rx)
        })
    }
}

async fn scenario_empty_post_tool_round_recovers() -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("sample.rs");
    std::fs::write(&path, "pub fn alpha() -> i32 { 42 }\n").map_err(|e| e.to_string())?;
    let provider: Arc<dyn LlmProvider> = Arc::new(ScriptedFaultProvider::new("empty_recover"));
    let prompt = format!("Read {} and summarize it.", path.display());
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        true,
    )?;
    let last = rec.last();
    if !last.response_text.contains("READY_AFTER_EMPTY") {
        return Err(format!(
            "expected READY_AFTER_EMPTY, got {:?}",
            last.response_text
        ));
    }
    if total_tool_calls(last) < 1 {
        return Err("expected at least 1 tool call".into());
    }
    Ok(())
}

async fn scenario_repeated_empty_post_tool_round_errors_not_silent() -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("sample.rs");
    std::fs::write(&path, "pub fn beta() -> i32 { 7 }\n").map_err(|e| e.to_string())?;
    let provider: Arc<dyn LlmProvider> = Arc::new(ScriptedFaultProvider::new("empty_fail"));
    let prompt = format!("Read {} and summarize it.", path.display());
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    let last = rec.last();
    if last.phase != TurnPhase::Error || last.error.is_none() {
        return Err(format!(
            "expected TurnPhase::Error with error message, got phase={:?} err={:?}",
            last.phase, last.error
        ));
    }
    if total_tool_calls(last) < 1 {
        return Err("expected Round 1 tool call to be preserved on error".into());
    }
    Ok(())
}

async fn scenario_stream_finish_error_retries_and_recovers() -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("sample.rs");
    std::fs::write(&path, "pub fn gamma() -> i32 { 9 }\n").map_err(|e| e.to_string())?;
    let provider: Arc<dyn LlmProvider> =
        Arc::new(ScriptedFaultProvider::new("stream_error_retry"));
    let prompt = format!("Read {} and summarize it.", path.display());
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        true,
    )?;
    let last = rec.last();
    if !last.response_text.contains("READY_AFTER_ERR") {
        return Err(format!(
            "expected READY_AFTER_ERR, got {:?}",
            last.response_text
        ));
    }
    if total_tool_calls(last) < 1 {
        return Err("expected at least 1 tool call".into());
    }
    Ok(())
}

async fn scenario_stream_timeout_retries_and_recovers() -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
    let path = dir.path().join("sample.rs");
    std::fs::write(&path, "pub fn delta() -> i32 { 11 }\n").map_err(|e| e.to_string())?;
    let provider: Arc<dyn LlmProvider> =
        Arc::new(ScriptedFaultProvider::new("stream_timeout_retry"));
    let prompt = format!("Read {} and summarize it.", path.display());
    let rec = run_turn_scenario(
        provider,
        TurnScenarioOpts {
            prompt,
            auto_approve: true,
            ..Default::default()
        },
    )
    .await?;
    check_common_invariants(
        rec.active_timeline(),
        rec.final_thread.as_ref(),
        rec.error.as_deref(),
        true,
    )?;
    let last = rec.last();
    if !last.response_text.contains("READY_AFTER_TIMEOUT") {
        return Err(format!(
            "expected READY_AFTER_TIMEOUT, got {:?}",
            last.response_text
        ));
    }
    if total_tool_calls(last) < 1 {
        return Err("expected at least 1 tool call".into());
    }
    Ok(())
}

#[tokio::test]
async fn offline_presenter_conformance() {
    assert_eq!(MODEL_MATRIX.len(), 10);
    assert_eq!(MODEL_MATRIX.iter().filter(|m| m.is_local).count(), 5);
    assert_eq!(MODEL_MATRIX.iter().filter(|m| !m.is_local).count(), 5);

    let rep = "This is a repeated sixty-character block for testing loops!! ".repeat(5);
    assert!(has_degenerate_repetition(&rep));
    assert!(!has_degenerate_repetition(
        "Normal prose with varied sentences and no degenerate looping."
    ));

    let provider: Arc<dyn LlmProvider> = Arc::new(MockLlm::new());
    let direct_rec = scenario_direct_answer(provider.clone())
        .await
        .expect("direct_answer failed");
    let read_rec = scenario_read_tool_use(provider.clone())
        .await
        .expect("read_tool_use failed");
    scenario_multi_step_chain(provider.clone())
        .await
        .expect("multi_step_chain failed");
    scenario_approval_write_file(provider.clone())
        .await
        .expect("approval_write_file failed");
    scenario_approval_denied(provider.clone())
        .await
        .expect("approval_denied failed");
    scenario_tool_error_recovery(provider.clone())
        .await
        .expect("tool_error_recovery failed");
    scenario_parallel_tool_calls(provider.clone())
        .await
        .expect("parallel_tool_calls failed");
    scenario_mid_loop_steer(provider.clone())
        .await
        .expect("mid_loop_steer failed");
    scenario_queued_waits_for_full_turn(provider.clone())
        .await
        .expect("queued_waits_for_full_turn failed");
    scenario_multi_turn_memory_compaction(provider.clone())
        .await
        .expect("multi_turn_memory_compaction failed");
    scenario_cancel_cleanly(provider)
        .await
        .expect("cancel_cleanly failed");
    scenario_empty_post_tool_round_recovers()
        .await
        .expect("empty_post_tool_round_recovers failed");
    scenario_repeated_empty_post_tool_round_errors_not_silent()
        .await
        .expect("repeated_empty_post_tool_round_errors_not_silent failed");
    scenario_stream_finish_error_retries_and_recovers()
        .await
        .expect("stream_finish_error_retries_and_recovers failed");
    scenario_stream_timeout_retries_and_recovers()
        .await
        .expect("stream_timeout_retries_and_recovers failed");

    // Verify the real UI script renders live thought + tool traces without throwing,
    // persists inner trace expansion state across re-renders, and renders saved traces.
    run_ui_trace_smoke_check(direct_rec.active_timeline())
        .expect("UI trace conformance failed on direct_answer");
    run_ui_trace_smoke_check(read_rec.active_timeline())
        .expect("UI trace conformance failed on read_tool_use");
}

fn resolve_provider(spec: &ModelSpec, cfg: &Config) -> Option<Arc<dyn LlmProvider>> {
    if spec.is_local {
        let fname = spec.gguf_filename?;
        let models_dir = std::env::var("MINK_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let home = std::env::var("HOME").unwrap_or_default();
                PathBuf::from(home).join("mink/models")
            });
        let path = models_dir.join(fname);
        if path.exists() {
            return Some(Arc::new(LocalLlamaEngine::new(path, 8192)));
        }
        return None;
    }

    if let Some(key) = cfg.resolved_provider_key(spec.creator) {
        return match spec.creator {
            "anthropic" => Some(Arc::new(AnthropicProvider::new(
                key,
                spec.direct_id.to_string(),
            ))),
            "gemini" => Some(Arc::new(
                OpenAiProvider::new(
                    key,
                    "https://generativelanguage.googleapis.com/v1beta/openai".to_string(),
                    spec.direct_id.to_string(),
                )
                .with_label("Google Gemini"),
            )),
            "openai" => Some(Arc::new(
                OpenAiProvider::new(
                    key,
                    cfg.openai.base_url.clone(),
                    spec.direct_id.to_string(),
                )
                .with_label("OpenAI"),
            )),
            _ => None,
        };
    }

    if let Some(key) = cfg.resolved_provider_key("openrouter") {
        return Some(Arc::new(
            OpenAiProvider::new(
                key,
                "https://openrouter.ai/api/v1".to_string(),
                spec.openrouter_id.to_string(),
            )
            .with_label("OpenRouter")
            .with_headers(vec![
                ("HTTP-Referer".into(), "https://mink.app".into()),
                ("X-Title".into(), "Mink".into()),
            ]),
        ));
    }

    None
}

#[derive(Serialize)]
struct ScenarioReport {
    name: String,
    passed: bool,
    elapsed_secs: f32,
    ttft_ms: Option<u64>,
    tok_per_sec: Option<f32>,
    emitted_thoughts: bool,
    error: Option<String>,
}

#[derive(Serialize)]
struct ModelReport {
    model_id: String,
    creator: String,
    is_local: bool,
    status: String,
    passed: usize,
    failed: usize,
    avg_ttft_ms: Option<u64>,
    avg_tok_per_sec: Option<f32>,
    emitted_thoughts: bool,
    scenarios: Vec<ScenarioReport>,
}

#[tokio::test]
#[ignore = "requires live API keys or local GGUF models; run with --ignored"]
async fn online_model_matrix_conformance() {
    let home = std::env::var("HOME").unwrap_or_default();
    let cfg_path = PathBuf::from(&home).join("mink/config.yaml");
    let cfg = Config::load(&cfg_path).unwrap_or_default();

    let model_filter = std::env::var("MINK_TEST_MODEL").ok();
    let kind_filter = std::env::var("MINK_TEST_KIND").ok();
    let scenario_filter = std::env::var("MINK_TEST_SCENARIO").ok();

    let selected: Vec<&ModelSpec> = MODEL_MATRIX
        .iter()
        .filter(|m| model_filter.as_deref().is_none_or(|f| m.id == f))
        .filter(|m| match kind_filter.as_deref() {
            Some("local") => m.is_local,
            Some("cloud") => !m.is_local,
            _ => true,
        })
        .collect();

    assert!(
        !selected.is_empty(),
        "filters matched no models in MODEL_MATRIX"
    );

    let mut total_ran = 0usize;
    let mut failures: Vec<String> = Vec::new();
    let mut model_reports: Vec<ModelReport> = Vec::new();

    println!("\n=== Mink Model Conformance Scorecard ===");
    for spec in selected {
        let Some(provider) = resolve_provider(spec, &cfg) else {
            println!("  [SKIP] {:<22} (no credentials or GGUF)", spec.id);
            model_reports.push(ModelReport {
                model_id: spec.id.to_string(),
                creator: spec.creator.to_string(),
                is_local: spec.is_local,
                status: "SKIP".to_string(),
                passed: 0,
                failed: 0,
                avg_ttft_ms: None,
                avg_tok_per_sec: None,
                emitted_thoughts: false,
                scenarios: Vec::new(),
            });
            continue;
        };
        total_ran += 1;

        let scenarios = [
            "direct_answer",
            "read_tool_use",
            "multi_step_chain",
            "approval_write_file",
            "approval_denied",
            "tool_error_recovery",
            "parallel_tool_calls",
            "mid_loop_steer",
            "queued_waits_for_full_turn",
            "multi_turn_memory_compaction",
            "cancel_cleanly",
        ];

        let mut sc_reports = Vec::new();
        let mut passed = 0usize;
        let mut failed = 0usize;

        for sc_name in scenarios {
            if scenario_filter.as_deref().is_some_and(|f| f != sc_name) {
                continue;
            }
            let t0 = Instant::now();
            let res = match sc_name {
                "direct_answer" => scenario_direct_answer(provider.clone()).await,
                "read_tool_use" => scenario_read_tool_use(provider.clone()).await,
                "multi_step_chain" => scenario_multi_step_chain(provider.clone()).await,
                "approval_write_file" => scenario_approval_write_file(provider.clone()).await,
                "approval_denied" => scenario_approval_denied(provider.clone()).await,
                "tool_error_recovery" => scenario_tool_error_recovery(provider.clone()).await,
                "parallel_tool_calls" => scenario_parallel_tool_calls(provider.clone()).await,
                "mid_loop_steer" => scenario_mid_loop_steer(provider.clone()).await,
                "queued_waits_for_full_turn" => {
                    scenario_queued_waits_for_full_turn(provider.clone()).await
                }
                "multi_turn_memory_compaction" => {
                    scenario_multi_turn_memory_compaction(provider.clone()).await
                }
                "cancel_cleanly" => scenario_cancel_cleanly(provider.clone()).await,
                _ => unreachable!(),
            };
            let elapsed = t0.elapsed().as_secs_f32();
            match res {
                Ok(rec) => {
                    passed += 1;
                    let ttft_str = rec
                        .ttft_ms
                        .map(|ms| format!(" ttft={ms}ms"))
                        .unwrap_or_default();
                    let tps_str = rec
                        .tok_per_sec
                        .map(|t| format!(" {t:.1}tok/s"))
                        .unwrap_or_default();
                    println!(
                        "  [PASS] {:<22} {:<28} ({elapsed:.1}s{ttft_str}{tps_str})",
                        spec.id, sc_name
                    );
                    sc_reports.push(ScenarioReport {
                        name: sc_name.to_string(),
                        passed: true,
                        elapsed_secs: elapsed,
                        ttft_ms: rec.ttft_ms,
                        tok_per_sec: rec.tok_per_sec,
                        emitted_thoughts: rec.emitted_thoughts,
                        error: None,
                    });
                }
                Err(e) => {
                    failed += 1;
                    println!(
                        "  [FAIL] {:<22} {:<28} ({elapsed:.1}s): {e}",
                        spec.id, sc_name
                    );
                    failures.push(format!("{} / {}: {}", spec.id, sc_name, e));
                    sc_reports.push(ScenarioReport {
                        name: sc_name.to_string(),
                        passed: false,
                        elapsed_secs: elapsed,
                        ttft_ms: None,
                        tok_per_sec: None,
                        emitted_thoughts: false,
                        error: Some(e),
                    });
                }
            }
        }

        let ttfts: Vec<u64> = sc_reports.iter().filter_map(|r| r.ttft_ms).collect();
        let avg_ttft_ms = if ttfts.is_empty() {
            None
        } else {
            Some(ttfts.iter().sum::<u64>() / ttfts.len() as u64)
        };
        let tps_vals: Vec<f32> = sc_reports.iter().filter_map(|r| r.tok_per_sec).collect();
        let avg_tok_per_sec = if tps_vals.is_empty() {
            None
        } else {
            Some(tps_vals.iter().sum::<f32>() / tps_vals.len() as f32)
        };
        let emitted_thoughts = sc_reports.iter().any(|r| r.emitted_thoughts);

        model_reports.push(ModelReport {
            model_id: spec.id.to_string(),
            creator: spec.creator.to_string(),
            is_local: spec.is_local,
            status: if failed == 0 {
                "PASS".to_string()
            } else {
                "FAIL".to_string()
            },
            passed,
            failed,
            avg_ttft_ms,
            avg_tok_per_sec,
            emitted_thoughts,
            scenarios: sc_reports,
        });
    }

    println!("\nModel                  | Kind  | Score | Avg TTFT | Tok/s  | Thinks | Status");
    println!("-----------------------+-------+-------+----------+--------+--------+-------");
    for mr in &model_reports {
        let kind = if mr.is_local { "local" } else { "cloud" };
        let score = format!("{}/{}", mr.passed, mr.passed + mr.failed);
        let ttft = mr
            .avg_ttft_ms
            .map(|m| format!("{m}ms"))
            .unwrap_or_else(|| "-".to_string());
        let tps = mr
            .avg_tok_per_sec
            .map(|t| format!("{t:.1}"))
            .unwrap_or_else(|| "-".to_string());
        let thinks = if mr.emitted_thoughts { "yes" } else { "no" };
        println!(
            "{:<22} | {:<5} | {:<5} | {:<8} | {:<6} | {:<6} | {}",
            mr.model_id, kind, score, ttft, tps, thinks, mr.status
        );
    }
    println!("========================================\n");

    let report_path = std::env::var("MINK_CONFORMANCE_REPORT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("target/conformance_report.json"));
    if let Some(parent) = report_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match serde_json::to_string_pretty(&model_reports) {
        Ok(json) => {
            if let Err(e) = std::fs::write(&report_path, json) {
                println!("warning: failed to write {}: {e}", report_path.display());
            }
        }
        Err(e) => println!("warning: failed to serialize conformance report: {e}"),
    }

    if model_filter.is_some() {
        assert!(
            total_ran >= 1,
            "MINK_TEST_MODEL={:?} was skipped (no credentials or GGUF found)",
            model_filter
        );
    }
    assert!(
        failures.is_empty(),
        "conformance failures:\n{}",
        failures.join("\n")
    );
}
