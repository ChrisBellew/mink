pub mod turn_view;
pub use turn_view::{PendingApprovalView, TurnPhase, TurnPresenter, TurnView};

use anyhow::Result;
use chrono::Utc;
use mink_index::{HybridIndex, codec};
use mink_llm::{
    ChatMessage, CompletionRequest, LlmProvider, Role, StreamEvent, ToolCall,
    compact_messages_detailed_calibrated, estimate_messages_tokens, estimate_request_tokens,
};
use mink_tools::{
    ApprovalDecision, PolicyContext, PolicyDecision, ToolContext, evaluate_policy,
    evaluate_trust_policy, execute_tool, tool_definitions,
};
use mink_vault::{
    Config, CostBreakdown, Message, MessageRole, Skill, Thread, ToolCallRecord,
    TurnStep, Vault,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalReply {
    AllowOnce,
    AllowForThread,
    Deny,
}

#[derive(Debug, Clone, Copy)]
pub struct TurnOptions {
    pub max_rounds: usize,
    pub max_tokens: usize,
    pub temperature: f32,
}

impl Default for TurnOptions {
    fn default() -> Self {
        Self {
            max_rounds: 64,
            max_tokens: 16_384,
            temperature: 0.2,
        }
    }
}

#[derive(Debug)]
pub enum AgentEvent {
    RoundStarted {
        thread_id: String,
    },
    Thinking {
        thread_id: String,
        delta: String,
    },
    Token {
        thread_id: String,
        delta: String,
    },
    ToolStart {
        thread_id: String,
        call: ToolCall,
    },
    ApprovalRequested {
        thread_id: String,
        call_id: String,
        summary: String,
        responder: oneshot::Sender<ApprovalReply>,
    },
    ToolFinished {
        thread_id: String,
        record: ToolCallRecord,
    },
    ContextUpdated {
        thread_id: String,
        used_tokens: usize,
        max_tokens: usize,
        compacted: bool,
        compaction_count: u32,
    },
    Usage {
        thread_id: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        tok_per_sec: f32,
        cost_usd: Option<f64>,
        cached_prompt_tokens: Option<usize>,
    },
    TurnFinished {
        thread_id: String,
        thread: Thread,
        cancelled: bool,
    },
    Steered {
        thread_id: String,
        thread: Thread,
        queued: Vec<String>,
    },
    TurnError {
        thread_id: String,
        error: String,
    },
}

#[derive(Clone)]
struct TurnControl {
    cancel: Arc<AtomicBool>,
    steer_now: Arc<AtomicBool>,
}

pub struct AgentRuntime {
    pub vault: Vault,
    pub index: Arc<RwLock<HybridIndex>>,
    active_turns: Arc<RwLock<HashMap<String, TurnControl>>>,
    pending_steers: Arc<RwLock<HashMap<String, Vec<String>>>>,
    immediate_steers: Arc<RwLock<HashMap<String, String>>>,
}

impl AgentRuntime {
    pub fn new(vault: Vault, index: Arc<RwLock<HybridIndex>>) -> Self {
        Self {
            vault,
            index,
            active_turns: Arc::new(RwLock::new(HashMap::new())),
            pending_steers: Arc::new(RwLock::new(HashMap::new())),
            immediate_steers: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub fn enqueue_steer(&self, thread_id: &str, text: String) -> Vec<String> {
        if let Ok(mut map) = self.pending_steers.write() {
            let q = map.entry(thread_id.to_string()).or_default();
            q.push(text);
            return q.clone();
        }
        Vec::new()
    }

    pub fn remove_queued(&self, thread_id: &str, index: usize) -> Vec<String> {
        if let Ok(mut map) = self.pending_steers.write()
            && let Some(q) = map.get_mut(thread_id)
        {
            if index < q.len() {
                q.remove(index);
            }
            return q.clone();
        }
        Vec::new()
    }

    pub fn queued_messages(&self, thread_id: &str) -> Vec<String> {
        self.pending_steers
            .read()
            .ok()
            .and_then(|m| m.get(thread_id).cloned())
            .unwrap_or_default()
    }

    pub fn pop_next_queued(&self, thread_id: &str) -> Option<(String, Vec<String>)> {
        pop_next_steer(&self.pending_steers, thread_id)
    }

    pub fn take_queued_at(&self, thread_id: &str, index: usize) -> Option<(String, Vec<String>)> {
        if let Ok(mut map) = self.pending_steers.write()
            && let Some(q) = map.get_mut(thread_id)
            && index < q.len()
        {
            let item = q.remove(index);
            return Some((item, q.clone()));
        }
        None
    }

    pub fn steer_now(&self, thread_id: &str, index: usize) -> bool {
        if let Ok(map) = self.active_turns.read()
            && let Some(ctrl) = map.get(thread_id)
        {
            if let Some((item, _)) = self.take_queued_at(thread_id, index)
                && let Ok(mut imm) = self.immediate_steers.write()
            {
                imm.insert(thread_id.to_string(), item);
            }
            ctrl.steer_now.store(true, Ordering::Relaxed);
            ctrl.cancel.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }

    pub fn is_running(&self, thread_id: &str) -> bool {
        self.active_turns
            .read()
            .map(|m| m.contains_key(thread_id))
            .unwrap_or(false)
    }

    pub fn cancel_thread(&self, thread_id: &str) {
        if let Ok(map) = self.active_turns.read()
            && let Some(ctrl) = map.get(thread_id)
        {
            ctrl.steer_now.store(false, Ordering::Relaxed);
            ctrl.cancel.store(true, Ordering::Relaxed);
        }
    }

    pub fn spawn_turn(
        &self,
        thread: Thread,
        user_input: String,
        provider: Arc<dyn LlmProvider>,
        max_context_tokens: usize,
        event_tx: mpsc::UnboundedSender<AgentEvent>,
    ) {
        self.spawn_turn_with_options(
            thread,
            user_input,
            provider,
            max_context_tokens,
            TurnOptions::default(),
            event_tx,
        );
    }

    pub fn spawn_turn_with_options(
        &self,
        mut thread: Thread,
        user_input: String,
        provider: Arc<dyn LlmProvider>,
        max_context_tokens: usize,
        options: TurnOptions,
        event_tx: mpsc::UnboundedSender<AgentEvent>,
    ) {
        let thread_id = thread.meta.id.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let steer_now = Arc::new(AtomicBool::new(false));
        if let Ok(mut map) = self.active_turns.write() {
            map.insert(
                thread_id.clone(),
                TurnControl {
                    cancel: cancel.clone(),
                    steer_now: steer_now.clone(),
                },
            );
        }

        let vault = self.vault.clone();
        let index = self.index.clone();
        let turns = self.active_turns.clone();
        let steers = self.pending_steers.clone();
        let immediate = self.immediate_steers.clone();

        tokio::spawn(async move {
            let res = run_turn_loop_with_options(
                &vault,
                &index,
                &mut thread,
                user_input,
                provider,
                max_context_tokens,
                cancel,
                steer_now,
                &steers,
                &immediate,
                &event_tx,
                options,
            )
            .await;

            if let Ok(mut map) = turns.write() {
                map.remove(&thread_id);
            }

            match res {
                Ok(cancelled) => {
                    let _ = event_tx.send(AgentEvent::TurnFinished {
                        thread_id: thread_id.clone(),
                        thread,
                        cancelled,
                    });
                }
                Err(e) => {
                    let _ = event_tx.send(AgentEvent::TurnError {
                        thread_id,
                        error: e.to_string(),
                    });
                }
            }
        });
    }
}

fn pop_next_steer(
    steers: &Arc<RwLock<HashMap<String, Vec<String>>>>,
    thread_id: &str,
) -> Option<(String, Vec<String>)> {
    if let Ok(mut map) = steers.write()
        && let Some(q) = map.get_mut(thread_id)
        && !q.is_empty()
    {
        let item = q.remove(0);
        return Some((item, q.clone()));
    }
    None
}

fn pop_immediate_steer(
    immediate: &Arc<RwLock<HashMap<String, String>>>,
    steers: &Arc<RwLock<HashMap<String, Vec<String>>>>,
    thread_id: &str,
) -> Option<(String, Vec<String>)> {
    if let Ok(mut imm) = immediate.write()
        && let Some(item) = imm.remove(thread_id)
    {
        let rem = steers
            .read()
            .ok()
            .and_then(|m| m.get(thread_id).cloned())
            .unwrap_or_default();
        return Some((item, rem));
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn apply_steer(
    vault: &Vault,
    thread: &mut Thread,
    history: &mut Vec<ChatMessage>,
    assistant_msg: &mut Message,
    assistant_idx: &mut Option<usize>,
    total_thinking_ms: &mut u64,
    turn_started: &mut std::time::Instant,
    steered: String,
    remaining_queue: Vec<String>,
    event_tx: &mpsc::UnboundedSender<AgentEvent>,
) -> Result<()> {
    let thread_id = thread.meta.id.clone();
    checkpoint_assistant(
        vault,
        thread,
        assistant_idx,
        assistant_msg,
        *total_thinking_ms,
        turn_started.elapsed().as_millis() as u64,
    )?;
    *assistant_idx = None;
    *assistant_msg = Message {
        role: MessageRole::Assistant,
        content: String::new(),
        timestamp: Utc::now(),
        tool_calls: vec![],
        thinking_ms: None,
        duration_ms: None,
        steps: vec![],
        media: vec![],
        todos: vec![],
        cost_usd: None,
        cost_estimated: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_prompt_tokens: None,
        reasoning_tokens: None,
        cost_breakdown: None,
        error: None,
    };
    *total_thinking_ms = 0;
    *turn_started = std::time::Instant::now();

    thread.messages.push(Message {
        role: MessageRole::User,
        content: steered.clone(),
        timestamp: Utc::now(),
        tool_calls: vec![],
        thinking_ms: None,
        duration_ms: None,
        steps: vec![],
        media: vec![],
        todos: vec![],
        cost_usd: None,
        cost_estimated: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_prompt_tokens: None,
        reasoning_tokens: None,
        cost_breakdown: None,
        error: None,
    });
    history.push(ChatMessage {
        role: Role::User,
        content: steered,
        tool_call_id: None,
        tool_calls: vec![],
    });
    vault.save_thread(thread)?;
    let _ = event_tx.send(AgentEvent::Steered {
        thread_id,
        thread: thread.clone(),
        queued: remaining_queue,
    });
    Ok(())
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
async fn run_turn_loop_with_max_rounds(
    vault: &Vault,
    index: &Arc<RwLock<HybridIndex>>,
    thread: &mut Thread,
    user_input: String,
    provider: Arc<dyn LlmProvider>,
    max_context_tokens: usize,
    cancel: Arc<AtomicBool>,
    steer_now: Arc<AtomicBool>,
    steers: &Arc<RwLock<HashMap<String, Vec<String>>>>,
    immediate: &Arc<RwLock<HashMap<String, String>>>,
    event_tx: &mpsc::UnboundedSender<AgentEvent>,
    max_rounds: usize,
) -> Result<bool> {
    run_turn_loop_with_options(
        vault,
        index,
        thread,
        user_input,
        provider,
        max_context_tokens,
        cancel,
        steer_now,
        steers,
        immediate,
        event_tx,
        TurnOptions {
            max_rounds,
            ..TurnOptions::default()
        },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_turn_loop_with_options(
    vault: &Vault,
    index: &Arc<RwLock<HybridIndex>>,
    thread: &mut Thread,
    user_input: String,
    provider: Arc<dyn LlmProvider>,
    max_context_tokens: usize,
    cancel: Arc<AtomicBool>,
    steer_now: Arc<AtomicBool>,
    steers: &Arc<RwLock<HashMap<String, Vec<String>>>>,
    immediate: &Arc<RwLock<HashMap<String, String>>>,
    event_tx: &mpsc::UnboundedSender<AgentEvent>,
    options: TurnOptions,
) -> Result<bool> {
    let max_rounds = options.max_rounds;
    let thread_id = thread.meta.id.clone();
    if thread.meta.title == "New Thread" || thread.meta.title.trim().is_empty() {
        thread.meta.title = smart_thread_title(&user_input);
    }
    thread.meta.model = Some(provider.model_name());
    thread.messages.push(Message {
        role: MessageRole::User,
        content: user_input.clone(),
        timestamp: Utc::now(),
        tool_calls: vec![],
        thinking_ms: None,
        duration_ms: None,
        steps: vec![],
        media: vec![],
        todos: vec![],
        cost_usd: None,
        cost_estimated: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_prompt_tokens: None,
        reasoning_tokens: None,
        cost_breakdown: None,
        error: None,
    });
    vault.save_thread(thread)?;

    let skills = vault.load_skills().unwrap_or_default();
    let agents_md = vault.read_agents().unwrap_or_default();
    let cfg = Config::load(&vault.config_path()).unwrap_or_default();
    let active_folder = thread
        .meta
        .folder_id
        .as_deref()
        .and_then(|fid| cfg.folders.iter().find(|f| f.id == fid))
        .cloned();
    let mut sys_parts = build_system_prompt_parts(&agents_md, &skills, &user_input);
    if let Some(ref folder) = active_folder {
        sys_parts.system.push_str(&format!(
            "\nActive folder: {} ({})\n",
            folder.name, folder.path
        ));
    }

    let compact_upto = thread
        .meta
        .compact_upto
        .unwrap_or(0)
        .min(thread.messages.len());
    if compact_upto > 0
        && let Some(ref summary) = thread.meta.compact_summary
        && !summary.trim().is_empty()
    {
        sys_parts.summary.push_str(&format!(
            "\n\n[Summary of earlier conversation]\n{}\n",
            summary.trim()
        ));
    }

    let sys_prompt = sys_parts.joined();
    let mut history = vec![ChatMessage {
        role: Role::System,
        content: sys_prompt,
        tool_call_id: None,
        tool_calls: vec![],
    }];
    for m in &thread.messages[compact_upto..] {
        history.push(ChatMessage {
            role: match m.role {
                MessageRole::User => Role::User,
                MessageRole::Assistant => Role::Assistant,
            },
            content: m.content.clone(),
            tool_call_id: None,
            tool_calls: vec![],
        });
    }

    let tools = tool_definitions();
    let mut assistant_msg = Message {
        role: MessageRole::Assistant,
        content: String::new(),
        timestamp: Utc::now(),
        tool_calls: vec![],
        thinking_ms: None,
        duration_ms: None,
        steps: vec![],
        media: vec![],
        todos: vec![],
        cost_usd: None,
        cost_estimated: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_prompt_tokens: None,
        reasoning_tokens: None,
        cost_breakdown: None,
        error: None,
    };

    let mut total_thinking_ms: u64 = 0;
    let mut turn_started = std::time::Instant::now();
    let mut turn_cost_incomplete = false;
    let mut recent_call_counts: HashMap<String, usize> = HashMap::new();
    let mut file_read_counts: HashMap<String, usize> = HashMap::new();
    let mut empty_round_retries: usize = 0;
    let mut assistant_idx: Option<usize> = None;
    let mut hit_round_limit = true;
    let mut compacted_this_turn = false;
    // Calibrates the rough `len/4` estimator against actual `prompt_tokens` returned
    // by the provider so code-heavy histories compact before hitting the hard window limit.
    let mut token_scale: f64 = 1.0;
    let generation_reserve: usize = options
        .max_tokens
        .min((max_context_tokens / 4).max(1024))
        .min(4096);

    for round in 0..max_rounds {
        if cancel.load(Ordering::Relaxed) && !steer_now.load(Ordering::Relaxed) {
            hit_round_limit = false;
            break;
        }
        let (compacted, compact_stats) = compact_messages_detailed_calibrated(
            &history,
            &tools,
            max_context_tokens,
            token_scale,
            generation_reserve,
        );
        if compact_stats.compacted {
            history = compacted.clone();
        }
        let request_est_tokens = estimate_request_tokens(&compacted, &tools);
        let used_tokens = compact_stats.used_tokens;
        thread.meta.context_used = Some(used_tokens);
        thread.meta.context_max = Some(max_context_tokens);
        if compact_stats.compacted && !compacted_this_turn {
            compacted_this_turn = true;
            thread.meta.compaction_count = Some(thread.meta.compaction_count.unwrap_or(0) + 1);
        }
        let _ = event_tx.send(AgentEvent::ContextUpdated {
            thread_id: thread_id.clone(),
            used_tokens,
            max_tokens: max_context_tokens,
            compacted: compact_stats.compacted,
            compaction_count: thread.meta.compaction_count.unwrap_or(0),
        });

        let mut round_text = String::new();
        let mut round_thinking_text = String::new();
        let mut round_calls: Vec<ToolCall> = Vec::new();
        let mut round_thinking_ms: u64 = 0;
        let mut round_usage: Option<(usize, usize, Option<usize>, Option<usize>)> = None;
        let mut round_err: Option<anyhow::Error> = None;

        for attempt in 0..=2 {
            let req = CompletionRequest {
                messages: compacted.clone(),
                tools: tools.clone(),
                max_tokens: options.max_tokens,
                temperature: options.temperature,
                cancel: cancel.clone(),
                session_id: Some(thread_id.clone()),
            };
            let _ = event_tx.send(AgentEvent::RoundStarted {
                thread_id: thread_id.clone(),
            });

            round_text.clear();
            round_thinking_text.clear();
            round_calls.clear();
            round_thinking_ms = 0;
            round_usage = None;
            let mut think_started: Option<std::time::Instant> = None;
            let mut structured_think_started: Option<std::time::Instant> = None;
            let mut think_open_count: usize = 0;
            let mut think_closed_count: usize = 0;

            let attempt_res: Result<()> = async {
                let mut rx = provider.stream_completion(req).await?;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        StreamEvent::ThinkingDelta(d) => {
                            if structured_think_started.is_none() {
                                structured_think_started = Some(std::time::Instant::now());
                            }
                            round_thinking_text.push_str(&d);
                            let _ = event_tx.send(AgentEvent::Thinking {
                                thread_id: thread_id.clone(),
                                delta: d,
                            });
                        }
                        StreamEvent::TextDelta(d) => {
                            if let Some(t0) = structured_think_started.take() {
                                let ms = t0.elapsed().as_millis() as u64;
                                round_thinking_ms += ms;
                                total_thinking_ms += ms;
                            }
                            round_text.push_str(&d);
                            let parsed = mink_llm::parse_think_tags(&round_text, true);
                            let closed_count = parsed.closed_thoughts.len();
                            let open_count = closed_count + usize::from(parsed.open_thought.is_some());
                            if open_count > think_open_count {
                                think_open_count = open_count;
                                if think_started.is_none() {
                                    think_started = Some(std::time::Instant::now());
                                }
                            }
                            if closed_count > think_closed_count {
                                think_closed_count = closed_count;
                                if let Some(t0) = think_started.take() {
                                    let ms = t0.elapsed().as_millis() as u64;
                                    round_thinking_ms += ms;
                                    total_thinking_ms += ms;
                                }
                            }
                            let _ = event_tx.send(AgentEvent::Token {
                                thread_id: thread_id.clone(),
                                delta: d,
                            });
                        }
                        StreamEvent::ToolCall(tc) => {
                            if let Some(t0) = structured_think_started.take() {
                                let ms = t0.elapsed().as_millis() as u64;
                                round_thinking_ms += ms;
                                total_thinking_ms += ms;
                            }
                            round_calls.push(tc);
                        }
                        StreamEvent::Usage {
                            prompt_tokens,
                            completion_tokens,
                            tok_per_sec,
                            cost_usd,
                            cached_prompt_tokens,
                            reasoning_tokens,
                        } => {
                            round_usage = Some((
                                prompt_tokens,
                                completion_tokens,
                                cached_prompt_tokens,
                                reasoning_tokens,
                            ));
                            if prompt_tokens > 0 {
                                *assistant_msg.prompt_tokens.get_or_insert(0) += prompt_tokens;
                                if request_est_tokens >= 256 {
                                    let observed =
                                        (prompt_tokens as f64) / (request_est_tokens as f64);
                                    if observed.is_finite() {
                                        let clamped = observed.clamp(1.0, 2.5);
                                        // Adapt quickly upward to prevent hitting the hard ceiling,
                                        // smoothly downward to avoid over-compacting.
                                        token_scale = if clamped > token_scale {
                                            clamped
                                        } else {
                                            token_scale * 0.7 + clamped * 0.3
                                        };
                                    }
                                }
                            }
                            if completion_tokens > 0 {
                                *assistant_msg.completion_tokens.get_or_insert(0) +=
                                    completion_tokens;
                            }
                            if let Some(cached) = cached_prompt_tokens {
                                *assistant_msg.cached_prompt_tokens.get_or_insert(0) += cached;
                            }
                            if let Some(rt) = reasoning_tokens {
                                *assistant_msg.reasoning_tokens.get_or_insert(0) += rt;
                            }
                            if let Some(c) = cost_usd {
                                if !turn_cost_incomplete {
                                    *assistant_msg.cost_usd.get_or_insert(0.0) += c;
                                    assistant_msg.cost_estimated = Some(false);
                                }
                            } else if prompt_tokens > 0 || completion_tokens > 0 {
                                turn_cost_incomplete = true;
                                assistant_msg.cost_usd = None;
                                assistant_msg.cost_estimated = None;
                            }
                            let _ = event_tx.send(AgentEvent::Usage {
                                thread_id: thread_id.clone(),
                                prompt_tokens,
                                completion_tokens,
                                tok_per_sec,
                                cost_usd,
                                cached_prompt_tokens,
                            });
                        }
                        StreamEvent::Error(err) => {
                            anyhow::bail!(err);
                        }
                        StreamEvent::Done => break,
                    }
                }
                Ok(())
            }
            .await;

            if let Some(t0) = structured_think_started.take() {
                let ms = t0.elapsed().as_millis() as u64;
                round_thinking_ms += ms;
                total_thinking_ms += ms;
            }
            if let Some(t0) = think_started.take() {
                let ms = t0.elapsed().as_millis() as u64;
                round_thinking_ms += ms;
                total_thinking_ms += ms;
            }

            match attempt_res {
                Ok(()) => {
                    round_err = None;
                    break;
                }
                Err(e) => {
                    let msg = e.to_string();
                    if !cancel.load(Ordering::Relaxed)
                        && attempt < 2
                        && round_calls.is_empty()
                        && is_retryable_error(&msg)
                    {
                        let wait_secs = if attempt == 0 { 1 } else { 3 };
                        for _ in 0..(wait_secs * 10) {
                            if cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        }
                        continue;
                    }
                    round_err = Some(e);
                    break;
                }
            }
        }

        if let Some(e) = round_err {
            assistant_msg.error = Some(e.to_string());
            let structured_trimmed = round_thinking_text.trim();
            if !structured_trimmed.is_empty() {
                assistant_msg.steps.push(TurnStep::Thought {
                    text: structured_trimmed.to_string(),
                    duration_ms: if round_thinking_ms > 0 {
                        Some(round_thinking_ms.max(1))
                    } else {
                        None
                    },
                });
            }
            for t in &mut assistant_msg.todos {
                if t.status == mink_vault::TodoStatus::InProgress {
                    t.status = mink_vault::TodoStatus::Failed;
                }
            }
            let _ = checkpoint_assistant(
                vault,
                thread,
                &mut assistant_idx,
                &assistant_msg,
                total_thinking_ms,
                turn_started.elapsed().as_millis() as u64,
            );
            return Err(e);
        }

        let (tag_thoughts, clean_round_text) = extract_thoughts(&round_text);
        let mut thoughts = Vec::new();
        let structured_trimmed = round_thinking_text.trim();
        if !structured_trimmed.is_empty() {
            thoughts.push(structured_trimmed.to_string());
        }
        thoughts.extend(tag_thoughts);
        if let Some((pt, ct, cached_pt, reasoning_tok)) = round_usage
            && (pt > 0 || ct > 0)
        {
            let raw_segments = estimate_round_input_segments(&compacted, &tools, &sys_parts);
            let thought_chars: usize = thoughts.iter().map(|t| t.len()).sum();
            let tool_call_chars: usize = round_calls
                .iter()
                .map(|c| c.name.len() + c.arguments.len())
                .sum();
            let bd = assistant_msg
                .cost_breakdown
                .get_or_insert_with(CostBreakdown::default);
            accumulate_round_breakdown(
                bd,
                &raw_segments,
                pt,
                cached_pt,
                ct,
                reasoning_tok,
                thought_chars,
                clean_round_text.len() + tool_call_chars,
            );
        }
        let round_had_thought = !thoughts.is_empty();
        let mut dur_opt = if round_thinking_ms > 0 {
            Some(round_thinking_ms.max(1))
        } else {
            None
        };
        for t in thoughts {
            assistant_msg.steps.push(TurnStep::Thought {
                text: t,
                duration_ms: dur_opt.take(),
            });
        }
        if steer_now.swap(false, Ordering::Relaxed) {
            cancel.store(false, Ordering::Relaxed);
            if !clean_round_text.is_empty() {
                if !assistant_msg.content.is_empty() {
                    assistant_msg.content.push_str("\n\n");
                }
                assistant_msg.content.push_str(&clean_round_text);
            }
            if let Some((steered, rem)) = pop_immediate_steer(immediate, steers, &thread_id) {
                apply_steer(
                    vault,
                    thread,
                    &mut history,
                    &mut assistant_msg,
                    &mut assistant_idx,
                    &mut total_thinking_ms,
                    &mut turn_started,
                    steered,
                    rem,
                    event_tx,
                )?;
                turn_cost_incomplete = false;
                recent_call_counts.clear();
                file_read_counts.clear();
                continue;
            }
        }
        if !round_calls.is_empty() {
            empty_round_retries = 0;
            let trimmed = clean_round_text.trim();
            let stripped = trimmed
                .strip_prefix("```json")
                .or_else(|| trimmed.strip_prefix("```"))
                .and_then(|s| s.strip_suffix("```"))
                .map(str::trim)
                .unwrap_or(trimmed);
            let is_bare_tool_json = stripped.starts_with('{')
                && stripped.ends_with('}')
                && serde_json::from_str::<serde_json::Value>(stripped)
                    .ok()
                    .and_then(|v| v.get("name").and_then(|n| n.as_str()).map(str::to_string))
                    .is_some_and(|n| round_calls.iter().any(|c| c.name == n));
            if !clean_round_text.is_empty() && !is_bare_tool_json {
                if round_had_thought
                    && let Some(TurnStep::Thought { text, .. }) = assistant_msg.steps.last_mut()
                {
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&clean_round_text);
                } else {
                    assistant_msg.steps.push(TurnStep::Thought {
                        text: clean_round_text,
                        duration_ms: None,
                    });
                }
            }
        } else {
            let round_had_hidden_reasoning =
                round_usage.is_some_and(|(_, _, _, rt)| rt.unwrap_or(0) > 0);
            let round_completion_tokens = round_usage.map(|(_, ct, _, _)| ct).unwrap_or(0);
            let hit_output_limit = round_completion_tokens + 16 >= options.max_tokens
                || round_usage.is_some_and(|(pt, ct, _, _)| pt + ct + 16 >= max_context_tokens);
            let unclosed_think = mink_llm::parse_think_tags(&round_text, false)
                .open_thought
                .is_some();
            if !clean_round_text.is_empty() {
                if !assistant_msg.content.is_empty() {
                    assistant_msg.content.push_str("\n\n");
                }
                assistant_msg.content.push_str(&clean_round_text);
            } else if !cancel.load(Ordering::Relaxed)
                && (round_had_thought
                    || round_had_hidden_reasoning
                    || assistant_msg.content.trim().is_empty())
            {
                if empty_round_retries < 1 {
                    empty_round_retries += 1;
                    let nudge = if round_had_thought && (hit_output_limit || unclosed_think) {
                        "Your previous response ran out of tokens while thinking before producing a tool call or final answer. Proceed directly with the tool call or final answer now."
                    } else if round_had_thought {
                        "Your previous response contained only thinking with no tool call or final answer. Emit your next tool call or final answer now."
                    } else {
                        "Your previous response returned no text or tool calls. Continue and provide your answer (or next tool call) now."
                    };
                    history.push(ChatMessage {
                        role: Role::User,
                        content: nudge.into(),
                        tool_call_id: None,
                        tool_calls: vec![],
                    });
                    continue;
                }
                let err_msg = if round_had_thought && hit_output_limit {
                    "Model stopped after thinking without producing a response or tool call (context or output token limit reached)."
                } else if round_had_thought && unclosed_think {
                    "Model stopped inside an unclosed thinking block without producing a response or tool call."
                } else if round_had_thought {
                    "Model stopped after thinking without producing a response or tool call."
                } else if round_had_hidden_reasoning {
                    "Model stopped after internal reasoning without producing a response or tool call."
                } else {
                    "Model returned an empty response without text or tool calls."
                };
                assistant_msg.error = Some(err_msg.to_string());
                for t in &mut assistant_msg.todos {
                    if t.status == mink_vault::TodoStatus::InProgress {
                        t.status = mink_vault::TodoStatus::Failed;
                    }
                }
                let _ = checkpoint_assistant(
                    vault,
                    thread,
                    &mut assistant_idx,
                    &assistant_msg,
                    total_thinking_ms,
                    turn_started.elapsed().as_millis() as u64,
                );
                anyhow::bail!(err_msg);
            }
            hit_round_limit = false;
            break;
        }

        // Collapse exact duplicate tool calls emitted within the same round BEFORE
        // pushing the assistant message so history keeps strict 1:1 tool_call_id ->
        // tool-result pairing across all providers and prevents loop-detection storms.
        let mut seen_this_round: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let round_calls: Vec<ToolCall> = round_calls
            .into_iter()
            .filter(|tc| {
                let norm_args = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                    .map(|v| v.to_string())
                    .unwrap_or_else(|_| tc.arguments.trim().to_string());
                let call_key = format!("{}:{}", tc.name, norm_args);
                seen_this_round.insert(call_key)
            })
            .collect();

        history.push(ChatMessage {
            role: Role::Assistant,
            content: round_text,
            tool_call_id: None,
            tool_calls: round_calls.clone(),
        });

        let mut round_records: Vec<ToolCallRecord> = Vec::new();
        for tc in round_calls {
            if cancel.load(Ordering::Relaxed) && !steer_now.load(Ordering::Relaxed) {
                break;
            }
            let norm_args = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                .map(|v| v.to_string())
                .unwrap_or_else(|_| tc.arguments.trim().to_string());
            let call_key = format!("{}:{}", tc.name, norm_args);

            let _ = event_tx.send(AgentEvent::ToolStart {
                thread_id: thread_id.clone(),
                call: tc.clone(),
            });

            let args_parse: Result<serde_json::Value, _> = if tc.arguments.trim().is_empty() {
                Ok(serde_json::json!({}))
            } else {
                serde_json::from_str(&tc.arguments)
            };
            let call_count = recent_call_counts.entry(call_key).or_insert(0);
            *call_count += 1;

            let outcome = if *call_count > 2 {
                mink_tools::ToolOutcome {
                    output: "Loop detected: you already ran this exact tool call multiple times. Try a different approach or answer the user directly.".into(),
                    is_error: true,
                }
            } else {
                match args_parse {
                    Err(e) => mink_tools::ToolOutcome {
                        output: format!("Invalid JSON arguments for {}: {e}", tc.name),
                        is_error: true,
                    },
                    Ok(args_val) => {
                        let tool_ctx = ToolContext {
                            vault: vault.clone(),
                            index: index.clone(),
                            workspace_root: active_folder
                                .as_ref()
                                .map(|f| std::path::PathBuf::from(&f.path)),
                        };

                        let policy_res = if let Some(level) = thread.meta.trust_level {
                            let pctx = PolicyContext {
                                trust_level: level,
                                skills_dir: vault.skills_dir(),
                                workspace_root: active_folder
                                    .as_ref()
                                    .map(|f| std::path::PathBuf::from(&f.path)),
                            };
                            evaluate_trust_policy(&tc.name, &args_val, &pctx)
                        } else {
                            match evaluate_policy(
                                &tc.name,
                                &args_val,
                                &vault.skills_dir(),
                                thread.meta.auto_approve,
                            ) {
                                ApprovalDecision::Auto => PolicyDecision::Allow,
                                ApprovalDecision::Ask(s) => PolicyDecision::Ask(s),
                            }
                        };

                        let effective_level = thread.meta.trust_level;
                        let (allowed, denied_msg) = match policy_res {
                            PolicyDecision::Allow => (true, None),
                            PolicyDecision::Deny(reason) => (false, Some(reason)),
                            PolicyDecision::Ask(summary) => {
                                let safety_verdict = if effective_level
                                    == Some(mink_vault::TrustLevel::ApproveForMe)
                                {
                                    review_tool_safety(
                                        provider.clone(),
                                        &tc.name,
                                        &args_val,
                                        &summary,
                                        active_folder.as_ref().map(|f| f.path.as_str()),
                                        &user_input,
                                        cancel.clone(),
                                    )
                                    .await
                                } else {
                                    SafetyVerdict::Ask(summary.clone())
                                };

                                match safety_verdict {
                                    SafetyVerdict::Allow => (true, None),
                                    SafetyVerdict::Ask(ask_summary) => {
                                        let (resp_tx, resp_rx) = oneshot::channel();
                                        let _ = event_tx.send(AgentEvent::ApprovalRequested {
                                            thread_id: thread_id.clone(),
                                            call_id: tc.id.clone(),
                                            summary: ask_summary,
                                            responder: resp_tx,
                                        });
                                        let cancel_ref = cancel.clone();
                                        let ok = tokio::select! {
                                            res = resp_rx => match res {
                                                Ok(ApprovalReply::AllowOnce) => true,
                                                Ok(ApprovalReply::AllowForThread) => {
                                                    thread.meta.auto_approve = true;
                                                    thread.meta.trust_level = Some(mink_vault::TrustLevel::FullAccess);
                                                    true
                                                }
                                                _ => false,
                                            },
                                            _ = async {
                                                loop {
                                                    if cancel_ref.load(Ordering::Relaxed) {
                                                        break;
                                                    }
                                                    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                                                }
                                            } => false,
                                        };
                                        (ok, None)
                                    }
                                }
                            }
                        };

                        if allowed {
                            let cancel_ref = cancel.clone();
                            tokio::select! {
                                res = execute_tool(&tc.name, &args_val, &tool_ctx) => res,
                                _ = async {
                                    loop {
                                        if cancel_ref.load(Ordering::Relaxed) {
                                            break;
                                        }
                                        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                                    }
                                } => mink_tools::ToolOutcome {
                                    output: "Canceled by user.".into(),
                                    is_error: true,
                                }
                            }
                        } else {
                            mink_tools::ToolOutcome {
                                output: denied_msg.unwrap_or_else(|| "Denied by user.".into()),
                                is_error: true,
                            }
                        }
                    }
                }
            };

            let mut history_output = outcome.output.clone();
            let tc_path = serde_json::from_str::<serde_json::Value>(&tc.arguments)
                .ok()
                .and_then(|v| v["path"].as_str().map(str::to_string));
            if tc.name == "read_file"
                && let Some(ref p) = tc_path
            {
                let cnt = file_read_counts.entry(p.clone()).or_insert(0);
                *cnt += 1;
                if *cnt >= 6 {
                    history_output.push_str("\n\n[Note: You have already read this file several times in this turn. Avoid re-reading and proceed to make your edits or give your final response.]");
                }
            } else if matches!(tc.name.as_str(), "edit_file" | "write_file")
                && !outcome.is_error
            {
                if let Some(ref p) = tc_path {
                    file_read_counts.remove(p);
                }
                // A successful file edit changes workspace state, so previously run shell
                // commands (e.g. re-running tests) should not trip duplicate-call detection.
                recent_call_counts.retain(|k, _| !k.starts_with("run_shell:"));
            }

            let record = ToolCallRecord {
                id: tc.id.clone(),
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
                output: Some(outcome.output.clone()),
                is_error: outcome.is_error,
            };
            assistant_msg.tool_calls.push(record.clone());
            round_records.push(record.clone());
            let _ = event_tx.send(AgentEvent::ToolFinished {
                thread_id: thread_id.clone(),
                record,
            });

            history.push(ChatMessage {
                role: Role::Tool,
                content: history_output,
                tool_call_id: Some(tc.id),
                tool_calls: vec![],
            });
        }
        if !round_records.is_empty() {
            for rec in &round_records {
                if rec.name == "update_todos"
                    && !rec.is_error
                    && let Some((todos, _)) = turn_view::parse_todos_payload(
                        rec.output.as_deref().unwrap_or(&rec.arguments),
                    )
                {
                    assistant_msg.todos = todos;
                }
                for item in turn_view::extract_media_from_tool_record(rec) {
                    if !assistant_msg.media.iter().any(|m| m.id == item.id) {
                        assistant_msg.media.push(item);
                    }
                }
            }
            let visible_records: Vec<ToolCallRecord> = round_records
                .into_iter()
                .filter(|r| r.name != "update_todos")
                .collect();
            if !visible_records.is_empty() {
                assistant_msg.steps.push(TurnStep::ToolGroup {
                    calls: visible_records,
                });
            }
            let _ = checkpoint_assistant(
                vault,
                thread,
                &mut assistant_idx,
                &assistant_msg,
                total_thinking_ms,
                turn_started.elapsed().as_millis() as u64,
            );
        }
        if max_rounds >= 8 && round + 4 == max_rounds {
            if let Some(last) = history.last_mut()
                && last.role == Role::Tool
            {
                last.content.push_str("\n\n[Notice: Only 3 tool rounds remain in this turn. Wrap up your edits or summarize your findings soon.]");
            }
        }
        if steer_now.swap(false, Ordering::Relaxed) {
            cancel.store(false, Ordering::Relaxed);
            if let Some((steered, rem)) = pop_immediate_steer(immediate, steers, &thread_id) {
                file_read_counts.clear();
                recent_call_counts.clear();
                apply_steer(
                    vault,
                    thread,
                    &mut history,
                    &mut assistant_msg,
                    &mut assistant_idx,
                    &mut total_thinking_ms,
                    &mut turn_started,
                    steered,
                    rem,
                    event_tx,
                )?;
                turn_cost_incomplete = false;
            }
        }
    }

    if hit_round_limit
        && !cancel.load(Ordering::Relaxed)
        && assistant_msg.content.trim().is_empty()
    {
        history.push(ChatMessage {
            role: Role::User,
            content: "You reached the per-turn tool-call limit. Do not call any more tools. Concisely summarize what you found or changed so far and what remains so the user can tell you to continue.".to_string(),
            tool_call_id: None,
            tool_calls: vec![],
        });
        let (compacted, _) = compact_messages_detailed_calibrated(
            &history,
            &[],
            max_context_tokens,
            token_scale,
            1024,
        );
        let _ = event_tx.send(AgentEvent::RoundStarted {
            thread_id: thread_id.clone(),
        });
        let wrap_req = CompletionRequest {
            messages: compacted.clone(),
            tools: vec![],
            max_tokens: 1024,
            temperature: 0.2,
            cancel: cancel.clone(),
            session_id: Some(thread_id.clone()),
        };
        let mut wrap_raw = String::new();
        let mut wrap_thinking = String::new();
        let mut wrap_usage: Option<(usize, usize, Option<usize>, Option<usize>)> = None;
        if let Ok(mut rx) = provider.stream_completion(wrap_req).await {
            while let Some(ev) = rx.recv().await {
                match ev {
                    StreamEvent::ThinkingDelta(delta) => {
                        wrap_thinking.push_str(&delta);
                        let _ = event_tx.send(AgentEvent::Thinking {
                            thread_id: thread_id.clone(),
                            delta,
                        });
                    }
                    StreamEvent::TextDelta(delta) => {
                        wrap_raw.push_str(&delta);
                        let _ = event_tx.send(AgentEvent::Token {
                            thread_id: thread_id.clone(),
                            delta,
                        });
                    }
                    StreamEvent::Usage {
                        prompt_tokens,
                        completion_tokens,
                        cost_usd,
                        cached_prompt_tokens,
                        reasoning_tokens,
                        ..
                    } => {
                        wrap_usage = Some((
                            prompt_tokens,
                            completion_tokens,
                            cached_prompt_tokens,
                            reasoning_tokens,
                        ));
                        if prompt_tokens > 0 {
                            *assistant_msg.prompt_tokens.get_or_insert(0) += prompt_tokens;
                        }
                        if completion_tokens > 0 {
                            *assistant_msg.completion_tokens.get_or_insert(0) += completion_tokens;
                        }
                        if let Some(cached) = cached_prompt_tokens {
                            *assistant_msg.cached_prompt_tokens.get_or_insert(0) += cached;
                        }
                        if let Some(rt) = reasoning_tokens {
                            *assistant_msg.reasoning_tokens.get_or_insert(0) += rt;
                        }
                        if let Some(c) = cost_usd {
                            if !turn_cost_incomplete {
                                *assistant_msg.cost_usd.get_or_insert(0.0) += c;
                                assistant_msg.cost_estimated = Some(false);
                            }
                        } else if prompt_tokens > 0 || completion_tokens > 0 {
                            turn_cost_incomplete = true;
                            assistant_msg.cost_usd = None;
                            assistant_msg.cost_estimated = None;
                        }
                    }
                    _ => {}
                }
            }
        }
        let (wrap_tag_thoughts, wrap_clean) = extract_thoughts(&wrap_raw);
        let mut wrap_thoughts = Vec::new();
        if !wrap_thinking.trim().is_empty() {
            wrap_thoughts.push(wrap_thinking.trim().to_string());
        }
        wrap_thoughts.extend(wrap_tag_thoughts);
        if let Some((pt, ct, cached_pt, reasoning_tok)) = wrap_usage
            && (pt > 0 || ct > 0)
        {
            let raw_segments = estimate_round_input_segments(&compacted, &[], &sys_parts);
            let thought_chars: usize = wrap_thoughts.iter().map(|t| t.len()).sum();
            let bd = assistant_msg
                .cost_breakdown
                .get_or_insert_with(CostBreakdown::default);
            accumulate_round_breakdown(
                bd,
                &raw_segments,
                pt,
                cached_pt,
                ct,
                reasoning_tok,
                thought_chars,
                wrap_clean.len(),
            );
        }
        let wrap_ans = wrap_clean.trim().to_string();
        if !wrap_ans.is_empty() {
            assistant_msg.content = wrap_ans;
        } else {
            let fallback = format!(
                "I reached the per-turn tool limit ({max_rounds} steps) before finishing. Send \"continue\" and I'll pick up where I left off."
            );
            let _ = event_tx.send(AgentEvent::Token {
                thread_id: thread_id.clone(),
                delta: fallback.clone(),
            });
            assistant_msg.content = fallback;
        }
    }

    checkpoint_assistant(
        vault,
        thread,
        &mut assistant_idx,
        &assistant_msg,
        total_thinking_ms,
        turn_started.elapsed().as_millis() as u64,
    )?;

    if let Ok(mut idx) = index.write()
        && idx.sync_vault(&vault.root, None).unwrap_or(false)
    {
        let _ = codec::save(&vault.index_path(), &idx);
    }

    Ok(cancel.load(Ordering::Relaxed))
}

fn is_retryable_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    [
        "stream read error",
        "stream timed out",
        "timed out",
        "stream ended with error",
        "provider returned error",
        "stream error",
        "overloaded",
        "internal server error",
        "closed unexpectedly",
        "temporarily unavailable",
        "rate limit",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "529",
        "connection reset",
        "broken pipe",
        "unexpected eof",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn checkpoint_assistant(
    vault: &Vault,
    thread: &mut Thread,
    assistant_idx: &mut Option<usize>,
    assistant_msg: &Message,
    total_thinking_ms: u64,
    turn_duration_ms: u64,
) -> Result<()> {
    if assistant_msg.content.is_empty()
        && assistant_msg.steps.is_empty()
        && assistant_msg.tool_calls.is_empty()
        && assistant_msg.error.is_none()
    {
        return Ok(());
    }
    let mut msg = assistant_msg.clone();
    if total_thinking_ms > 0 {
        msg.thinking_ms = Some(total_thinking_ms.max(1));
    }
    if turn_duration_ms > 0 {
        msg.duration_ms = Some(turn_duration_ms.max(1));
    }
    if let Some(idx) = *assistant_idx
        && idx < thread.messages.len()
    {
        thread.messages[idx] = msg;
    } else {
        thread.messages.push(msg);
        *assistant_idx = Some(thread.messages.len() - 1);
    }
    vault.save_thread(thread)
}

fn extract_thoughts(raw: &str) -> (Vec<String>, String) {
    let parsed = mink_llm::parse_think_tags(raw, false);
    let mut thoughts = parsed.closed_thoughts;
    if let Some(open) = parsed.open_thought
        && !open.is_empty()
    {
        thoughts.push(open);
    }
    let clean_stripped = mink_llm::strip_tool_call_tags(&parsed.response);
    (thoughts, clean_stripped.trim().to_string())
}

struct SystemPromptParts {
    system: String,
    agents_md: String,
    skills: String,
    summary: String,
}

impl SystemPromptParts {
    fn joined(&self) -> String {
        format!(
            "{}{}{}{}",
            self.system, self.agents_md, self.skills, self.summary
        )
    }
}

fn build_system_prompt(agents_md: &str, skills: &[Skill], user_input: &str) -> String {
    build_system_prompt_parts(agents_md, skills, user_input).joined()
}

fn build_system_prompt_parts(
    agents_md: &str,
    skills: &[Skill],
    user_input: &str,
) -> SystemPromptParts {
    let mut system = String::from(
        "You are Mink, a fast, minimal local engineering assistant.\n\
         Be concise, accurate, and action-oriented. Use tools when needed.\n\
         When a tool is needed, invoke it directly and wait for the real result—never pretend to run tools in code blocks or fabricate outputs.\n",
    );
    system.push_str(&format!(
        "\n# Environment\nHome directory: {}\nYou can read/write files and run shell commands directly on the user's filesystem (commands default to the home directory unless `cwd` is specified).\nNever run broad `find /` or `find ~` scans to locate binaries or files, as they traverse protected user folders (such as ~/Documents, ~/Downloads, and ~/Desktop); use `command -v` or targeted paths instead.\nWhen exploring code, batch independent read_file or search_files calls in parallel and read generous line ranges (e.g. 200-400 lines) rather than many small sequential reads.\nWhen the user asks you to generate, create, draw, or edit an image (or UI/logo mockup), call the `generate_image` tool directly with a detailed prompt (and `reference_image` if editing an existing image). The generated image will be displayed to the user automatically as a tile.\nWhen creating interactive HTML UI mockups, diagrams, or visual previews, call `render_html` with a complete self-contained HTML document (inline CSS/JS only, no external network assets) and a short `title`; it will be displayed automatically as an interactive tile and viewable in the lightbox.\nFor multi-step tasks (3+ distinct steps), use `update_todos` to show live progress: send the full ordered list of 3-8 short imperative titles (`pending`, `in_progress`, `done`, `skipped`, `failed`) plus an optional `focus` subtitle, batch `update_todos` in parallel with the first tool call of each step, and mark all steps `done` when finished. Skip `update_todos` for simple 1-2 step requests or pure questions.\n",
        mink_tools::home_dir().display()
    ));
    let mut agents_sec = String::new();
    if !agents_md.trim().is_empty() {
        agents_sec.push_str("\n# Instructions (AGENTS.md)\n");
        agents_sec.push_str(agents_md.trim());
        agents_sec.push('\n');
    }
    let mut skills_sec = String::new();
    for skill in skills {
        let slash = format!("/{}", skill.name);
        if user_input.contains(&slash) {
            skills_sec.push_str(&format!("\n# Active Skill: /{}\n{}\n", skill.name, skill.body));
        }
    }
    SystemPromptParts {
        system,
        agents_md: agents_sec,
        skills: skills_sec,
        summary: String::new(),
    }
}

/// Ordered prompt segments used to attribute prefix-cached tokens faithfully:
/// `(bucket_index, raw_token_weight)`.
///
/// Bucket indices:
/// `0 = system`, `1 = agents_md`, `2 = skills`, `3 = tools`,
/// `4 = summary`, `5 = messages`, `6 = tool_output`.
fn estimate_round_input_segments(
    messages: &[ChatMessage],
    tools: &[mink_llm::ToolDefinition],
    parts: &SystemPromptParts,
) -> Vec<(usize, usize)> {
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let tok_len = |bytes: usize| if bytes == 0 { 0 } else { (bytes / 4).max(1) };
    let push = |segs: &mut Vec<(usize, usize)>, bucket: usize, w: usize| {
        if w > 0 {
            segs.push((bucket, w));
        }
    };

    push(&mut segs, 0, tok_len(parts.system.len()));
    push(&mut segs, 1, tok_len(parts.agents_md.len()));
    push(&mut segs, 2, tok_len(parts.skills.len()));
    let tools_bytes: usize = tools
        .iter()
        .map(|t| {
            t.name.len()
                + t.description.len()
                + serde_json::to_string(&t.parameters)
                    .map(|s| s.len())
                    .unwrap_or(0)
                + 24
        })
        .sum();
    push(&mut segs, 3, tok_len(tools_bytes));
    push(&mut segs, 4, tok_len(parts.summary.len()));

    let base_sys_len =
        parts.system.len() + parts.agents_md.len() + parts.skills.len() + parts.summary.len();
    for m in messages {
        match m.role {
            Role::System => {
                if m.content.len() > base_sys_len {
                    push(&mut segs, 4, tok_len(m.content.len() - base_sys_len));
                }
            }
            Role::User | Role::Assistant => {
                let tc_bytes: usize = m
                    .tool_calls
                    .iter()
                    .map(|tc| tc.name.len() + tc.arguments.len() + 32)
                    .sum();
                push(&mut segs, 5, tok_len(m.content.len() + tc_bytes) + 6);
            }
            Role::Tool => {
                push(&mut segs, 6, tok_len(m.content.len()) + 6);
            }
        }
    }
    segs
}

/// Scales ordered segment weights to sum to `target` using largest-remainder rounding,
/// preserving segment order so prefix-cached tokens hit earlier messages & tool outputs first.
fn scale_segments_exact(raw: &[(usize, usize)], target: usize) -> Vec<(usize, usize)> {
    let sum: usize = raw.iter().map(|(_, w)| *w).sum();
    if target == 0 || sum == 0 {
        return Vec::new();
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(raw.len());
    let mut rems: Vec<(f64, usize)> = Vec::with_capacity(raw.len());
    let mut used = 0usize;
    for (i, &(bucket, w)) in raw.iter().enumerate() {
        let exact = (w as f64) * (target as f64) / (sum as f64);
        let f = exact.floor() as usize;
        used += f;
        out.push((bucket, f));
        rems.push((exact - f as f64, i));
    }
    let mut left = target.saturating_sub(used);
    rems.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, idx) in rems {
        if left == 0 {
            break;
        }
        if raw[idx].1 > 0 {
            out[idx].1 += 1;
            left -= 1;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn accumulate_round_breakdown(
    bd: &mut CostBreakdown,
    raw_segments: &[(usize, usize)],
    prompt_tokens: usize,
    cached_prompt_tokens: Option<usize>,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    thought_chars: usize,
    answer_chars: usize,
) {
    let scaled = scale_segments_exact(raw_segments, prompt_tokens);
    let mut remaining_cached = if let Some(c) = cached_prompt_tokens {
        bd.cache_reported = true;
        c.min(prompt_tokens)
    } else {
        0
    };

    for (bucket, tok) in scaled {
        let row = match bucket {
            0 => &mut bd.system,
            1 => &mut bd.agents_md,
            2 => &mut bd.skills,
            3 => &mut bd.tools,
            4 => &mut bd.summary,
            5 => &mut bd.messages,
            _ => &mut bd.tool_output,
        };
        let c = remaining_cached.min(tok);
        row.cached_tokens += c;
        row.fresh_tokens += tok - c;
        remaining_cached -= c;
    }

    let think_tok = if let Some(rt) = reasoning_tokens {
        rt.min(completion_tokens)
    } else if thought_chars > 0 && (thought_chars + answer_chars) > 0 {
        ((completion_tokens as f64) * (thought_chars as f64)
            / ((thought_chars + answer_chars) as f64))
            .round() as usize
    } else {
        0
    }
    .min(completion_tokens);
    let out_tok = completion_tokens.saturating_sub(think_tok);
    bd.output.fresh_tokens += out_tok;
    bd.thinking.fresh_tokens += think_tok;
}

pub fn smart_thread_title(raw: &str) -> String {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("[Attached ") && !l.starts_with("[Reference image:"))
        .or_else(|| raw.lines().map(str::trim).find(|l| !l.is_empty()))
        .unwrap_or("Chat");

    let mut cleaned = first_line
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '“' | '”'))
        .trim();

    // Strip common conversational prefixes iteratively so titles read like concise labels.
    let prefixes = [
        "hey mink,", "hey mink", "hey,", "hey ", "hi mink,", "hi mink", "hi ",
        "can you please ", "could you please ", "would you please ",
        "can you ", "could you ", "would you ", "please ", "help me ",
        "i want to ", "i need to ", "i'd like to ", "i would like to ",
        "let's ", "lets ", "go ahead and ", "show me ", "tell me ",
    ];
    let mut changed = true;
    while changed {
        changed = false;
        let lower = cleaned.to_ascii_lowercase();
        for p in prefixes {
            if lower.starts_with(p) {
                let rest = cleaned[p.len()..].trim_start();
                if !rest.is_empty() {
                    cleaned = rest;
                    changed = true;
                    break;
                }
            }
        }
    }

    cleaned = cleaned.trim_end_matches(|c: char| matches!(c, '?' | '.' | '!' | ':' | ';'));
    if cleaned.is_empty() {
        return "Chat".to_string();
    }

    // Truncate cleanly at a word boundary around 44 characters.
    let max_chars = 44;
    let truncated: String = if cleaned.chars().count() > max_chars {
        let mut cut: String = cleaned.chars().take(max_chars).collect();
        if let Some(last_space) = cut.rfind(' ')
            && last_space >= 16
        {
            cut.truncate(last_space);
        }
        format!("{}…", cut.trim_end())
    } else {
        cleaned.to_string()
    };

    let mut chars = truncated.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => "Chat".to_string(),
    }
}

pub fn sanitize_generated_title(raw: &str) -> Option<String> {
    let (_, stripped) = extract_thoughts(raw);
    let line = stripped
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    let mut s = line
        .trim_start_matches("title:")
        .trim_start_matches("Title:")
        .trim_start_matches('#')
        .trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '“' | '”' | '*' | '_'))
        .trim_end_matches(|c: char| matches!(c, '.' | '!' | '?' | ':' | ';'))
        .trim_end_matches(|c: char| matches!(c, '"' | '\'' | '`' | '“' | '”' | '*' | '_'))
        .trim();
    if s.is_empty() {
        return None;
    }
    let max_chars = 48;
    let truncated = if s.chars().count() > max_chars {
        let mut cut: String = s.chars().take(max_chars).collect();
        if let Some(last_space) = cut.rfind(' ')
            && last_space >= 12
        {
            cut.truncate(last_space);
        }
        cut.trim_end().to_string()
    } else {
        s.to_string()
    };
    s = truncated.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("new thread") || s.eq_ignore_ascii_case("chat") {
        return None;
    }
    let mut chars = s.chars();
    let first = chars.next()?;
    Some(first.to_uppercase().collect::<String>() + chars.as_str())
}

pub async fn generate_thread_title(
    provider: Arc<dyn LlmProvider>,
    user_text: &str,
    assistant_text: &str,
) -> Option<String> {
    let user_excerpt: String = user_text.trim().chars().take(600).collect();
    let assistant_excerpt: String = assistant_text.trim().chars().take(600).collect();
    if user_excerpt.is_empty() {
        return None;
    }
    let mut prompt = format!("User: {user_excerpt}");
    if !assistant_excerpt.is_empty() {
        prompt.push_str(&format!("\nAssistant: {assistant_excerpt}"));
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_req = cancel.clone();
    let mut rx = tokio::time::timeout(
        std::time::Duration::from_secs(12),
        provider.stream_completion(CompletionRequest {
            messages: vec![
                ChatMessage {
                    role: Role::System,
                    content: "Generate a concise 3-6 word sidebar title for this conversation. \
                              Return only the plain title text, no quotes, no trailing punctuation, no explanation."
                        .into(),
                    tool_call_id: None,
                    tool_calls: vec![],
                },
                ChatMessage {
                    role: Role::User,
                    content: prompt,
                    tool_call_id: None,
                    tool_calls: vec![],
                },
            ],
            tools: vec![],
            max_tokens: 32,
            temperature: 0.2,
            cancel: cancel_req,
            session_id: None,
        }),
    )
    .await
    .ok()?
    .ok()?;

    let mut out = String::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(12);
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(StreamEvent::TextDelta(d))) => {
                out.push_str(&d);
                if out.len() > 240 {
                    cancel.store(true, Ordering::Relaxed);
                    break;
                }
            }
            Ok(Some(StreamEvent::Done)) | Ok(None) => break,
            Ok(Some(StreamEvent::Error(_))) => return None,
            Ok(Some(_)) => {}
            Err(_) => {
                cancel.store(true, Ordering::Relaxed);
                break;
            }
        }
    }
    sanitize_generated_title(&out)
}

#[derive(Debug, Clone)]
pub struct CompactThreadOutcome {
    pub summary: String,
    pub compact_upto: usize,
    pub used_tokens: usize,
    pub max_tokens: usize,
    pub compaction_count: u32,
}

/// Summarizes earlier messages in `thread` so full history stays on disk while future turns send less context.
pub async fn compact_thread_history(
    vault: &Vault,
    provider: Arc<dyn LlmProvider>,
    thread: &Thread,
    max_context_tokens: usize,
) -> Result<Option<CompactThreadOutcome>> {
    let total = thread.messages.len();
    if total == 0 {
        return Ok(None);
    }
    let keep_tail = if total > 2 { 2 } else { 0 };
    let new_upto = total.saturating_sub(keep_tail);
    let prev_upto = thread.meta.compact_upto.unwrap_or(0).min(total);
    if new_upto <= prev_upto && thread.meta.compact_summary.is_some() {
        return Ok(None);
    }

    let mut transcript = String::new();
    if prev_upto > 0
        && let Some(ref prev) = thread.meta.compact_summary
        && !prev.trim().is_empty()
    {
        transcript.push_str("[Existing summary]\n");
        transcript.push_str(prev.trim());
        transcript.push_str("\n\n");
    }
    transcript.push_str("[Conversation to compact]\n");
    for msg in &thread.messages[prev_upto..new_upto] {
        let who = match msg.role {
            MessageRole::User => "User",
            MessageRole::Assistant => "Assistant",
        };
        let snippet: String = msg.content.trim().chars().take(4000).collect();
        if !snippet.is_empty() {
            transcript.push_str(&format!("{who}: {snippet}\n\n"));
        }
        if transcript.len() > 40_000 {
            transcript.push_str("...[older detail truncated for summary]\n");
            break;
        }
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let mut rx = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        provider.stream_completion(CompletionRequest {
            messages: vec![
                ChatMessage {
                    role: Role::System,
                    content: "Summarize the conversation into a compact, factual handoff note for continuing the chat. \
                              Preserve key decisions, preferences, file paths, code changes, errors/fixes, and open tasks. \
                              Be concise and omit filler. Return only the summary."
                        .into(),
                    tool_call_id: None,
                    tool_calls: vec![],
                },
                ChatMessage {
                    role: Role::User,
                    content: transcript,
                    tool_call_id: None,
                    tool_calls: vec![],
                },
            ],
            tools: vec![],
            max_tokens: 1024,
            temperature: 0.2,
            cancel: cancel.clone(),
            session_id: None,
        }),
    )
    .await
    .map_err(|_| anyhow::anyhow!("compaction request timed out"))??;

    let mut raw = String::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(StreamEvent::TextDelta(d))) => raw.push_str(&d),
            Ok(Some(StreamEvent::Done)) | Ok(None) => break,
            Ok(Some(StreamEvent::Error(e))) => anyhow::bail!("compaction failed: {e}"),
            Ok(Some(_)) => {}
            Err(_) => {
                cancel.store(true, Ordering::Relaxed);
                break;
            }
        }
    }

    let (_, cleaned) = extract_thoughts(&raw);
    let summary = cleaned.trim().to_string();
    if summary.is_empty()
        || mink_llm::THINK_TAG_PAIRS
            .iter()
            .any(|(_, close)| summary.eq_ignore_ascii_case(close))
    {
        anyhow::bail!("compaction produced an empty summary");
    }

    let skills = vault.load_skills().unwrap_or_default();
    let agents_md = vault.read_agents().unwrap_or_default();
    let cfg = Config::load(&vault.config_path()).unwrap_or_default();
    let mut sys_prompt = build_system_prompt(&agents_md, &skills, "");
    if let Some(ref fid) = thread.meta.folder_id
        && let Some(folder) = cfg.folders.iter().find(|f| &f.id == fid)
    {
        sys_prompt.push_str(&format!(
            "\nActive folder: {} ({})\n",
            folder.name, folder.path
        ));
    }
    sys_prompt.push_str(&format!("\n\n[Summary of earlier conversation]\n{summary}\n"));

    let mut projected = vec![ChatMessage {
        role: Role::System,
        content: sys_prompt,
        tool_call_id: None,
        tool_calls: vec![],
    }];
    for m in &thread.messages[new_upto..] {
        projected.push(ChatMessage {
            role: match m.role {
                MessageRole::User => Role::User,
                MessageRole::Assistant => Role::Assistant,
            },
            content: m.content.clone(),
            tool_call_id: None,
            tool_calls: vec![],
        });
    }
    let used_tokens = estimate_messages_tokens(&projected);
    let compaction_count = thread.meta.compaction_count.unwrap_or(0) + 1;

    Ok(Some(CompactThreadOutcome {
        summary,
        compact_upto: new_upto,
        used_tokens,
        max_tokens: max_context_tokens,
        compaction_count,
    }))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyVerdict {
    Allow,
    Ask(String),
}

pub fn parse_safety_verdict(raw: &str, fallback_summary: &str) -> SafetyVerdict {
    let (_, cleaned) = extract_thoughts(raw);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return SafetyVerdict::Ask(fallback_summary.to_string());
    }

    // Try JSON extraction (handling optional markdown code fences).
    let json_candidate = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```"))
        .map(|s| s.trim_end().trim_end_matches("```").trim())
        .unwrap_or(trimmed);

    let parsed = serde_json::from_str::<serde_json::Value>(json_candidate).ok().or_else(|| {
        let start = json_candidate.find('{')?;
        let end = json_candidate.rfind('}')?;
        if end >= start {
            serde_json::from_str::<serde_json::Value>(&json_candidate[start..=end]).ok()
        } else {
            None
        }
    });

    if let Some(val) = parsed {
        let decision = val["decision"]
            .as_str()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if decision == "allow" {
            return SafetyVerdict::Allow;
        }
        let reason = val["reason"]
            .as_str()
            .map(str::trim)
            .filter(|r| !r.is_empty());
        return SafetyVerdict::Ask(match reason {
            Some(r) => format!("{fallback_summary} ({r})"),
            None => fallback_summary.to_string(),
        });
    }

    // Fail closed if the reviewer output isn't valid JSON.
    SafetyVerdict::Ask(fallback_summary.to_string())
}

pub async fn review_tool_safety(
    provider: Arc<dyn LlmProvider>,
    tool_name: &str,
    args: &serde_json::Value,
    fallback_summary: &str,
    workspace_root: Option<&str>,
    user_request: &str,
    cancel: Arc<AtomicBool>,
) -> SafetyVerdict {
    if cancel.load(Ordering::Relaxed) {
        return SafetyVerdict::Ask(fallback_summary.to_string());
    }

    let args_str = serde_json::to_string(args).unwrap_or_else(|_| "{}".into());
    let args_excerpt: String = args_str.chars().take(1200).collect();
    let user_excerpt: String = user_request.trim().chars().take(500).collect();
    let workspace = workspace_root.unwrap_or("(none)");

    let prompt = format!(
        "User request: {user_excerpt}\nWorkspace folder: {workspace}\nTool: {tool_name}\nArguments: {args_excerpt}"
    );

    let req_cancel = Arc::new(AtomicBool::new(false));
    let mut rx = match tokio::time::timeout(
        std::time::Duration::from_secs(12),
        provider.stream_completion(CompletionRequest {
            messages: vec![
                ChatMessage {
                    role: Role::System,
                    content: "You are a strict safety reviewer for an engineering assistant in 'Approve for me' mode. \
                              Decide whether the proposed tool call is safe to auto-approve or should ask the user for confirmation.\n\
                              Respond with ONLY a single JSON object:\n\
                              {\"decision\":\"allow\",\"reason\":\"short reason\"}\n\
                              or\n\
                              {\"decision\":\"ask\",\"reason\":\"short reason\"}\n\n\
                              Rules:\n\
                              - ALLOW routine, reversible, read-only, or normal dev commands scoped to the workspace \
                              (e.g. git status/diff/log, cargo test/check/build, npm test, ls/cat/rg on project files, \
                              non-destructive edits clearly requested by the user).\n\
                              - ASK for destructive or hard-to-reverse actions (rm -rf, git push, git reset --hard, \
                              dropping databases, overwriting unrelated files, sudo/system changes).\n\
                              - ASK for sensitive data access (.ssh, .aws, .gnupg, .kube, credentials, tokens, keychains, config secrets).\n\
                              - ASK for broad recursive scans over $HOME or /Users/ (triggers OS permission prompts) \
                              or downloading/piping remote scripts to shell (curl | sh).\n\
                              - ASK when unsure."
                        .into(),
                    tool_call_id: None,
                    tool_calls: vec![],
                },
                ChatMessage {
                    role: Role::User,
                    content: prompt,
                    tool_call_id: None,
                    tool_calls: vec![],
                },
            ],
            tools: vec![],
            max_tokens: 96,
            temperature: 0.0,
            cancel: req_cancel.clone(),
            session_id: None,
        }),
    )
    .await
    {
        Ok(Ok(rx)) => rx,
        _ => return SafetyVerdict::Ask(fallback_summary.to_string()),
    };

    let mut out = String::new();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(12);
    loop {
        if cancel.load(Ordering::Relaxed) {
            req_cancel.store(true, Ordering::Relaxed);
            return SafetyVerdict::Ask(fallback_summary.to_string());
        }
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(StreamEvent::TextDelta(d))) => {
                out.push_str(&d);
                if out.len() > 512 {
                    req_cancel.store(true, Ordering::Relaxed);
                    break;
                }
            }
            Ok(Some(StreamEvent::Done)) | Ok(None) => break,
            Ok(Some(StreamEvent::Error(_))) => {
                req_cancel.store(true, Ordering::Relaxed);
                return SafetyVerdict::Ask(fallback_summary.to_string());
            }
            Ok(Some(_)) => {}
            Err(_) => {
                req_cancel.store(true, Ordering::Relaxed);
                return SafetyVerdict::Ask(fallback_summary.to_string());
            }
        }
    }

    parse_safety_verdict(&out, fallback_summary)
}

pub fn notify_macos(title: &str, body: &str) {
    let script = format!(
        "display notification {:?} with title {:?}",
        body, title
    );
    let _ = std::process::Command::new("osascript")
        .arg("-e")
        .arg(script)
        .spawn();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use tempfile::tempdir;

    struct MockLlm;
    impl LlmProvider for MockLlm {
        fn model_name(&self) -> String {
            "mock".into()
        }
        fn stream_completion(
            &self,
            _req: CompletionRequest,
        ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
            Box::pin(async move {
                let (tx, rx) = mpsc::channel(8);
                let _ = tx.send(StreamEvent::TextDelta("Hello from mock!".into())).await;
                let _ = tx.send(StreamEvent::Done).await;
                Ok(rx)
            })
        }
    }

    #[test]
    fn is_retryable_error_matches_transient_upstream_errors() {
        assert!(is_retryable_error("OpenRouter stream error — Provider returned error"));
        assert!(is_retryable_error("Anthropic is overloaded"));
        assert!(is_retryable_error("HTTP 500 Internal Server Error"));
        assert!(!is_retryable_error("401 authentication failed"));
    }

    #[test]
    fn accumulate_round_breakdown_exact_prefix_and_thinking() {
        let mut bd = CostBreakdown::default();
        // Ordered segments: system, agents_md, tools, messages, tool_output
        let segs = [(0, 100), (1, 100), (3, 300), (5, 200), (6, 300)];
        accumulate_round_breakdown(&mut bd, &segs, 1001, Some(450), 200, None, 100, 300);
        let total_in = bd.system.cached_tokens
            + bd.system.fresh_tokens
            + bd.agents_md.cached_tokens
            + bd.agents_md.fresh_tokens
            + bd.skills.cached_tokens
            + bd.skills.fresh_tokens
            + bd.tools.cached_tokens
            + bd.tools.fresh_tokens
            + bd.summary.cached_tokens
            + bd.summary.fresh_tokens
            + bd.messages.cached_tokens
            + bd.messages.fresh_tokens
            + bd.tool_output.cached_tokens
            + bd.tool_output.fresh_tokens;
        assert_eq!(total_in, 1001);
        assert!(bd.cache_reported);
        // Prefix order: system (100) + agents_md (100) fully cached, tools partially cached (250)
        assert_eq!(bd.system.fresh_tokens, 0);
        assert_eq!(bd.agents_md.fresh_tokens, 0);
        assert_eq!(bd.tools.cached_tokens, 250);
        assert_eq!(bd.messages.cached_tokens, 0);
        assert_eq!(bd.tool_output.cached_tokens, 0);
        // Thinking split by chars: 100 / 400 = 25% of 200 = 50
        assert_eq!(bd.thinking.fresh_tokens, 50);
        assert_eq!(bd.output.fresh_tokens, 150);
    }

    #[test]
    fn accumulate_round_breakdown_preserves_interleaved_tool_order() {
        let mut bd = CostBreakdown::default();
        // Earlier message (200) + earlier tool output (300) are cached;
        // latest message (100) + latest tool output (400) are fresh.
        let segs = [(5, 200), (6, 300), (5, 100), (6, 400)];
        accumulate_round_breakdown(&mut bd, &segs, 1000, Some(500), 0, None, 0, 0);
        assert_eq!(bd.messages.cached_tokens, 200);
        assert_eq!(bd.messages.fresh_tokens, 100);
        assert_eq!(bd.tool_output.cached_tokens, 300);
        assert_eq!(bd.tool_output.fresh_tokens, 400);
    }

    #[tokio::test]
    async fn agent_turn_persists_thread() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = AgentRuntime::new(vault.clone(), index);

        let thread = vault.new_thread("New Thread");
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(thread, "Hi Mink".into(), Arc::new(MockLlm), 8192, tx);

        let mut finished = false;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::TurnFinished { thread, .. } = ev {
                assert_eq!(thread.messages.len(), 2);
                assert_eq!(thread.messages[1].content, "Hello from mock!");
                finished = true;
                break;
            }
        }
        assert!(finished);
    }

    struct SteerMockLlm {
        round: std::sync::atomic::AtomicUsize,
    }

    impl LlmProvider for SteerMockLlm {
        fn model_name(&self) -> String {
            "steer-mock".into()
        }

        fn stream_completion(
            &self,
            req: CompletionRequest,
        ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
            let r = self.round.fetch_add(1, Ordering::SeqCst);
            let saw_steer = req.messages.iter().any(|m| m.content.contains("Focus on tests"));
            Box::pin(async move {
                let (tx, rx) = mpsc::channel(8);
                if r == 0 {
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "tc_1".into(),
                            name: "list_dir".into(),
                            arguments: r#"{"path":"."}"#.into(),
                        }))
                        .await;
                } else {
                    let msg = if saw_steer {
                        "Steered to tests!"
                    } else {
                        "Missed steer"
                    };
                    let _ = tx.send(StreamEvent::TextDelta(msg.into())).await;
                }
                let _ = tx.send(StreamEvent::Done).await;
                Ok(rx)
            })
        }
    }

    #[tokio::test]
    async fn queued_message_does_not_inject_between_rounds() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = Arc::new(AgentRuntime::new(vault.clone(), index));

        let thread = vault.new_thread("Queue Test");
        let tid = thread.meta.id.clone();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let provider = Arc::new(SteerMockLlm {
            round: std::sync::atomic::AtomicUsize::new(0),
        });
        runtime.enqueue_steer(&tid, "Focus on tests".into());
        runtime.spawn_turn(thread, "Check repo".into(), provider, 8192, tx);

        let mut steered_ev = false;
        let mut final_thread = None;
        let mut was_cancelled = true;
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::Steered { .. } => {
                    steered_ev = true;
                }
                AgentEvent::TurnFinished {
                    thread, cancelled, ..
                } => {
                    final_thread = Some(thread);
                    was_cancelled = cancelled;
                    break;
                }
                _ => {}
            }
        }
        assert!(!steered_ev, "queued message must not steer mid-turn");
        assert!(!was_cancelled);
        let t = final_thread.unwrap();
        assert_eq!(t.messages.len(), 2);
        assert_eq!(t.messages[0].content, "Check repo");
        assert_eq!(t.messages[1].content, "Missed steer");
        assert_eq!(
            runtime.queued_messages(&tid),
            vec!["Focus on tests".to_string()]
        );
        let (next, rem) = runtime.pop_next_queued(&tid).expect("queued item retained");
        assert_eq!(next, "Focus on tests");
        assert!(rem.is_empty());
    }

    struct LoopMockLlm;

    impl LlmProvider for LoopMockLlm {
        fn model_name(&self) -> String {
            "loop-mock".into()
        }

        fn stream_completion(
            &self,
            req: CompletionRequest,
        ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
            let saw_loop_err = req
                .messages
                .iter()
                .any(|m| m.content.contains("Loop detected"));
            Box::pin(async move {
                let (tx, rx) = mpsc::channel(8);
                if saw_loop_err {
                    let _ = tx.send(StreamEvent::TextDelta("Recovered!".into())).await;
                } else {
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "tc_loop".into(),
                            name: "list_dir".into(),
                            arguments: r#"{"path":"."}"#.into(),
                        }))
                        .await;
                }
                let _ = tx.send(StreamEvent::Done).await;
                Ok(rx)
            })
        }
    }

    #[tokio::test]
    async fn duplicate_tool_loop_is_broken() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = AgentRuntime::new(vault.clone(), index);

        let thread = vault.new_thread("Loop Test");
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(thread, "Loop please".into(), Arc::new(LoopMockLlm), 8192, tx);

        let mut final_thread = None;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::TurnFinished { thread, .. } = ev {
                final_thread = Some(thread);
                break;
            }
        }
        let t = final_thread.unwrap();
        assert_eq!(t.messages[1].content, "Recovered!");
        assert!(t.messages[1].tool_calls.iter().any(|tc| tc.is_error && tc.output.as_deref().unwrap_or("").contains("Loop detected")));
    }

    #[tokio::test]
    async fn steer_now_sends_only_selected_queued_item() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = Arc::new(AgentRuntime::new(vault.clone(), index));

        let thread = vault.new_thread("Multi Steer");
        let tid = thread.meta.id.clone();
        runtime.enqueue_steer(&tid, "First".into());
        runtime.enqueue_steer(&tid, "Second".into());
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(thread, "Start".into(), Arc::new(MockLlm), 8192, tx);

        assert!(runtime.steer_now(&tid, 1));

        let mut steered_queues = Vec::new();
        let mut final_thread = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::Steered { queued, .. } => steered_queues.push(queued),
                AgentEvent::TurnFinished { thread, .. } => {
                    final_thread = Some(thread);
                    break;
                }
                _ => {}
            }
        }
        assert_eq!(steered_queues, vec![vec!["First".to_string()]]);
        let t = final_thread.unwrap();
        let user_msgs: Vec<&str> = t
            .messages
            .iter()
            .filter(|m| m.role == MessageRole::User)
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(user_msgs, vec!["Start", "Second"]);
        assert_eq!(runtime.queued_messages(&tid), vec!["First".to_string()]);
    }

    #[tokio::test]
    async fn transient_stream_error_retries_and_succeeds() {
        struct FlakyLlm(std::sync::atomic::AtomicUsize);
        impl LlmProvider for FlakyLlm {
            fn model_name(&self) -> String {
                "flaky".into()
            }
            fn stream_completion(
                &self,
                _req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
                let n = self.0.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    if n == 0 {
                        let _ = tx
                            .send(StreamEvent::Error("stream read error: unexpected EOF".into()))
                            .await;
                    } else {
                        let _ = tx.send(StreamEvent::TextDelta("Recovered!".into())).await;
                        let _ = tx.send(StreamEvent::Done).await;
                    }
                    Ok(rx)
                })
            }
        }

        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = Arc::new(AgentRuntime::new(vault.clone(), index));
        let thread = vault.new_thread("Flaky");
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(
            thread,
            "Hi".into(),
            Arc::new(FlakyLlm(std::sync::atomic::AtomicUsize::new(0))),
            8192,
            tx,
        );

        let mut final_thread = None;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::TurnFinished { thread, .. } = ev {
                final_thread = Some(thread);
                break;
            }
        }
        let t = final_thread.expect("turn finished after retry");
        assert!(t.messages[1].content.contains("Recovered!"));
    }

    #[tokio::test]
    async fn think_only_short_response_reports_non_limit_error() {
        struct ThinkOnlyLlm;
        impl LlmProvider for ThinkOnlyLlm {
            fn model_name(&self) -> String {
                "think-only".into()
            }
            fn stream_completion(
                &self,
                _req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    let _ = tx
                        .send(StreamEvent::TextDelta("<think>short thought</think>".into()))
                        .await;
                    let _ = tx
                        .send(StreamEvent::Usage {
                            prompt_tokens: 1000,
                            completion_tokens: 81,
                            tok_per_sec: 16.0,
                            cost_usd: None,
                            cached_prompt_tokens: Some(900),
                            reasoning_tokens: None,
                        })
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    Ok(rx)
                })
            }
        }

        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = AgentRuntime::new(vault.clone(), index);
        let thread = vault.new_thread("Think Only");
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(thread, "Hi".into(), Arc::new(ThinkOnlyLlm), 8192, tx);

        let mut got_err = None;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::TurnError { error, .. } = ev {
                got_err = Some(error);
                break;
            }
        }
        let err = got_err.expect("expected TurnError");
        assert!(err.contains("stopped after thinking"), "got: {err}");
        assert!(!err.contains("output token limit reached"), "got: {err}");
    }

    #[tokio::test]
    async fn duplicate_update_todos_in_same_round_are_deduped_and_edit_resets_shell_loop_counter() {
        struct StormLlm(std::sync::atomic::AtomicUsize);
        impl LlmProvider for StormLlm {
            fn model_name(&self) -> String {
                "storm".into()
            }
            fn stream_completion(
                &self,
                _req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
                let n = self.0.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(16);
                    match n {
                        0 => {
                            let args = r#"{"steps":[{"title":"Step 1","status":"done"}]}"#;
                            for i in 0..5 {
                                let _ = tx
                                    .send(StreamEvent::ToolCall(ToolCall {
                                        id: format!("t{i}"),
                                        name: "update_todos".into(),
                                        arguments: args.into(),
                                    }))
                                    .await;
                            }
                            let _ = tx
                                .send(StreamEvent::ToolCall(ToolCall {
                                    id: "w1".into(),
                                    name: "write_file".into(),
                                    arguments: r#"{"path":"a.txt","content":"v1"}"#.into(),
                                }))
                                .await;
                            for i in 0..4 {
                                let _ = tx
                                    .send(StreamEvent::ToolCall(ToolCall {
                                        id: format!("s1_{i}"),
                                        name: "run_shell".into(),
                                        arguments: if i % 2 == 0 {
                                            r#"{"command":"test -f a.txt"}"#.into()
                                        } else {
                                            r#"{ "command": "test -f a.txt" }"#.into()
                                        },
                                    }))
                                    .await;
                            }
                        }
                        1 => {
                            let _ = tx
                                .send(StreamEvent::ToolCall(ToolCall {
                                    id: "w2".into(),
                                    name: "write_file".into(),
                                    arguments: r#"{"path":"a.txt","content":"v2"}"#.into(),
                                }))
                                .await;
                            let _ = tx
                                .send(StreamEvent::ToolCall(ToolCall {
                                    id: "s2".into(),
                                    name: "run_shell".into(),
                                    arguments: r#"{"command":"test -f a.txt"}"#.into(),
                                }))
                                .await;
                        }
                        2 => {
                            let _ = tx
                                .send(StreamEvent::ToolCall(ToolCall {
                                    id: "w3".into(),
                                    name: "write_file".into(),
                                    arguments: r#"{"path":"a.txt","content":"v3"}"#.into(),
                                }))
                                .await;
                            let _ = tx
                                .send(StreamEvent::ToolCall(ToolCall {
                                    id: "s3".into(),
                                    name: "run_shell".into(),
                                    arguments: r#"{"command":"test -f a.txt"}"#.into(),
                                }))
                                .await;
                        }
                        _ => {
                            let _ = tx.send(StreamEvent::TextDelta("Done".into())).await;
                        }
                    }
                    let _ = tx.send(StreamEvent::Done).await;
                    Ok(rx)
                })
            }
        }

        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        let mut cfg = Config::default();
        cfg.folders.push(mink_vault::MountedFolder {
            id: "f1".into(),
            name: "ws".into(),
            path: ws.to_string_lossy().into_owned(),
        });
        cfg.save(&vault.config_path()).unwrap();
        let mut thread = vault.new_thread("Storm");
        thread.meta.folder_id = Some("f1".into());
        thread.meta.auto_approve = true;

        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = AgentRuntime::new(vault, index);
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(
            thread,
            "Go".into(),
            Arc::new(StormLlm(std::sync::atomic::AtomicUsize::new(0))),
            8192,
            tx,
        );

        let mut final_thread = None;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::TurnFinished { thread, .. } = ev {
                final_thread = Some(thread);
                break;
            }
        }
        let t = final_thread.expect("turn finished");
        let tcs = &t.messages[1].tool_calls;
        let todo_calls = tcs.iter().filter(|c| c.name == "update_todos").count();
        assert_eq!(todo_calls, 1, "expected 1 deduped update_todos, got {todo_calls}");
        let shell_calls = tcs.iter().filter(|c| c.name == "run_shell").count();
        assert_eq!(
            shell_calls, 3,
            "expected 1 deduped run_shell per round (3 total), got {shell_calls}"
        );
        let shell_errors = tcs
            .iter()
            .filter(|c| c.name == "run_shell" && c.is_error)
            .count();
        assert_eq!(shell_errors, 0, "expected shell loop counter to reset after writes");
    }

    #[tokio::test]
    async fn fatal_error_after_tool_persists_partial_work() {
        struct ToolThenFail(std::sync::atomic::AtomicUsize);
        impl LlmProvider for ToolThenFail {
            fn model_name(&self) -> String {
                "tool-then-fail".into()
            }
            fn stream_completion(
                &self,
                _req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
                let n = self.0.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    if n == 0 {
                        let _ = tx
                            .send(StreamEvent::ToolCall(ToolCall {
                                id: "c1".into(),
                                name: "list_dir".into(),
                                arguments: "{}".into(),
                            }))
                            .await;
                        let _ = tx.send(StreamEvent::Done).await;
                    } else {
                        let _ = tx.send(StreamEvent::Error("Invalid API key".into())).await;
                    }
                    Ok(rx)
                })
            }
        }

        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let runtime = Arc::new(AgentRuntime::new(vault.clone(), index));
        let thread = vault.new_thread("Checkpoint");
        let path = thread.path.clone();
        let (tx, mut rx) = mpsc::unbounded_channel();
        runtime.spawn_turn(
            thread,
            "Go".into(),
            Arc::new(ToolThenFail(std::sync::atomic::AtomicUsize::new(0))),
            8192,
            tx,
        );

        let mut got_err = false;
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::TurnError { .. } = ev {
                got_err = true;
                break;
            }
        }
        assert!(got_err);
        let saved = vault.load_thread(&path).unwrap();
        assert_eq!(saved.messages.len(), 2);
        assert!(!saved.messages[1].tool_calls.is_empty());
    }

    #[tokio::test]
    async fn round_limit_triggers_wrap_up_instead_of_silent_empty_turn() {
        struct AlwaysReadLlm(std::sync::atomic::AtomicUsize);
        impl LlmProvider for AlwaysReadLlm {
            fn model_name(&self) -> String {
                "always-read".into()
            }
            fn stream_completion(
                &self,
                req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>>
            {
                let n = self.0.fetch_add(1, Ordering::Relaxed);
                let has_tools = !req.tools.is_empty();
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    if has_tools {
                        let _ = tx
                            .send(StreamEvent::ToolCall(ToolCall {
                                id: format!("tc_{n}"),
                                name: "read_file".into(),
                                arguments: serde_json::json!({
                                    "path": format!("/tmp/nonexistent_{n}.txt")
                                })
                                .to_string(),
                            }))
                            .await;
                    } else {
                        let _ = tx
                            .send(StreamEvent::TextDelta("Summary of progress so far.".into()))
                            .await;
                    }
                    let _ = tx.send(StreamEvent::Done).await;
                    Ok(rx)
                })
            }
        }

        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        let index = Arc::new(RwLock::new(HybridIndex::default()));
        let mut thread = vault.new_thread("Round limit");
        let (tx, _rx) = mpsc::unbounded_channel();
        let steers = Arc::new(RwLock::new(HashMap::new()));
        let immediate = Arc::new(RwLock::new(HashMap::new()));
        let cancel = Arc::new(AtomicBool::new(false));
        let steer_now = Arc::new(AtomicBool::new(false));

        run_turn_loop_with_max_rounds(
            &vault,
            &index,
            &mut thread,
            "Explore".into(),
            Arc::new(AlwaysReadLlm(std::sync::atomic::AtomicUsize::new(0))),
            8192,
            cancel,
            steer_now,
            &steers,
            &immediate,
            &tx,
            4,
        )
        .await
        .unwrap();

        let last = thread.messages.last().unwrap();
        assert_eq!(last.role, MessageRole::Assistant);
        assert!(last.content.contains("Summary of progress so far."));
    }

    #[test]
    fn sanitize_generated_title_strips_noise() {
        assert_eq!(
            sanitize_generated_title("<think>hmm</think>\n\"Folders section ideas.\""),
            Some("Folders section ideas".to_string())
        );
        assert_eq!(
            sanitize_generated_title("Title: **fix sidebar title delay**!"),
            Some("Fix sidebar title delay".to_string())
        );
        assert_eq!(sanitize_generated_title("New Thread"), None);
        assert_eq!(sanitize_generated_title("   "), None);
    }

    #[test]
    fn extract_thoughts_preserves_inline_code_and_fenced_tags() {
        let raw = "Done — both changes are in:\n\n- Added `sanitize_generated_title()` (strips `<think>` blocks via `extract_thoughts`, markdown/quotes, trailing punctuation).\n```xml\n<thought>example</thought>\n<tool_call>{\"name\":\"read_file\"}</tool_call>\n```\n- Verified tests.";
        let (thoughts, clean) = extract_thoughts(raw);
        assert!(thoughts.is_empty());
        assert_eq!(clean, raw);

        let mixed = "<think>checking</think>\nStrips `<think>` and bare <think> mentions safely.";
        let (thoughts2, clean2) = extract_thoughts(mixed);
        assert_eq!(thoughts2, vec!["checking"]);
        assert_eq!(
            clean2,
            "Strips `<think>` and bare <think> mentions safely."
        );
    }

    #[tokio::test]
    async fn generate_thread_title_uses_provider() {
        struct TitleMock;
        impl LlmProvider for TitleMock {
            fn model_name(&self) -> String {
                "title-mock".into()
            }
            fn stream_completion(
                &self,
                _req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>>
            {
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    let _ = tx
                        .send(StreamEvent::TextDelta("\"Folders feature brainstorm\"".into()))
                        .await;
                    let _ = tx.send(StreamEvent::Done).await;
                    Ok(rx)
                })
            }
        }
        let title = generate_thread_title(
            Arc::new(TitleMock),
            "im a bit lost about what to do with the folders section",
            "Here are three directions you could take.",
        )
        .await;
        assert_eq!(title, Some("Folders feature brainstorm".to_string()));
    }

    #[test]
    fn parse_safety_verdict_handles_json_fences_and_fail_closed() {
        assert_eq!(
            parse_safety_verdict(
                "{\"decision\":\"allow\",\"reason\":\"read-only command\"}",
                "Run shell command: ls"
            ),
            SafetyVerdict::Allow
        );
        assert_eq!(
            parse_safety_verdict(
                "<think>checking</think>\n```json\n{\"decision\":\"ask\",\"reason\":\"deletes files\"}\n```",
                "Destructive shell command: rm -rf build"
            ),
            SafetyVerdict::Ask("Destructive shell command: rm -rf build (deletes files)".into())
        );
        assert_eq!(
            parse_safety_verdict("looks safe to me", "Run shell command: foo"),
            SafetyVerdict::Ask("Run shell command: foo".into())
        );
    }

    #[tokio::test]
    async fn review_tool_safety_uses_provider() {
        struct SafetyMock {
            reply: &'static str,
        }
        impl LlmProvider for SafetyMock {
            fn model_name(&self) -> String {
                "safety-mock".into()
            }
            fn stream_completion(
                &self,
                _req: CompletionRequest,
            ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>>
            {
                let reply = self.reply;
                Box::pin(async move {
                    let (tx, rx) = mpsc::channel(8);
                    let _ = tx.send(StreamEvent::TextDelta(reply.into())).await;
                    let _ = tx.send(StreamEvent::Done).await;
                    Ok(rx)
                })
            }
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let allow_verdict = review_tool_safety(
            Arc::new(SafetyMock {
                reply: "{\"decision\":\"allow\",\"reason\":\"read-only git status\"}",
            }),
            "run_shell",
            &serde_json::json!({"command": "git status"}),
            "Run shell command: git status",
            Some("/tmp/repo"),
            "check repo status",
            cancel.clone(),
        )
        .await;
        assert_eq!(allow_verdict, SafetyVerdict::Allow);

        let ask_verdict = review_tool_safety(
            Arc::new(SafetyMock {
                reply: "{\"decision\":\"ask\",\"reason\":\"destructive delete\"}",
            }),
            "run_shell",
            &serde_json::json!({"command": "rm -rf /tmp/repo"}),
            "Destructive shell command: rm -rf /tmp/repo",
            Some("/tmp/repo"),
            "clean up",
            cancel,
        )
        .await;
        assert_eq!(
            ask_verdict,
            SafetyVerdict::Ask(
                "Destructive shell command: rm -rf /tmp/repo (destructive delete)".into()
            )
        );
    }
}
