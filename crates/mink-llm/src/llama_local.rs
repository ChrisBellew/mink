use crate::types::{
    ChatMessage, CompletionRequest, LlmProvider, Role, StreamEvent, ToolCall, ToolDefinition,
};
use anyhow::Result;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use mink_index::Embedder;
use std::future::Future;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;
use tokio::sync::mpsc;

static LLAMA_BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();

fn shared_backend() -> Result<&'static LlamaBackend> {
    LLAMA_BACKEND
        .get_or_init(|| LlamaBackend::init().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| anyhow::anyhow!("failed to init llama.cpp backend: {e}"))
}

enum WorkerCmd {
    Chat {
        model_path: PathBuf,
        context_tokens: usize,
        req: CompletionRequest,
        tx: mpsc::Sender<StreamEvent>,
    },
    Unload,
}

static NEXT_LOCAL_TC_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub struct LocalLlamaEngine {
    model_cfg: Arc<Mutex<(PathBuf, usize)>>,
    cmd_tx: Option<std::sync::mpsc::SyncSender<WorkerCmd>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl LocalLlamaEngine {
    pub fn new(model_path: PathBuf, context_tokens: usize) -> Self {
        let (cmd_tx, cmd_rx) = std::sync::mpsc::sync_channel::<WorkerCmd>(16);
        let shared_cfg = Arc::new(Mutex::new((model_path, context_tokens)));

        let worker = std::thread::Builder::new()
            .name("mink-llama-worker".into())
            .spawn(move || {
                let Ok(backend) = shared_backend() else {
                    tracing::error!("failed to init llama.cpp backend");
                    return;
                };
                let mut pending_cmd: Option<WorkerCmd> = None;

                'worker: loop {
                    let cmd = match pending_cmd.take() {
                        Some(c) => c,
                        None => match cmd_rx.recv() {
                            Ok(c) => c,
                            Err(_) => break 'worker,
                        },
                    };
                    let WorkerCmd::Chat {
                        model_path,
                        mut context_tokens,
                        mut req,
                        mut tx,
                    } = cmd
                    else {
                        continue;
                    };

                    let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
                    let loaded_model = match LlamaModel::load_from_file(backend, &model_path, &params) {
                        Ok(m) => m,
                        Err(e) => {
                            let detail = inspect_local_gguf_meta(&model_path)
                                .and_then(|meta| {
                                    if let Some(arch) = meta.architecture.filter(|a| !is_supported_architecture(a)) {
                                        Some(format!(
                                            "Unsupported GGUF architecture '{arch}' for bundled llama.cpp runtime. Choose another model."
                                        ))
                                    } else if let Some(pre) = meta.pre_tokenizer.filter(|p| !is_supported_pre_tokenizer(p)) {
                                        Some(format!(
                                            "Unsupported GGUF pre-tokenizer '{pre}' for bundled llama.cpp runtime. Choose another model."
                                        ))
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or_else(|| format!("Failed to load model: {e}"));
                            let _ = tx.blocking_send(StreamEvent::Error(detail));
                            continue;
                        }
                    };

                    'model_session: loop {
                        let n_ctx_u32 = context_tokens.max(2048) as u32;
                        let ctx_params =
                            LlamaContextParams::default().with_n_ctx(NonZeroU32::new(n_ctx_u32));
                        let mut ctx = match loaded_model.new_context(backend, ctx_params) {
                            Ok(c) => c,
                            Err(e) => {
                                let _ = tx.blocking_send(StreamEvent::Error(format!(
                                    "Inference error: failed to create llama context: {e}"
                                )));
                                break 'model_session;
                            }
                        };
                        let mut cached_tokens: Vec<LlamaToken> = Vec::new();

                        loop {
                            if let Err(e) = run_inference(
                                &loaded_model,
                                &mut ctx,
                                &mut cached_tokens,
                                n_ctx_u32,
                                &req,
                                &tx,
                            ) {
                                let _ = tx.blocking_send(StreamEvent::Error(format!(
                                    "Inference error: {e}"
                                )));
                            }

                            match cmd_rx.recv() {
                                Ok(WorkerCmd::Unload) => break 'model_session,
                                Ok(WorkerCmd::Chat {
                                    model_path: mp,
                                    context_tokens: ct,
                                    req: r,
                                    tx: t,
                                }) => {
                                    if mp == model_path && ct == context_tokens {
                                        req = r;
                                        tx = t;
                                    } else if mp == model_path {
                                        context_tokens = ct;
                                        req = r;
                                        tx = t;
                                        continue 'model_session;
                                    } else {
                                        pending_cmd = Some(WorkerCmd::Chat {
                                            model_path: mp,
                                            context_tokens: ct,
                                            req: r,
                                            tx: t,
                                        });
                                        break 'model_session;
                                    }
                                }
                                Err(_) => break 'worker,
                            }
                        }
                    }
                }
            })
            .ok();

        Self {
            model_cfg: shared_cfg,
            cmd_tx: Some(cmd_tx),
            worker,
        }
    }

    pub fn set_model(&self, path: PathBuf, context_tokens: usize) {
        if let Ok(mut guard) = self.model_cfg.lock() {
            *guard = (path, context_tokens);
        }
    }

    pub fn unload(&self) {
        if let Some(ref cmd_tx) = self.cmd_tx {
            let _ = cmd_tx.try_send(WorkerCmd::Unload);
        }
    }
}

impl Drop for LocalLlamaEngine {
    fn drop(&mut self) {
        self.cmd_tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl LlmProvider for LocalLlamaEngine {
    fn model_name(&self) -> String {
        self.model_cfg
            .lock()
            .ok()
            .and_then(|p| p.0.file_name().map(|n| n.to_string_lossy().to_string()))
            .unwrap_or_else(|| "local-gguf".into())
    }

    fn stream_completion(
        &self,
        req: CompletionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
        let (model_path, context_tokens) = self.model_cfg.lock().unwrap().clone();
        let cmd_tx = self.cmd_tx.clone();
        Box::pin(async move {
            let Some(cmd_tx) = cmd_tx else {
                anyhow::bail!("LocalLlamaEngine is shutting down");
            };
            let (tx, rx) = mpsc::channel(128);
            cmd_tx
                .send(WorkerCmd::Chat {
                    model_path,
                    context_tokens,
                    req,
                    tx,
                })
                .map_err(|_| anyhow::anyhow!("llama worker thread exited"))?;
            Ok(rx)
        })
    }
}

/// Returns how many leading tokens of `cached` can be reused for `next`,
/// always leaving at least 1 token to decode so logits at `-1` are populated.
pub fn compute_prefix_reuse_len<T: PartialEq>(cached: &[T], next: &[T]) -> usize {
    let lcp = cached
        .iter()
        .zip(next.iter())
        .take_while(|(a, b)| a == b)
        .count();
    lcp.min(next.len().saturating_sub(1))
}

fn run_inference(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    cached_tokens: &mut Vec<LlamaToken>,
    n_ctx_u32: u32,
    req: &CompletionRequest,
    tx: &mpsc::Sender<StreamEvent>,
) -> Result<()> {
    let tmpl_str = model
        .chat_template(None)
        .ok()
        .and_then(|t| t.to_str().ok().map(str::to_string));
    let chat_format = detect_chat_format(tmpl_str.as_deref());
    let prompt = format_prompt_for_format(chat_format, &req.messages, &req.tools);
    let vocab = model.vocab();
    let tokens = vocab.tokenize(prompt.as_bytes(), true, true);

    let n_ctx_i32 = n_ctx_u32 as i32;
    if tokens.len() as i32 >= n_ctx_i32 - 32 {
        anyhow::bail!(
            "prompt ({} tokens) exceeds context window ({} tokens)",
            tokens.len(),
            n_ctx_i32
        );
    }

    let mut start_pos = compute_prefix_reuse_len(cached_tokens, &tokens);
    if start_pos == 0 {
        if !cached_tokens.is_empty() {
            ctx.clear_kv_cache();
            cached_tokens.clear();
        }
    } else if start_pos < cached_tokens.len() {
        match ctx.clear_kv_cache_seq(Some(0), Some(start_pos as u32), None) {
            Ok(true) => cached_tokens.truncate(start_pos),
            _ => {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                start_pos = 0;
            }
        }
    }
    tracing::info!(
        cached_tokens = start_pos,
        new_prompt_tokens = tokens.len().saturating_sub(start_pos),
        total_prompt_tokens = tokens.len(),
        "local kv prefix cache"
    );

    let mut batch = LlamaBatch::new(512, 1);
    let last_idx = tokens.len().saturating_sub(1);
    let mut batch_start = start_pos;
    for i in start_pos..tokens.len() {
        if req.cancel.load(Ordering::Relaxed) {
            let _ = tx.blocking_send(StreamEvent::Done);
            return Ok(());
        }
        batch.add(tokens[i], i as i32, &[0], i == last_idx)?;
        if batch.n_tokens() >= 512 || i == last_idx {
            if let Err(e) = ctx.decode(&mut batch) {
                ctx.clear_kv_cache();
                cached_tokens.clear();
                return Err(e.into());
            }
            cached_tokens.extend_from_slice(&tokens[batch_start..=i]);
            batch.clear();
            batch_start = i + 1;
        }
    }

    let mut sampler = LlamaSampler::chain_simple([
        LlamaSampler::temp(req.temperature),
        LlamaSampler::top_p(0.95, 1),
        LlamaSampler::dist(42),
    ]);

    let start = Instant::now();
    let mut n_cur = tokens.len() as i32;
    let mut generated = 0usize;
    let mut full_output = String::new();
    let mut in_tool_tag = false;
    let mut seen_tool_call = false;
    let mut tool_buf = String::new();
    let mut pending_buf = String::new();
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut normalizer = StreamNormalizer::new(chat_format);
    let include_special = matches!(chat_format, ChatFormat::Muse | ChatFormat::Gemma4);

    for _ in 0..req.max_tokens {
        if req.cancel.load(Ordering::Relaxed) || n_cur + 1 >= n_ctx_i32 || tx.is_closed() {
            break;
        }
        let token = sampler.sample(&ctx, -1);
        sampler.accept(token);
        if vocab.is_eog(token) {
            break;
        }
        let bytes = vocab.token_to_piece(token, include_special, None);
        utf8_buf.extend_from_slice(&bytes);
        let raw_piece = match std::str::from_utf8(&utf8_buf) {
            Ok(s) => {
                let owned = s.to_string();
                utf8_buf.clear();
                owned
            }
            Err(e) if e.error_len().is_none() => {
                let valid_len = e.valid_up_to();
                let owned = String::from_utf8_lossy(&utf8_buf[..valid_len]).to_string();
                utf8_buf.drain(..valid_len);
                owned
            }
            Err(_) => {
                let owned = String::from_utf8_lossy(&utf8_buf).to_string();
                utf8_buf.clear();
                owned
            }
        };
        generated += 1;

        let (piece, hit_stop) = normalizer.push(&raw_piece);
        full_output.push_str(&piece);

        let mut stop_after_tool = false;
        let inside_think = is_inside_think(&full_output);
        pending_buf.push_str(&piece);
        loop {
            if in_tool_tag {
                if let Some(end_idx) = pending_buf.find("</tool_call>") {
                    tool_buf.push_str(&pending_buf[..end_idx]);
                    pending_buf.drain(..end_idx + "</tool_call>".len());
                    in_tool_tag = false;
                    let wrapped = format!("<tool_call>{tool_buf}</tool_call>");
                    let valid = !parse_tool_calls(&wrapped).is_empty();
                    tool_buf.clear();
                    if valid {
                        seen_tool_call = true;
                    } else {
                        let _ = tx.blocking_send(StreamEvent::TextDelta(wrapped));
                    }
                } else {
                    let keep = "</tool_call>".len();
                    if pending_buf.len() > keep {
                        let mut cut = pending_buf.len() - keep;
                        while cut < pending_buf.len() && !pending_buf.is_char_boundary(cut) {
                            cut += 1;
                        }
                        if tool_buf.len() < 32_768 {
                            tool_buf.push_str(&pending_buf[..cut]);
                        }
                        pending_buf.drain(..cut);
                    }
                    break;
                }
            } else if inside_think {
                if !pending_buf.is_empty() {
                    let _ = tx.blocking_send(StreamEvent::TextDelta(std::mem::take(&mut pending_buf)));
                }
                break;
            } else if let Some(idx) = pending_buf.find("<tool_call>") {
                if idx > 0 {
                    let _ = tx.blocking_send(StreamEvent::TextDelta(pending_buf[..idx].to_string()));
                }
                pending_buf.drain(..idx + "<tool_call>".len());
                tool_buf.clear();
                in_tool_tag = true;
            } else if seen_tool_call {
                let trimmed = pending_buf.trim_start();
                if !trimmed.is_empty() && trailing_tag_prefix_len(trimmed, "<tool_call>") == 0 {
                    pending_buf.clear();
                    stop_after_tool = true;
                }
                break;
            } else {
                let hold = trailing_tag_prefix_len(&pending_buf, "<tool_call>");
                let emit_len = pending_buf.len() - hold;
                if emit_len > 0 {
                    let _ = tx.blocking_send(StreamEvent::TextDelta(
                        pending_buf[..emit_len].to_string(),
                    ));
                    pending_buf.drain(..emit_len);
                }
                break;
            }
        }
        if stop_after_tool || hit_stop {
            break;
        }

        batch.clear();
        batch.add(token, n_cur, &[0], true)?;
        n_cur += 1;
        if let Err(e) = ctx.decode(&mut batch) {
            ctx.clear_kv_cache();
            cached_tokens.clear();
            return Err(e.into());
        }
        cached_tokens.push(token);
    }

    let tail = normalizer.finish();
    if !tail.is_empty() {
        full_output.push_str(&tail);
        if !seen_tool_call && !in_tool_tag {
            pending_buf.push_str(&tail);
        }
    }

    if !in_tool_tag && !seen_tool_call && !pending_buf.is_empty() {
        let _ = tx.blocking_send(StreamEvent::TextDelta(pending_buf));
    }

    let allowed_names: Vec<&str> = req.tools.iter().map(|t| t.name.as_str()).collect();
    for mut tc in parse_tool_calls_with_tools(&full_output, &allowed_names) {
        let seq = NEXT_LOCAL_TC_ID.fetch_add(1, Ordering::Relaxed);
        tc.id = format!("local_tc_{seq}");
        let _ = tx.blocking_send(StreamEvent::ToolCall(tc));
    }

    let elapsed = start.elapsed().as_secs_f32().max(0.01);
    let _ = tx.blocking_send(StreamEvent::Usage {
        prompt_tokens: tokens.len(),
        completion_tokens: generated,
        tok_per_sec: generated as f32 / elapsed,
        cost_usd: None,
    });
    let _ = tx.blocking_send(StreamEvent::Done);
    Ok(())
}

fn trailing_tag_prefix_len(text: &str, tag: &str) -> usize {
    let max_k = text.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_k).rev() {
        if text.is_char_boundary(text.len() - k) && text.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    ChatMl,
    Muse,
    Gemma4,
    Llama3,
}

pub fn detect_chat_format(template: Option<&str>) -> ChatFormat {
    let Some(t) = template else {
        return ChatFormat::ChatMl;
    };
    if t.contains("<|start|>") && t.contains("<|message|>") && t.contains("<|eot|>") {
        ChatFormat::Muse
    } else if t.contains("<|turn>") && t.contains("<turn|>") {
        ChatFormat::Gemma4
    } else if t.contains("<|start_header_id|>") && t.contains("<|eot_id|>") {
        ChatFormat::Llama3
    } else {
        ChatFormat::ChatMl
    }
}

pub fn format_prompt_for_format(
    format: ChatFormat,
    messages: &[ChatMessage],
    tools: &[ToolDefinition],
) -> String {
    match format {
        ChatFormat::ChatMl => format_chatml_prompt(messages, tools),
        ChatFormat::Muse => format_muse_prompt(messages, tools),
        ChatFormat::Gemma4 => format_gemma4_prompt(messages, tools),
        ChatFormat::Llama3 => format_llama3_prompt(messages, tools),
    }
}

fn build_tools_instructions(tools: &[ToolDefinition]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut sys_extra = String::from(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let schema = serde_json::json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
        });
        sys_extra.push_str(&schema.to_string());
        sys_extra.push('\n');
    }
    sys_extra.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\nWait for the tool response before continuing. Never simulate tool calls in code blocks or fabricate tool output.\n");
    sys_extra
}

fn append_assistant_tool_calls(out: &mut String, m: &ChatMessage) {
    for tc in &m.tool_calls {
        if !m.content.is_empty() {
            out.push('\n');
        }
        out.push_str("<tool_call>\n{\"name\": ");
        out.push_str(&serde_json::to_string(&tc.name).unwrap_or_else(|_| "\"tool\"".into()));
        out.push_str(", \"arguments\": ");
        if tc.arguments.trim().is_empty() {
            out.push_str("{}");
        } else {
            out.push_str(tc.arguments.trim());
        }
        out.push_str("}\n</tool_call>");
    }
}

fn format_muse_prompt(messages: &[ChatMessage], tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    let sys_extra = build_tools_instructions(tools);
    let muse_footer = "\n\nReasoning strength: 32.\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"user\": final response to the user.";

    let mut idx = 0;
    out.push_str("<|start|>system<|message|>");
    if let Some(first) = messages.first()
        && first.role == Role::System
    {
        out.push_str(&first.content);
        idx = 1;
    }
    out.push_str(&sys_extra);
    out.push_str(muse_footer);
    out.push_str("<|eot|>");

    for m in &messages[idx..] {
        match m.role {
            Role::System => {
                out.push_str("<|start|>system<|message|>");
                out.push_str(&m.content);
                out.push_str("<|eot|>");
            }
            Role::User => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&m.content);
                out.push_str("<|eot|>");
            }
            Role::Tool => {
                out.push_str("<|start|>user<|message|><tool_response>\n");
                out.push_str(&m.content);
                out.push_str("\n</tool_response><|eot|>");
            }
            Role::Assistant => {
                out.push_str("<|start|>assistant to=user<|message|>");
                out.push_str(&m.content);
                append_assistant_tool_calls(&mut out, m);
                out.push_str("<|eot|>");
            }
        }
    }
    out.push_str("<|start|>assistant");
    out
}

fn format_gemma4_prompt(messages: &[ChatMessage], tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    let sys_extra = build_tools_instructions(tools);
    for (i, m) in messages.iter().enumerate() {
        let role = match m.role {
            Role::System => "system",
            Role::User | Role::Tool => "user",
            Role::Assistant => "model",
        };
        out.push_str(&format!("<|turn>{role}\n"));
        if m.role == Role::Tool {
            out.push_str("<tool_response>\n");
            out.push_str(&m.content);
            out.push_str("\n</tool_response>");
        } else {
            out.push_str(&m.content);
            if m.role == Role::Assistant {
                append_assistant_tool_calls(&mut out, m);
            }
        }
        if i == 0 && m.role == Role::System && !sys_extra.is_empty() {
            out.push_str(&sys_extra);
        }
        out.push_str("<turn|>\n");
    }
    out.push_str("<|turn>model\n");
    out
}

fn format_llama3_prompt(messages: &[ChatMessage], tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    let sys_extra = build_tools_instructions(tools);
    for (i, m) in messages.iter().enumerate() {
        let role = match m.role {
            Role::System => "system",
            Role::User | Role::Tool => "user",
            Role::Assistant => "assistant",
        };
        out.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n"));
        if m.role == Role::Tool {
            out.push_str("<tool_response>\n");
            out.push_str(&m.content);
            out.push_str("\n</tool_response>");
        } else {
            out.push_str(&m.content);
            if m.role == Role::Assistant {
                append_assistant_tool_calls(&mut out, m);
            }
        }
        if i == 0 && m.role == Role::System && !sys_extra.is_empty() {
            out.push_str(&sys_extra);
        }
        out.push_str("<|eot_id|>");
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum MuseState {
    Header,
    Thinking,
    Visible,
    ToolCall { recipient: String, body: String },
}

pub struct StreamNormalizer {
    format: ChatFormat,
    muse_state: MuseState,
    buf: String,
}

impl StreamNormalizer {
    pub fn new(format: ChatFormat) -> Self {
        Self {
            format,
            muse_state: MuseState::Header,
            buf: String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> (String, bool) {
        self.buf.push_str(piece);
        match self.format {
            ChatFormat::Muse => self.pump_muse(),
            ChatFormat::Gemma4 => self.pump_gemma4(),
            ChatFormat::ChatMl | ChatFormat::Llama3 => self.pump_stop_markers(&[
                "<|im_end|>",
                "<|im_start|>",
                "<|eot_id|>",
                "<|eot|>",
                "<end_of_turn>",
                "<turn|>",
            ]),
        }
    }

    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        match self.format {
            ChatFormat::Muse => match std::mem::replace(&mut self.muse_state, MuseState::Visible) {
                MuseState::Thinking => {
                    out.push_str(&self.buf);
                    out.push_str("</think>");
                }
                MuseState::Visible => {
                    out.push_str(&self.buf);
                }
                MuseState::ToolCall { recipient, mut body } => {
                    if body.len() < 32_768 {
                        body.push_str(&self.buf);
                    }
                    out.push_str(&format_muse_recipient_tool_call(&recipient, &body));
                }
                MuseState::Header => {}
            },
            _ => {
                out.push_str(&self.buf);
            }
        }
        self.buf.clear();
        out
    }

    fn pump_muse(&mut self) -> (String, bool) {
        const MARKERS: &[&str] = &[
            "<|eot|>",
            "<|eom|>",
            "<|start|>",
            "<|im_end|>",
            "<|im_start|>",
        ];
        let mut out = String::new();
        loop {
            match self.muse_state {
                MuseState::Header => {
                    let msg_idx = self.buf.find("<|message|>");
                    let eot_idx = self
                        .buf
                        .find("<|eot|>")
                        .or_else(|| self.buf.find("<|start|>user"))
                        .or_else(|| self.buf.find("<|start|>system"));
                    if let Some(ei) = eot_idx
                        && msg_idx.is_none_or(|mi| ei < mi)
                    {
                        self.buf.clear();
                        return (out, true);
                    }
                    if let Some(idx) = msg_idx {
                        let header = &self.buf[..idx];
                        let recipient = header
                            .split("to=")
                            .nth(1)
                            .and_then(|s| s.split_whitespace().next());
                        match recipient {
                            Some("self") => {
                                self.muse_state = MuseState::Thinking;
                                out.push_str("<think>");
                            }
                            Some("user") | Some("commentary") | None => {
                                self.muse_state = MuseState::Visible;
                            }
                            Some(other) => {
                                self.muse_state = MuseState::ToolCall {
                                    recipient: other.to_string(),
                                    body: String::new(),
                                };
                            }
                        }
                        self.buf.drain(..idx + "<|message|>".len());
                    } else {
                        if self.buf.len() > 80 {
                            self.muse_state = MuseState::Visible;
                            out.push_str(&std::mem::take(&mut self.buf));
                        }
                        return (out, false);
                    }
                }
                MuseState::ToolCall { .. } => {
                    let earliest = MARKERS
                        .iter()
                        .filter_map(|m| self.buf.find(m).map(|idx| (idx, *m)))
                        .min_by_key(|(idx, _)| *idx);
                    if let Some((idx, marker)) = earliest {
                        let chunk = self.buf[..idx].to_string();
                        self.buf.drain(..idx + marker.len());
                        let (recipient, mut body) = match std::mem::replace(
                            &mut self.muse_state,
                            MuseState::Header,
                        ) {
                            MuseState::ToolCall { recipient, body } => (recipient, body),
                            _ => unreachable!(),
                        };
                        if body.len() < 32_768 {
                            body.push_str(&chunk);
                        }
                        out.push_str(&format_muse_recipient_tool_call(&recipient, &body));
                        if matches!(marker, "<|eot|>" | "<|im_end|>" | "<|im_start|>") {
                            self.muse_state = MuseState::Visible;
                            self.buf.clear();
                            return (out, true);
                        }
                    } else {
                        let hold = MARKERS
                            .iter()
                            .map(|m| trailing_tag_prefix_len(&self.buf, m))
                            .max()
                            .unwrap_or(0);
                        let emit = self.buf.len() - hold;
                        if emit > 0 {
                            let chunk = self.buf[..emit].to_string();
                            self.buf.drain(..emit);
                            if let MuseState::ToolCall { body, .. } = &mut self.muse_state
                                && body.len() < 32_768
                            {
                                body.push_str(&chunk);
                            }
                        }
                        return (out, false);
                    }
                }
                MuseState::Thinking | MuseState::Visible => {
                    let earliest = MARKERS
                        .iter()
                        .filter_map(|m| self.buf.find(m).map(|idx| (idx, *m)))
                        .min_by_key(|(idx, _)| *idx);
                    if let Some((idx, marker)) = earliest {
                        if idx > 0 {
                            out.push_str(&self.buf[..idx]);
                        }
                        self.buf.drain(..idx + marker.len());
                        if self.muse_state == MuseState::Thinking {
                            out.push_str("</think>");
                        }
                        if matches!(marker, "<|eot|>" | "<|im_end|>" | "<|im_start|>") {
                            self.muse_state = MuseState::Visible;
                            self.buf.clear();
                            return (out, true);
                        }
                        self.muse_state = MuseState::Header;
                    } else {
                        let hold = MARKERS
                            .iter()
                            .map(|m| trailing_tag_prefix_len(&self.buf, m))
                            .max()
                            .unwrap_or(0);
                        let emit = self.buf.len() - hold;
                        if emit > 0 {
                            out.push_str(&self.buf[..emit]);
                            self.buf.drain(..emit);
                        }
                        return (out, false);
                    }
                }
            }
        }
    }

    fn pump_gemma4(&mut self) -> (String, bool) {
        const MARKERS: &[&str] = &[
            "<|thought>",
            "<thought|>",
            "<turn|>",
            "<|turn>user",
            "<|turn>system",
            "<end_of_turn>",
            "<|im_end|>",
            "<|im_start|>",
        ];
        let mut out = String::new();
        loop {
            let earliest = MARKERS
                .iter()
                .filter_map(|m| self.buf.find(m).map(|idx| (idx, *m)))
                .min_by_key(|(idx, _)| *idx);
            if let Some((idx, marker)) = earliest {
                if idx > 0 {
                    out.push_str(&self.buf[..idx]);
                }
                self.buf.drain(..idx + marker.len());
                match marker {
                    "<|thought>" => out.push_str("<think>"),
                    "<thought|>" => out.push_str("</think>"),
                    _ => return (out, true),
                }
            } else {
                let hold = MARKERS
                    .iter()
                    .map(|m| trailing_tag_prefix_len(&self.buf, m))
                    .max()
                    .unwrap_or(0);
                let emit = self.buf.len() - hold;
                if emit > 0 {
                    out.push_str(&self.buf[..emit]);
                    self.buf.drain(..emit);
                }
                return (out, false);
            }
        }
    }

    fn pump_stop_markers(&mut self, markers: &[&str]) -> (String, bool) {
        let earliest = markers
            .iter()
            .filter_map(|m| self.buf.find(m).map(|idx| (idx, *m)))
            .min_by_key(|(idx, _)| *idx);
        if let Some((idx, _)) = earliest {
            let out = self.buf[..idx].to_string();
            self.buf.clear();
            return (out, true);
        }
        let hold = markers
            .iter()
            .map(|m| trailing_tag_prefix_len(&self.buf, m))
            .max()
            .unwrap_or(0);
        let emit = self.buf.len() - hold;
        if emit > 0 {
            let out = self.buf[..emit].to_string();
            self.buf.drain(..emit);
            (out, false)
        } else {
            (String::new(), false)
        }
    }
}

pub fn format_chatml_prompt(messages: &[ChatMessage], tools: &[ToolDefinition]) -> String {
    let mut out = String::new();
    let sys_extra = build_tools_instructions(tools);

    for (i, m) in messages.iter().enumerate() {
        let role = match m.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        out.push_str(&format!("<|im_start|>{role}\n"));
        if m.role == Role::Tool {
            out.push_str("<tool_response>\n");
            out.push_str(&m.content);
            out.push_str("\n</tool_response>");
        } else {
            out.push_str(&m.content);
            if m.role == Role::Assistant {
                append_assistant_tool_calls(&mut out, m);
            }
        }
        if i == 0 && m.role == Role::System && !sys_extra.is_empty() {
            out.push_str(&sys_extra);
        }
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn push_parsed_tool_value(val: &serde_json::Value, calls: &mut Vec<ToolCall>, idx: &mut usize) {
    if let Some(arr) = val.as_array() {
        for item in arr {
            push_parsed_tool_value(item, calls, idx);
        }
        return;
    }
    if let Some(name) = val["name"].as_str() {
        let raw_args = if !val["arguments"].is_null() {
            &val["arguments"]
        } else {
            &val["parameters"]
        };
        let args = if raw_args.is_null() {
            "{}".to_string()
        } else if raw_args.is_string() {
            raw_args.as_str().unwrap_or("{}").to_string()
        } else {
            raw_args.to_string()
        };
        *idx += 1;
        calls.push(ToolCall {
            id: format!("local_tc_{}", *idx),
            name: name.to_string(),
            arguments: args,
        });
    }
}

fn strip_think_blocks(text: &str) -> String {
    let tags = [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<reasoning>", "</reasoning>"),
        ("<|thought|>", "<|/thought|>"),
    ];
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        let lower = rest.to_ascii_lowercase();
        let next = tags
            .iter()
            .filter_map(|(o, c)| lower.find(o).map(|pos| (pos, *o, *c)))
            .min_by_key(|(pos, _, _)| *pos);
        let Some((pos, open, close)) = next else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos]);
        let after = &rest[pos + open.len()..];
        let after_lower = after.to_ascii_lowercase();
        if let Some(end_idx) = after_lower.find(close) {
            rest = &after[end_idx + close.len()..];
        } else {
            break;
        }
    }
    out
}

fn is_inside_think(text: &str) -> bool {
    let tags = [
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
        ("<reasoning>", "</reasoning>"),
        ("<|thought|>", "<|/thought|>"),
    ];
    let mut rest = text;
    while !rest.is_empty() {
        let lower = rest.to_ascii_lowercase();
        let next = tags
            .iter()
            .filter_map(|(o, c)| lower.find(o).map(|pos| (pos, *o, *c)))
            .min_by_key(|(pos, _, _)| *pos);
        let Some((pos, open, close)) = next else {
            return false;
        };
        let after = &rest[pos + open.len()..];
        let after_lower = after.to_ascii_lowercase();
        if let Some(end_idx) = after_lower.find(close) {
            rest = &after[end_idx + close.len()..];
        } else {
            return true;
        }
    }
    false
}

pub fn parse_tool_calls(text: &str) -> Vec<ToolCall> {
    let outside = strip_think_blocks(text);
    let mut calls = Vec::new();
    let mut rest = outside.as_str();
    let mut idx = 0usize;
    let delimiters = [
        ("<tool_call>", "</tool_call>"),
        ("<|tool_call|>", "<|/tool_call|>"),
        ("```tool_call\n", "```"),
    ];
    while !rest.is_empty() {
        let next = delimiters
            .iter()
            .filter_map(|(o, c)| rest.find(o).map(|pos| (pos, *o, *c)))
            .min_by_key(|(pos, _, _)| *pos);
        let Some((start, open, close)) = next else {
            break;
        };
        let after = &rest[start + open.len()..];
        let Some(end) = after.find(close) else {
            break;
        };
        let json_str = after[..end].trim();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
            push_parsed_tool_value(&val, &mut calls, &mut idx);
        }
        rest = &after[end + close.len()..];
    }
    calls
}

fn format_muse_recipient_tool_call(recipient: &str, body: &str) -> String {
    let trimmed = body.trim();
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
        if val.get("name").and_then(|v| v.as_str()).is_some() || val.is_array() {
            return format!("<tool_call>\n{trimmed}\n</tool_call>");
        }
        return format!(
            "<tool_call>\n{}\n</tool_call>",
            serde_json::json!({ "name": recipient, "arguments": val })
        );
    }
    if !trimmed.is_empty() && recipient != "tool_call" {
        trimmed.to_string()
    } else {
        String::new()
    }
}

/// Parses `<tool_call>` blocks, falling back to bare JSON tool-call objects whose `"name"` is in `allowed_tool_names`.
pub fn parse_tool_calls_with_tools(text: &str, allowed_tool_names: &[&str]) -> Vec<ToolCall> {
    let tagged = parse_tool_calls(text);
    if !tagged.is_empty() || allowed_tool_names.is_empty() {
        return tagged;
    }

    let outside = strip_think_blocks(text);
    let bytes = outside.as_bytes();
    let mut calls = Vec::new();
    let mut idx = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'{' {
            i += 1;
            continue;
        }
        let mut depth = 0i32;
        let mut in_str = false;
        let mut esc = false;
        let mut end_pos = None;
        for (offset, &b) in bytes[i..].iter().enumerate() {
            if in_str {
                if esc {
                    esc = false;
                } else if b == b'\\' {
                    esc = true;
                } else if b == b'"' {
                    in_str = false;
                }
            } else {
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            end_pos = Some(i + offset);
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        let Some(end) = end_pos else {
            break;
        };
        let slice = &outside[i..=end];
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(slice)
            && let Some(name) = val.get("name").and_then(|v| v.as_str())
            && allowed_tool_names.contains(&name)
            && (val.get("arguments").is_some() || val.get("parameters").is_some())
        {
            push_parsed_tool_value(&val, &mut calls, &mut idx);
        }
        i = end + 1;
    }
    calls
}

pub struct LlamaEmbedder {
    model_id: String,
    model_path: PathBuf,
    dim: usize,
}

impl LlamaEmbedder {
    pub fn new(model_path: PathBuf, dim: usize) -> Self {
        let model_id = model_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "embed-gguf".into());
        Self {
            model_id,
            model_path,
            dim,
        }
    }
}

impl Embedder for LlamaEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let backend = shared_backend()?;
        let params = LlamaModelParams::default().with_n_gpu_layers(u32::MAX);
        let model = LlamaModel::load_from_file(backend, &self.model_path, &params)?;
        let ctx_params = LlamaContextParams::default().with_embeddings(true);
        let mut ctx = model.new_context(backend, ctx_params)?;

        let vocab = model.vocab();
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let tokens = vocab.tokenize(text.as_bytes(), true, false);
            let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
            let last = tokens.len().saturating_sub(1);
            for (i, tok) in tokens.iter().enumerate() {
                batch.add(*tok, i as i32, &[0], i == last)?;
            }
            ctx.clear_kv_cache();
            ctx.decode(&mut batch)?;
            let emb = ctx.embeddings_seq_ith(0)?;
            out.push(emb.to_vec());
        }
        Ok(out)
    }
}

/// Minimal metadata extracted from a GGUF file header.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufHeaderMeta {
    pub architecture: Option<String>,
    pub pre_tokenizer: Option<String>,
}

/// Returns `true` if `arch` is a `general.architecture` value supported by `llama.cpp` (`1579b025`).
pub fn is_supported_architecture(arch: &str) -> bool {
    matches!(
        arch,
        "clip"
            | "llama"
            | "llama4"
            | "deci"
            | "falcon"
            | "grok"
            | "gpt2"
            | "gptj"
            | "gptneox"
            | "mpt"
            | "baichuan"
            | "starcoder"
            | "refact"
            | "bert"
            | "modern-bert"
            | "nomic-bert"
            | "nomic-bert-moe"
            | "neo-bert"
            | "jina-bert-v2"
            | "jina-bert-v3"
            | "eurobert"
            | "bloom"
            | "stablelm"
            | "qwen"
            | "qwen2"
            | "qwen2moe"
            | "qwen2vl"
            | "sensenova_u1"
            | "qwen3"
            | "flint"
            | "qwen3moe"
            | "clover_moe"
            | "qwen3next"
            | "qwen3vl"
            | "qwen3vlmoe"
            | "qwen35"
            | "qwen35moe"
            | "clef"
            | "clef-omni"
            | "vllm-decision2"
            | "qwen4exp"
            | "phi2"
            | "phi3"
            | "phimoe"
            | "plamo"
            | "plamo2"
            | "plamo3"
            | "codeshell"
            | "orion"
            | "internlm2"
            | "minicpm"
            | "minicpm3"
            | "gemma"
            | "gemma2"
            | "gemma3"
            | "gemma3n"
            | "gemma4"
            | "gemma4-assistant"
            | "gemma-embedding"
            | "gemma-embedding2"
            | "starcoder2"
            | "mamba"
            | "mamba2"
            | "maple"
            | "jamba"
            | "falcon-h1"
            | "xverse"
            | "command-r"
            | "cohere2"
            | "cohere2moe"
            | "dbrx"
            | "olmo"
            | "olmo2"
            | "olmoe"
            | "muse-glimmer"
            | "muse-spark"
            | "openelm"
            | "arctic"
            | "deepseek"
            | "deepseek2"
            | "deepseek2-ocr"
            | "deepseek32"
            | "deepseek4"
            | "deepseek41"
            | "xing4_0"
            | "chatglm"
            | "glm4"
            | "glm4moe"
            | "glm-dsa"
            | "bitnet"
            | "t5"
            | "t5encoder"
            | "jais"
            | "jais2"
            | "nemotron"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "metis16"
            | "exaone"
            | "exaone4"
            | "exaone-moe"
            | "rwkv6"
            | "rwkv6qwen2"
            | "rwkv7"
            | "arwkv7"
            | "granite"
            | "granitemoe"
            | "granitehybrid"
            | "graniteswitch"
            | "granite_swa"
            | "chameleon"
            | "wavtokenizer-dec"
            | "plm"
            | "bailingmoe"
            | "bailingmoe2"
            | "bailingmoe3"
            | "dots1"
            | "dots3note"
            | "arcee"
            | "afmoe"
            | "minicpm5_moe"
            | "laguna"
            | "ernie4_5"
            | "ernie4_5-moe"
            | "hunyuan-moe"
            | "hunyuan-dense"
            | "hunyuan_vl"
            | "hy_v3"
            | "hy_v4"
            | "hy_v4_flash"
            | "smollm3"
            | "gpt-oss"
            | "lfm2"
            | "lfm2moe"
            | "lfm3"
            | "zaya1"
            | "dream"
            | "smallthinker"
            | "llada"
            | "llada-moe"
            | "seed_oss"
            | "grovemoe"
            | "apertus"
            | "minimax-01"
            | "hrm_text"
            | "limite"
            | "minimax-m2"
            | "minimax-m3"
            | "cogvlm"
            | "rnd1"
            | "pangu-embedded"
            | "mistral3"
            | "eagle3"
            | "dflash"
            | "mistral4"
            | "mistral-large4"
            | "paddleocr"
            | "mimo2"
            | "step35"
            | "spark2_5"
            | "llama-embed"
            | "maincoder"
            | "maion-coder"
            | "kimi-linear"
            | "kimi-k3"
            | "kimi-k31"
            | "raon1"
            | "glm5-next"
            | "talkie"
            | "mellum"
            | "nanbeige"
            | "qwen3tts"
            | "pockettts"
            | "moshi"
            | "zonos3"
            | "kokoro"
            | "tiny-voca"
            | "k2-horizon"
            | "beam"
            | "ergo"
            | "kolibri1"
            | "ricursive"
            | "inkling2"
            | "inkling2_loop"
            | "domynedge"
    )
}

/// Returns `true` if both architecture and pre-tokenizer (when present) are supported.
pub fn is_supported_gguf_meta(meta: &GgufHeaderMeta) -> bool {
    meta.architecture
        .as_deref()
        .is_none_or(is_supported_architecture)
        && meta
            .pre_tokenizer
            .as_deref()
            .is_none_or(is_supported_pre_tokenizer)
}

/// Returns `true` if `pre` is a `tokenizer.ggml.pre` value supported by `llama.cpp` (`1579b025`).
pub fn is_supported_pre_tokenizer(pre: &str) -> bool {
    matches!(
        pre,
        "a.x-4.0"
            | "afmoe"
            | "bailingmoe"
            | "bailingmoe2"
            | "bloom"
            | "chameleon"
            | "chatglm-bpe"
            | "codeshell"
            | "cohere2moe"
            | "command-r"
            | "dbrx"
            | "deepseek-coder"
            | "deepseek-llm"
            | "deepseek-r1-qwen"
            | "deepseek-v3"
            | "default"
            | "domyn-edge"
            | "domyn-small"
            | "exaone"
            | "exaone-moe"
            | "exaone4"
            | "f2llmv2"
            | "falcon"
            | "falcon-h1"
            | "falcon3"
            | "flint"
            | "gemma4"
            | "gigachat"
            | "glm4"
            | "glm5"
            | "gpt-2"
            | "gpt-4o"
            | "gpt3-finnish"
            | "granite-docling"
            | "granite-embed-multi-311m"
            | "granite-embed-multi-97m"
            | "grok-2"
            | "hunyuan"
            | "hunyuan-dense"
            | "hy_v4"
            | "inkling2"
            | "jais"
            | "jais-2"
            | "jina-de"
            | "jina-es"
            | "jina-v1-en"
            | "jina-v2-code"
            | "jina-v2-de"
            | "jina-v2-es"
            | "jina-v5-nano"
            | "joyai-llm"
            | "k2-horizon"
            | "kanana2"
            | "kimi-k2"
            | "kormo"
            | "laguna"
            | "lfm2"
            | "llada-moe"
            | "llama-bpe"
            | "llama-v3"
            | "llama3"
            | "llama4"
            | "megrez"
            | "mellum"
            | "mellum2"
            | "midm-2.0"
            | "minerva-7b"
            | "minicpm5"
            | "minimax-m2"
            | "mmbert"
            | "modern-bert"
            | "mpt"
            | "nemotron-3.5-embed"
            | "olmo"
            | "phi-2"
            | "pixtral"
            | "poro-chat"
            | "qwen2"
            | "qwen35"
            | "qwen4"
            | "raon"
            | "refact"
            | "roberta-bpe"
            | "sarvam-moe"
            | "seed-coder"
            | "smaug-bpe"
            | "smollm"
            | "solar-open"
            | "soprano"
            | "spark2_5"
            | "stablelm2"
            | "starcoder"
            | "superbpe"
            | "talkie"
            | "tekken"
            | "tekken-num3"
            | "tiny_aya"
            | "trillion"
            | "ufakzeka"
            | "viking"
            | "whitespace"
            | "youtu"
            | "zonos3"
    )
}

/// Inspects the first 64 KB of a local GGUF file for `tokenizer.ggml.pre`.
pub fn inspect_local_gguf_meta(path: &std::path::Path) -> Option<GgufHeaderMeta> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 64 * 1024];
    let n = file.read(&mut buf).ok()?;
    buf.truncate(n);
    parse_gguf_header_meta(&buf)
}

/// Parses `tokenizer.ggml.pre` from a GGUF header prefix buffer (works on partial 16 KB+ buffers).
pub fn parse_gguf_header_meta(buf: &[u8]) -> Option<GgufHeaderMeta> {
    if buf.len() < 24 || &buf[..4] != b"GGUF" {
        return None;
    }
    let mut pos = 4;
    let version = read_u32(buf, &mut pos)?;
    if version < 2 {
        return None;
    }
    let _tensor_count = read_u64(buf, &mut pos)?;
    let kv_count = read_u64(buf, &mut pos)?;

    let mut meta = GgufHeaderMeta::default();
    for _ in 0..kv_count.min(4096) {
        let key = read_gguf_str(buf, &mut pos)?;
        let val_type = read_u32(buf, &mut pos)?;
        if key == "general.architecture" && val_type == 8 {
            meta.architecture = read_gguf_str(buf, &mut pos).map(str::to_string);
            if meta.pre_tokenizer.is_some() {
                return Some(meta);
            }
            continue;
        }
        if key == "tokenizer.ggml.pre" && val_type == 8 {
            meta.pre_tokenizer = read_gguf_str(buf, &mut pos).map(str::to_string);
            if meta.architecture.is_some() {
                return Some(meta);
            }
            continue;
        }
        if !skip_gguf_value(buf, &mut pos, val_type) {
            break;
        }
    }
    Some(meta)
}

fn read_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let bytes: [u8; 4] = buf.get(*pos..end)?.try_into().ok()?;
    *pos = end;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    let bytes: [u8; 8] = buf.get(*pos..end)?.try_into().ok()?;
    *pos = end;
    Some(u64::from_le_bytes(bytes))
}

fn read_gguf_str<'a>(buf: &'a [u8], pos: &mut usize) -> Option<&'a str> {
    let len = usize::try_from(read_u64(buf, pos)?).ok()?;
    let end = pos.checked_add(len)?;
    let bytes = buf.get(*pos..end)?;
    *pos = end;
    std::str::from_utf8(bytes).ok()
}

fn skip_gguf_value(buf: &[u8], pos: &mut usize, val_type: u32) -> bool {
    let scalar_len = match val_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    };
    if let Some(n) = scalar_len {
        let Some(end) = pos.checked_add(n) else {
            return false;
        };
        if end > buf.len() {
            return false;
        }
        *pos = end;
        return true;
    }
    match val_type {
        8 => read_gguf_str(buf, pos).is_some(),
        9 => {
            let Some(elem_type) = read_u32(buf, pos) else {
                return false;
            };
            let Some(len) = read_u64(buf, pos) else {
                return false;
            };
            for _ in 0..len {
                if !skip_gguf_value(buf, pos, elem_type) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}
