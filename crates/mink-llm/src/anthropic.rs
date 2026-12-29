use crate::types::{ChatMessage, CompletionRequest, LlmProvider, Role, StreamEvent, ToolCall};
use anyhow::Result;
use futures::StreamExt;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tokio::sync::mpsc;

pub struct AnthropicProvider {
    pub api_key: String,
    pub model: String,
    client: reqwest::Client,
}

impl AnthropicProvider {
    pub fn new(api_key: String, model: String) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .tcp_keepalive(std::time::Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            api_key,
            model,
            client,
        }
    }
}

impl LlmProvider for AnthropicProvider {
    fn model_name(&self) -> String {
        self.model.clone()
    }

    fn stream_completion(
        &self,
        req: CompletionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(128);
            let (system, messages) = to_anthropic_messages(&req.messages);

            let mut body = json!({
                "model": self.model,
                "messages": messages,
                "max_tokens": req.max_tokens.max(1024),
                "stream": true,
            });
            if !system.is_empty() {
                body["system"] = Value::String(system);
            }
            if !req.tools.is_empty() {
                let tools: Vec<Value> = req
                    .tools
                    .iter()
                    .map(|t| {
                        json!({
                            "name": t.name,
                            "description": t.description,
                            "input_schema": t.parameters,
                        })
                    })
                    .collect();
                body["tools"] = Value::Array(tools);
            }

            let cancel_send = req.cancel.clone();
            let send_fut = self
                .client
                .post("https://api.anthropic.com/v1/messages")
                .header("x-api-key", &self.api_key)
                .header("anthropic-version", "2023-06-01")
                .header("content-type", "application/json")
                .json(&body)
                .send();
            let resp = tokio::select! {
                res = send_fut => res?,
                _ = tokio::time::sleep(std::time::Duration::from_secs(60)) => {
                    let _ = tx
                        .send(StreamEvent::Error(
                            "Anthropic request timed out waiting for headers".into(),
                        ))
                        .await;
                    return Ok(rx);
                }
                _ = async {
                    loop {
                        if cancel_send.load(Ordering::Relaxed) {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                    }
                } => {
                    let _ = tx.send(StreamEvent::Done).await;
                    return Ok(rx);
                }
            };

            if !resp.status().is_success() {
                let status = resp.status();
                let err_text = resp.text().await.unwrap_or_default();
                let msg =
                    crate::openai::format_http_error("Anthropic", &self.model, status, &err_text);
                let _ = tx.send(StreamEvent::Error(msg)).await;
                return Ok(rx);
            }

            let mut stream = resp.bytes_stream();
            tokio::spawn(async move {
                let start = Instant::now();
                let mut raw_buf: Vec<u8> = Vec::new();
                let mut completion_chunks = 0usize;
                let mut prompt_tokens = 0usize;
                let mut cached_prompt_tokens: Option<usize> = None;
                let mut real_completion_tokens: Option<usize> = None;
                let mut tool_blocks: HashMap<usize, (String, String, String)> = HashMap::new();
                let mut thinking_blocks: HashMap<usize, bool> = HashMap::new();
                let mut stop_reason: Option<String> = None;
                let mut saw_message_stop = false;
                let mut last_meaningful_data = Instant::now();
                let mut saw_meaningful_data = false;

                loop {
                    if req.cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let idle_limit =
                        std::time::Duration::from_secs(if saw_meaningful_data { 90 } else { 75 });
                    let remaining = idle_limit.saturating_sub(last_meaningful_data.elapsed());
                    if remaining.is_zero() {
                        let _ = tx
                            .send(StreamEvent::Error(
                                "Anthropic stream timed out waiting for data".into(),
                            ))
                            .await;
                        return;
                    }
                    let next_chunk = tokio::select! {
                        c = tokio::time::timeout(remaining, stream.next()) => {
                            match c {
                                Ok(Some(item)) => item,
                                Ok(None) => break,
                                Err(_) => {
                                    let _ = tx
                                        .send(StreamEvent::Error(
                                            "Anthropic stream timed out waiting for data".into(),
                                        ))
                                        .await;
                                    return;
                                }
                            }
                        }
                        _ = async {
                            loop {
                                if req.cancel.load(Ordering::Relaxed) {
                                    break;
                                }
                                tokio::time::sleep(std::time::Duration::from_millis(80)).await;
                            }
                        } => break,
                    };
                    let bytes = match next_chunk {
                        Ok(b) => b,
                        Err(e) => {
                            let _ = tx
                                .send(StreamEvent::Error(format!("stream read error: {e}")))
                                .await;
                            return;
                        }
                    };
                    raw_buf.extend_from_slice(&bytes);

                    while let Some(pos) = raw_buf.iter().position(|&b| b == b'\n') {
                        let line_bytes: Vec<u8> = raw_buf.drain(..=pos).collect();
                        let line = String::from_utf8_lossy(&line_bytes).trim().to_string();
                        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                            continue;
                        };
                        let Ok(val) = serde_json::from_str::<Value>(data) else {
                            continue;
                        };
                        let ev_type = val["type"].as_str().unwrap_or("");
                        if matches!(
                            ev_type,
                            "message_start"
                                | "message_delta"
                                | "content_block_start"
                                | "content_block_delta"
                                | "content_block_stop"
                                | "message_stop"
                                | "error"
                        ) {
                            last_meaningful_data = Instant::now();
                            saw_meaningful_data = true;
                        }
                        match ev_type {
                            "message_start" => {
                                let usage = &val["message"]["usage"];
                                if usage.is_object() {
                                    let inp = usage["input_tokens"].as_u64().unwrap_or(0);
                                    let cache_create = usage["cache_creation_input_tokens"]
                                        .as_u64()
                                        .unwrap_or(0);
                                    let cache_read =
                                        usage["cache_read_input_tokens"].as_u64().unwrap_or(0);
                                    prompt_tokens = (inp + cache_create + cache_read) as usize;
                                    if usage.get("cache_read_input_tokens").is_some() {
                                        cached_prompt_tokens = Some(cache_read as usize);
                                    }
                                }
                            }
                            "message_delta" => {
                                if let Some(sr) = val["delta"]["stop_reason"].as_str()
                                    && !sr.is_empty()
                                {
                                    stop_reason = Some(sr.to_string());
                                }
                                if let Some(out_tok) = val["usage"]["output_tokens"].as_u64() {
                                    real_completion_tokens = Some(out_tok as usize);
                                }
                            }
                            "content_block_start" => {
                                let idx = val["index"].as_u64().unwrap_or(0) as usize;
                                let block = &val["content_block"];
                                match block["type"].as_str().unwrap_or("") {
                                    "tool_use" => {
                                        let id = block["id"].as_str().unwrap_or("").to_string();
                                        let name = block["name"].as_str().unwrap_or("").to_string();
                                        tool_blocks.insert(idx, (id, name, String::new()));
                                    }
                                    "thinking" => {
                                        thinking_blocks.insert(idx, true);
                                        let _ = tx
                                            .send(StreamEvent::TextDelta("<think>".to_string()))
                                            .await;
                                    }
                                    _ => {}
                                }
                            }
                            "content_block_delta" => {
                                let idx = val["index"].as_u64().unwrap_or(0) as usize;
                                let delta = &val["delta"];
                                match delta["type"].as_str().unwrap_or("") {
                                    "text_delta" => {
                                        if let Some(txt) = delta["text"].as_str()
                                            && !txt.is_empty()
                                        {
                                            completion_chunks += 1;
                                            let _ = tx
                                                .send(StreamEvent::TextDelta(txt.to_string()))
                                                .await;
                                        }
                                    }
                                    "thinking_delta" => {
                                        if let Some(txt) = delta["thinking"].as_str()
                                            && !txt.is_empty()
                                        {
                                            completion_chunks += 1;
                                            let _ = tx
                                                .send(StreamEvent::TextDelta(txt.to_string()))
                                                .await;
                                        }
                                    }
                                    "input_json_delta" => {
                                        if let Some(part) = delta["partial_json"].as_str()
                                            && let Some(entry) = tool_blocks.get_mut(&idx)
                                        {
                                            entry.2.push_str(part);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            "content_block_stop" => {
                                let idx = val["index"].as_u64().unwrap_or(0) as usize;
                                if thinking_blocks.remove(&idx).is_some() {
                                    let _ = tx
                                        .send(StreamEvent::TextDelta("</think>".to_string()))
                                        .await;
                                }
                                if let Some((id, name, args)) = tool_blocks.remove(&idx) {
                                    let arguments = if args.trim().is_empty() {
                                        "{}".to_string()
                                    } else {
                                        args
                                    };
                                    let _ = tx
                                        .send(StreamEvent::ToolCall(ToolCall {
                                            id,
                                            name,
                                            arguments,
                                        }))
                                        .await;
                                }
                            }
                            "message_stop" => {
                                saw_message_stop = true;
                                if stop_reason.as_deref() == Some("refusal")
                                    && completion_chunks == 0
                                    && tool_blocks.is_empty()
                                {
                                    let _ = tx
                                        .send(StreamEvent::Error(
                                            "Anthropic refused to complete the response (stop_reason: refusal)"
                                                .into(),
                                        ))
                                        .await;
                                    return;
                                }
                                let elapsed = start.elapsed().as_secs_f32().max(0.01);
                                let final_completion =
                                    real_completion_tokens.unwrap_or(completion_chunks);
                                let _ = tx
                                    .send(StreamEvent::Usage {
                                        prompt_tokens,
                                        completion_tokens: final_completion,
                                        tok_per_sec: final_completion as f32 / elapsed,
                                        cost_usd: None,
                                        cached_prompt_tokens,
                                        reasoning_tokens: None,
                                    })
                                    .await;
                                if !thinking_blocks.is_empty() {
                    thinking_blocks.clear();
                    let _ = tx.send(StreamEvent::TextDelta("</think>".to_string())).await;
                }
                if !req.cancel.load(Ordering::Relaxed)
                    && !saw_message_stop
                    && completion_chunks == 0
                    && tool_blocks.is_empty()
                {
                    let _ = tx
                        .send(StreamEvent::Error(
                            "Anthropic stream closed unexpectedly before message_stop".into(),
                        ))
                        .await;
                    return;
                }
                let _ = tx.send(StreamEvent::Done).await;
                                return;
                            }
                            "error" => {
                                let msg = val["error"]["message"]
                                    .as_str()
                                    .unwrap_or("Anthropic stream error");
                                let _ = tx.send(StreamEvent::Error(msg.to_string())).await;
                                return;
                            }
                            _ => {}
                        }
                    }
                }

                if !thinking_blocks.is_empty() {
                    thinking_blocks.clear();
                    let _ = tx.send(StreamEvent::TextDelta("</think>".to_string())).await;
                }
                if !req.cancel.load(Ordering::Relaxed)
                    && !saw_message_stop
                    && completion_chunks == 0
                    && tool_blocks.is_empty()
                {
                    let _ = tx
                        .send(StreamEvent::Error(
                            "Anthropic stream closed unexpectedly before message_stop".into(),
                        ))
                        .await;
                    return;
                }
                let _ = tx.send(StreamEvent::Done).await;
            });

            Ok(rx)
        })
    }
}

fn to_anthropic_messages(messages: &[ChatMessage]) -> (String, Vec<Value>) {
    let mut system_parts = Vec::new();
    let mut out: Vec<Value> = Vec::new();

    for m in messages {
        match m.role {
            Role::System => {
                if !m.content.trim().is_empty() {
                    system_parts.push(m.content.trim().to_string());
                }
            }
            Role::User => {
                out.push(json!({ "role": "user", "content": m.content }));
            }
            Role::Assistant => {
                let mut blocks: Vec<Value> = Vec::new();
                if !m.content.is_empty() {
                    blocks.push(json!({ "type": "text", "text": m.content }));
                }
                for tc in &m.tool_calls {
                    let input: Value = serde_json::from_str(&tc.arguments).unwrap_or(json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": input,
                    }));
                }
                if blocks.is_empty() {
                    blocks.push(json!({ "type": "text", "text": "" }));
                }
                out.push(json!({ "role": "assistant", "content": blocks }));
            }
            Role::Tool => {
                let block = json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": m.content,
                });
                let merged = if let Some(last) = out.last_mut()
                    && last["role"] == "user"
                    && last["content"].is_array()
                {
                    if let Some(arr) = last["content"].as_array_mut() {
                        arr.push(block.clone());
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !merged {
                    out.push(json!({ "role": "user", "content": [block] }));
                }
            }
        }
    }

    (system_parts.join("\n\n"), out)
}
