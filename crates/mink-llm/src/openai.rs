use crate::types::{
    ChatMessage, CompletionRequest, LlmProvider, ProviderBalance, Role, StreamEvent, ToolCall,
};
use anyhow::Result;
use futures::StreamExt;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::time::Instant;
use tokio::sync::mpsc;

pub struct OpenAiProvider {
    pub api_key: String,
    pub base_url: String,
    pub model: String,
    pub provider_label: String,
    pub extra_headers: Vec<(String, String)>,
    client: reqwest::Client,
}

impl OpenAiProvider {
    pub fn new(api_key: String, base_url: String, model: String) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .tcp_keepalive(std::time::Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            api_key,
            base_url: base_url.trim_end_matches('/').to_string(),
            model,
            provider_label: "OpenAI".to_string(),
            extra_headers: Vec::new(),
            client,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.provider_label = label.into();
        self
    }

    pub fn with_headers(mut self, headers: Vec<(String, String)>) -> Self {
        self.extra_headers = headers;
        self
    }
}

pub(crate) fn format_http_error(
    provider: &str,
    model: &str,
    status: reqwest::StatusCode,
    raw_body: &str,
) -> String {
    let clean = extract_error_message(raw_body);
    match status.as_u16() {
        401 => format!("{provider} authentication failed — reconnect your API key. ({clean})"),
        402 => format!("Insufficient {provider} credits — {clean}"),
        404 => format!("Model '{model}' wasn't found on {provider} — {clean}"),
        429 => format!("{provider} rate limit or quota exceeded — {clean}"),
        500..=599 => format!(
            "{provider} is temporarily unavailable (HTTP {}) — {clean}",
            status.as_u16()
        ),
        code => format!("{provider} request failed (HTTP {code}) — {clean}"),
    }
}

fn extract_error_message(raw_body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(raw_body) {
        if let Some(raw) = val["error"]["metadata"]["raw"].as_str() {
            if let Ok(inner) = serde_json::from_str::<Value>(raw)
                && let Some(msg) = inner["error"]["message"].as_str()
            {
                return msg.trim().to_string();
            }
            if !raw.trim().is_empty() {
                return raw.trim().to_string();
            }
        }
        if let Some(msg) = val["error"]["message"].as_str()
            && !msg.trim().is_empty()
        {
            return msg.trim().to_string();
        }
        if let Some(msg) = val["message"].as_str()
            && !msg.trim().is_empty()
        {
            return msg.trim().to_string();
        }
    }
    let trimmed = raw_body.trim();
    if trimmed.len() > 240 {
        format!("{}…", &trimmed[..240])
    } else if trimmed.is_empty() {
        "no details returned".to_string()
    } else {
        trimmed.to_string()
    }
}

impl LlmProvider for OpenAiProvider {
    fn model_name(&self) -> String {
        self.model.clone()
    }

    fn stream_completion(
        &self,
        req: CompletionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
        Box::pin(async move {
            let (tx, rx) = mpsc::channel(128);
            let url = format!("{}/chat/completions", self.base_url);

            let mut msgs: Vec<Value> = req
                .messages
                .iter()
                .map(|m| to_openai_message(m))
                .collect();

            let is_openrouter = self.provider_label == "OpenRouter";
            if is_openrouter && should_apply_cache_control(&self.model) {
                apply_cache_control_breakpoints(&mut msgs);
            }

            let mut body = json!({
                "model": self.model,
                "messages": msgs,
                "stream": true,
                "stream_options": { "include_usage": true },
                "temperature": req.temperature,
                "max_tokens": req.max_tokens,
            });
            if is_openrouter {
                body["usage"] = json!({ "include": true });
                if let Some(ref sid) = req.session_id
                    && !sid.trim().is_empty()
                {
                    let clamped: String = sid.trim().chars().take(256).collect();
                    body["session_id"] = Value::String(clamped);
                }
            }

            if !req.tools.is_empty() {
                let tools: Vec<Value> = req
                    .tools
                    .iter()
                    .map(|t| {
                        json!({
                            "type": "function",
                            "function": {
                                "name": t.name,
                                "description": t.description,
                                "parameters": t.parameters,
                            }
                        })
                    })
                    .collect();
                body["tools"] = Value::Array(tools);
            }

            let mut req_builder = self.client.post(&url).bearer_auth(&self.api_key).json(&body);
            for (k, v) in &self.extra_headers {
                req_builder = req_builder.header(k.as_str(), v.as_str());
            }
            let cancel_send = req.cancel.clone();
            let resp = tokio::select! {
                res = req_builder.send() => res?,
                _ = tokio::time::sleep(std::time::Duration::from_secs(60)) => {
                    let _ = tx
                        .send(StreamEvent::Error(format!(
                            "{} request timed out waiting for headers",
                            self.provider_label
                        )))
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
                let msg = format_http_error(&self.provider_label, &self.model, status, &err_text);
                let _ = tx.send(StreamEvent::Error(msg)).await;
                return Ok(rx);
            }

            let mut stream = resp.bytes_stream();
            let provider_label = self.provider_label.clone();
            tokio::spawn(async move {
                let start = Instant::now();
                let mut raw_buf: Vec<u8> = Vec::new();
                let mut pending_tools: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
                let mut completion_chunks = 0usize;
                let mut prompt_tokens = 0usize;
                let mut cached_prompt_tokens: Option<usize> = None;
                let mut real_completion_tokens: Option<usize> = None;
                let mut reasoning_tokens: Option<usize> = None;
                let mut cost_usd: Option<f64> = None;
                let mut in_reasoning = false;
                let mut emitted_content_tail_nl = true;
                let mut last_finish_reason: Option<String> = None;
                let mut last_native_finish_reason: Option<String> = None;
                let mut refusal_text = String::new();
                let mut emitted_visible_content = false;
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
                        if in_reasoning {
                            let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                        }
                        let _ = tx
                            .send(StreamEvent::Error(format!(
                                "{provider_label} stream timed out waiting for data"
                            )))
                            .await;
                        return;
                    }
                    let next_chunk = tokio::select! {
                        c = tokio::time::timeout(remaining, stream.next()) => {
                            match c {
                                Ok(Some(item)) => item,
                                Ok(None) => break,
                                Err(_) => {
                                    if in_reasoning {
                                        let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                    }
                                    let _ = tx
                                        .send(StreamEvent::Error(format!(
                                            "{provider_label} stream timed out waiting for data"
                                        )))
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
                            if in_reasoning {
                                let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                            }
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
                        if data == "[DONE]" {
                            match check_terminal_stream_state(
                                &provider_label,
                                last_finish_reason.as_deref(),
                                last_native_finish_reason.as_deref(),
                                emitted_visible_content,
                                !pending_tools.is_empty(),
                                &refusal_text,
                            ) {
                                Err(msg) => {
                                    if in_reasoning {
                                        let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                    }
                                    let _ = tx.send(StreamEvent::Error(msg)).await;
                                    return;
                                }
                                Ok(Some(refusal)) => {
                                    if in_reasoning {
                                        in_reasoning = false;
                                        let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                    }
                                    let _ = tx.send(StreamEvent::TextDelta(refusal)).await;
                                }
                                Ok(None) => {}
                            }
                            if in_reasoning {
                                let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                            }
                            for (_, (id, name, args)) in std::mem::take(&mut pending_tools) {
                                let _ = tx
                                    .send(StreamEvent::ToolCall(ToolCall {
                                        id,
                                        name,
                                        arguments: args,
                                    }))
                                    .await;
                            }
                            let elapsed = start.elapsed().as_secs_f32().max(0.01);
                            let final_completion = real_completion_tokens.unwrap_or(completion_chunks);
                            let _ = tx
                                .send(StreamEvent::Usage {
                                    prompt_tokens,
                                    completion_tokens: final_completion,
                                    tok_per_sec: final_completion as f32 / elapsed,
                                    cost_usd,
                                    cached_prompt_tokens,
                                    reasoning_tokens,
                                })
                                .await;
                            let _ = tx.send(StreamEvent::Done).await;
                            return;
                        }
                        if let Ok(val) = serde_json::from_str::<Value>(data) {
                            if is_meaningful_sse_chunk(&val) {
                                last_meaningful_data = Instant::now();
                                saw_meaningful_data = true;
                            }
                            if let Some(err_obj) = val.get("error")
                                && !err_obj.is_null()
                            {
                                if in_reasoning {
                                    let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                }
                                let detail = extract_error_message(data);
                                let _ = tx
                                    .send(StreamEvent::Error(format!(
                                        "{provider_label} stream error — {detail}"
                                    )))
                                    .await;
                                return;
                            }
                            if let Some(choice_err) = val["choices"][0].get("error")
                                && !choice_err.is_null()
                            {
                                if in_reasoning {
                                    let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                }
                                let detail = extract_error_message(&val["choices"][0].to_string());
                                let _ = tx
                                    .send(StreamEvent::Error(format!(
                                        "{provider_label} stream error — {detail}"
                                    )))
                                    .await;
                                return;
                            }
                            if let Some(fr) = val["choices"][0]["finish_reason"].as_str()
                                && !fr.is_empty()
                            {
                                last_finish_reason = Some(fr.to_string());
                            }
                            if let Some(nfr) = val["choices"][0]["native_finish_reason"].as_str()
                                && !nfr.is_empty()
                            {
                                last_native_finish_reason = Some(nfr.to_string());
                            }
                            if let Some(usage) = val.get("usage")
                                && usage.is_object()
                            {
                                if let Some(pt) = usage["prompt_tokens"].as_u64() {
                                    prompt_tokens = pt as usize;
                                }
                                if let Some(ct) = usage["completion_tokens"].as_u64() {
                                    real_completion_tokens = Some(ct as usize);
                                }
                                if let Some(cached) = usage["prompt_tokens_details"]["cached_tokens"]
                                    .as_u64()
                                {
                                    cached_prompt_tokens = Some(cached as usize);
                                }
                                if let Some(rt) = usage["completion_tokens_details"]
                                    ["reasoning_tokens"]
                                    .as_u64()
                                {
                                    reasoning_tokens = Some(rt as usize);
                                }
                                if let Some(c) = usage["cost"].as_f64()
                                    && c.is_finite()
                                    && c >= 0.0
                                {
                                    cost_usd = Some(c);
                                }
                            }
                            let delta = &val["choices"][0]["delta"];
                            let reason_txt = delta["reasoning"]
                                .as_str()
                                .or_else(|| delta["reasoning_content"].as_str())
                                .map(str::to_string)
                                .or_else(|| {
                                    delta["reasoning_details"].as_array().map(|arr| {
                                        arr.iter()
                                            .filter_map(|item| {
                                                item["text"]
                                                    .as_str()
                                                    .or_else(|| item["summary"].as_str())
                                            })
                                            .collect::<String>()
                                    })
                                });
                            if let Some(rt) = reason_txt
                                && !rt.is_empty()
                            {
                                if !in_reasoning {
                                    in_reasoning = true;
                                    let open = if emitted_content_tail_nl {
                                        "<think>"
                                    } else {
                                        "\n<think>"
                                    };
                                    let _ = tx.send(StreamEvent::TextDelta(open.into())).await;
                                }
                                completion_chunks += 1;
                                let _ = tx.send(StreamEvent::TextDelta(rt)).await;
                            }
                            if let Some(refusal) = delta["refusal"].as_str()
                                && !refusal.is_empty()
                            {
                                refusal_text.push_str(refusal);
                            }
                            if let Some(txt) = delta["content"].as_str()
                                && !txt.is_empty()
                            {
                                if in_reasoning {
                                    in_reasoning = false;
                                    let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                }
                                emitted_visible_content = true;
                                emitted_content_tail_nl = txt.ends_with('\n');
                                completion_chunks += 1;
                                let _ = tx.send(StreamEvent::TextDelta(txt.to_string())).await;
                            }
                            if let Some(tcs) = delta["tool_calls"].as_array()
                                && !tcs.is_empty()
                            {
                                if in_reasoning {
                                    in_reasoning = false;
                                    let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                                }
                                for tc in tcs {
                                    let idx = tc["index"].as_u64().unwrap_or(0) as usize;
                                    let entry = pending_tools.entry(idx).or_default();
                                    if let Some(id) = tc["id"].as_str() {
                                        entry.0 = id.to_string();
                                    }
                                    if let Some(name) = tc["function"]["name"].as_str() {
                                        entry.1.push_str(name);
                                    }
                                    if let Some(args) = tc["function"]["arguments"].as_str() {
                                        entry.2.push_str(args);
                                    }
                                }
                            }
                        }
                    }
                }
                if !req.cancel.load(Ordering::Relaxed) {
                    match check_terminal_stream_state(
                        &provider_label,
                        last_finish_reason.as_deref(),
                        last_native_finish_reason.as_deref(),
                        emitted_visible_content,
                        !pending_tools.is_empty(),
                        &refusal_text,
                    ) {
                        Err(msg) => {
                            if in_reasoning {
                                let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                            }
                            let _ = tx.send(StreamEvent::Error(msg)).await;
                            return;
                        }
                        Ok(Some(refusal)) => {
                            if in_reasoning {
                                in_reasoning = false;
                                let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                            }
                            let _ = tx.send(StreamEvent::TextDelta(refusal)).await;
                        }
                        Ok(None) => {}
                    }
                }
                if in_reasoning {
                    let _ = tx.send(StreamEvent::TextDelta("</think>".into())).await;
                }
                for (_, (id, name, args)) in std::mem::take(&mut pending_tools) {
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id,
                            name,
                            arguments: args,
                        }))
                        .await;
                }
                if prompt_tokens > 0 || real_completion_tokens.is_some() || cost_usd.is_some() {
                    let elapsed = start.elapsed().as_secs_f32().max(0.01);
                    let final_completion = real_completion_tokens.unwrap_or(completion_chunks);
                    let _ = tx
                        .send(StreamEvent::Usage {
                            prompt_tokens,
                            completion_tokens: final_completion,
                            tok_per_sec: final_completion as f32 / elapsed,
                            cost_usd,
                            cached_prompt_tokens,
                            reasoning_tokens,
                        })
                        .await;
                }
                let _ = tx.send(StreamEvent::Done).await;
            });

            Ok(rx)
        })
    }
}

fn is_meaningful_sse_chunk(val: &Value) -> bool {
    if val.get("error").is_some_and(|e| !e.is_null())
        || val["choices"][0].get("error").is_some_and(|e| !e.is_null())
        || val.get("usage").is_some_and(Value::is_object)
        || val["choices"][0]["finish_reason"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
    {
        return true;
    }
    let delta = &val["choices"][0]["delta"];
    delta["content"].as_str().is_some_and(|s| !s.is_empty())
        || delta["reasoning"].as_str().is_some_and(|s| !s.is_empty())
        || delta["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
        || delta["reasoning_details"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
        || delta["refusal"].as_str().is_some_and(|s| !s.is_empty())
        || delta["tool_calls"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
}

fn check_terminal_stream_state(
    provider_label: &str,
    finish_reason: Option<&str>,
    native_finish_reason: Option<&str>,
    emitted_visible_content: bool,
    has_pending_tools: bool,
    refusal_text: &str,
) -> Result<Option<String>, String> {
    if finish_reason == Some("error") {
        let detail = native_finish_reason
            .filter(|n| !n.is_empty() && *n != "error")
            .map(|n| format!(" ({n})"))
            .unwrap_or_default();
        return Err(format!("{provider_label} stream ended with error{detail}"));
    }
    if finish_reason == Some("content_filter") && !emitted_visible_content && !has_pending_tools {
        if !refusal_text.trim().is_empty() {
            return Ok(Some(refusal_text.trim().to_string()));
        }
        return Err(format!(
            "{provider_label} blocked the response (content_filter)"
        ));
    }
    if !emitted_visible_content && !has_pending_tools && !refusal_text.trim().is_empty() {
        return Ok(Some(refusal_text.trim().to_string()));
    }
    Ok(None)
}

pub async fn fetch_openrouter_balance(api_key: &str) -> Result<ProviderBalance> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(8))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let key_resp = client
        .get("https://openrouter.ai/api/v1/key")
        .bearer_auth(api_key)
        .send()
        .await?
        .error_for_status()?
        .json::<Value>()
        .await?;

    let d = &key_resp["data"];
    let usage_usd = d["usage"].as_f64().unwrap_or(0.0);
    let usage_daily_usd = d["usage_daily"].as_f64();
    let usage_monthly_usd = d["usage_monthly"].as_f64();
    let mut limit_usd = d["limit"].as_f64();
    let mut limit_remaining_usd = d["limit_remaining"].as_f64();
    let limit_reset = d["limit_reset"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let mut source = if limit_remaining_usd.is_some() {
        "OpenRouter key limit".to_string()
    } else {
        "OpenRouter key usage".to_string()
    };

    // If the key has no explicit cap, opportunistically check account credits
    // (succeeds on keys permitted to view credits; silently ignored on 403/other).
    if limit_remaining_usd.is_none()
        && let Ok(resp) = client
            .get("https://openrouter.ai/api/v1/credits")
            .bearer_auth(api_key)
            .send()
            .await
        && resp.status().is_success()
        && let Ok(credits_json) = resp.json::<Value>().await
    {
        let cd = &credits_json["data"];
        if let (Some(total_credits), Some(total_usage)) =
            (cd["total_credits"].as_f64(), cd["total_usage"].as_f64())
        {
            limit_usd = Some(total_credits);
            limit_remaining_usd = Some((total_credits - total_usage).max(0.0));
            source = "OpenRouter account credits".to_string();
        }
    }

    Ok(ProviderBalance {
        provider: "openrouter".to_string(),
        limit_usd,
        limit_remaining_usd,
        usage_usd,
        usage_daily_usd,
        usage_monthly_usd,
        limit_reset,
        source,
    })
}

fn to_openai_message(m: &ChatMessage) -> Value {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let mut obj = json!({
        "role": role,
        "content": m.content,
    });
    if let Some(ref id) = m.tool_call_id {
        obj["tool_call_id"] = Value::String(id.clone());
    }
    if !m.tool_calls.is_empty() {
        obj["tool_calls"] = Value::Array(
            m.tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect(),
        );
    }
    obj
}

fn should_apply_cache_control(model: &str) -> bool {
    let m = model.trim().to_ascii_lowercase();
    m.starts_with("anthropic/") || m.starts_with("google/")
}

fn mark_message_cache_control(msg: &mut Value) -> bool {
    let Some(text) = msg.get("content").and_then(Value::as_str) else {
        return false;
    };
    if text.is_empty() {
        return false;
    }
    let text_owned = text.to_string();
    msg["content"] = json!([
        {
            "type": "text",
            "text": text_owned,
            "cache_control": { "type": "ephemeral" }
        }
    ]);
    true
}

/// Inserts OpenRouter/Anthropic/Gemini-compatible `cache_control` breakpoints
/// on the leading `system` message and on the last non-empty `user`/`assistant`
/// message so multi-turn chats and tool loops cache the growing prefix.
/// (At most 2 breakpoints — well within Anthropic's 4-breakpoint limit; Gemini
/// uses the last breakpoint automatically.)
fn apply_cache_control_breakpoints(msgs: &mut [Value]) {
    if msgs.is_empty() {
        return;
    }
    if msgs[0].get("role").and_then(Value::as_str) == Some("system") {
        mark_message_cache_control(&mut msgs[0]);
    }
    for i in (1..msgs.len()).rev() {
        let role = msgs[i].get("role").and_then(Value::as_str);
        if matches!(role, Some("user") | Some("assistant")) && mark_message_cache_control(&mut msgs[i]) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_control_targets_system_and_last_user_or_assistant() {
        assert!(should_apply_cache_control("google/gemini-helium"));
        assert!(should_apply_cache_control("anthropic/claude-sonnet-4"));
        assert!(!should_apply_cache_control("openai/gpt-5"));
        assert!(!should_apply_cache_control("deepseek/deepseek-chat"));

        let mut msgs = vec![
            to_openai_message(&ChatMessage {
                role: Role::System,
                content: "sys prompt".into(),
                tool_call_id: None,
                tool_calls: vec![],
            }),
            to_openai_message(&ChatMessage {
                role: Role::User,
                content: "turn 1".into(),
                tool_call_id: None,
                tool_calls: vec![],
            }),
            to_openai_message(&ChatMessage {
                role: Role::Assistant,
                content: "calling tool".into(),
                tool_call_id: None,
                tool_calls: vec![],
            }),
            to_openai_message(&ChatMessage {
                role: Role::Tool,
                content: "tool output".into(),
                tool_call_id: Some("c1".into()),
                tool_calls: vec![],
            }),
        ];

        apply_cache_control_breakpoints(&mut msgs);

        assert_eq!(msgs[0]["content"][0]["cache_control"]["type"], "ephemeral");
        assert!(msgs[1]["content"].is_string());
        assert_eq!(msgs[2]["content"][0]["cache_control"]["type"], "ephemeral");
        assert!(msgs[3]["content"].is_string());
    }

    #[test]
    fn terminal_stream_state_handles_error_filter_and_refusal() {
        let err = check_terminal_stream_state(
            "OpenRouter",
            Some("error"),
            Some("upstream_timeout"),
            false,
            false,
            "",
        )
        .unwrap_err();
        assert!(err.contains("stream ended with error"));
        assert!(err.contains("upstream_timeout"));

        let cf = check_terminal_stream_state(
            "OpenRouter",
            Some("content_filter"),
            None,
            false,
            false,
            "",
        )
        .unwrap_err();
        assert!(cf.contains("content_filter"));

        let ref_ok = check_terminal_stream_state(
            "OpenRouter",
            Some("stop"),
            None,
            false,
            false,
            "I cannot help with that.",
        )
        .unwrap();
        assert_eq!(ref_ok.as_deref(), Some("I cannot help with that."));

        assert_eq!(
            check_terminal_stream_state("OpenRouter", Some("stop"), None, true, false, "").unwrap(),
            None
        );
    }

    #[test]
    fn meaningful_sse_chunk_ignores_empty_keepalives() {
        let empty = json!({"choices": [{"delta": {"content": ""}, "finish_reason": null}]});
        assert!(!is_meaningful_sse_chunk(&empty));

        let text = json!({"choices": [{"delta": {"content": "hi"}, "finish_reason": null}]});
        assert!(is_meaningful_sse_chunk(&text));

        let usage = json!({"usage": {"prompt_tokens": 10, "completion_tokens": 2}});
        assert!(is_meaningful_sse_chunk(&usage));
    }
}
