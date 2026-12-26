use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadMeta {
    pub id: String,
    pub title: String,
    pub created: DateTime<Utc>,
    pub updated: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub auto_approve: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub folder_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trust_level: Option<crate::TrustLevel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_used: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_max: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_upto: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ThreadRecord {
    Meta(ThreadMeta),
    Message(Message),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub id: String,
    pub name: String,
    pub arguments: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(default)]
    pub is_error: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TurnStep {
    Thought {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        duration_ms: Option<u64>,
    },
    ToolGroup {
        calls: Vec<ToolCallRecord>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    Pending,
    InProgress,
    Done,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TodoItem {
    pub title: String,
    pub status: TodoStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MediaItem {
    pub id: String,
    pub path: String,
    pub mime: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CostRowBreakdown {
    #[serde(default)]
    pub cached_tokens: usize,
    #[serde(default)]
    pub fresh_tokens: usize,
    #[serde(default)]
    pub cached_cost_usd: f64,
    #[serde(default)]
    pub fresh_cost_usd: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct CostBreakdown {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_rate_per_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_rate_per_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_rate_per_m: Option<f64>,
    #[serde(default)]
    pub cache_reported: bool,
    #[serde(default)]
    pub system: CostRowBreakdown,
    #[serde(default)]
    pub agents_md: CostRowBreakdown,
    #[serde(default)]
    pub skills: CostRowBreakdown,
    #[serde(default)]
    pub tools: CostRowBreakdown,
    #[serde(default)]
    pub summary: CostRowBreakdown,
    #[serde(default)]
    pub messages: CostRowBreakdown,
    #[serde(default)]
    pub tool_output: CostRowBreakdown,
    #[serde(default)]
    pub output: CostRowBreakdown,
    #[serde(default)]
    pub thinking: CostRowBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: MessageRole,
    pub content: String,
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCallRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<TurnStep>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<MediaItem>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub todos: Vec<TodoItem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_estimated: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_prompt_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_breakdown: Option<CostBreakdown>,
}

#[derive(Debug, Clone)]
pub struct Thread {
    pub meta: ThreadMeta,
    pub messages: Vec<Message>,
    pub path: PathBuf,
}

impl Thread {
    pub fn new(threads_dir: &Path, title: impl Into<String>) -> Self {
        let now = Utc::now();
        let id = Uuid::new_v4().to_string();
        let title_str = title.into();
        let slug = slugify(&title_str);
        let short_id = &id[..8];
        let date = now.format("%Y-%m-%d");
        let filename = format!("{date}-{slug}-{short_id}.jsonl");
        Self {
            meta: ThreadMeta {
                id,
                title: title_str,
                created: now,
                updated: now,
                model: None,
                auto_approve: false,
                folder_id: None,
                trust_level: None,
                context_used: None,
                context_max: None,
                compaction_count: None,
                compact_summary: None,
                compact_upto: None,
            },
            messages: Vec::new(),
            path: threads_dir.join(filename),
        }
    }

    pub fn to_jsonl(&self) -> Result<String> {
        let mut out = serde_json::to_string(&ThreadRecord::Meta(self.meta.clone()))
            .context("failed to serialize thread meta")?;
        out.push('\n');
        for msg in &self.messages {
            let line = serde_json::to_string(&ThreadRecord::Message(msg.clone()))
                .context("failed to serialize thread message")?;
            out.push_str(&line);
            out.push('\n');
        }
        Ok(out)
    }

    pub fn parse_jsonl(path: &Path, raw: &str) -> Result<Self> {
        let mut meta: Option<ThreadMeta> = None;
        let mut messages = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: ThreadRecord = serde_json::from_str(trimmed).with_context(|| {
                format!("failed to parse JSONL line {} in {}", idx + 1, path.display())
            })?;
            match rec {
                ThreadRecord::Meta(m) => meta = Some(m),
                ThreadRecord::Message(msg) => messages.push(msg),
            }
        }
        let meta = meta.with_context(|| format!("missing meta record in {}", path.display()))?;
        Ok(Self {
            meta,
            messages,
            path: path.to_path_buf(),
        })
    }

    pub fn to_markdown(&self) -> Result<String> {
        let yaml = serde_yaml::to_string(&self.meta).context("failed to serialize thread meta")?;
        let mut out = String::new();
        out.push_str("---\n");
        out.push_str(&yaml);
        if !yaml.ends_with('\n') {
            out.push('\n');
        }
        out.push_str("---\n\n");

        for msg in &self.messages {
            let role_label = match msg.role {
                MessageRole::User => "User",
                MessageRole::Assistant => "Assistant",
            };
            out.push_str(&format!("## {role_label}\n\n"));
            if !msg.steps.is_empty() {
                for step in &msg.steps {
                    match step {
                        TurnStep::Thought { text, duration_ms } => {
                            if let Some(ms) = duration_ms
                                && *ms > 0
                            {
                                out.push_str(&format!("<!-- thought: {ms}ms -->\n"));
                            }
                            out.push_str("<think>\n");
                            out.push_str(text.trim());
                            out.push_str("\n</think>\n\n");
                        }
                        TurnStep::ToolGroup { calls } => {
                            for tc in calls {
                                let header = serde_json::json!({
                                    "id": tc.id,
                                    "name": tc.name,
                                    "arguments": tc.arguments,
                                });
                                out.push_str("```tool-call\n");
                                out.push_str(&header.to_string());
                                out.push_str("\n```\n");
                                if let Some(ref result) = tc.output {
                                    let tag = if tc.is_error {
                                        "tool-error"
                                    } else {
                                        "tool-result"
                                    };
                                    out.push_str(&format!("```{tag}\n{result}\n```\n"));
                                }
                                out.push('\n');
                            }
                        }
                    }
                }
            } else {
                if let Some(ms) = msg.thinking_ms
                    && ms > 0
                {
                    out.push_str(&format!("<!-- thought: {ms}ms -->\n"));
                }

                for tc in &msg.tool_calls {
                    let header = serde_json::json!({
                        "id": tc.id,
                        "name": tc.name,
                        "arguments": tc.arguments,
                    });
                    out.push_str("```tool-call\n");
                    out.push_str(&header.to_string());
                    out.push_str("\n```\n");
                    if let Some(ref result) = tc.output {
                        let tag = if tc.is_error {
                            "tool-error"
                        } else {
                            "tool-result"
                        };
                        out.push_str(&format!("```{tag}\n{result}\n```\n"));
                    }
                    out.push('\n');
                }
            }

            if !msg.content.trim().is_empty() {
                out.push_str(msg.content.trim());
                out.push_str("\n\n");
            }
        }

        Ok(out)
    }

    pub fn parse_markdown(path: &Path, raw: &str) -> Result<Self> {
        let normalized = raw.replace("\r\n", "\n");
        let (meta, body) = if let Some(rest) = normalized.strip_prefix("---\n")
            && let Some(end_idx) = rest.find("\n---\n")
        {
            let yaml_part = &rest[..end_idx];
            let body_part = &rest[end_idx + 5..];
            let meta: ThreadMeta = serde_yaml::from_str(yaml_part)
                .with_context(|| format!("invalid thread frontmatter in {}", path.display()))?;
            (meta, body_part)
        } else {
            let now = Utc::now();
            let title = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Untitled")
                .to_string();
            (
                ThreadMeta {
                    id: Uuid::new_v4().to_string(),
                    title,
                    created: now,
                    updated: now,
                    model: None,
                    auto_approve: false,
                    folder_id: None,
                    trust_level: None,
                    context_used: None,
                    context_max: None,
                    compaction_count: None,
                    compact_summary: None,
                    compact_upto: None,
                },
                normalized.as_str(),
            )
        };

        let messages = parse_messages(body);
        Ok(Self {
            meta,
            messages,
            path: path.to_path_buf(),
        })
    }
}

fn push_built_message(messages: &mut Vec<Message>, msg: Message) {
    let is_empty_assistant = msg.role == MessageRole::Assistant
        && msg.content.is_empty()
        && msg.steps.is_empty()
        && msg.tool_calls.is_empty();
    if !is_empty_assistant {
        messages.push(msg);
    }
}

fn parse_messages(body: &str) -> Vec<Message> {
    let mut messages = Vec::new();
    let mut current_role: Option<MessageRole> = None;
    let mut current_lines: Vec<&str> = Vec::new();

    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed == "## User" {
            if let Some(role) = current_role.take() {
                push_built_message(&mut messages, build_message(role, &current_lines.join("\n")));
                current_lines.clear();
            }
            current_role = Some(MessageRole::User);
        } else if trimmed == "## Assistant" {
            if let Some(role) = current_role.take() {
                push_built_message(&mut messages, build_message(role, &current_lines.join("\n")));
                current_lines.clear();
            }
            current_role = Some(MessageRole::Assistant);
        } else if current_role.is_some() {
            current_lines.push(line);
        }
    }

    if let Some(role) = current_role {
        push_built_message(&mut messages, build_message(role, &current_lines.join("\n")));
    }

    messages
}

fn build_message(role: MessageRole, raw_section: &str) -> Message {
    let mut tool_calls: Vec<ToolCallRecord> = Vec::new();
    let mut current_tools: Vec<ToolCallRecord> = Vec::new();
    let mut steps: Vec<TurnStep> = Vec::new();
    let mut content_lines: Vec<&str> = Vec::new();
    let mut thinking_ms: Option<u64> = None;
    let mut pending_thought_ms: Option<u64> = None;

    let flush_tools = |current: &mut Vec<ToolCallRecord>, out_steps: &mut Vec<TurnStep>| {
        if !current.is_empty() {
            out_steps.push(TurnStep::ToolGroup {
                calls: std::mem::take(current),
            });
        }
    };

    let lines: Vec<&str> = raw_section.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "```tool-call" {
            let pre_note = content_lines.join("\n").trim().to_string();
            content_lines.clear();
            if !pre_note.is_empty() {
                if let Some(TurnStep::Thought { text, .. }) = steps.last_mut() {
                    if !text.is_empty() {
                        text.push_str("\n\n");
                    }
                    text.push_str(&pre_note);
                } else {
                    steps.push(TurnStep::Thought {
                        text: pre_note,
                        duration_ms: None,
                    });
                }
            }
            i += 1;
            let mut block = Vec::new();
            while i < lines.len() && lines[i].trim() != "```" {
                block.push(lines[i]);
                i += 1;
            }
            let json_str = block.join("\n");
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&json_str) {
                let rec = ToolCallRecord {
                    id: val["id"].as_str().unwrap_or("").to_string(),
                    name: val["name"].as_str().unwrap_or("tool").to_string(),
                    arguments: val["arguments"].as_str().unwrap_or("{}").to_string(),
                    output: None,
                    is_error: false,
                };
                tool_calls.push(rec.clone());
                current_tools.push(rec);
            }
        } else if trimmed == "```tool-result" || trimmed == "```tool-error" {
            let is_err = trimmed == "```tool-error";
            i += 1;
            let mut block = Vec::new();
            while i < lines.len() && lines[i].trim() != "```" {
                block.push(lines[i]);
                i += 1;
            }
            let out = block.join("\n");
            if let Some(last) = tool_calls.last_mut() {
                last.output = Some(out.clone());
                last.is_error = is_err;
            }
            if let Some(last) = current_tools.last_mut() {
                last.output = Some(out);
                last.is_error = is_err;
            }
        } else if trimmed.starts_with("<!-- thought:") && trimmed.ends_with("ms -->") {
            let num = trimmed
                .trim_start_matches("<!-- thought:")
                .trim_end_matches("ms -->")
                .trim();
            if let Ok(ms) = num.parse::<u64>() {
                pending_thought_ms = Some(ms);
                if thinking_ms.is_none() {
                    thinking_ms = Some(ms);
                }
            }
        } else if let Some((open_tag, close_tag)) = [
            ("<think>", "</think>"),
            ("<thought>", "</thought>"),
            ("<reasoning>", "</reasoning>"),
            ("<|thought|>", "<|/thought|>"),
        ]
        .into_iter()
        .find(|(o, _)| trimmed.to_ascii_lowercase().starts_with(o))
        {
            flush_tools(&mut current_tools, &mut steps);
            let after_open = &trimmed[open_tag.len()..];
            let mut thought_lines: Vec<String> = Vec::new();
            if let Some(end_idx) = after_open.to_ascii_lowercase().find(close_tag) {
                let inner = after_open[..end_idx].trim();
                if !inner.is_empty() {
                    thought_lines.push(inner.to_string());
                }
            } else {
                if !after_open.trim().is_empty() {
                    thought_lines.push(after_open.trim().to_string());
                }
                i += 1;
                while i < lines.len() {
                    let t = lines[i].trim();
                    if let Some(end_idx) = t.to_ascii_lowercase().find(close_tag) {
                        let before = t[..end_idx].trim();
                        if !before.is_empty() {
                            thought_lines.push(before.to_string());
                        }
                        break;
                    }
                    thought_lines.push(lines[i].to_string());
                    i += 1;
                }
            }
            let text = thought_lines.join("\n").trim().to_string();
            if !text.is_empty() {
                steps.push(TurnStep::Thought {
                    text,
                    duration_ms: pending_thought_ms.take(),
                });
            }
        } else {
            if !trimmed.is_empty() {
                flush_tools(&mut current_tools, &mut steps);
            }
            content_lines.push(lines[i]);
        }
        i += 1;
    }
    flush_tools(&mut current_tools, &mut steps);

    Message {
        role,
        content: content_lines.join("\n").trim().to_string(),
        timestamp: Utc::now(),
        tool_calls: tool_calls,
        thinking_ms,
        duration_ms: None,
        steps,
        media: vec![],
        todos: vec![],
        cost_usd: None,
        cost_estimated: None,
        prompt_tokens: None,
        completion_tokens: None,
        cached_prompt_tokens: None,
        reasoning_tokens: None,
        cost_breakdown: None,
    }
}

fn read_thread_meta_jsonl(raw: &str) -> Option<ThreadMeta> {
    let mut meta = None;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(ThreadRecord::Meta(m)) = serde_json::from_str::<ThreadRecord>(trimmed) {
            meta = Some(m);
        }
    }
    meta
}

pub fn list_threads(threads_dir: &Path) -> Result<Vec<ThreadMeta>> {
    if !threads_dir.exists() {
        return Ok(Vec::new());
    }
    let mut by_id: HashMap<String, (bool, ThreadMeta)> = HashMap::new();
    for entry in std::fs::read_dir(threads_dir)? {
        let entry = entry?;
        let path = entry.path();
        let ext = path.extension().and_then(|e| e.to_str());
        let is_jsonl = match ext {
            Some("jsonl") => true,
            Some("md") => false,
            _ => continue,
        };
        if let Ok(raw) = std::fs::read_to_string(&path) {
            let meta_opt = if is_jsonl {
                read_thread_meta_jsonl(&raw)
            } else {
                Thread::parse_markdown(&path, &raw).ok().map(|t| t.meta)
            };
            if let Some(meta) = meta_opt {
                match by_id.get(&meta.id) {
                    Some((true, _)) if !is_jsonl => {}
                    _ => {
                        by_id.insert(meta.id.clone(), (is_jsonl, meta));
                    }
                }
            }
        }
    }
    let mut items: Vec<ThreadMeta> = by_id.into_values().map(|(_, m)| m).collect();
    items.sort_by(|a, b| b.updated.cmp(&a.updated));
    Ok(items)
}

pub fn load_thread(path: &Path) -> Result<Thread> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read thread {}", path.display()))?;
    if path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
        Thread::parse_jsonl(path, &raw)
    } else {
        Thread::parse_markdown(path, &raw)
    }
}

pub fn save_thread(thread: &mut Thread) -> Result<()> {
    thread.meta.updated = Utc::now();
    let old_md = if thread.path.extension().and_then(|e| e.to_str()) == Some("md") {
        let old = thread.path.clone();
        thread.path = thread.path.with_extension("jsonl");
        Some(old)
    } else {
        None
    };
    let jsonl = thread.to_jsonl()?;
    crate::atomic_write(&thread.path, jsonl.as_bytes())?;
    if let Some(old) = old_md
        && old != thread.path
    {
        let _ = std::fs::remove_file(old);
    }
    Ok(())
}

pub fn fork_thread(
    threads_dir: &Path,
    source: &Thread,
    up_to_message_idx: usize,
) -> Result<Thread> {
    let new_title = format!("{} (fork)", source.meta.title);
    let mut forked = Thread::new(threads_dir, new_title);
    forked.meta.model = source.meta.model.clone();
    forked.meta.auto_approve = source.meta.auto_approve;
    forked.meta.folder_id = source.meta.folder_id.clone();
    forked.meta.trust_level = source.meta.trust_level;

    let end = (up_to_message_idx + 1).min(source.messages.len());
    forked.messages = source.messages[..end].to_vec();
    save_thread(&mut forked)?;
    Ok(forked)
}

pub fn slugify(s: &str) -> String {
    let out: String = s
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let collapsed: Vec<&str> = out.split('-').filter(|p| !p.is_empty()).collect();
    let joined = collapsed.join("-");
    if joined.is_empty() {
        "chat".to_string()
    } else {
        joined.chars().take(40).collect()
    }
}
