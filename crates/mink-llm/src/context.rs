use crate::tags::{might_contain_think_tag, strip_think_tags};
use crate::types::{ChatMessage, Role};

pub fn estimate_tokens(text: &str) -> usize {
    (text.len() / 4).max(1)
}

pub fn estimate_messages_tokens(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|m| {
            let tc_len: usize = m
                .tool_calls
                .iter()
                .map(|tc| (tc.name.len() + tc.arguments.len()) / 4 + 8)
                .sum();
            estimate_tokens(&m.content) + tc_len + 6
        })
        .sum()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactStats {
    pub used_tokens: usize,
    pub compacted: bool,
}

/// Keeps system prompt + active turn intact, compacting prior turns oldest-first and stopping as soon as `used <= budget`.
pub fn compact_messages(messages: &[ChatMessage], max_tokens: usize) -> (Vec<ChatMessage>, usize) {
    let (out, stats) = compact_messages_detailed(messages, max_tokens);
    (out, stats.used_tokens)
}

pub fn estimate_tool_schema_tokens(tools: &[crate::types::ToolDefinition]) -> usize {
    tools
        .iter()
        .map(|t| (t.name.len() + t.description.len() + t.parameters.to_string().len()) / 4 + 12)
        .sum()
}

pub fn estimate_request_tokens(
    messages: &[ChatMessage],
    tools: &[crate::types::ToolDefinition],
) -> usize {
    estimate_messages_tokens(messages) + estimate_tool_schema_tokens(tools)
}

/// Like [`compact_messages`], also accounting for serialized tool definitions and
/// stripping/truncating older active-turn history with a real target headroom so
/// consecutive rounds do not thrash compaction near the context ceiling.
pub fn compact_messages_detailed_with_tools(
    messages: &[ChatMessage],
    tools: &[crate::types::ToolDefinition],
    max_tokens: usize,
) -> (Vec<ChatMessage>, CompactStats) {
    compact_messages_detailed_calibrated(messages, tools, max_tokens, 1.0, 0)
}

/// Like [`compact_messages_detailed_with_tools`], also scaling the rough `len/4`
/// token estimate by an observed tokenizer ratio (`token_scale`, clamped to
/// `1.0..=2.5`) and reserving `reserve_tokens` of context for the model's reply.
///
/// The returned `CompactStats.used_tokens` is reported in the same calibrated units
/// so UI gauges and compaction decisions match real provider `prompt_tokens`.
pub fn compact_messages_detailed_calibrated(
    messages: &[ChatMessage],
    tools: &[crate::types::ToolDefinition],
    max_tokens: usize,
    token_scale: f64,
    reserve_tokens: usize,
) -> (Vec<ChatMessage>, CompactStats) {
    let scale = if token_scale.is_finite() {
        token_scale.clamp(1.0, 2.5)
    } else {
        1.0
    };
    let tool_tokens = estimate_tool_schema_tokens(tools);
    let budget_base = max_tokens.saturating_sub(reserve_tokens).max(max_tokens / 2);
    let budget_base_raw = ((budget_base as f64) / scale).floor() as usize;
    let effective_max = budget_base_raw
        .saturating_sub(tool_tokens)
        .max(budget_base_raw / 2);
    let (out, mut stats) = compact_messages_detailed(messages, effective_max);
    let raw_total = stats.used_tokens + tool_tokens;
    stats.used_tokens = ((raw_total as f64) * scale).ceil() as usize;
    (out, stats)
}

/// Like [`compact_messages`], also reporting whether any trimming or dropping occurred.
pub fn compact_messages_detailed(
    messages: &[ChatMessage],
    max_tokens: usize,
) -> (Vec<ChatMessage>, CompactStats) {
    let mut out = messages.to_vec();
    let trigger_budget = (max_tokens * 85) / 100;
    // Target extra headroom once compaction triggers so the next round doesn't
    // immediately compact again.
    let target_budget = (max_tokens * 65) / 100;
    let mut used = estimate_messages_tokens(&out);
    if used <= trigger_budget || out.len() <= 4 {
        return (
            out,
            CompactStats {
                used_tokens: used,
                compacted: false,
            },
        );
    }

    let mut active_turn_start = out
        .iter()
        .rposition(|m| m.role == Role::User)
        .unwrap_or_else(|| out.len().saturating_sub(4));
    let mut any_modified = false;

    // Pass 1: Compact prior turns (strictly before active_turn_start), oldest-first, stopping once under target_budget.
    for idx in 1..active_turn_start {
        if used <= target_budget {
            break;
        }
        let mut modified = false;
        if out[idx].role == Role::Assistant && might_contain_think_tag(&out[idx].content) {
            let stripped = strip_think_tags(&out[idx].content).trim().to_string();
            if stripped != out[idx].content.trim() {
                out[idx].content = stripped;
                modified = true;
            }
        }
        if out[idx].role == Role::Tool && out[idx].content.len() > 400 {
            let preview: String = out[idx].content.chars().take(240).collect();
            out[idx].content =
                format!("{preview}\n...[compacted {} chars]", out[idx].content.len() - 240);
            modified = true;
        }
        if modified {
            any_modified = true;
            used = estimate_messages_tokens(&out);
        }
    }

    // Pass 2: Drop oldest complete prior turns (strictly before active_turn_start).
    let mut dropped = false;
    while used > target_budget && active_turn_start > 1 && out.len() > 5 {
        out.remove(1);
        active_turn_start -= 1;
        while active_turn_start > 1 && out.len() > 2 && out[1].role == Role::Tool {
            out.remove(1);
            active_turn_start -= 1;
        }
        dropped = true;
        used = estimate_messages_tokens(&out);
    }

    // Pass 3: Last resort if the single active turn alone still exceeds trigger_budget.
    if used > target_budget {
        // First strip <think> blocks and shrink large tool outputs across the active turn,
        // keeping the most recent messages untouched when possible.
        for keep_recent in [6usize, 2usize] {
            if used <= target_budget {
                break;
            }
            let end_active = out.len().saturating_sub(keep_recent);
            if active_turn_start >= end_active {
                continue;
            }
            for idx in active_turn_start..end_active {
                if used <= target_budget {
                    break;
                }
                let mut modified = false;
                if out[idx].role == Role::Assistant && might_contain_think_tag(&out[idx].content) {
                    let stripped = strip_think_tags(&out[idx].content).trim().to_string();
                    if stripped != out[idx].content.trim() {
                        out[idx].content = stripped;
                        modified = true;
                    }
                }
                if out[idx].role == Role::Tool && out[idx].content.len() > 400 {
                    let preview: String = out[idx].content.chars().take(240).collect();
                    out[idx].content =
                        format!("{preview}\n...[compacted {} chars]", out[idx].content.len() - 240);
                    modified = true;
                }
                if modified {
                    any_modified = true;
                    used = estimate_messages_tokens(&out);
                }
            }
        }
        // Only drop messages if still over budget after trimming think tags and tool outputs.
        while used > target_budget && out.len() > 5 {
            // Preserve system prompt (idx 0) and the user prompt if it is at idx 1 and we have
            // a following assistant/tool message to drop instead.
            let drop_idx = if out.len() > 6 && out[1].role == Role::User && active_turn_start == 1 {
                2
            } else {
                1
            };
            out.remove(drop_idx);
            while out.len() > drop_idx + 1 && out[drop_idx].role == Role::Tool {
                out.remove(drop_idx);
            }
            dropped = true;
            used = estimate_messages_tokens(&out);
        }
    }

    if dropped && !out.is_empty() && out[0].role == Role::System {
        let marker = "[Earlier conversation messages were compacted to fit the context window.]";
        if !out[0].content.contains(marker) {
            out[0].content.push_str("\n\n");
            out[0].content.push_str(marker);
            used = estimate_messages_tokens(&out);
        }
    }
    (
        out,
        CompactStats {
            used_tokens: used,
            compacted: any_modified || dropped,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: Role, content: impl Into<String>) -> ChatMessage {
        ChatMessage {
            role,
            content: content.into(),
            tool_call_id: None,
            tool_calls: vec![],
        }
    }

    #[test]
    fn compaction_frees_headroom_and_does_not_repeat_marker_or_thrash() {
        let max_tokens = 2000;
        let mut history = vec![
            msg(Role::System, "System prompt"),
            msg(Role::User, "Solve the task"),
        ];
        for i in 0..8 {
            history.push(msg(
                Role::Assistant,
                format!("<think>{}</think>working {i}", "t".repeat(1200)),
            ));
            history.push(msg(
                Role::Tool,
                format!("output {i}: {}", "x".repeat(1400)),
            ));
        }

        let (c1, s1) = compact_messages_detailed(&history, max_tokens);
        assert!(s1.compacted);
        assert!(
            s1.used_tokens <= (max_tokens * 65) / 100 + 40,
            "expected headroom <= ~65%, got {} / {}",
            s1.used_tokens,
            max_tokens
        );
        // Active user prompt stays intact when earlier assistant/tool turns can be dropped.
        assert_eq!(c1[1].role, Role::User);
        assert_eq!(c1[1].content, "Solve the task");

        // Re-running compaction on the persisted compacted history must not thrash or duplicate marker.
        let (c2, s2) = compact_messages_detailed(&c1, max_tokens);
        assert!(!s2.compacted, "expected second compaction pass to be a no-op");
        let marker = "[Earlier conversation messages were compacted to fit the context window.]";
        assert!(c2[0].content.matches(marker).count() <= 1);
    }

    #[test]
    fn compaction_accounts_for_tool_schema_tokens() {
        let tool = crate::types::ToolDefinition {
            name: "big_tool".into(),
            description: "d".repeat(1200),
            parameters: serde_json::json!({"type": "object", "properties": {"a": {"type": "string"}}}),
        };
        let mut history = vec![
            msg(Role::System, "Sys"),
            msg(Role::User, "Go"),
        ];
        for _ in 0..4 {
            history.push(msg(Role::Assistant, "a".repeat(800)));
            history.push(msg(Role::Tool, "o".repeat(800)));
        }
        let (_out, stats) = compact_messages_detailed_with_tools(&history, &[tool], 2000);
        assert!(stats.compacted);
        assert!(stats.used_tokens <= 2000, "used={}", stats.used_tokens);
    }

    #[test]
    fn compaction_calibrates_token_scale_and_reserves_generation_headroom() {
        let mut history = vec![msg(Role::System, "Sys"), msg(Role::User, "Go")];
        for i in 0..8 {
            history.push(msg(Role::Assistant, format!("step {i} {}", "a".repeat(600))));
            history.push(msg(Role::Tool, format!("out {i} {}", "x".repeat(800))));
        }
        let raw_est = estimate_messages_tokens(&history);
        // At scale=1.0, raw_est (~2900) fits easily inside 8000 without compacting.
        let (_out_uncal, s_uncal) =
            compact_messages_detailed_calibrated(&history, &[], 8000, 1.0, 0);
        assert!(!s_uncal.compacted);

        // When the real tokenizer runs at 1.8x chars/token and we reserve 2000 tokens
        // for generation, budget is 6000 (effective raw ~3333 -> trigger ~2833), so it compacts.
        let (_out_cal, s_cal) =
            compact_messages_detailed_calibrated(&history, &[], 8000, 1.8, 2000);
        assert!(s_cal.compacted, "raw_est={raw_est} should compact at scale=1.8, reserve=2000");
        assert!(
            s_cal.used_tokens <= 6000,
            "expected calibrated used_tokens <= 6000, got {}",
            s_cal.used_tokens
        );
    }
}
