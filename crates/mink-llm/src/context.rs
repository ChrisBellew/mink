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

/// Like [`compact_messages`], also reporting whether any trimming or dropping occurred.
pub fn compact_messages_detailed(
    messages: &[ChatMessage],
    max_tokens: usize,
) -> (Vec<ChatMessage>, CompactStats) {
    let mut out = messages.to_vec();
    let budget = (max_tokens * 85) / 100;
    let mut used = estimate_messages_tokens(&out);
    if used <= budget || out.len() <= 4 {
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

    // Pass 1: Compact prior turns (strictly before active_turn_start), oldest-first, stopping once under budget.
    for idx in 1..active_turn_start {
        if used <= budget {
            break;
        }
        let mut modified = false;
        if out[idx].role == Role::Assistant && out[idx].content.contains("<think>") {
            out[idx].content = strip_think_tags(&out[idx].content);
            modified = true;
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
    while used > budget && active_turn_start > 1 && out.len() > 5 {
        out.remove(1);
        active_turn_start -= 1;
        while active_turn_start > 1 && out.len() > 2 && out[1].role == Role::Tool {
            out.remove(1);
            active_turn_start -= 1;
        }
        dropped = true;
        used = estimate_messages_tokens(&out);
    }

    // Pass 3: Last resort if the single active turn alone still exceeds budget.
    if used > budget {
        let keep_recent = 10usize;
        let end_active = out.len().saturating_sub(keep_recent);
        if active_turn_start < end_active {
            for idx in active_turn_start..end_active {
                if used <= budget {
                    break;
                }
                let mut modified = false;
                if out[idx].role == Role::Assistant && out[idx].content.contains("<think>") {
                    out[idx].content = strip_think_tags(&out[idx].content);
                    modified = true;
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
        while used > budget && out.len() > 5 {
            out.remove(1);
            while out.len() > 2 && out[1].role == Role::Tool {
                out.remove(1);
            }
            dropped = true;
            used = estimate_messages_tokens(&out);
        }
    }

    if dropped && !out.is_empty() && out[0].role == Role::System {
        out[0]
            .content
            .push_str("\n\n[Earlier conversation messages were compacted to fit the context window.]");
        used = estimate_messages_tokens(&out);
    }
    (
        out,
        CompactStats {
            used_tokens: used,
            compacted: any_modified || dropped,
        },
    )
}

fn strip_think_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<think>") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 7..];
        if let Some(end) = after.find("</think>") {
            rest = &after[end + 8..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}
