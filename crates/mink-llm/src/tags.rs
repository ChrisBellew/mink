//! Markdown-aware parsing for reasoning (`<think>`, `<thought>`, ...) and
//! `<tool_call>` XML-style delimiter tags.
//!
//! Ignores tags inside fenced code blocks (```` ``` ```` / `~~~`) and inline
//! code spans (matching backtick runs) so technical prose quoting literal tag
//! names is never truncated or misclassified as reasoning.

pub const THINK_TAG_PAIRS: [(&str, &str); 4] = [
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<reasoning>", "</reasoning>"),
    ("<|thought|>", "<|/thought|>"),
];

pub const TOOL_CALL_TAG_PAIRS: [(&str, &str); 2] = [
    ("<tool_call>", "</tool_call>"),
    ("<|tool_call|>", "<|/tool_call|>"),
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedThoughts {
    /// Completed reasoning blocks (trimmed, non-empty).
    pub closed_thoughts: Vec<String>,
    /// Unclosed reasoning block at the end of the text, if any (trimmed).
    pub open_thought: Option<String>,
    /// Visible response text outside reasoning blocks (untrimmed).
    pub response: String,
}

/// Fast check for whether `text` might contain a reasoning opening tag
/// (case-insensitive ASCII). Use before allocating if calling in a hot loop.
pub fn might_contain_think_tag(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            for (open, _) in THINK_TAG_PAIRS {
                if starts_with_ignore_ascii_case(&bytes[i..], open.as_bytes()) {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

/// Parses reasoning blocks out of `raw` while ignoring tags inside Markdown
/// fenced code blocks and inline code spans.
///
/// When `streaming` is `true`:
/// - An unclosed backtick run in the current paragraph is treated as an
///   incomplete inline code span so live streaming doesn't flicker.
/// - A trailing partial opening/closing tag prefix is held back from output.
pub fn parse_think_tags(raw: &str, streaming: bool) -> ParsedThoughts {
    let bytes = raw.as_bytes();
    let mut closed_thoughts = Vec::new();
    let mut open_thought: Option<String> = None;
    let mut response = String::with_capacity(raw.len());

    let mut i = 0usize;
    let mut fence: Option<(u8, usize)> = None;
    let mut at_line_start = true;
    let mut boundary_ok = true;

    while i < bytes.len() {
        if at_line_start {
            if let Some((ch, flen, line_end)) = parse_fence_line(bytes, i) {
                let is_closing = match fence {
                    Some((fc, open_len)) => {
                        ch == fc && flen >= open_len && is_blank_ascii(&bytes[i + fence_ws_and_run_len(bytes, i, ch)..line_end])
                    }
                    None => false,
                };
                if fence.is_none() {
                    if is_valid_opening_fence(bytes, i, ch, flen, line_end) {
                        response.push_str(&raw[i..line_end]);
                        fence = Some((ch, flen));
                        i = line_end;
                        at_line_start = true;
                        boundary_ok = true;
                        continue;
                    }
                } else if is_closing {
                    response.push_str(&raw[i..line_end]);
                    fence = None;
                    i = line_end;
                    at_line_start = true;
                    boundary_ok = true;
                    continue;
                }
            }

            if fence.is_some() {
                let line_end = find_line_end(bytes, i);
                response.push_str(&raw[i..line_end]);
                i = line_end;
                at_line_start = true;
                boundary_ok = true;
                continue;
            }
        }

        if bytes[i] == b'`' {
            let run_len = count_byte_run(bytes, i, b'`');
            match find_inline_code_end(bytes, i + run_len, run_len) {
                Some(end) => {
                    response.push_str(&raw[i..end]);
                    i = end;
                    at_line_start = false;
                    boundary_ok = false;
                    continue;
                }
                None => {
                    if streaming && !has_blank_line_ahead(bytes, i + run_len) {
                        response.push_str(&raw[i..]);
                        break;
                    }
                    response.push_str(&raw[i..i + run_len]);
                    i += run_len;
                    at_line_start = false;
                    boundary_ok = false;
                    continue;
                }
            }
        }

        if bytes[i] == b'<' {
            if let Some((open, close)) = match_open_tag(&bytes[i..], &THINK_TAG_PAIRS) {
                let after_open = i + open.len();
                let close_match = find_close_tag(bytes, after_open, close.as_bytes(), streaming);
                if let Some(end_idx) = close_match {
                    let inner = raw[after_open..end_idx].trim();
                    if !inner.is_empty() {
                        closed_thoughts.push(inner.to_string());
                    }
                    i = end_idx + close.len();
                    at_line_start = false;
                    boundary_ok = true;
                    continue;
                } else if boundary_ok {
                    let slice = &raw[after_open..];
                    let trimmed_slice = if streaming {
                        let trim_len = trailing_tag_prefix_len_ci(slice, &[close]);
                        &slice[..slice.len() - trim_len]
                    } else {
                        slice
                    };
                    open_thought = Some(trimmed_slice.trim().to_string());
                    break;
                }
            }
        }

        // In streaming mode, hold back a trailing partial opening tag prefix.
        if streaming && bytes[i] == b'<' {
            let opens: [&str; 4] = THINK_TAG_PAIRS.map(|(o, _)| o);
            let rem = &raw[i..];
            if rem.len() <= opens.iter().map(|o| o.len()).max().unwrap_or(0)
                && is_strict_prefix_of_any_ci(rem, &opens)
            {
                break;
            }
        }

        let ch_len = next_char_len(bytes, i);
        let b = bytes[i];
        response.push_str(&raw[i..i + ch_len]);
        i += ch_len;
        if b == b'\n' {
            at_line_start = true;
            boundary_ok = true;
        } else if b == b' ' || b == b'\t' || b == b'\r' {
            // Preserve at_line_start/boundary_ok across leading horizontal whitespace.
        } else {
            at_line_start = false;
            boundary_ok = false;
        }
    }

    ParsedThoughts {
        closed_thoughts,
        open_thought,
        response,
    }
}

/// Strips reasoning blocks from `raw` while preserving code blocks/spans and
/// literal inline mentions. Does not trim the resulting string.
pub fn strip_think_tags(raw: &str) -> String {
    if !might_contain_think_tag(raw) {
        return raw.to_string();
    }
    parse_think_tags(raw, false).response
}

/// Strips `<tool_call>...</tool_call>` and `<|tool_call|>...</|tool_call|>`
/// blocks from `raw` while ignoring mentions inside Markdown fenced code blocks
/// and inline code spans.
///
/// Unclosed tool-call tags are only stripped if they appear at a structural
/// boundary (start of line / after closing tag) or are immediately followed by
/// `{`, `[`, or end-of-input — avoiding accidental truncation of prose.
pub fn strip_tool_call_tags(raw: &str) -> String {
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'<') {
        return raw.to_string();
    }
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    let mut fence: Option<(u8, usize)> = None;
    let mut at_line_start = true;
    let mut boundary_ok = true;

    while i < bytes.len() {
        if at_line_start {
            if let Some((ch, flen, line_end)) = parse_fence_line(bytes, i) {
                let is_closing = match fence {
                    Some((fc, open_len)) => {
                        ch == fc
                            && flen >= open_len
                            && is_blank_ascii(
                                &bytes[i + fence_ws_and_run_len(bytes, i, ch)..line_end],
                            )
                    }
                    None => false,
                };
                if fence.is_none() {
                    if is_valid_opening_fence(bytes, i, ch, flen, line_end) {
                        out.push_str(&raw[i..line_end]);
                        fence = Some((ch, flen));
                        i = line_end;
                        at_line_start = true;
                        boundary_ok = true;
                        continue;
                    }
                } else if is_closing {
                    out.push_str(&raw[i..line_end]);
                    fence = None;
                    i = line_end;
                    at_line_start = true;
                    boundary_ok = true;
                    continue;
                }
            }

            if fence.is_some() {
                let line_end = find_line_end(bytes, i);
                out.push_str(&raw[i..line_end]);
                i = line_end;
                at_line_start = true;
                boundary_ok = true;
                continue;
            }
        }

        if bytes[i] == b'`' {
            let run_len = count_byte_run(bytes, i, b'`');
            if let Some(end) = find_inline_code_end(bytes, i + run_len, run_len) {
                out.push_str(&raw[i..end]);
                i = end;
                at_line_start = false;
                boundary_ok = false;
                continue;
            }
            out.push_str(&raw[i..i + run_len]);
            i += run_len;
            at_line_start = false;
            boundary_ok = false;
            continue;
        }

        if bytes[i] == b'<' {
            if let Some((open, close)) = match_open_tag(&bytes[i..], &TOOL_CALL_TAG_PAIRS) {
                let after_open = i + open.len();
                if let Some(end_idx) = find_close_tag(bytes, after_open, close.as_bytes(), false)
                    && looks_like_tool_call_body(&bytes[after_open..end_idx])
                {
                    i = end_idx + close.len();
                    at_line_start = false;
                    boundary_ok = true;
                    continue;
                }
                if !contains_ignore_ascii_case(&bytes[after_open..], close.as_bytes())
                    && (boundary_ok || looks_like_unclosed_tool_call(&bytes[after_open..]))
                {
                    break;
                }
            }
        }

        let ch_len = next_char_len(bytes, i);
        let b = bytes[i];
        out.push_str(&raw[i..i + ch_len]);
        i += ch_len;
        if b == b'\n' {
            at_line_start = true;
            boundary_ok = true;
        } else if b == b' ' || b == b'\t' || b == b'\r' {
            // Preserve flags across leading horizontal whitespace.
        } else {
            at_line_start = false;
            boundary_ok = false;
        }
    }

    out
}

/// Returns the byte length of the longest trailing suffix of `s` that is a
/// strict prefix (case-insensitive ASCII) of any tag in `tags`.
pub fn trailing_tag_prefix_len_ci(s: &str, tags: &[&str]) -> usize {
    let sb = s.as_bytes();
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    let max_len = max_tag.saturating_sub(1).min(sb.len());
    for len in (1..=max_len).rev() {
        let suffix = &sb[sb.len() - len..];
        if tags
            .iter()
            .any(|tag| tag.len() > len && starts_with_ignore_ascii_case(&tag.as_bytes()[..len], suffix))
        {
            return len;
        }
    }
    0
}

fn looks_like_tool_call_body(body: &[u8]) -> bool {
    let trimmed = body
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .map(|pos| &body[pos..])
        .unwrap_or(&[]);
    trimmed.is_empty() || matches!(trimmed[0], b'{' | b'[')
}

fn looks_like_unclosed_tool_call(after: &[u8]) -> bool {
    let trimmed = after
        .iter()
        .position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .map(|pos| &after[pos..])
        .unwrap_or(&[]);
    trimmed.is_empty() || matches!(trimmed[0], b'{' | b'[')
}

fn is_strict_prefix_of_any_ci(s: &str, tags: &[&str]) -> bool {
    let sb = s.as_bytes();
    !sb.is_empty()
        && tags
            .iter()
            .any(|t| sb.len() < t.len() && starts_with_ignore_ascii_case(t.as_bytes(), sb))
}

fn match_open_tag<'a>(bytes: &[u8], pairs: &[(&'a str, &'a str)]) -> Option<(&'a str, &'a str)> {
    for &(open, close) in pairs {
        if starts_with_ignore_ascii_case(bytes, open.as_bytes()) {
            return Some((open, close));
        }
    }
    None
}

/// Scans forward from `start` for `close` (case-insensitive ASCII), skipping
/// matched fenced code blocks and same-line closed inline code spans so
/// reasoning that quotes a literal closing tag doesn't end prematurely.
///
/// When `streaming` is `true`, closed inline code spans and unclosed trailing
/// code fences are skipped optimistically so a quoted `</think>` does not
/// flash or break out of the thought block before the real closing tag arrives.
fn find_close_tag(bytes: &[u8], start: usize, close: &[u8], streaming: bool) -> Option<usize> {
    let mut i = start;
    let mut fence: Option<(u8, usize)> = None;
    let mut at_line_start = i == 0 || bytes[i - 1] == b'\n';

    while i < bytes.len() {
        if at_line_start {
            if let Some((ch, flen, line_end)) = parse_fence_line(bytes, i) {
                match fence {
                    None if is_valid_opening_fence(bytes, i, ch, flen, line_end) => {
                        // In non-streaming mode, only honor a fence inside a tag block if it
                        // actually closes later so an unclosed fence cannot swallow `</think>`.
                        if streaming || has_closing_fence_ahead(bytes, line_end, ch, flen) {
                            fence = Some((ch, flen));
                            i = line_end;
                            at_line_start = true;
                            continue;
                        }
                    }
                    Some((fc, open_len))
                        if ch == fc
                            && flen >= open_len
                            && is_blank_ascii(
                                &bytes[i + fence_ws_and_run_len(bytes, i, ch)..line_end],
                            ) =>
                    {
                        fence = None;
                        i = line_end;
                        at_line_start = true;
                        continue;
                    }
                    _ => {}
                }
            }
            if fence.is_some() {
                i = find_line_end(bytes, i);
                at_line_start = true;
                continue;
            }
        }

        if bytes[i] == b'`' {
            let run_len = count_byte_run(bytes, i, b'`');
            if let Some(end) = find_inline_code_end_same_line(bytes, i + run_len, run_len) {
                // While streaming, skip closed inline code spans even if the real
                // closing tag hasn't arrived yet. After completion, require another
                // closing tag later so stray backticks spanning across a real close
                // tag never swallow the visible response.
                if streaming || contains_ignore_ascii_case(&bytes[end..], close) {
                    i = end;
                    at_line_start = false;
                    continue;
                }
            }
            i += run_len;
            at_line_start = false;
            continue;
        }

        if bytes[i] == b'<' && starts_with_ignore_ascii_case(&bytes[i..], close) {
            return Some(i);
        }

        let b = bytes[i];
        i += 1;
        if b == b'\n' {
            at_line_start = true;
        } else if b != b' ' && b != b'\t' && b != b'\r' {
            at_line_start = false;
        }
    }
    None
}

fn has_closing_fence_ahead(bytes: &[u8], start: usize, ch: u8, min_len: usize) -> bool {
    let mut i = start;
    while i < bytes.len() {
        let line_end = find_line_end(bytes, i);
        if let Some((c, flen, _)) = parse_fence_line(bytes, i) {
            if c == ch
                && flen >= min_len
                && is_blank_ascii(&bytes[i + fence_ws_and_run_len(bytes, i, c)..line_end])
            {
                return true;
            }
        }
        i = line_end;
    }
    false
}

/// Checks if `bytes[start..]` starts with up to 3 spaces followed by 3+
/// identical fence characters (`` ` `` or `~`).
/// Returns `(fence_char, fence_len, line_end_exclusive)`.
fn parse_fence_line(bytes: &[u8], start: usize) -> Option<(u8, usize, usize)> {
    let mut i = start;
    let mut spaces = 0;
    while i < bytes.len() && bytes[i] == b' ' && spaces < 3 {
        i += 1;
        spaces += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let ch = bytes[i];
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let flen = count_byte_run(bytes, i, ch);
    if flen < 3 {
        return None;
    }
    let line_end = find_line_end(bytes, i + flen);
    Some((ch, flen, line_end))
}

fn fence_ws_and_run_len(bytes: &[u8], start: usize, ch: u8) -> usize {
    let mut i = start;
    while i < bytes.len() && bytes[i] == b' ' {
        i += 1;
    }
    i += count_byte_run(bytes, i, ch);
    i - start
}

fn is_valid_opening_fence(
    bytes: &[u8],
    start: usize,
    ch: u8,
    _flen: usize,
    line_end: usize,
) -> bool {
    if ch != b'`' {
        return true;
    }
    let info_start = start + fence_ws_and_run_len(bytes, start, ch);
    !bytes[info_start..line_end].contains(&b'`')
}

fn find_line_end(bytes: &[u8], start: usize) -> usize {
    match bytes[start..].iter().position(|&b| b == b'\n') {
        Some(rel) => start + rel + 1,
        None => bytes.len(),
    }
}

fn is_blank_ascii(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
}

fn count_byte_run(bytes: &[u8], start: usize, ch: u8) -> usize {
    bytes[start..].iter().take_while(|&&b| b == ch).count()
}

/// Finds the end index (exclusive) of a CommonMark inline code span opened by
/// `run_len` backticks, stopping at a blank line (paragraph boundary).
fn find_inline_code_end(bytes: &[u8], start: usize, run_len: usize) -> Option<usize> {
    let mut i = start;
    let mut saw_newline = false;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'`' {
            let n = count_byte_run(bytes, i, b'`');
            if n == run_len {
                return Some(i + n);
            }
            i += n;
            saw_newline = false;
            continue;
        }
        if b == b'\n' {
            if saw_newline {
                return None;
            }
            saw_newline = true;
        } else if b != b' ' && b != b'\t' && b != b'\r' {
            saw_newline = false;
        }
        i += 1;
    }
    None
}

fn find_inline_code_end_same_line(bytes: &[u8], start: usize, run_len: usize) -> Option<usize> {
    let mut i = start;
    while i < bytes.len() && bytes[i] != b'\n' {
        if bytes[i] == b'`' {
            let n = count_byte_run(bytes, i, b'`');
            if n == run_len {
                return Some(i + n);
            }
            i += n;
            continue;
        }
        i += 1;
    }
    None
}

fn has_blank_line_ahead(bytes: &[u8], start: usize) -> bool {
    let mut saw_newline = false;
    for &b in &bytes[start..] {
        if b == b'\n' {
            if saw_newline {
                return true;
            }
            saw_newline = true;
        } else if b != b' ' && b != b'\t' && b != b'\r' {
            saw_newline = false;
        }
    }
    false
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len() && haystack[..needle.len()].eq_ignore_ascii_case(needle)
}

fn contains_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn next_char_len(bytes: &[u8], i: usize) -> usize {
    let b = bytes[i];
    if b < 0x80 {
        1
    } else if b & 0xE0 == 0xC0 {
        2.min(bytes.len() - i)
    } else if b & 0xF0 == 0xE0 {
        3.min(bytes.len() - i)
    } else {
        4.min(bytes.len() - i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_inline_code_think_tag_without_truncating() {
        let input = "- Added `sanitize_generated_title()` (strips `<think>` blocks via `extract_thoughts`, markdown/quotes, trailing punctuation).\n- Updated sidebar refresh.";
        let parsed = parse_think_tags(input, false);
        assert!(parsed.closed_thoughts.is_empty());
        assert!(parsed.open_thought.is_none());
        assert_eq!(parsed.response, input);
    }

    #[test]
    fn preserves_double_backtick_and_fenced_code_blocks() {
        let input = "Example: `` `<think>` ``\n```rust\nlet tag = \"<think>foo\";\nlet other = \"<thought>bar\";\n```\nAfter fence.";
        let parsed = parse_think_tags(input, false);
        assert!(parsed.closed_thoughts.is_empty());
        assert!(parsed.open_thought.is_none());
        assert_eq!(parsed.response, input);

        let tilde = "~~~xml\n<reasoning>sample</reasoning>\n~~~\nDone.";
        let parsed_tilde = parse_think_tags(tilde, false);
        assert!(parsed_tilde.closed_thoughts.is_empty());
        assert_eq!(parsed_tilde.response, tilde);
    }

    #[test]
    fn preserves_midline_bare_unclosed_think_mention() {
        let input = "It searches for <think> and removes reasoning blocks safely.";
        let parsed = parse_think_tags(input, false);
        assert!(parsed.closed_thoughts.is_empty());
        assert!(parsed.open_thought.is_none());
        assert_eq!(parsed.response, input);
    }

    #[test]
    fn extracts_real_think_blocks_and_handles_quoted_close_tag() {
        let input = "<think>Check how `</think>` is parsed.\n```xml\n</think>\n```\nDone.</think>\nFinal answer.";
        let parsed = parse_think_tags(input, false);
        assert_eq!(
            parsed.closed_thoughts,
            vec!["Check how `</think>` is parsed.\n```xml\n</think>\n```\nDone."]
        );
        assert!(parsed.open_thought.is_none());
        assert_eq!(parsed.response.trim(), "Final answer.");
    }

    #[test]
    fn handles_unclosed_real_think_at_start_and_newline() {
        let start = "<think>still reasoning";
        let p1 = parse_think_tags(start, false);
        assert_eq!(p1.open_thought.as_deref(), Some("still reasoning"));
        assert_eq!(p1.response, "");

        let nl = "Intro.\n  <thought>second thought";
        let p2 = parse_think_tags(nl, false);
        assert_eq!(p2.open_thought.as_deref(), Some("second thought"));
        assert_eq!(p2.response, "Intro.\n  ");
    }

    #[test]
    fn handles_case_insensitive_and_all_tag_variants() {
        let input = "<THINK>a</THINK><Thought>b</thought><reasoning>c</reasoning><|thought|>d<|/thought|>ok";
        let parsed = parse_think_tags(input, false);
        assert_eq!(parsed.closed_thoughts, vec!["a", "b", "c", "d"]);
        assert_eq!(parsed.response, "ok");
    }

    #[test]
    fn handles_streaming_unclosed_backtick_and_partial_tags() {
        let s1 = "Strips `<think>";
        let p1 = parse_think_tags(s1, true);
        assert!(p1.open_thought.is_none());
        assert_eq!(p1.response, s1);

        let s2 = "Hello <thi";
        let p2 = parse_think_tags(s2, true);
        assert_eq!(p2.response, "Hello ");

        let s3 = "<think>working </th";
        let p3 = parse_think_tags(s3, true);
        assert_eq!(p3.open_thought.as_deref(), Some("working"));

        let s4 = "Earlier stray ` tick.\n\n<think>real thought</think>Answer";
        let p4 = parse_think_tags(s4, true);
        assert_eq!(p4.closed_thoughts, vec!["real thought"]);
        assert_eq!(p4.response.trim(), "Earlier stray ` tick.\n\nAnswer");
    }

    #[test]
    fn handles_utf8_and_tool_call_stripping() {
        let input = "Done — added `<tool_call>` helper.\n```xml\n<tool_call>{\"name\":\"x\"}</tool_call>\n```\n<tool_call>{\"name\":\"read_file\"}</tool_call>Tail.";
        let stripped = strip_tool_call_tags(input);
        assert_eq!(
            stripped,
            "Done — added `<tool_call>` helper.\n```xml\n<tool_call>{\"name\":\"x\"}</tool_call>\n```\nTail."
        );

        let bare_prose = "Never emit <tool_call> tags manually.";
        assert_eq!(strip_tool_call_tags(bare_prose), bare_prose);

        let unclosed_real = "Wait<tool_call>{\"name\":\"x\"";
        assert_eq!(strip_tool_call_tags(unclosed_real), "Wait");
    }

    #[test]
    fn streaming_does_not_close_early_on_quoted_close_tag_or_open_fence() {
        let s1 = "<think>Check `</think>` carefully. Still thinking";
        let p1 = parse_think_tags(s1, true);
        assert!(p1.closed_thoughts.is_empty());
        assert_eq!(
            p1.open_thought.as_deref(),
            Some("Check `</think>` carefully. Still thinking")
        );
        assert_eq!(p1.response, "");

        let s2 = "<think>Example:\n```xml\n</think>\nstill in fence";
        let p2 = parse_think_tags(s2, true);
        assert!(p2.closed_thoughts.is_empty());
        assert!(p2.open_thought.is_some());
        assert_eq!(p2.response, "");

        // Non-streaming still recovers from stray mismatched backticks spanning a real close tag.
        let s3 = "<think>stray ` tick before real</think>Answer with another ` tick.";
        let p3 = parse_think_tags(s3, false);
        assert_eq!(p3.closed_thoughts, vec!["stray ` tick before real"]);
        assert_eq!(p3.response, "Answer with another ` tick.");
    }

    #[test]
    fn strip_tool_call_tags_preserves_non_json_prose_mentions() {
        let prose = "Treated the <tool_call>...</tool_call> tags instead of dropping them.";
        assert_eq!(strip_tool_call_tags(prose), prose);

        let wrapped_prose = "Wait <tool_call>example text</tool_call> done.";
        assert_eq!(strip_tool_call_tags(wrapped_prose), wrapped_prose);

        let real_empty = "Before<tool_call></tool_call>After";
        assert_eq!(strip_tool_call_tags(real_empty), "BeforeAfter");

        let real_json = "Before<tool_call> {\"name\":\"read_file\"} </tool_call>After";
        assert_eq!(strip_tool_call_tags(real_json), "BeforeAfter");
    }
}
