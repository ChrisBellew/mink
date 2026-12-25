use std::collections::HashSet;

pub fn tokenize(text: &str) -> Vec<String> {
    let stopwords: HashSet<&'static str> = [
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
        "is", "it", "that", "this", "as", "be", "are", "was", "were", "by", "from",
    ]
    .into_iter()
    .collect();

    let mut tokens = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.is_empty() {
            continue;
        }
        // Split snake_case and camelCase
        for part in raw.split('_') {
            for camel in split_camel(part) {
                let lower = camel.to_lowercase();
                if lower.len() >= 2 && !stopwords.contains(lower.as_str()) {
                    tokens.push(lower);
                }
            }
        }
    }
    tokens
}

fn split_camel(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let bytes = s.as_bytes();
    for i in 1..bytes.len() {
        if bytes[i].is_ascii_uppercase() && bytes[i - 1].is_ascii_lowercase() {
            parts.push(&s[start..i]);
            start = i;
        }
    }
    if start < s.len() {
        parts.push(&s[start..]);
    }
    parts
}
