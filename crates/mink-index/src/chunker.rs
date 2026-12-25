use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DocKind {
    Agents,
    Thread,
    Skill,
    Note,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: u32,
    pub rel_path: String,
    pub kind: DocKind,
    pub title: String,
    pub heading: String,
    pub text: String,
    pub byte_start: usize,
    pub byte_end: usize,
}

pub fn chunk_markdown(rel_path: &str, kind: DocKind, title: &str, content: &str) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut current_heading = String::new();
    let mut current_words: Vec<&str> = Vec::new();
    let mut chunk_start = 0usize;

    let max_words = 350usize;
    let overlap_words = 40usize;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('#') {
            if !current_words.is_empty() {
                let text = current_words.join(" ");
                let len = text.len();
                chunks.push(Chunk {
                    id: 0,
                    rel_path: rel_path.to_string(),
                    kind,
                    title: title.to_string(),
                    heading: current_heading.clone(),
                    text,
                    byte_start: chunk_start,
                    byte_end: chunk_start + len,
                });
                chunk_start += len;
                current_words.clear();
            }
            current_heading = trimmed.trim_start_matches('#').trim().to_string();
            continue;
        }

        for word in trimmed.split_whitespace() {
            current_words.push(word);
            if current_words.len() >= max_words {
                let text = current_words.join(" ");
                let len = text.len();
                chunks.push(Chunk {
                    id: 0,
                    rel_path: rel_path.to_string(),
                    kind,
                    title: title.to_string(),
                    heading: current_heading.clone(),
                    text,
                    byte_start: chunk_start,
                    byte_end: chunk_start + len,
                });
                chunk_start += len;
                let keep_from = current_words.len().saturating_sub(overlap_words);
                current_words = current_words[keep_from..].to_vec();
            }
        }
    }

    if !current_words.is_empty() {
        let text = current_words.join(" ");
        let len = text.len();
        chunks.push(Chunk {
            id: 0,
            rel_path: rel_path.to_string(),
            kind,
            title: title.to_string(),
            heading: current_heading,
            text,
            byte_start: chunk_start,
            byte_end: chunk_start + len,
        });
    }

    chunks
}
