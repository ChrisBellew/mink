use crate::bm25::Bm25Index;
use crate::chunker::{Chunk, DocKind, chunk_markdown};
use crate::vector::VectorStore;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::time::UNIX_EPOCH;

pub trait Embedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileManifestEntry {
    pub rel_path: String,
    pub mtime_secs: u64,
    pub content_hash: u64,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub chunk: Chunk,
    pub score: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HybridIndex {
    pub embed_model_id: String,
    pub chunks: Vec<Chunk>,
    pub bm25: Bm25Index,
    pub vectors: VectorStore,
    pub manifest: HashMap<String, FileManifestEntry>,
}

impl HybridIndex {
    pub fn search(&self, query: &str, query_vec: Option<&[f32]>, limit: usize) -> Vec<SearchHit> {
        let bm25_hits = self.bm25.search(query, limit * 3);
        let vec_hits = match query_vec {
            Some(qv) if self.vectors.dim > 0 => self.vectors.search(qv, limit * 3),
            _ => Vec::new(),
        };

        let mut rrf: HashMap<u32, f32> = HashMap::new();
        for (rank, (doc_id, _)) in bm25_hits.iter().enumerate() {
            *rrf.entry(*doc_id).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
        }
        for (rank, (doc_id, _)) in vec_hits.iter().enumerate() {
            *rrf.entry(*doc_id).or_insert(0.0) += 1.0 / (60.0 + rank as f32 + 1.0);
        }

        // Title/prefix boost for Cmd+K instant search
        let q_lower = query.to_lowercase();
        if !q_lower.is_empty() {
            for (idx, chunk) in self.chunks.iter().enumerate() {
                if chunk.title.to_lowercase().contains(&q_lower) {
                    *rrf.entry(idx as u32).or_insert(0.0) += 0.05;
                }
            }
        }

        let mut ranked: Vec<(u32, f32)> = rrf.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(limit);

        ranked
            .into_iter()
            .filter_map(|(id, score)| {
                self.chunks.get(id as usize).map(|c| SearchHit {
                    chunk: c.clone(),
                    score,
                })
            })
            .collect()
    }

    pub fn sync_vault(&mut self, vault_root: &Path, embedder: Option<&dyn Embedder>) -> Result<bool> {
        let model_id = embedder.map(|e| e.model_id().to_string()).unwrap_or_default();
        let dim = embedder.map(|e| e.dim()).unwrap_or(0);
        let model_changed = self.embed_model_id != model_id || self.vectors.dim != dim;
        if model_changed {
            self.embed_model_id = model_id;
            self.vectors = VectorStore::new(dim);
            self.manifest.clear();
            self.chunks.clear();
        }

        let files = collect_vault_markdown(vault_root)?;
        let mut changed = false;
        let mut current_paths = std::collections::HashSet::new();

        for (rel_path, kind, title, abs_path) in &files {
            current_paths.insert(rel_path.clone());
            let meta = std::fs::metadata(abs_path)?;
            let mtime_secs = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let content = std::fs::read_to_string(abs_path)?;
            let hash = fnv1a_64(content.as_bytes());

            let up_to_date = self
                .manifest
                .get(rel_path)
                .is_some_and(|m| m.mtime_secs == mtime_secs && m.content_hash == hash);
            if up_to_date {
                continue;
            }

            changed = true;
            // Remove old chunks for this file
            self.chunks.retain(|c| &c.rel_path != rel_path);

            let (effective_title, searchable_text) =
                if abs_path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                    let (jsonl_title, body) = extract_jsonl_thread_text(&content);
                    (jsonl_title.unwrap_or_else(|| title.clone()), body)
                } else {
                    (title.clone(), content.clone())
                };
            let new_chunks = chunk_markdown(rel_path, *kind, &effective_title, &searchable_text);
            self.chunks.extend(new_chunks);
            self.manifest.insert(
                rel_path.clone(),
                FileManifestEntry {
                    rel_path: rel_path.clone(),
                    mtime_secs,
                    content_hash: hash,
                },
            );
        }

        let before_len = self.manifest.len();
        self.manifest.retain(|k, _| current_paths.contains(k));
        if self.manifest.len() != before_len {
            self.chunks.retain(|c| current_paths.contains(&c.rel_path));
            changed = true;
        }

        if changed {
            for (idx, c) in self.chunks.iter_mut().enumerate() {
                c.id = idx as u32;
            }
            let texts: Vec<String> = self
                .chunks
                .iter()
                .map(|c| format!("{} {} {}", c.title, c.heading, c.text))
                .collect();
            self.bm25.rebuild(&texts);

            self.vectors = VectorStore::new(dim);
            if let Some(emb) = embedder
                && !texts.is_empty()
                && let Ok(vecs) = emb.embed(&texts)
            {
                for v in vecs {
                    self.vectors.push_normalized(&v);
                }
            }
        }

        Ok(changed)
    }
}

fn collect_vault_markdown(
    vault_root: &Path,
) -> Result<Vec<(String, DocKind, String, std::path::PathBuf)>> {
    let mut out = Vec::new();
    let agents_upper = vault_root.join("AGENTS.md");
    let agents_lower = vault_root.join("agents.md");
    let agents = if agents_upper.exists() {
        Some(agents_upper)
    } else if agents_lower.exists() {
        Some(agents_lower)
    } else {
        None
    };
    if let Some(path) = agents {
        out.push(("AGENTS.md".into(), DocKind::Agents, "AGENTS.md".into(), path));
    }

    for (sub, kind) in [("threads", DocKind::Thread), ("skills", DocKind::Skill)] {
        let dir = vault_root.join(sub);
        if dir.is_dir() {
            for entry in std::fs::read_dir(&dir)? {
                let path = entry?.path();
                let ext = path.extension().and_then(|e| e.to_str());
                let keep = match kind {
                    DocKind::Thread => matches!(ext, Some("jsonl" | "md")),
                    _ => ext == Some("md"),
                };
                if keep {
                    let name = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("doc.md");
                    let title = path
                        .file_stem()
                        .and_then(|n| n.to_str())
                        .unwrap_or("doc")
                        .to_string();
                    out.push((format!("{sub}/{name}"), kind, title, path));
                }
            }
        }
    }

    Ok(out)
}

fn extract_jsonl_thread_text(raw: &str) -> (Option<String>, String) {
    let mut title = None;
    let mut body = String::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        match val.get("type").and_then(|v| v.as_str()) {
            Some("meta") => {
                if let Some(t) = val.get("title").and_then(|v| v.as_str()) {
                    title = Some(t.to_string());
                }
            }
            Some("message") => {
                let role = val.get("role").and_then(|v| v.as_str()).unwrap_or("message");
                let heading = if role == "user" { "User" } else { "Assistant" };
                if let Some(content) = val.get("content").and_then(|v| v.as_str()) {
                    body.push_str(&format!("## {heading}\n\n{content}\n\n"));
                }
            }
            _ => {}
        }
    }
    (title, body)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}
