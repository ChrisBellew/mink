pub mod bm25;
pub mod chunker;
pub mod codec;
pub mod hybrid;
pub mod tokenizer;
pub mod vector;

pub use chunker::{Chunk, DocKind};
pub use hybrid::{Embedder, HybridIndex, SearchHit};

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;
    use tempfile::tempdir;

    struct DummyEmbedder;
    impl Embedder for DummyEmbedder {
        fn model_id(&self) -> &str {
            "dummy-4"
        }
        fn dim(&self) -> usize {
            4
        }
        fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| {
                    let has_rust = if t.to_lowercase().contains("rust") { 1.0 } else { 0.0 };
                    let has_git = if t.to_lowercase().contains("git") { 1.0 } else { 0.0 };
                    vec![has_rust, has_git, 0.1, 0.1]
                })
                .collect())
        }
    }

    #[test]
    fn hybrid_search_and_codec_round_trip() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("threads")).unwrap();
        std::fs::create_dir_all(dir.path().join("skills")).unwrap();
        std::fs::write(
            dir.path().join("AGENTS.md"),
            "# AGENTS.md\n- Prefers Rust and GPUI on Apple Silicon.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("threads/2026-12-20-git.md"),
            "# Git Worktrees\nUse git worktree add for isolated branches.\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("threads/2026-12-25-jsonl.jsonl"),
            "{\"type\":\"meta\",\"id\":\"t-jsonl\",\"title\":\"Rust Seatbelt\"}\n{\"type\":\"message\",\"role\":\"user\",\"content\":\"How does Seatbelt sandboxing work?\"}\n",
        )
        .unwrap();

        let emb = DummyEmbedder;
        let mut idx = HybridIndex::default();
        let changed = idx.sync_vault(dir.path(), Some(&emb)).unwrap();
        assert!(changed);
        assert_eq!(idx.chunks.len(), 3);

        let qvec = emb.embed(&["rust gpui".into()]).unwrap().pop().unwrap();
        let hits = idx.search("rust", Some(&qvec), 5);
        assert!(hits.iter().any(|h| h.chunk.rel_path == "AGENTS.md"));

        let jsonl_hits = idx.search("Seatbelt sandboxing", None, 5);
        assert!(!jsonl_hits.is_empty());
        assert_eq!(jsonl_hits[0].chunk.title, "Rust Seatbelt");

        let index_path = dir.path().join("index.bin");
        codec::save(&index_path, &idx).unwrap();
        let loaded = codec::load_or_new(&index_path);
        assert_eq!(loaded.chunks.len(), 3);
        assert_eq!(loaded.embed_model_id, "dummy-4");

        // Corrupt file recovery
        std::fs::write(&index_path, b"BADDATA").unwrap();
        let recovered = codec::load_or_new(&index_path);
        assert_eq!(recovered.chunks.len(), 0);
    }
}
