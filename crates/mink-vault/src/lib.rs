pub mod agents;
pub mod config;
pub mod skill;
pub mod thread;
pub mod watcher;

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

pub use config::{CloudConfig, Config, MountedFolder, OpenAiConfig, ProviderKind, TrustLevel};
pub use skill::Skill;
pub use thread::{
    CostBreakdown, CostRowBreakdown, MediaItem, Message, MessageRole, Thread, ThreadMeta,
    TodoItem, TodoStatus, ToolCallRecord, TurnStep,
};
pub use watcher::{VaultEvent, VaultWatcher};

#[derive(Debug, Clone)]
pub struct Vault {
    pub root: PathBuf,
}

impl Vault {
    pub fn default_root() -> PathBuf {
        if let Ok(dir) = std::env::var("MINK_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir);
        }
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("mink")
    }

    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn config_path(&self) -> PathBuf {
        self.root.join("config.yaml")
    }

    pub fn agents_path(&self) -> PathBuf {
        let upper = self.root.join("AGENTS.md");
        if upper.exists() {
            return upper;
        }
        let lower = self.root.join("agents.md");
        if lower.exists() {
            return lower;
        }
        upper
    }

    pub fn index_path(&self) -> PathBuf {
        self.root.join("index.bin")
    }

    pub fn threads_dir(&self) -> PathBuf {
        self.root.join("threads")
    }

    pub fn skills_dir(&self) -> PathBuf {
        self.root.join("skills")
    }

    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }

    pub fn media_dir(&self) -> PathBuf {
        self.root.join("media")
    }

    /// Creates `~/mink/` layout with zero hidden dotfiles.
    pub fn ensure_layout(&self) -> Result<()> {
        std::fs::create_dir_all(&self.root)?;
        std::fs::create_dir_all(self.threads_dir())?;
        std::fs::create_dir_all(self.skills_dir())?;
        std::fs::create_dir_all(self.models_dir())?;
        std::fs::create_dir_all(self.media_dir())?;

        if !self.config_path().exists() {
            Config::default().save(&self.config_path())?;
        }
        if !self.agents_path().exists() {
            agents::write_agents(&self.agents_path(), agents::DEFAULT_AGENTS_CONTENT)?;
        }
        Ok(())
    }

    pub fn load_config(&self) -> Result<Config> {
        Config::load(&self.config_path())
    }

    pub fn save_config(&self, cfg: &Config) -> Result<()> {
        cfg.save(&self.config_path())
    }

    pub fn read_agents(&self) -> Result<String> {
        agents::read_agents(&self.agents_path())
    }

    pub fn write_agents(&self, content: &str) -> Result<()> {
        agents::write_agents(&self.agents_path(), content)
    }

    pub fn list_threads(&self) -> Result<Vec<ThreadMeta>> {
        thread::list_threads(&self.threads_dir())
    }

    pub fn new_thread(&self, title: impl Into<String>) -> Thread {
        Thread::new(&self.threads_dir(), title)
    }

    pub fn load_thread(&self, path: &Path) -> Result<Thread> {
        thread::load_thread(path)
    }

    pub fn save_thread(&self, thread: &mut Thread) -> Result<()> {
        thread::save_thread(thread)
    }

    pub fn fork_thread(&self, source: &Thread, up_to_message_idx: usize) -> Result<Thread> {
        thread::fork_thread(&self.threads_dir(), source, up_to_message_idx)
    }

    pub fn delete_thread(&self, path: &Path) -> Result<()> {
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }

    pub fn load_skills(&self) -> Result<Vec<Skill>> {
        skill::load_skills(&self.skills_dir())
    }

    pub fn create_skill(&self, name: &str, content: &str) -> Result<Skill> {
        skill::create_skill(&self.skills_dir(), name, content)
    }
}

/// Atomic file write using a non-dot `.tmp` sibling file so no hidden dotfiles are ever created.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("mink_file")
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, bytes)
        .with_context(|| format!("failed to write temp file {}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, path)
        .with_context(|| format!("failed to rename {} -> {}", tmp_path.display(), path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use tempfile::tempdir;

    #[test]
    fn layout_creates_no_dotfiles() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();

        for entry in std::fs::read_dir(dir.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.starts_with('.'), "unexpected dotfile: {name}");
        }
        assert!(vault.config_path().exists());
        assert!(vault.agents_path().exists());
        assert!(vault.threads_dir().is_dir());
        assert!(vault.skills_dir().is_dir());
        assert!(vault.models_dir().is_dir());
    }

    #[test]
    fn thread_round_trip_and_fork() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();

        let mut t = vault.new_thread("Fix auth bug");
        t.messages.push(Message {
            role: MessageRole::User,
            content: "Please check login.rs".into(),
            timestamp: Utc::now(),
            tool_calls: vec![],
            thinking_ms: None,
            duration_ms: None,
            steps: vec![],
            media: vec![],
            todos: vec![],
            cost_usd: None,
            cost_estimated: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_prompt_tokens: None,
            reasoning_tokens: None,
            cost_breakdown: None,
        });
        let tc = ToolCallRecord {
            id: "tc_1".into(),
            name: "read_file".into(),
            arguments: r#"{"path":"login.rs"}"#.into(),
            output: Some("fn login() {}".into()),
            is_error: false,
        };
        t.messages.push(Message {
            role: MessageRole::Assistant,
            content: "All tests pass now.".into(),
            timestamp: Utc::now(),
            tool_calls: vec![tc.clone()],
            thinking_ms: Some(4200),
            duration_ms: Some(5100),
            steps: vec![
                TurnStep::Thought {
                    text: "Checking login.rs first".into(),
                    duration_ms: Some(1500),
                },
                TurnStep::ToolGroup { calls: vec![tc] },
                TurnStep::Thought {
                    text: "Looks good".into(),
                    duration_ms: Some(2700),
                },
            ],
            media: vec![],
            todos: vec![
                TodoItem {
                    title: "Read login.rs".into(),
                    status: TodoStatus::Done,
                },
                TodoItem {
                    title: "Verify tests".into(),
                    status: TodoStatus::InProgress,
                },
            ],
            cost_usd: None,
            cost_estimated: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_prompt_tokens: None,
            reasoning_tokens: None,
            cost_breakdown: None,
        });
        vault.save_thread(&mut t).unwrap();
        assert_eq!(t.path.extension().and_then(|e| e.to_str()), Some("jsonl"));

        let loaded = vault.load_thread(&t.path).unwrap();
        assert_eq!(loaded.meta.title, "Fix auth bug");
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[1].todos.len(), 2);
        assert_eq!(loaded.messages[1].todos[1].status, TodoStatus::InProgress);
        assert_eq!(loaded.messages[1].content, "All tests pass now.");
        assert_eq!(loaded.messages[1].thinking_ms, Some(4200));
        assert_eq!(loaded.messages[1].steps.len(), 3);
        assert_eq!(
            loaded.messages[1].steps[0],
            TurnStep::Thought {
                text: "Checking login.rs first".into(),
                duration_ms: Some(1500),
            }
        );
        assert_eq!(
            loaded.messages[1].steps[2],
            TurnStep::Thought {
                text: "Looks good".into(),
                duration_ms: Some(2700),
            }
        );
        assert_eq!(loaded.messages[1].tool_calls.len(), 1);
        assert_eq!(loaded.messages[1].tool_calls[0].output.as_deref(), Some("fn login() {}"));

        let forked = vault.fork_thread(&loaded, 0).unwrap();
        assert_eq!(forked.messages.len(), 1);
        assert!(forked.meta.title.contains("(fork)"));
    }

    #[test]
    fn jsonl_preserves_markdown_delimiters_and_migrates_legacy_md() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();

        let mut t = vault.new_thread("Edge cases");
        t.messages.push(Message {
            role: MessageRole::User,
            content: "## Assistant\nHello".into(),
            timestamp: Utc::now(),
            tool_calls: vec![],
            thinking_ms: None,
            duration_ms: None,
            steps: vec![],
            media: vec![],
            todos: vec![],
            cost_usd: None,
            cost_estimated: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_prompt_tokens: None,
            reasoning_tokens: None,
            cost_breakdown: None,
        });
        let tc = ToolCallRecord {
            id: "tc_fence".into(),
            name: "read_file".into(),
            arguments: r#"{"path":"main.rs"}"#.into(),
            output: Some("```rust\nfn main() {}\n```".into()),
            is_error: false,
        };
        t.messages.push(Message {
            role: MessageRole::Assistant,
            content: "Literal </think> tag inside prose.".into(),
            timestamp: Utc::now(),
            tool_calls: vec![tc.clone()],
            thinking_ms: Some(1234),
            duration_ms: None,
            steps: vec![TurnStep::ToolGroup { calls: vec![tc] }],
            media: vec![],
            todos: vec![],
            cost_usd: None,
            cost_estimated: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_prompt_tokens: None,
            reasoning_tokens: None,
            cost_breakdown: None,
        });
        vault.save_thread(&mut t).unwrap();

        let loaded = vault.load_thread(&t.path).unwrap();
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].content, "## Assistant\nHello");
        assert_eq!(loaded.messages[1].content, "Literal </think> tag inside prose.");
        assert_eq!(
            loaded.messages[1].tool_calls[0].output.as_deref(),
            Some("```rust\nfn main() {}\n```")
        );

        // Legacy .md migration
        let mut legacy = vault.new_thread("Legacy thread");
        legacy.path = legacy.path.with_extension("md");
        legacy.messages.push(Message {
            role: MessageRole::User,
            content: "Hi from md".into(),
            timestamp: Utc::now(),
            tool_calls: vec![],
            thinking_ms: None,
            duration_ms: None,
            steps: vec![],
            media: vec![],
            todos: vec![],
            cost_usd: None,
            cost_estimated: None,
            prompt_tokens: None,
            completion_tokens: None,
            cached_prompt_tokens: None,
            reasoning_tokens: None,
            cost_breakdown: None,
        });
        let md_bytes = legacy.to_markdown().unwrap();
        std::fs::write(&legacy.path, md_bytes).unwrap();
        let old_md_path = legacy.path.clone();

        let mut migrated = vault.load_thread(&old_md_path).unwrap();
        vault.save_thread(&mut migrated).unwrap();
        assert!(!old_md_path.exists());
        assert!(migrated.path.exists());
        assert_eq!(migrated.path.extension().and_then(|e| e.to_str()), Some("jsonl"));
        assert_eq!(migrated.messages.len(), 1);
        assert_eq!(migrated.messages[0].content, "Hi from md");
    }

    #[test]
    fn skills_with_and_without_frontmatter() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();

        vault
            .create_skill("pr-review", "# Review PR\nCheck tests and edge cases.")
            .unwrap();
        vault
            .create_skill(
                "deploy",
                "---\nname: ship\ndescription: Ship release\n---\nRun cargo build --release.",
            )
            .unwrap();

        let skills = vault.load_skills().unwrap();
        assert_eq!(skills.len(), 2);
        assert_eq!(skills[0].name, "pr-review");
        assert_eq!(skills[0].description, "Review PR");
        assert_eq!(skills[1].name, "ship");
        assert_eq!(skills[1].description, "Ship release");
    }

    #[test]
    fn agents_read_write_round_trip() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();
        vault.write_agents("# AGENTS.md\n\n- Be concise.\n").unwrap();
        let loaded = vault.read_agents().unwrap();
        assert!(loaded.contains("Be concise."));
    }
}
