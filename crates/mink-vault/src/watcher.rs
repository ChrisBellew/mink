use anyhow::Result;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VaultEvent {
    AgentsChanged,
    ConfigChanged,
    ThreadChanged(PathBuf),
    SkillChanged(PathBuf),
    Removed(PathBuf),
}

pub struct VaultWatcher {
    _watcher: RecommendedWatcher,
    rx: Receiver<VaultEvent>,
}

impl VaultWatcher {
    pub fn start(vault_root: &Path) -> Result<Self> {
        let root = vault_root.to_path_buf();
        let (tx, rx) = mpsc::channel();

        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            let Ok(event) = res else { return };
            let is_remove = matches!(event.kind, EventKind::Remove(_));
            for path in event.paths {
                let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if file_name.ends_with(".tmp") || file_name == "index.bin" {
                    continue;
                }
                if is_remove {
                    let _ = tx.send(VaultEvent::Removed(path));
                    continue;
                }
                if path.parent() == Some(&root) && file_name.eq_ignore_ascii_case("agents.md") {
                    let _ = tx.send(VaultEvent::AgentsChanged);
                } else if path == root.join("config.yaml") {
                    let _ = tx.send(VaultEvent::ConfigChanged);
                } else if path.parent() == Some(&root.join("threads"))
                    && path.extension().and_then(|e| e.to_str()) == Some("md")
                {
                    let _ = tx.send(VaultEvent::ThreadChanged(path));
                } else if path.parent() == Some(&root.join("skills"))
                    && path.extension().and_then(|e| e.to_str()) == Some("md")
                {
                    let _ = tx.send(VaultEvent::SkillChanged(path));
                }
            }
        })?;

        watcher.watch(vault_root, RecursiveMode::Recursive)?;
        Ok(Self {
            _watcher: watcher,
            rx,
        })
    }

    /// Drains pending events with a small coalesce window.
    pub fn drain_debounced(&self, window: Duration) -> Vec<VaultEvent> {
        let mut events = Vec::new();
        let deadline = Instant::now() + window;
        while let Ok(ev) = self.rx.try_recv() {
            if !events.contains(&ev) {
                events.push(ev);
            }
            if Instant::now() >= deadline {
                break;
            }
        }
        events
    }
}
