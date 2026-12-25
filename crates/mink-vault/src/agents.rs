use anyhow::{Context, Result};
use std::path::Path;

pub const DEFAULT_AGENTS_CONTENT: &str = "\
# AGENTS.md

Instructions, conventions, and preferences Mink should always follow.
Edit this file directly anytime.
";

pub fn read_agents(path: &Path) -> Result<String> {
    if !path.exists() {
        return Ok(String::new());
    }
    std::fs::read_to_string(path)
        .with_context(|| format!("failed to read AGENTS.md at {}", path.display()))
}

pub fn write_agents(path: &Path, content: &str) -> Result<()> {
    crate::atomic_write(path, content.as_bytes())
}
