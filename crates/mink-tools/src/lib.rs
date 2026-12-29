pub mod html_artifact;
pub mod image_gen;
pub mod policy;
pub mod shell;
pub mod web;

use anyhow::{Context, Result};
use ignore::WalkBuilder;
use mink_index::HybridIndex;
use mink_llm::ToolDefinition;
use mink_vault::Vault;
use regex::Regex;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

pub use policy::{
    ApprovalDecision, PolicyContext, PolicyDecision, evaluate_policy, evaluate_trust_policy,
};

#[derive(Clone)]
pub struct ToolContext {
    pub vault: Vault,
    pub index: Arc<RwLock<HybridIndex>>,
    pub workspace_root: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct ToolOutcome {
    pub output: String,
    pub is_error: bool,
}

impl ToolOutcome {
    fn ok(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: false,
        }
    }

    fn err(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: true,
        }
    }
}

pub fn tool_definitions() -> Vec<ToolDefinition> {
    vec![
        def("read_file", "Read a file's contents (optionally line-bounded). Relative paths resolve against the active folder.", json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"}
            },
            "required": ["path"]
        })),
        def("write_file", "Create or overwrite a file.", json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["path", "content"]
        })),
        def("edit_file", "Replace exact text in a file.", json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"}
            },
            "required": ["path", "old_text", "new_text"]
        })),
        def("list_dir", "List files and directories.", json!({
            "type": "object",
            "properties": { "path": {"type": "string"} },
            "required": ["path"]
        })),
        def("search_files", "Search text files using regex. Pass a specific `path` directory when possible.", json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"}
            },
            "required": ["pattern"]
        })),
        def("run_shell", "Run a shell command (defaults to the active folder when set, otherwise $HOME, unless cwd is given).", json!({
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "cwd": {"type": "string"},
                "timeout_secs": {"type": "integer"}
            },
            "required": ["command"]
        })),
        def("vault_search", "Search past threads, AGENTS.md, and skills using hybrid search.", json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"}
            },
            "required": ["query"]
        })),
        def("vault_read", "Read a file inside ~/mink/.", json!({
            "type": "object",
            "properties": { "rel_path": {"type": "string"} },
            "required": ["rel_path"]
        })),
        def("skill_create", "Save a reusable skill markdown file in ~/mink/skills/.", json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["name", "content"]
        })),
        def("web_search", "Search the web (DuckDuckGo).", json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"}
            },
            "required": ["query"]
        })),
        def("web_fetch", "Fetch a URL as clean Markdown.", json!({
            "type": "object",
            "properties": { "url": {"type": "string"} },
            "required": ["url"]
        })),
        def("generate_image", "Generate an image from a text prompt (and optional reference_image path) and save it to the media gallery.", json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Detailed visual description of the image to generate."},
                "aspect_ratio": {"type": "string", "description": "Optional aspect ratio such as 1:1, 16:9, 9:16, 4:3, 3:4."},
                "reference_image": {"type": "string", "description": "Optional path to a reference image (e.g. media/<id>.png) to edit or use as inspiration."}
            },
            "required": ["prompt"]
        })),
        def("render_html", "Render a self-contained HTML artifact (interactive UI mockup, diagram, or visualization) viewable as a preview tile and in the lightbox.", json!({
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short title shown on the tile and lightbox bar."},
                "html": {"type": "string", "description": "Complete self-contained HTML document (inline CSS and JS only; no external network requests)."},
                "width": {"type": "integer", "description": "Optional preferred viewport width in pixels (240-2400)."},
                "height": {"type": "integer", "description": "Optional preferred viewport height in pixels (160-1800)."}
            },
            "required": ["title", "html"]
        })),
        def("update_todos", "Update the live progress checklist shown to the user for multi-step tasks (3+ steps). Always send the full ordered list of steps.", json!({
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "maxItems": 12,
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]}
                        },
                        "required": ["title", "status"]
                    }
                },
                "focus": {"type": "string", "description": "Concise present-participle subtitle for the active step, e.g. 'Editing crates/mink-app/src/main.rs'."}
            },
            "required": ["steps"]
        })),
    ]
}

fn def(name: &str, description: &str, parameters: Value) -> ToolDefinition {
    ToolDefinition {
        name: name.to_string(),
        description: description.to_string(),
        parameters,
    }
}

pub async fn execute_tool(name: &str, args: &Value, ctx: &ToolContext) -> ToolOutcome {
    let secs = if name == "run_shell" {
        args["timeout_secs"].as_u64().unwrap_or(60).clamp(5, 120) + 5
    } else if name == "generate_image" {
        90
    } else {
        20
    };
    let mut outcome = match tokio::time::timeout(
        std::time::Duration::from_secs(secs),
        execute_inner(name, args, ctx),
    )
    .await
    {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => ToolOutcome::err(format!("Error in {name}: {e}")),
        Err(_) => ToolOutcome::err(format!("Error in {name}: timed out after {secs}s")),
    };
    if outcome.output.len() > 32_000 {
        let mut cut: String = outcome.output.chars().take(32_000).collect();
        cut.push_str("\n...[output truncated]");
        outcome.output = cut;
    }
    outcome
}

async fn execute_inner(name: &str, args: &Value, ctx: &ToolContext) -> Result<ToolOutcome> {
    match name {
        "update_todos" => {
            let Some(arr) = args["steps"].as_array() else {
                return Ok(ToolOutcome::err("update_todos requires a `steps` array"));
            };
            let mut parsed = Vec::new();
            for item in arr.iter().take(12) {
                let title = item["title"].as_str().unwrap_or("").trim();
                if title.is_empty() {
                    continue;
                }
                let status = match item["status"].as_str().unwrap_or("pending") {
                    "in_progress" => "in_progress",
                    "done" => "done",
                    "skipped" => "skipped",
                    "failed" => "failed",
                    _ => "pending",
                };
                parsed.push(json!({ "title": title, "status": status }));
            }
            let focus = args["focus"]
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            Ok(ToolOutcome::ok(serde_json::to_string(&json!({
                "ok": true,
                "steps": parsed,
                "focus": focus,
            }))?))
        }
        "generate_image" => image_gen::generate_image(args, &ctx.vault).await,
        "render_html" => html_artifact::render_html(args, &ctx.vault).await,
        "read_file" => {
            let p = resolve_path_with_base(
                args["path"].as_str().unwrap_or(""),
                ctx.workspace_root.as_deref(),
            );
            let start = args["start_line"].as_u64().unwrap_or(1).max(1) as usize;
            let end = args["end_line"].as_u64().map(|v| v as usize);
            tokio::task::spawn_blocking(move || -> Result<ToolOutcome> {
                let meta = std::fs::metadata(&p)
                    .with_context(|| format!("failed to stat {}", p.display()))?;
                if meta.len() > 2 * 1024 * 1024 && end.is_none() {
                    return Ok(ToolOutcome::err(format!(
                        "File {} is {} bytes (>2 MiB); pass start_line and end_line",
                        p.display(),
                        meta.len()
                    )));
                }
                let bytes = std::fs::read(&p)
                    .with_context(|| format!("failed to read {}", p.display()))?;
                let probe = &bytes[..bytes.len().min(8192)];
                if probe.contains(&0) {
                    return Ok(ToolOutcome::err(format!(
                        "File {} appears to be binary",
                        p.display()
                    )));
                }
                let content = String::from_utf8_lossy(&bytes);
                let lines: Vec<&str> = content.lines().collect();
                let s_idx = start.saturating_sub(1).min(lines.len());
                let e_idx = end.unwrap_or(lines.len()).min(lines.len());
                Ok(ToolOutcome::ok(lines[s_idx..e_idx].join("\n")))
            })
            .await?
        }
        "write_file" => {
            let p = resolve_path_with_base(
                args["path"].as_str().unwrap_or(""),
                ctx.workspace_root.as_deref(),
            );
            let content = args["content"].as_str().unwrap_or("").to_string();
            tokio::task::spawn_blocking(move || -> Result<ToolOutcome> {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let len = content.len();
                std::fs::write(&p, content)?;
                Ok(ToolOutcome::ok(format!("Wrote {len} bytes to {}", p.display())))
            })
            .await?
        }
        "edit_file" => {
            let p = resolve_path_with_base(
                args["path"].as_str().unwrap_or(""),
                ctx.workspace_root.as_deref(),
            );
            let old_text = args["old_text"].as_str().unwrap_or("").to_string();
            let new_text = args["new_text"].as_str().unwrap_or("").to_string();
            tokio::task::spawn_blocking(move || -> Result<ToolOutcome> {
                let raw = std::fs::read_to_string(&p)?;
                if !raw.contains(&old_text) {
                    return Ok(ToolOutcome::err(format_edit_not_found(&p, &raw, &old_text)));
                }
                let updated = raw.replacen(&old_text, &new_text, 1);
                std::fs::write(&p, updated)?;
                Ok(ToolOutcome::ok(format!("Updated {}", p.display())))
            })
            .await?
        }
        "list_dir" => {
            let raw_p = args["path"].as_str().unwrap_or("");
            let p = if raw_p.trim().is_empty() {
                ctx.workspace_root.clone().unwrap_or_else(home_dir)
            } else {
                resolve_path_with_base(raw_p, ctx.workspace_root.as_deref())
            };
            tokio::task::spawn_blocking(move || -> Result<ToolOutcome> {
                let mut entries = Vec::new();
                for entry in std::fs::read_dir(&p)? {
                    let entry = entry?;
                    let name = entry.file_name().to_string_lossy().to_string();
                    let suffix = if entry.file_type()?.is_dir() { "/" } else { "" };
                    entries.push(format!("{name}{suffix}"));
                }
                entries.sort();
                let total = entries.len();
                if total > 300 {
                    entries.truncate(300);
                    entries.push(format!("... and {} more entries", total - 300));
                }
                Ok(ToolOutcome::ok(entries.join("\n")))
            })
            .await?
        }
        "search_files" => {
            let pattern = args["pattern"].as_str().unwrap_or("").to_string();
            let root = match args["path"].as_str() {
                Some(p) if !p.trim().is_empty() => {
                    resolve_path_with_base(p, ctx.workspace_root.as_deref())
                }
                _ => ctx.workspace_root.clone().unwrap_or_else(home_dir),
            };
            let re = Regex::new(&pattern)?;
            let is_home_root = root == home_dir();
            let max_depth = if is_home_root { 4 } else { 12 };
            tokio::task::spawn_blocking(move || -> Result<ToolOutcome> {
                let started = std::time::Instant::now();
                let mut hits = Vec::new();
                let mut scanned = 0usize;
                let mut capped = false;
                let walker = WalkBuilder::new(&root)
                    .max_depth(Some(max_depth))
                    .max_filesize(Some(512 * 1024))
                    .filter_entry(move |e| {
                        if e.depth() == 0 {
                            return true;
                        }
                        if e.file_type().is_some_and(|ft| ft.is_dir()) {
                            let name = e.file_name().to_string_lossy();
                            return !should_skip_search_dir(&name, is_home_root, e.depth());
                        }
                        true
                    })
                    .build();

                for entry in walker.flatten() {
                    if scanned >= 5_000 || started.elapsed() >= std::time::Duration::from_secs(8) {
                        capped = true;
                        break;
                    }
                    if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                        continue;
                    }
                    scanned += 1;
                    let Ok(bytes) = std::fs::read(entry.path()) else {
                        continue;
                    };
                    if bytes[..bytes.len().min(512)].contains(&0) {
                        continue;
                    }
                    let Ok(text) = std::str::from_utf8(&bytes) else {
                        continue;
                    };
                    for (i, line) in text.lines().enumerate() {
                        if re.is_match(line) {
                            hits.push(format!("{}:{}: {}", entry.path().display(), i + 1, line.trim()));
                            if hits.len() >= 80 {
                                capped = true;
                                break;
                            }
                        }
                    }
                    if hits.len() >= 80 {
                        break;
                    }
                }
                let mut out = if hits.is_empty() {
                    "No matches.".to_string()
                } else {
                    hits.join("\n")
                };
                if capped {
                    out.push_str("\n...[search capped; pass a narrower path to search deeper]");
                }
                Ok(ToolOutcome::ok(out))
            })
            .await?
        }
        "run_shell" => {
            let cmd = args["command"].as_str().unwrap_or("");
            let timeout = args["timeout_secs"].as_u64().unwrap_or(60);
            let cwd = match args["cwd"].as_str() {
                Some(p) if !p.trim().is_empty() => {
                    resolve_path_with_base(p.trim(), ctx.workspace_root.as_deref())
                }
                _ => ctx.workspace_root.clone().unwrap_or_else(home_dir),
            };
            let (ok, out) = shell::run_shell(cmd, &cwd, timeout).await?;
            if ok {
                Ok(ToolOutcome::ok(out))
            } else {
                Ok(ToolOutcome::err(out))
            }
        }
        "vault_search" => {
            let query = args["query"].as_str().unwrap_or("");
            let limit = args["limit"].as_u64().unwrap_or(6) as usize;
            let idx = ctx.index.read().unwrap();
            let hits = idx.search(query, None, limit);
            if hits.is_empty() {
                return Ok(ToolOutcome::ok("No matching vault entries."));
            }
            let formatted: Vec<String> = hits
                .into_iter()
                .map(|h| {
                    format!(
                        "[{}] {} ({})\n{}",
                        h.chunk.rel_path, h.chunk.title, h.chunk.heading, h.chunk.text
                    )
                })
                .collect();
            Ok(ToolOutcome::ok(formatted.join("\n\n---\n\n")))
        }
        "vault_read" => {
            let rel = args["rel_path"].as_str().unwrap_or("");
            let target = ctx.vault.root.join(rel);
            let content = std::fs::read_to_string(&target)?;
            Ok(ToolOutcome::ok(content))
        }
        "skill_create" => {
            let skill_name = args["name"].as_str().unwrap_or("custom");
            let content = args["content"].as_str().unwrap_or("");
            let skill = ctx.vault.create_skill(skill_name, content)?;
            Ok(ToolOutcome::ok(format!(
                "Created skill /{} at {}",
                skill.name,
                skill.path.display()
            )))
        }
        "web_search" => {
            let query = args["query"].as_str().unwrap_or("");
            let limit = args["limit"].as_u64().unwrap_or(5) as usize;
            Ok(ToolOutcome::ok(web::web_search(query, limit).await?))
        }
        "web_fetch" => {
            let url = args["url"].as_str().unwrap_or("");
            Ok(ToolOutcome::ok(web::web_fetch(url).await?))
        }
        _ => Ok(ToolOutcome::err(format!("Unknown tool: {name}"))),
    }
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

fn should_skip_search_dir(name: &str, is_home_root: bool, depth: usize) -> bool {
    if is_home_root && depth == 1 && matches!(name, "Documents" | "Downloads" | "Desktop") {
        return true;
    }
    matches!(
        name,
        "Library"
            | "Applications"
            | "Movies"
            | "Music"
            | "Pictures"
            | ".Trash"
            | "node_modules"
            | "target"
            | ".git"
            | ".venv"
            | "venv"
            | "__pycache__"
            | "dist"
            | "build"
            | "models"
            | ".cache"
            | "Caches"
            | "Pods"
            | ".cargo"
            | ".rustup"
    )
}

pub fn resolve_path(raw: &str) -> PathBuf {
    resolve_path_with_base(raw, None)
}

pub fn resolve_path_with_base(raw: &str, base: Option<&Path>) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        return home_dir();
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        return home_dir().join(rest);
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(base_dir) = base {
        base_dir.join(p)
    } else {
        home_dir().join(p)
    }
}

fn truncate_preview(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("...");
    }
    out
}

fn format_edit_not_found(path: &Path, raw: &str, old_text: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    let total_lines = lines.len();
    if old_text.is_empty() {
        return format!(
            "old_text was empty for {} ({total_lines} lines). Provide the exact snippet to replace.",
            path.display()
        );
    }

    // Also catch line-ending mismatches right away.
    let norm_raw = raw.replace("\r\n", "\n");
    let norm_old = old_text.replace("\r\n", "\n");
    if norm_raw.contains(&norm_old) {
        return format!(
            "old_text not found in {} ({total_lines} lines): line endings differ (CRLF vs LF). Re-read the file or match the file's exact line endings.",
            path.display()
        );
    }

    // Find the best matching line window using the first non-empty line of old_text
    // (token overlap + substring check) so the model can recover in one step instead
    // of blindly retrying the exact same edit.
    let anchor = old_text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let anchor_tokens: std::collections::HashSet<&str> = anchor
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| t.len() >= 2)
        .collect();

    let mut best: Option<(usize, usize)> = None; // (line_idx, score)
    if !anchor.is_empty() {
        for (idx, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let score = if trimmed == anchor {
                10_000
            } else if trimmed.contains(anchor) || anchor.contains(trimmed) {
                500 + trimmed.len().min(anchor.len())
            } else if !anchor_tokens.is_empty() {
                let overlap = anchor_tokens
                    .iter()
                    .filter(|tok| trimmed.contains(**tok))
                    .count();
                if overlap > 0 { overlap * 10 } else { 0 }
            } else {
                0
            };
            if score > 0 && best.is_none_or(|(_, b)| score > b) {
                best = Some((idx, score));
            }
        }
    }

    if let Some((best_idx, _)) = best {
        let start = best_idx.saturating_sub(1);
        let end = (best_idx + 4).min(total_lines);
        let mut snippet = String::new();
        for i in start..end {
            snippet.push_str(&format!("{}: {}\n", i + 1, truncate_preview(lines[i], 140)));
        }
        format!(
            "old_text not found in {} ({total_lines} lines). Closest match near line {}:\n{}Re-read that range if needed and copy exact text including indentation.",
            path.display(),
            best_idx + 1,
            snippet
        )
    } else {
        format!(
            "old_text not found in {} ({total_lines} lines). Call read_file to inspect the current contents and copy the exact text including whitespace/indentation.",
            path.display()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn policy_checks() {
        let skills = Path::new("/tmp/mink/skills");

        assert_eq!(
            evaluate_policy("read_file", &json!({"path": "/etc/hosts"}), skills, false),
            ApprovalDecision::Auto
        );
        assert_eq!(
            evaluate_policy("write_file", &json!({"path": "/tmp/mink/skills/my-skill/SKILL.md"}), skills, false),
            ApprovalDecision::Auto
        );
        assert!(matches!(
            evaluate_policy("write_file", &json!({"path": "/etc/passwd"}), skills, false),
            ApprovalDecision::Ask(_)
        ));
        assert!(matches!(
            evaluate_policy("run_shell", &json!({"command": "ls -la"}), skills, false),
            ApprovalDecision::Ask(_)
        ));
        assert_eq!(
            evaluate_policy("run_shell", &json!({"command": "ls -la"}), skills, true),
            ApprovalDecision::Auto
        );
        assert_eq!(resolve_path("~/foo/bar"), home_dir().join("foo/bar"));
    }

    #[test]
    fn trust_policy_levels() {
        use mink_vault::TrustLevel;
        let skills = Path::new("/tmp/mink/skills");
        let ws = PathBuf::from("/tmp/my-repo");

        let ro_ctx = PolicyContext {
            trust_level: TrustLevel::ReadOnly,
            skills_dir: skills.to_path_buf(),
            workspace_root: Some(ws.clone()),
        };
        assert_eq!(
            evaluate_trust_policy("read_file", &json!({"path": "/tmp/my-repo/a.rs"}), &ro_ctx),
            PolicyDecision::Allow
        );
        assert!(matches!(
            evaluate_trust_policy("write_file", &json!({"path": "/tmp/my-repo/a.rs"}), &ro_ctx),
            PolicyDecision::Deny(_)
        ));

        let approve_ctx = PolicyContext {
            trust_level: TrustLevel::ApproveForMe,
            skills_dir: skills.to_path_buf(),
            workspace_root: Some(ws),
        };
        assert_eq!(
            evaluate_trust_policy("write_file", &json!({"path": "/tmp/my-repo/a.rs"}), &approve_ctx),
            PolicyDecision::Allow
        );
        assert_eq!(
            evaluate_trust_policy("web_search", &json!({"query": "rust"}), &approve_ctx),
            PolicyDecision::Allow
        );
        assert!(matches!(
            evaluate_trust_policy("write_file", &json!({"path": "/tmp/other/a.rs"}), &approve_ctx),
            PolicyDecision::Ask(_)
        ));
        assert!(matches!(
            evaluate_trust_policy("read_file", &json!({"path": "~/.ssh/id_rsa"}), &approve_ctx),
            PolicyDecision::Ask(_)
        ));
        assert!(matches!(
            evaluate_trust_policy("run_shell", &json!({"command": "ls"}), &approve_ctx),
            PolicyDecision::Ask(_)
        ));

        let full_ctx = PolicyContext {
            trust_level: TrustLevel::FullAccess,
            skills_dir: skills.to_path_buf(),
            workspace_root: Some(PathBuf::from("/tmp/my-repo")),
        };
        assert_eq!(
            evaluate_trust_policy("run_shell", &json!({"command": "rm -rf /tmp/test"}), &full_ctx),
            PolicyDecision::Allow
        );
        assert_eq!(
            evaluate_trust_policy("run_shell", &json!({"command": "sudo ls"}), &full_ctx),
            PolicyDecision::Allow
        );
        assert_eq!(
            evaluate_trust_policy("read_file", &json!({"path": "~/.ssh/id_rsa"}), &full_ctx),
            PolicyDecision::Allow
        );
    }

    #[test]
    fn html_stripping() {
        let md = web::html_to_markdown("<html><body><main><h1>Title</h1><p>Hello world</p></main></body></html>", 500);
        assert!(md.contains("Title"));
        assert!(md.contains("Hello world"));
    }

    #[tokio::test]
    async fn search_and_read_skip_binary_and_ignored_dirs() {
        let dir = tempdir().unwrap();
        let vault = Vault::new(dir.path());
        vault.ensure_layout().unwrap();

        let src = dir.path().join("src");
        let nm = dir.path().join("node_modules");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&nm).unwrap();
        std::fs::write(src.join("app.py"), "def hello(): pass\n").unwrap();
        std::fs::write(src.join("blob.bin"), b"\x00\x01\x02def hello").unwrap();
        std::fs::write(nm.join("ignored.py"), "def hello(): pass\n").unwrap();

        let ctx = ToolContext {
            vault,
            index: Arc::new(RwLock::new(HybridIndex::default())),
            workspace_root: None,
        };
        let search_out = execute_tool(
            "search_files",
            &json!({"pattern": "hello", "path": dir.path().to_string_lossy()}),
            &ctx,
        )
        .await;
        assert!(!search_out.is_error);
        assert!(search_out.output.contains("app.py"));
        assert!(!search_out.output.contains("blob.bin"));
        assert!(!search_out.output.contains("ignored.py"));

        let bin_out = execute_tool(
            "read_file",
            &json!({"path": src.join("blob.bin").to_string_lossy()}),
            &ctx,
        )
        .await;
        assert!(bin_out.is_error);
        assert!(bin_out.output.contains("binary"));
    }

    #[test]
    fn search_skips_protected_dirs_only_at_home_root() {
        assert!(should_skip_search_dir("Documents", true, 1));
        assert!(should_skip_search_dir("Downloads", true, 1));
        assert!(should_skip_search_dir("Desktop", true, 1));

        assert!(!should_skip_search_dir("Documents", true, 2));
        assert!(!should_skip_search_dir("Documents", false, 1));
        assert!(!should_skip_search_dir("Downloads", false, 1));
        assert!(should_skip_search_dir("Library", false, 1));
    }

    #[tokio::test]
    async fn relative_paths_resolve_against_workspace_root() {
        let dir = tempdir().unwrap();
        let ws = dir.path().join("project");
        std::fs::create_dir_all(ws.join("src")).unwrap();
        let vault = Vault::new(&dir.path().join("vault"));
        vault.ensure_layout().unwrap();

        let ctx = ToolContext {
            vault,
            index: Arc::new(RwLock::new(HybridIndex::default())),
            workspace_root: Some(ws.clone()),
        };

        let w = execute_tool(
            "write_file",
            &json!({"path": "src/main.rs", "content": "fn main() {}\n"}),
            &ctx,
        )
        .await;
        assert!(!w.is_error, "{}", w.output);
        assert!(ws.join("src/main.rs").exists());

        let r = execute_tool("read_file", &json!({"path": "src/main.rs"}), &ctx).await;
        assert!(!r.is_error, "{}", r.output);
        assert_eq!(r.output, "fn main() {}");

        let e = execute_tool(
            "edit_file",
            &json!({"path": "src/main.rs", "old_text": "{}", "new_text": "{ println!(\"hi\"); }"}),
            &ctx,
        )
        .await;
        assert!(!e.is_error, "{}", e.output);

        let l = execute_tool("list_dir", &json!({"path": "src"}), &ctx).await;
        assert!(!l.is_error, "{}", l.output);
        assert!(l.output.contains("main.rs"));

        let s = execute_tool("search_files", &json!({"pattern": "println"}), &ctx).await;
        assert!(!s.is_error, "{}", s.output);
        assert!(s.output.contains("main.rs"));

        let sh = execute_tool("run_shell", &json!({"command": "pwd"}), &ctx).await;
        assert!(!sh.is_error, "{}", sh.output);
        let sh_canon = std::fs::canonicalize(sh.output.trim()).unwrap();
        let ws_canon = std::fs::canonicalize(&ws).unwrap();
        assert_eq!(sh_canon, ws_canon);
    }

    #[test]
    fn policy_resolves_relative_paths_against_workspace_root() {
        use mink_vault::TrustLevel;
        let ws = PathBuf::from("/tmp/my-repo");
        let approve_ctx = PolicyContext {
            trust_level: TrustLevel::ApproveForMe,
            skills_dir: PathBuf::from("/tmp/mink/skills"),
            workspace_root: Some(ws),
        };
        assert_eq!(
            evaluate_trust_policy("write_file", &json!({"path": "src/lib.rs"}), &approve_ctx),
            PolicyDecision::Allow
        );
        assert!(matches!(
            evaluate_trust_policy("write_file", &json!({"path": "../other/a.rs"}), &approve_ctx),
            PolicyDecision::Ask(_)
        ));
    }

    #[tokio::test]
    async fn edit_file_not_found_includes_closest_match_hint_and_crlf_hint() {
        let dir = tempdir().unwrap();
        let ws = dir.path().join("project");
        std::fs::create_dir_all(&ws).unwrap();
        let file = ws.join("sample.rs");
        std::fs::write(&file, "fn alpha() {\n    let count = 1;\n    println!(\"{count}\");\n}\n")
            .unwrap();
        let vault = Vault::new(&dir.path().join("vault"));
        vault.ensure_layout().unwrap();
        let ctx = ToolContext {
            vault,
            index: Arc::new(RwLock::new(HybridIndex::default())),
            workspace_root: Some(ws.clone()),
        };

        let res = execute_tool(
            "edit_file",
            &json!({
                "path": "sample.rs",
                "old_text": "    let count = 2;\n    println!(\"{count}\");",
                "new_text": "    let count = 3;"
            }),
            &ctx,
        )
        .await;
        assert!(res.is_error);
        assert!(res.output.contains("Closest match near line 2"), "got: {}", res.output);
        assert!(res.output.contains("let count = 1;"), "got: {}", res.output);

        let crlf_file = ws.join("crlf.txt");
        std::fs::write(&crlf_file, "one\r\ntwo\r\nthree\r\n").unwrap();
        let crlf_res = execute_tool(
            "edit_file",
            &json!({
                "path": "crlf.txt",
                "old_text": "one\ntwo",
                "new_text": "ONE\nTWO"
            }),
            &ctx,
        )
        .await;
        assert!(crlf_res.is_error);
        assert!(crlf_res.output.contains("CRLF"), "got: {}", crlf_res.output);
    }
}
