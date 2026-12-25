use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalDecision {
    Auto,
    Ask(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    Ask(String),
    Deny(String),
}

#[derive(Debug, Clone)]
pub struct PolicyContext {
    pub trust_level: mink_vault::TrustLevel,
    pub skills_dir: PathBuf,
    pub workspace_root: Option<PathBuf>,
    pub folder_read_only: bool,
}

pub fn evaluate_trust_policy(
    tool_name: &str,
    args: &serde_json::Value,
    ctx: &PolicyContext,
) -> PolicyDecision {
    use mink_vault::TrustLevel;

    let effective_level = if ctx.folder_read_only {
        TrustLevel::ReadOnly
    } else {
        ctx.trust_level
    };

    if matches!(
        tool_name,
        "read_file" | "write_file" | "edit_file" | "list_dir" | "search_files"
    ) {
        let path_str = args["path"].as_str().unwrap_or("");
        if !path_str.is_empty() {
            let resolved = normalize_lexical(&crate::resolve_path(path_str));
            if is_sensitive_path(&resolved) {
                match effective_level {
                    TrustLevel::ReadOnly => {
                        return PolicyDecision::Deny(format!(
                            "Blocked access to sensitive path: {path_str}"
                        ));
                    }
                    TrustLevel::ApproveForMe => {
                        return PolicyDecision::Ask(format!("Access sensitive path: {path_str}"));
                    }
                    TrustLevel::FullAccess => {}
                }
            }
        }
    }

    match effective_level {
        TrustLevel::ReadOnly => match tool_name {
            "read_file" | "list_dir" | "search_files" | "vault_search" | "vault_read"
            | "update_todos" => {
                PolicyDecision::Allow
            }
            _ => PolicyDecision::Deny(format!(
                "Blocked by Read-only policy: {tool_name}. Switch access policy to allow this action."
            )),
        },
        TrustLevel::ApproveForMe => match tool_name {
            "read_file"
            | "list_dir"
            | "search_files"
            | "vault_search"
            | "vault_read"
            | "web_search"
            | "web_fetch"
            | "generate_image"
            | "update_todos"
            | "skill_create" => PolicyDecision::Allow,
            "write_file" | "edit_file" => {
                let path_str = args["path"].as_str().unwrap_or("");
                let in_skills = is_within_dir(path_str, &ctx.skills_dir);
                let in_workspace = ctx
                    .workspace_root
                    .as_ref()
                    .is_some_and(|w| is_within_dir(path_str, w));
                if in_skills || in_workspace {
                    PolicyDecision::Allow
                } else {
                    PolicyDecision::Ask(format!("Write outside folder: {path_str}"))
                }
            }
            "run_shell" => {
                let cmd = args["command"].as_str().unwrap_or("");
                if is_destructive_shell(cmd) {
                    PolicyDecision::Ask(format!("Destructive shell command: {cmd}"))
                } else {
                    PolicyDecision::Ask(format!("Run shell command: {cmd}"))
                }
            }
            _ => PolicyDecision::Ask(format!("Run tool {tool_name}")),
        },
        TrustLevel::FullAccess => {
            if tool_name == "run_shell" {
                let cmd = args["command"].as_str().unwrap_or("");
                if is_destructive_shell(cmd) {
                    return PolicyDecision::Ask(format!("Destructive shell command: {cmd}"));
                }
            }
            PolicyDecision::Allow
        }
    }
}

fn is_within_dir(path_str: &str, dir: &Path) -> bool {
    let p = crate::resolve_path(path_str);
    let norm = normalize_lexical(&p);
    let dir_norm = normalize_lexical(dir);
    norm.starts_with(&dir_norm)
}

fn is_sensitive_path(norm_path: &Path) -> bool {
    let home = normalize_lexical(&crate::home_dir());
    let sensitive = [
        home.join(".ssh"),
        home.join(".aws"),
        home.join(".gnupg"),
        home.join(".kube"),
        home.join("mink").join("config.yaml"),
    ];
    sensitive.iter().any(|s| norm_path.starts_with(s))
}

pub fn evaluate_policy(
    tool_name: &str,
    args: &serde_json::Value,
    skills_dir: &Path,
    auto_approve: bool,
) -> ApprovalDecision {
    if auto_approve {
        return ApprovalDecision::Auto;
    }

    match tool_name {
        "read_file"
        | "list_dir"
        | "search_files"
        | "vault_search"
        | "vault_read"
        | "web_search"
        | "web_fetch" => ApprovalDecision::Auto,

        "skill_create" => ApprovalDecision::Auto,

        "write_file" | "edit_file" => {
            let path_str = args["path"].as_str().unwrap_or("");
            if is_within_skills_dir(path_str, skills_dir) {
                ApprovalDecision::Auto
            } else {
                ApprovalDecision::Ask(format!("Write file: {path_str}"))
            }
        }

        "run_shell" => {
            let cmd = args["command"].as_str().unwrap_or("");
            if is_destructive_shell(cmd) {
                return ApprovalDecision::Ask(format!("Destructive shell command: {cmd}"));
            }
            ApprovalDecision::Ask(format!("Run shell command: {cmd}"))
        }

        _ => ApprovalDecision::Ask(format!("Run tool {tool_name}")),
    }
}

fn is_within_skills_dir(path_str: &str, skills_dir: &Path) -> bool {
    let p = crate::resolve_path(path_str);
    let norm = normalize_lexical(&p);
    let skills_norm = normalize_lexical(skills_dir);
    norm.starts_with(&skills_norm)
}

fn normalize_lexical(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

fn is_destructive_shell(cmd: &str) -> bool {
    let lower = cmd.to_lowercase();
    lower.contains("git push")
        || lower.contains("git reset --hard")
        || lower.contains("rm -rf")
        || lower.contains("rm -fr")
        || lower.contains("sudo ")
}
