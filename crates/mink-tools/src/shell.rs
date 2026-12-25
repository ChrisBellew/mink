use anyhow::Result;
use std::path::Path;
use std::time::Duration;
use tokio::process::Command;

pub async fn run_shell(command: &str, cwd: &Path, timeout_secs: u64) -> Result<(bool, String)> {
    let clamped = timeout_secs.clamp(5, 120);
    let fut = Command::new("zsh")
        .arg("-lc")
        .arg(command)
        .current_dir(cwd)
        .kill_on_drop(true)
        .output();

    let output = tokio::time::timeout(Duration::from_secs(clamped), fut).await??;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    let mut combined = String::new();
    if !stdout.is_empty() {
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&stderr);
    }

    if combined.len() > 32_000 {
        let mut cut: String = combined.chars().take(32_000).collect();
        cut.push_str("\n...[output truncated]");
        combined = cut;
    }

    Ok((output.status.success(), combined))
}
