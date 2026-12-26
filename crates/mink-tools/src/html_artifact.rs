use anyhow::{Context, Result, anyhow};
use mink_vault::{MediaItem, Vault};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::ToolOutcome;

const MAX_HTML_BYTES: usize = 512 * 1024;

pub async fn render_html(args: &Value, vault: &Vault) -> Result<ToolOutcome> {
    let html = args["html"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow!("render_html requires a non-empty `html` string"))?;

    if html.len() > MAX_HTML_BYTES {
        return Ok(ToolOutcome::err(format!(
            "HTML artifact exceeds maximum size of {MAX_HTML_BYTES} bytes"
        )));
    }

    let title = args["title"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("HTML Artifact");

    let width = args["width"]
        .as_u64()
        .map(|v| v.clamp(240, 2400) as u32);
    let height = args["height"]
        .as_u64()
        .map(|v| v.clamp(160, 1800) as u32);

    let media_dir = vault.media_dir();
    std::fs::create_dir_all(&media_dir)?;

    let id = Uuid::new_v4().to_string();
    let filename = format!("artifact_{id}.html");
    let dest = media_dir.join(&filename);
    std::fs::write(&dest, html.as_bytes())
        .with_context(|| format!("failed to write {}", dest.display()))?;

    let item = MediaItem {
        id,
        path: format!("media/{filename}"),
        mime: "text/html".to_string(),
        prompt: title.to_string(),
        width,
        height,
        model: None,
    };

    let payload = json!({
        "media": [item],
        "message": format!("HTML artifact saved to media/{filename}"),
    });
    Ok(ToolOutcome::ok(serde_json::to_string(&payload)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn render_html_writes_artifact_and_returns_media() {
        let dir = tempfile::tempdir().unwrap();
        let vault = Vault {
            root: dir.path().to_path_buf(),
        };
        let args = json!({
            "title": "Test Mockup",
            "html": "<!doctype html><html><body><h1>Hi</h1></body></html>",
            "width": 960,
            "height": 640
        });
        let outcome = render_html(&args, &vault).await.unwrap();
        assert!(!outcome.is_error);

        let v: Value = serde_json::from_str(&outcome.output).unwrap();
        let items: Vec<MediaItem> = serde_json::from_value(v["media"].clone()).unwrap();
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert_eq!(item.mime, "text/html");
        assert_eq!(item.prompt, "Test Mockup");
        assert_eq!(item.width, Some(960));
        assert_eq!(item.height, Some(640));
        assert!(item.path.starts_with("media/artifact_"));
        assert!(item.path.ends_with(".html"));

        let saved = std::fs::read_to_string(vault.root.join(&item.path)).unwrap();
        assert!(saved.contains("<h1>Hi</h1>"));
    }
}
