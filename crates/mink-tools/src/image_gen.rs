use anyhow::{Context, Result, anyhow};
use mink_vault::{Config, MediaItem, Vault};
use serde_json::{Value, json};
use std::path::Path;
use uuid::Uuid;

use crate::ToolOutcome;

/// Minimal base64 encoder (standard alphabet with `=` padding).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Minimal base64 decoder (ignores ASCII whitespace, supports standard & URL-safe alphabets).
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    fn val(b: u8) -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }

    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }

    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks(4) {
        if chunk.len() < 2 {
            return Err(anyhow!("invalid base64 length"));
        }
        let v0 = val(chunk[0]).ok_or_else(|| anyhow!("invalid base64 char"))?;
        let v1 = val(chunk[1]).ok_or_else(|| anyhow!("invalid base64 char"))?;
        let p2 = chunk.get(2).copied().unwrap_or(b'=');
        let p3 = chunk.get(3).copied().unwrap_or(b'=');

        let v2 = if p2 == b'=' {
            0
        } else {
            val(p2).ok_or_else(|| anyhow!("invalid base64 char"))?
        };
        let v3 = if p3 == b'=' {
            0
        } else {
            val(p3).ok_or_else(|| anyhow!("invalid base64 char"))?
        };

        let n = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((n >> 16) & 0xff) as u8);
        if p2 != b'=' {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if p3 != b'=' {
            out.push((n & 0xff) as u8);
        }
    }
    Ok(out)
}

/// Sniff (width, height) from PNG, JPEG, or WebP headers.
pub fn sniff_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    // PNG: 8-byte signature + IHDR chunk (width at 16..20, height at 20..24)
    if bytes.len() >= 24 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    // JPEG: scan SOF0..SOF3 markers (0xFFC0..0xFFC3)
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 8 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            let marker = bytes[i + 1];
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if matches!(marker, 0xC0..=0xC3) {
                let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            if i + 3 >= bytes.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
            if seg_len < 2 {
                break;
            }
            i += 2 + seg_len;
        }
    }
    // WebP VP8X: RIFF....WEBPVP8X
    if bytes.len() >= 30 && &bytes[0..4] == b"RIFF" && &bytes[8..16] == b"WEBPVP8X" {
        let w = 1 + (bytes[24] as u32 | ((bytes[25] as u32) << 8) | ((bytes[26] as u32) << 16));
        let h = 1 + (bytes[27] as u32 | ((bytes[28] as u32) << 8) | ((bytes[29] as u32) << 16));
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    None
}

fn ext_for_mime(mime: &str) -> &'static str {
    if mime.contains("jpeg") || mime.contains("jpg") {
        "jpg"
    } else if mime.contains("webp") {
        "webp"
    } else {
        "png"
    }
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        _ => "image/png",
    }
}

fn parse_data_url(url: &str) -> Option<(String, Vec<u8>)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta
        .split(';')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("image/png")
        .to_string();
    let bytes = base64_decode(data).ok()?;
    Some((mime, bytes))
}

fn resolve_reference_image(vault: &Vault, ref_arg: &str) -> Option<(String, Vec<u8>)> {
    let trimmed = ref_arg.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = if Path::new(trimmed).is_absolute() {
        Path::new(trimmed).to_path_buf()
    } else if let Some(rel) = trimmed.strip_prefix("media/") {
        vault.media_dir().join(rel)
    } else {
        vault.root.join(trimmed)
    };
    let bytes = std::fs::read(&candidate).ok()?;
    let mime = mime_for_path(&candidate).to_string();
    Some((mime, bytes))
}

pub async fn generate_image(args: &Value, vault: &Vault) -> Result<ToolOutcome> {
    let prompt = args["prompt"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("generate_image requires a non-empty `prompt`"))?;
    let aspect_ratio = args["aspect_ratio"].as_str().map(str::trim);
    let reference = args["reference_image"]
        .as_str()
        .and_then(|r| resolve_reference_image(vault, r));

    let cfg = Config::load(&vault.config_path()).unwrap_or_default();
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(85))
        .build()?;

    let (mime, bytes, model_used) = if !cfg.cloud.openrouter_key.trim().is_empty() {
        generate_via_openrouter(
            &client,
            cfg.cloud.openrouter_key.trim(),
            prompt,
            aspect_ratio,
            reference.as_ref(),
        )
        .await?
    } else if !cfg.cloud.gemini_key.trim().is_empty() {
        generate_via_gemini(
            &client,
            cfg.cloud.gemini_key.trim(),
            prompt,
            reference.as_ref(),
        )
        .await?
    } else if !cfg.cloud.openai_key.trim().is_empty() {
        generate_via_openai(&client, cfg.cloud.openai_key.trim(), prompt, aspect_ratio).await?
    } else {
        return Ok(ToolOutcome::err(
            "No cloud API key configured for image generation. Add an OpenRouter, Gemini, or OpenAI key in Settings -> Cloud.",
        ));
    };

    std::fs::create_dir_all(vault.media_dir())?;
    let id = Uuid::new_v4().to_string();
    let ext = ext_for_mime(&mime);
    let filename = format!("{id}.{ext}");
    let dest = vault.media_dir().join(&filename);
    std::fs::write(&dest, &bytes).with_context(|| format!("failed to write {}", dest.display()))?;

    let dims = sniff_image_dimensions(&bytes);
    let item = MediaItem {
        id,
        path: format!("media/{filename}"),
        mime,
        prompt: prompt.to_string(),
        width: dims.map(|(w, _)| w),
        height: dims.map(|(_, h)| h),
        model: Some(model_used),
    };

    let payload = json!({
        "media": [item],
        "message": format!("Generated image saved to media/{filename}"),
    });
    Ok(ToolOutcome::ok(serde_json::to_string(&payload)?))
}

async fn generate_via_openrouter(
    client: &reqwest::Client,
    api_key: &str,
    prompt: &str,
    aspect_ratio: Option<&str>,
    reference: Option<&(String, Vec<u8>)>,
) -> Result<(String, Vec<u8>, String)> {
    let models = ["google/gemini-3.1-flash-image", "google/gemini-2.5-flash-image"];
    let mut last_err = anyhow!("OpenRouter image generation failed");

    let mut content_parts = vec![json!({ "type": "text", "text": prompt })];
    if let Some((ref_mime, ref_bytes)) = reference {
        let data_url = format!("data:{ref_mime};base64,{}", base64_encode(ref_bytes));
        content_parts.push(json!({
            "type": "image_url",
            "image_url": { "url": data_url }
        }));
    }

    for model in models {
        let mut body = json!({
            "model": model,
            "modalities": ["image", "text"],
            "messages": [{
                "role": "user",
                "content": content_parts,
            }],
        });
        if let Some(ar) = aspect_ratio.filter(|s| !s.is_empty()) {
            body["image_config"] = json!({ "aspect_ratio": ar });
        }

        let resp = match client
            .post("https://openrouter.ai/api/v1/chat/completions")
            .bearer_auth(api_key)
            .header("HTTP-Referer", "https://mink.local")
            .header("X-Title", "Mink")
            .json(&body)
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                last_err = anyhow!("OpenRouter request error ({model}): {e}");
                continue;
            }
        };

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            last_err = anyhow!("OpenRouter {model} HTTP {status}: {text}");
            continue;
        }

        let v: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                last_err = anyhow!("OpenRouter {model} invalid JSON: {e}");
                continue;
            }
        };

        // OpenRouter returns images in choices[0].message.images[*].image_url.url
        if let Some(images) = v["choices"][0]["message"]["images"].as_array() {
            for img in images {
                if let Some(url) = img["image_url"]["url"].as_str()
                    && let Some((mime, bytes)) = parse_data_url(url)
                {
                    return Ok((mime, bytes, model.to_string()));
                }
            }
        }
        // Fallback: some providers return inline data URLs in content parts
        if let Some(parts) = v["choices"][0]["message"]["content"].as_array() {
            for part in parts {
                if let Some(url) = part["image_url"]["url"].as_str()
                    && let Some((mime, bytes)) = parse_data_url(url)
                {
                    return Ok((mime, bytes, model.to_string()));
                }
            }
        }

        last_err = anyhow!("OpenRouter {model} returned no image data");
    }

    Err(last_err)
}

async fn generate_via_gemini(
    client: &reqwest::Client,
    api_key: &str,
    prompt: &str,
    reference: Option<&(String, Vec<u8>)>,
) -> Result<(String, Vec<u8>, String)> {
    let model = "gemini-2.5-flash-image";
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    );
    let mut parts = vec![json!({ "text": prompt })];
    if let Some((ref_mime, ref_bytes)) = reference {
        parts.push(json!({
            "inlineData": {
                "mimeType": ref_mime,
                "data": base64_encode(ref_bytes),
            }
        }));
    }
    let body = json!({
        "contents": [{ "parts": parts }],
        "generationConfig": {
            "responseModalities": ["IMAGE", "TEXT"]
        }
    });

    let resp = client.post(&url).json(&body).send().await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!("Gemini image HTTP {status}: {text}"));
    }
    let v: Value = serde_json::from_str(&text)?;
    if let Some(cparts) = v["candidates"][0]["content"]["parts"].as_array() {
        for p in cparts {
            let inline = &p["inlineData"];
            if let Some(data) = inline["data"].as_str() {
                let mime = inline["mimeType"]
                    .as_str()
                    .unwrap_or("image/png")
                    .to_string();
                let bytes = base64_decode(data)?;
                return Ok((mime, bytes, model.to_string()));
            }
        }
    }
    Err(anyhow!("Gemini returned no image data"))
}

async fn generate_via_openai(
    client: &reqwest::Client,
    api_key: &str,
    prompt: &str,
    aspect_ratio: Option<&str>,
) -> Result<(String, Vec<u8>, String)> {
    let model = "gpt-image-1";
    let size = match aspect_ratio {
        Some("16:9") | Some("3:2") => "1536x1024",
        Some("9:16") | Some("2:3") => "1024x1536",
        _ => "1024x1024",
    };
    let body = json!({
        "model": model,
        "prompt": prompt,
        "size": size,
    });
    let resp = client
        .post("https://api.openai.com/v1/images/generations")
        .bearer_auth(api_key)
        .json(&body)
        .send()
        .await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!("OpenAI image HTTP {status}: {text}"));
    }
    let v: Value = serde_json::from_str(&text)?;
    if let Some(b64) = v["data"][0]["b64_json"].as_str() {
        let bytes = base64_decode(b64)?;
        return Ok(("image/png".to_string(), bytes, model.to_string()));
    }
    Err(anyhow!("OpenAI returned no image data"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        let samples: &[&[u8]] = &[b"", b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar", b"\x89PNG\r\n\x1a\n"];
        for &s in samples {
            let enc = base64_encode(s);
            let dec = base64_decode(&enc).unwrap();
            assert_eq!(dec, s);
        }
    }

    #[test]
    fn sniff_png_and_jpeg_dimensions() {
        let mut png = vec![0u8; 24];
        png[0..8].copy_from_slice(b"\x89PNG\r\n\x1a\n");
        png[16..20].copy_from_slice(&1280u32.to_be_bytes());
        png[20..24].copy_from_slice(&720u32.to_be_bytes());
        assert_eq!(sniff_image_dimensions(&png), Some((1280, 720)));

        let jpg = vec![
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x04, 0x00, 0x05, 0x00,
        ];
        assert_eq!(sniff_image_dimensions(&jpg), Some((1280, 1024)));
    }

    #[tokio::test]
    #[ignore]
    async fn live_generate_image_openrouter() {
        let vault = Vault::new(Vault::default_root());
        let args = json!({
            "prompt": "A minimal flat vector icon of a cute robot fox, dark slate background",
            "aspect_ratio": "1:1"
        });
        let outcome = generate_image(&args, &vault).await.unwrap();
        assert!(!outcome.is_error, "error: {}", outcome.output);
        let v: Value = serde_json::from_str(&outcome.output).unwrap();
        let rel = v["media"][0]["path"].as_str().unwrap();
        let full = vault.root.join(rel);
        let bytes = std::fs::read(&full).unwrap();
        assert!(bytes.len() > 1000, "image too small");
        let dims = sniff_image_dimensions(&bytes);
        assert!(dims.is_some(), "invalid image header");
        println!("Generated {} ({:?})", full.display(), dims);
    }
}
