use anyhow::{Context, Result};
use futures::StreamExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use tokio::io::AsyncWriteExt;

pub const AA_INDEX_VERSION: &str = "v5.1";
pub const AA_INDEX_URL: &str = "https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Chat,
    Embed,
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub size_bytes: u64,
    pub min_ram_gb: u64,
    pub context_tokens: usize,
    pub kind: ModelKind,
    pub aa_score: Option<f32>,
}

pub const CURATED_MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "gemma-4-31b-q4",
        display_name: "Gemma 4 31B",
        filename: "gemma-4-31B-it-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/main/gemma-4-31B-it-Q4_K_M.gguf",
        size_bytes: 18_323_733_440,
        min_ram_gb: 32,
        context_tokens: 32768,
        kind: ModelKind::Chat,
        aa_score: Some(21.5),
    },
    ModelSpec {
        id: "qwen3.5-35b-a3b-iq4",
        display_name: "Qwen3.5 35B A3B",
        filename: "Qwen3.5-35B-A3B-UD-IQ4_NL.gguf",
        url: "https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/resolve/main/Qwen3.5-35B-A3B-UD-IQ4_NL.gguf",
        size_bytes: 17_821_719_168,
        min_ram_gb: 32,
        context_tokens: 32768,
        kind: ModelKind::Chat,
        aa_score: Some(20.5),
    },
    ModelSpec {
        id: "qwen3.5-27b-q4",
        display_name: "Qwen3.5 27B",
        filename: "Qwen3.5-27B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/resolve/main/Qwen3.5-27B-Q4_K_M.gguf",
        size_bytes: 16_740_812_704,
        min_ram_gb: 32,
        context_tokens: 32768,
        kind: ModelKind::Chat,
        aa_score: Some(19.8),
    },
    ModelSpec {
        id: "gemma-4-26b-a4b-q4",
        display_name: "Gemma 4 26B A4B",
        filename: "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        url: "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
        size_bytes: 17_010_980_576,
        min_ram_gb: 32,
        context_tokens: 32768,
        kind: ModelKind::Chat,
        aa_score: Some(19.0),
    },
    ModelSpec {
        id: "qwen3-14b-q4",
        display_name: "Qwen3 14B",
        filename: "Qwen3-14B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf",
        size_bytes: 9_000_000_000,
        min_ram_gb: 16,
        context_tokens: 32768,
        kind: ModelKind::Chat,
        aa_score: Some(12.5),
    },
    ModelSpec {
        id: "qwen3-8b-q4",
        display_name: "Qwen3 8B",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf",
        size_bytes: 5_030_000_000,
        min_ram_gb: 12,
        context_tokens: 32768,
        kind: ModelKind::Chat,
        aa_score: Some(9.8),
    },
    ModelSpec {
        id: "qwen3-4b-q4",
        display_name: "Qwen3 4B",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        size_bytes: 2_500_000_000,
        min_ram_gb: 8,
        context_tokens: 16384,
        kind: ModelKind::Chat,
        aa_score: Some(6.8),
    },
    ModelSpec {
        id: "qwen2.5-coder-7b-q4",
        display_name: "Qwen2.5-Coder 7B",
        filename: "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
        size_bytes: 4_683_073_280,
        min_ram_gb: 12,
        context_tokens: 16384,
        kind: ModelKind::Chat,
        aa_score: Some(4.4),
    },
    ModelSpec {
        id: "nomic-embed-v1.5-q4",
        display_name: "Nomic Embed v1.5",
        filename: "nomic-embed-text-v1.5.Q4_K_M.gguf",
        url: "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf",
        size_bytes: 84_100_000,
        min_ram_gb: 8,
        context_tokens: 2048,
        kind: ModelKind::Embed,
        aa_score: None,
    },
];

pub fn system_ram_gb() -> u64 {
    let mut mem: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let name = c"hw.memsize";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut mem as *mut u64 as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && mem > 0 {
        mem / (1024 * 1024 * 1024)
    } else {
        16
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct HardwareBudget {
    pub ram_gb: u64,
    pub chip_brand: String,
    pub target_memory_gb: f64,
    pub max_model_bytes: u64,
    pub context_tokens: usize,
}

pub fn compute_hardware_budget(ram_gb: u64, chip_brand: String) -> HardwareBudget {
    let target_memory_gb = ((ram_gb as f64) * 0.66)
        .min((ram_gb.saturating_sub(8)) as f64)
        .max(4.0);
    let (context_tokens, reserve_gb) = if ram_gb >= 48 {
        (65_536usize, 4.0f64)
    } else if ram_gb >= 24 {
        (32_768usize, 2.8f64)
    } else {
        (16_384usize, 1.6f64)
    };
    let max_model_bytes =
        ((target_memory_gb - reserve_gb).max(2.0) * 1024.0 * 1024.0 * 1024.0) as u64;
    HardwareBudget {
        ram_gb,
        chip_brand,
        target_memory_gb,
        max_model_bytes,
        context_tokens,
    }
}

impl HardwareBudget {
    pub fn with_size_cap_gb(mut self, cap_gb: Option<f64>) -> Self {
        if let Some(gb) = cap_gb
            && gb > 0.0
        {
            let cap_bytes = (gb * 1024.0 * 1024.0 * 1024.0) as u64;
            self.max_model_bytes = self.max_model_bytes.min(cap_bytes);
        }
        self
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct LocalModelChoice {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub url: String,
    pub size_bytes: u64,
    pub context_tokens: usize,
    pub estimated_tps: u32,
    pub aa_score: f32,
    pub tag: String,
    pub recommended: bool,
}

pub fn estimate_tps(chip: &str, size_bytes: u64) -> u32 {
    let lower = chip.to_lowercase();
    let bw_gb_s = if lower.contains("ultra") {
        800.0f64
    } else if lower.contains("max") {
        480.0f64
    } else if lower.contains("pro") {
        240.0f64
    } else {
        120.0f64
    };
    let model_gb = ((size_bytes as f64) / (1024.0 * 1024.0 * 1024.0)).max(0.5);
    ((bw_gb_s / model_gb) * 0.72).round().max(6.0) as u32
}

/// Estimates decode speed, accounting for MoE active parameter ratios (e.g. `35B A3B`).
pub fn estimate_tps_for_model(chip: &str, size_bytes: u64, model_name: &str) -> u32 {
    let effective_bytes = parse_moe_active_ratio(model_name)
        .map(|ratio| ((size_bytes as f64) * ratio) as u64)
        .unwrap_or(size_bytes);
    estimate_tps(chip, effective_bytes)
}

fn parse_moe_active_ratio(name: &str) -> Option<f64> {
    let mut total_b: Option<f64> = None;
    let mut active_b: Option<f64> = None;
    for tok in name.split(|c: char| c.is_whitespace() || c == '-' || c == '_') {
        let u = tok.to_ascii_uppercase();
        if let Some(rest) = u.strip_prefix('A').and_then(|s| s.strip_suffix('B'))
            && let Ok(v) = rest.parse::<f64>()
            && v > 0.0
        {
            active_b = Some(v);
        } else if let Some(rest) = u.strip_suffix('B')
            && let Ok(v) = rest.parse::<f64>()
            && v > 0.0
        {
            total_b = Some(v);
        }
    }
    let (tot, act) = (total_b?, active_b?);
    if act >= tot {
        return None;
    }
    Some(((act / tot) * 1.35).clamp(0.18, 1.0))
}

pub fn system_chip_brand() -> String {
    let mut buf = [0u8; 128];
    let mut size = buf.len();
    let name = c"machdep.cpu.brand_string";
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            buf.as_mut_ptr() as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && size > 1 {
        let len = buf[..size].iter().position(|&b| b == 0).unwrap_or(size);
        let s = String::from_utf8_lossy(&buf[..len]).trim().to_string();
        if !s.is_empty() {
            return s;
        }
    }
    "Apple Silicon".to_string()
}

pub fn find_model_by_id(id: &str) -> Option<&'static ModelSpec> {
    CURATED_MODELS.iter().find(|m| m.id == id)
}

pub fn local_model_choices(ram_gb: u64, chip: &str) -> Vec<LocalModelChoice> {
    let budget = compute_hardware_budget(ram_gb, chip.to_string());
    local_model_choices_for_budget(&budget)
}

pub fn local_model_choices_for_budget(budget: &HardwareBudget) -> Vec<LocalModelChoice> {
    let mut fitting: Vec<LocalModelChoice> = CURATED_MODELS
        .iter()
        .filter(|m| m.kind == ModelKind::Chat && m.size_bytes <= budget.max_model_bytes)
        .map(|m| LocalModelChoice {
            id: m.id.to_string(),
            name: m.display_name.to_string(),
            filename: m.filename.to_string(),
            url: m.url.to_string(),
            size_bytes: m.size_bytes,
            context_tokens: budget.context_tokens,
            estimated_tps: estimate_tps_for_model(&budget.chip_brand, m.size_bytes, m.display_name),
            aa_score: m.aa_score.unwrap_or(0.0),
            tag: String::new(),
            recommended: false,
        })
        .collect();
    if fitting.is_empty() {
        let m = CURATED_MODELS
            .iter()
            .filter(|m| m.kind == ModelKind::Chat)
            .min_by_key(|m| m.size_bytes)
            .unwrap_or(&CURATED_MODELS[0]);
        fitting.push(LocalModelChoice {
            id: m.id.to_string(),
            name: m.display_name.to_string(),
            filename: m.filename.to_string(),
            url: m.url.to_string(),
            size_bytes: m.size_bytes,
            context_tokens: budget.context_tokens,
            estimated_tps: estimate_tps_for_model(&budget.chip_brand, m.size_bytes, m.display_name),
            aa_score: m.aa_score.unwrap_or(0.0),
            tag: String::new(),
            recommended: false,
        });
    }
    crate::aa_lookup::organize_pareto_choices(fitting)
}

pub fn recommended_chat_model(ram_gb: u64) -> &'static ModelSpec {
    CURATED_MODELS
        .iter()
        .filter(|m| m.kind == ModelKind::Chat && m.min_ram_gb <= ram_gb)
        .max_by_key(|m| m.min_ram_gb)
        .unwrap_or(&CURATED_MODELS[0])
}

pub fn recommended_embed_model() -> &'static ModelSpec {
    CURATED_MODELS
        .iter()
        .find(|m| m.kind == ModelKind::Embed)
        .unwrap()
}

pub fn list_local_ggufs(models_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(models_dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("gguf"))
        .collect();
    out.sort();
    out
}

pub const DL_RUNNING: u8 = 0;
pub const DL_PAUSE: u8 = 1;
pub const DL_CANCEL: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DownloadOutcome {
    Completed(PathBuf),
    Paused,
    Canceled,
}

pub fn list_partial_downloads(models_dir: &Path) -> std::collections::HashMap<String, u64> {
    let mut out = std::collections::HashMap::new();
    let Ok(rd) = std::fs::read_dir(models_dir) else {
        return out;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(orig) = fname.strip_suffix(".downloading")
            && let Ok(meta) = entry.metadata()
            && meta.len() > 0
        {
            out.insert(orig.to_string(), meta.len());
        }
    }
    out
}

pub async fn download_model(
    spec: &ModelSpec,
    models_dir: &Path,
    on_progress: impl FnMut(u64, u64) + Send,
) -> Result<PathBuf> {
    let signal = Arc::new(AtomicU8::new(DL_RUNNING));
    match download_gguf(
        spec.url,
        spec.filename,
        spec.size_bytes,
        models_dir,
        signal,
        on_progress,
    )
    .await?
    {
        DownloadOutcome::Completed(p) => Ok(p),
        DownloadOutcome::Paused | DownloadOutcome::Canceled => anyhow::bail!("download stopped"),
    }
}

pub async fn download_gguf(
    url: &str,
    filename: &str,
    expected_size: u64,
    models_dir: &Path,
    signal: Arc<AtomicU8>,
    mut on_progress: impl FnMut(u64, u64) + Send,
) -> Result<DownloadOutcome> {
    tokio::fs::create_dir_all(models_dir).await?;
    let dest = models_dir.join(filename);
    if dest.exists() {
        return Ok(DownloadOutcome::Completed(dest));
    }
    let downloading = models_dir.join(format!("{filename}.downloading"));
    let existing_len = tokio::fs::metadata(&downloading)
        .await
        .map(|m| m.len())
        .unwrap_or(0);

    let client = reqwest::Client::builder()
        .user_agent("mink/0.1")
        .build()?;
    let mut req = client.get(url);
    if existing_len > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
    }
    let resp = req
        .send()
        .await
        .with_context(|| format!("failed to download {url}"))?
        .error_for_status()?;

    let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let (mut file, mut downloaded, total) = if is_partial && existing_len > 0 {
        let f = tokio::fs::OpenOptions::new()
            .append(true)
            .open(&downloading)
            .await?;
        let tot = existing_len + resp.content_length().unwrap_or(0);
        (f, existing_len, tot)
    } else {
        let f = tokio::fs::File::create(&downloading).await?;
        let tot = resp.content_length().unwrap_or(expected_size);
        (f, 0u64, tot)
    };

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        match signal.load(Ordering::Relaxed) {
            DL_PAUSE => {
                let _ = file.flush().await;
                drop(file);
                return Ok(DownloadOutcome::Paused);
            }
            DL_CANCEL => {
                drop(file);
                let _ = tokio::fs::remove_file(&downloading).await;
                return Ok(DownloadOutcome::Canceled);
            }
            _ => {}
        }
        let bytes = chunk?;
        file.write_all(&bytes).await?;
        downloaded += bytes.len() as u64;
        on_progress(downloaded, total);
        match signal.load(Ordering::Relaxed) {
            DL_PAUSE => {
                let _ = file.flush().await;
                drop(file);
                return Ok(DownloadOutcome::Paused);
            }
            DL_CANCEL => {
                drop(file);
                let _ = tokio::fs::remove_file(&downloading).await;
                return Ok(DownloadOutcome::Canceled);
            }
            _ => {}
        }
    }
    file.flush().await?;
    drop(file);

    tokio::fs::rename(&downloading, &dest).await?;
    Ok(DownloadOutcome::Completed(dest))
}
