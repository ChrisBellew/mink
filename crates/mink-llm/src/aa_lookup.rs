use crate::catalog::{
    HardwareBudget, LocalModelChoice, estimate_tps_for_model, local_model_choices_for_budget,
};
use regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct AaCandidate {
    pub slug: String,
    pub name: String,
    pub aa_score: f32,
    pub parameters_b: f64,
}

#[derive(Deserialize)]
struct HfModelHit {
    id: String,
}

#[derive(Deserialize)]
struct HfTreeEntry {
    path: String,
    #[serde(default)]
    size: u64,
}

pub async fn discover_local_models(budget: &HardwareBudget) -> Vec<LocalModelChoice> {
    discover_local_models_with_status(budget).await.0
}

pub async fn discover_local_models_with_status(budget: &HardwareBudget) -> (Vec<LocalModelChoice>, bool) {
    let client = reqwest::Client::builder()
        .user_agent("mink/0.1")
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let mut choices: Vec<LocalModelChoice> = Vec::new();
    let max_params_b = (budget.max_model_bytes as f64 / 1e9) * 2.2;
    let mut synced_live = false;

    if let Ok(html) = fetch_aa_leaderboard(&client).await {
        synced_live = true;
        let candidates = parse_aa_open_weights(&html, max_params_b);
        for cand in candidates.into_iter().take(15) {
            if choices.len() >= 4 {
                break;
            }
            if let Some((repo, path, size)) =
                resolve_hf_gguf(&client, &cand.name, budget.max_model_bytes).await
            {
                let filename = path.rsplit('/').next().unwrap_or(&path).to_string();
                let url = format!("https://huggingface.co/{repo}/resolve/main/{path}");
                if !is_remote_gguf_compatible(&client, &url).await {
                    continue;
                }
                choices.push(LocalModelChoice {
                    id: cand.slug.clone(),
                    name: cand.name.clone(),
                    filename,
                    url,
                    size_bytes: size,
                    context_tokens: budget.context_tokens,
                    estimated_tps: estimate_tps_for_model(&budget.chip_brand, size, &cand.name),
                    aa_score: cand.aa_score,
                    tag: String::new(),
                    recommended: false,
                });
            }
        }
    }

    let baseline = local_model_choices_for_budget(budget);
    for fb in baseline {
        if !choices.iter().any(|c| c.filename == fb.filename || c.id == fb.id) {
            choices.push(fb);
        }
    }

    (organize_pareto_choices(choices), synced_live)
}

pub fn organize_pareto_choices(candidates: Vec<LocalModelChoice>) -> Vec<LocalModelChoice> {
    if candidates.is_empty() {
        return candidates;
    }

    let fast_enough: Vec<LocalModelChoice> = candidates
        .iter()
        .filter(|c| c.estimated_tps >= 12)
        .cloned()
        .collect();
    let pool = if fast_enough.is_empty() {
        candidates.clone()
    } else {
        fast_enough
    };

    let mut frontier: Vec<LocalModelChoice> = pool
        .iter()
        .filter(|b| {
            !pool.iter().any(|a| {
                a.id != b.id
                    && a.aa_score >= b.aa_score
                    && (a.estimated_tps as f32) >= (b.estimated_tps as f32) * 0.92
                    && (a.aa_score > b.aa_score || a.estimated_tps > b.estimated_tps)
            })
        })
        .cloned()
        .collect();

    if frontier.is_empty() {
        frontier = pool;
    }
    frontier.sort_by(|a, b| {
        b.aa_score
            .partial_cmp(&a.aa_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.estimated_tps.cmp(&b.estimated_tps))
    });

    // On 24GB+ Macs, prefer models >= 4 GB when >= 3 exist on the frontier so Fast stays ~8B (~69 t/s) instead of tiny 4B.
    let capable: Vec<LocalModelChoice> = frontier
        .iter()
        .filter(|c| c.size_bytes >= 4_000_000_000)
        .cloned()
        .collect();
    if capable.len() >= 3 {
        frontier = capable;
    }

    if frontier.len() == 1 {
        let mut only = frontier[0].clone();
        only.tag = "Smart".to_string();
        only.recommended = true;
        return vec![only];
    }

    let smart = frontier[0].clone();
    let fast = frontier[frontier.len() - 1].clone();

    let balanced_opt = if frontier.len() >= 3 {
        let min_aa = fast.aa_score;
        let max_aa = smart.aa_score;
        let min_tps = smart.estimated_tps as f32;
        let max_tps = fast.estimated_tps as f32;
        frontier[1..frontier.len() - 1]
            .iter()
            .max_by(|a, b| {
                let score = |c: &LocalModelChoice| {
                    let na = 0.1 + 0.9 * ((c.aa_score - min_aa) / (max_aa - min_aa).max(0.01));
                    let nt = 0.1
                        + 0.9
                            * (((c.estimated_tps as f32) - min_tps)
                                / (max_tps - min_tps).max(1.0));
                    (na * nt).sqrt()
                };
                score(a)
                    .partial_cmp(&score(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
    } else {
        candidates
            .iter()
            .filter(|c| {
                c.id != smart.id
                    && c.id != fast.id
                    && c.estimated_tps >= smart.estimated_tps
                    && c.estimated_tps <= fast.estimated_tps
            })
            .max_by(|a, b| {
                a.aa_score
                    .partial_cmp(&b.aa_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .cloned()
    };

    let mut trio = vec![smart];
    if let Some(b) = balanced_opt {
        trio.push(b);
    }
    trio.push(fast);

    // Guarantee monotonic speed order: Smart (slowest/smartest) -> Balanced -> Fast (fastest)
    trio.sort_by_key(|c| c.estimated_tps);
    let tags = match trio.len() {
        3 => ["Smart", "Balanced", "Fast"].as_slice(),
        2 => ["Smart", "Fast"].as_slice(),
        _ => ["Smart"].as_slice(),
    };
    for (idx, c) in trio.iter_mut().enumerate() {
        c.tag = tags[idx].to_string();
        c.recommended = idx == 0;
    }
    trio
}

async fn fetch_aa_leaderboard(client: &reqwest::Client) -> anyhow::Result<String> {
    let text = client
        .get("https://artificialanalysis.ai/leaderboards/models")
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    Ok(text)
}

pub fn parse_aa_open_weights(raw_html: &str, max_params_b: f64) -> Vec<AaCandidate> {
    let unescaped = raw_html.replace("\\\"", "\"");
    let re_open = Regex::new(r#""isOpenWeights":true"#).unwrap();
    let re_slug = Regex::new(r#""slug":"([^"]+)""#).unwrap();
    let re_short = Regex::new(r#""shortName":"([^"]+)""#).unwrap();
    let re_name = Regex::new(r#""name":"([^"]+)""#).unwrap();
    let re_ii = Regex::new(r#""intelligenceIndex":([0-9.]+)"#).unwrap();
    let re_params = Regex::new(r#""parameters":([0-9.]+)"#).unwrap();
    let re_briefcase = Regex::new(r#""aa-briefcase":([0-9.]+)"#).unwrap();
    let re_hle = Regex::new(r#""hle-diamond":([0-9.]+)"#).unwrap();
    let re_gdpval = Regex::new(r#""gdpval-aa-normalized":(-?[0-9.]+)"#).unwrap();

    let mut by_slug: HashMap<String, AaCandidate> = HashMap::new();
    for m in re_open.find_iter(&unescaped) {
        let chunk = extract_enclosing_json_object(&unescaped, m.start())
            .unwrap_or_else(|| {
                let start = m.start().saturating_sub(400);
                let end = (m.end() + 400).min(unescaped.len());
                &unescaped[start..end]
            });

        let raw_name = re_short
            .captures(chunk)
            .and_then(|c| c.get(1))
            .or_else(|| re_name.captures(chunk).and_then(|c| c.get(1)))
            .map(|m| m.as_str());
        let Some(raw_name) = raw_name else {
            continue;
        };
        let clean_name = strip_aa_mode_suffix(raw_name);
        if clean_name.is_empty() {
            continue;
        }

        let params_b = re_params
            .captures(chunk)
            .and_then(|c| c.get(1))
            .and_then(|v| v.as_str().parse::<f64>().ok())
            .unwrap_or(0.0);
        if params_b <= 0.0 || params_b > max_params_b {
            continue;
        }

        let ii = if let Some(v) = re_ii
            .captures(chunk)
            .and_then(|c| c.get(1))
            .and_then(|v| v.as_str().parse::<f32>().ok())
        {
            v
        } else if let Some(briefcase) = re_briefcase
            .captures(chunk)
            .and_then(|c| c.get(1))
            .and_then(|v| v.as_str().parse::<f32>().ok())
            .filter(|v| *v > 0.0)
        {
            let hle = re_hle
                .captures(chunk)
                .and_then(|c| c.get(1))
                .and_then(|v| v.as_str().parse::<f32>().ok())
                .unwrap_or(0.0);
            (briefcase / 1600.0 * 22.0 + hle * 35.0).clamp(4.0, 26.0)
        } else if let Some(gdpval) = re_gdpval
            .captures(chunk)
            .and_then(|c| c.get(1))
            .and_then(|v| v.as_str().parse::<f32>().ok())
            .filter(|v| *v > 100.0)
        {
            ((gdpval / 1500.0) * 18.0).clamp(4.0, 20.0)
        } else {
            continue;
        };

        let slug = re_slug
            .captures(chunk)
            .and_then(|c| c.get(1))
            .map(|v| v.as_str().to_string())
            .unwrap_or_else(|| clean_name.to_lowercase().replace(' ', "-"));

        let cand = AaCandidate {
            slug: slug.clone(),
            name: clean_name,
            aa_score: ii,
            parameters_b: params_b,
        };
        by_slug
            .entry(slug)
            .and_modify(|existing| {
                if cand.aa_score > existing.aa_score {
                    *existing = cand.clone();
                }
            })
            .or_insert(cand);
    }

    let mut out: Vec<AaCandidate> = by_slug.into_values().collect();
    out.sort_by(|a, b| {
        b.aa_score
            .partial_cmp(&a.aa_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

fn strip_aa_mode_suffix(name: &str) -> String {
    let mut s = name.trim();
    for suffix in [
        " (Reasoning)",
        " (Non-reasoning)",
        " (non-reasoning)",
        " (Xhigh)",
        " (xhigh)",
        " (High)",
        " (high)",
        " (Low)",
        " (low)",
        " (Max)",
        " (max)",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim();
        }
    }
    s.to_string()
}

fn extract_enclosing_json_object(s: &str, needle_idx: usize) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut depth: i32 = 0;
    let mut start: Option<usize> = None;
    let mut i = needle_idx;
    while i > 0 {
        i -= 1;
        match bytes[i] {
            b'}' => depth += 1,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                    break;
                }
                depth -= 1;
            }
            _ => {}
        }
        if needle_idx - i > 6000 {
            break;
        }
    }
    let start = start?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (offset, &b) in bytes[start..].iter().enumerate() {
        if offset > 8000 {
            break;
        }
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&s[start..=start + offset]);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

async fn resolve_hf_gguf(
    client: &reqwest::Client,
    model_name: &str,
    max_bytes: u64,
) -> Option<(String, String, u64)> {
    let query = format!("{model_name} GGUF");
    let resp = client
        .get("https://huggingface.co/api/models")
        .query(&[
            ("search", query.as_str()),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", "6"),
        ])
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut hits: Vec<HfModelHit> = resp.json().await.ok()?;
    hits.sort_by_key(|h| repo_priority(&h.id));

    for hit in hits.into_iter().take(4) {
        let tree_url = format!("https://huggingface.co/api/models/{}/tree/main", hit.id);
        let Ok(tree_resp) = client
            .get(&tree_url)
            .timeout(Duration::from_secs(5))
            .send()
            .await
        else {
            continue;
        };
        let Ok(entries) = tree_resp.json::<Vec<HfTreeEntry>>().await else {
            continue;
        };
        let pairs: Vec<(String, u64)> = entries.into_iter().map(|e| (e.path, e.size)).collect();
        if let Some((path, size)) = pick_best_gguf(&pairs, max_bytes) {
            return Some((hit.id, path, size));
        }
    }
    None
}

fn repo_priority(repo: &str) -> u8 {
    let lower = repo.to_lowercase();
    if lower.starts_with("unsloth/") {
        0
    } else if lower.starts_with("ggml-org/") {
        1
    } else if lower.starts_with("bartowski/") {
        2
    } else if lower.starts_with("lmstudio-community/") {
        3
    } else if lower.starts_with("qwen/") {
        4
    } else {
        5
    }
}

pub fn pick_best_gguf(files: &[(String, u64)], max_bytes: u64) -> Option<(String, u64)> {
    let mut candidates: Vec<&(String, u64)> = files
        .iter()
        .filter(|(p, sz)| {
            let lower = p.to_lowercase();
            lower.ends_with(".gguf")
                && *sz >= 500_000_000
                && *sz <= max_bytes
                && !lower.contains("mmproj")
                && !lower.contains("dflash")
                && !lower.contains("mtp")
                && !lower.contains("draft")
                && !lower.contains("imatrix")
                && !lower.contains("-00001-of-")
                && !lower.contains("-00002-of-")
        })
        .collect();

    if candidates.is_empty() {
        return None;
    }

    let rank = |p: &str| -> u8 {
        let u = p.to_uppercase();
        if u.contains("Q5_K_M") {
            0
        } else if u.contains("Q4_K_XL") {
            1
        } else if u.contains("Q4_K_M") {
            2
        } else if u.contains("IQ4_NL") {
            3
        } else if u.contains("IQ4_XS") {
            4
        } else if u.contains("Q4_K_S") {
            5
        } else if u.contains("Q3_K_XL") {
            6
        } else if u.contains("Q3_K_M") {
            7
        } else {
            8
        }
    };

    candidates.sort_by(|a, b| rank(&a.0).cmp(&rank(&b.0)).then_with(|| b.1.cmp(&a.1)));
    candidates.first().map(|(p, s)| (p.clone(), *s))
}

async fn is_remote_gguf_compatible(client: &reqwest::Client, url: &str) -> bool {
    let Ok(resp) = client
        .get(url)
        .header(reqwest::header::RANGE, "bytes=0-16383")
        .send()
        .await
    else {
        return true;
    };
    if !resp.status().is_success() {
        return true;
    }
    let Ok(bytes) = resp.bytes().await else {
        return true;
    };
    match crate::parse_gguf_header_meta(&bytes) {
        Some(meta) => crate::is_supported_gguf_meta(&meta),
        None => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::compute_hardware_budget;

    #[test]
    fn budget_tiers_leave_headroom() {
        let b16 = compute_hardware_budget(16, "Apple M3".into());
        assert_eq!(b16.context_tokens, 16_384);
        assert!(b16.target_memory_gb <= 8.0);

        let b36 = compute_hardware_budget(36, "Apple M5 Max".into());
        assert_eq!(b36.context_tokens, 32_768);
        assert!(b36.target_memory_gb <= 24.0);

        let b64 = compute_hardware_budget(64, "Apple M4 Max".into());
        assert_eq!(b64.context_tokens, 65_536);
        assert!(b64.target_memory_gb <= 43.0);

        let capped = b64.with_size_cap_gb(Some(10.0));
        assert!(capped.max_model_bytes <= 10 * 1024 * 1024 * 1024);
    }

    #[test]
    fn parse_aa_and_pick_best_gguf() {
        let sample = r#"{"slug":"muse-glimmer-1-5","name":"Muse Glimmer 1.5","isOpenWeights":true,"parameters":30,"intelligenceIndex":31.0},{"slug":"huge-model","name":"Huge","isOpenWeights":true,"parameters":500,"intelligenceIndex":40.0}"#;
        let parsed = parse_aa_open_weights(sample, 40.0);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].name, "Muse Glimmer 1.5");
        assert!((parsed[0].aa_score - 31.0).abs() < 0.01);

        let files = vec![
            ("mmproj-F16.gguf".into(), 1_000_000_000),
            ("Model-00001-of-00002.gguf".into(), 10_000_000_000),
            ("Model-UD-IQ4_XS.gguf".into(), 15_600_000_000),
            ("Model-UD-Q4_K_XL.gguf".into(), 15_700_000_000),
        ];
        let picked = pick_best_gguf(&files, 18_000_000_000).unwrap();
        assert_eq!(picked.0, "Model-UD-Q4_K_XL.gguf");
    }

    #[test]
    fn pareto_selects_smart_fast_and_other() {
        let mk = |id: &str, aa: f32, tps: u32| LocalModelChoice {
            id: id.into(),
            name: id.into(),
            filename: format!("{id}.gguf"),
            url: String::new(),
            size_bytes: 5_000_000_000,
            context_tokens: 32768,
            estimated_tps: tps,
            aa_score: aa,
            tag: String::new(),
            recommended: false,
        };
        let out = organize_pareto_choices(vec![
            mk("smart", 31.0, 22),
            mk("dominated", 19.0, 21),
            mk("fast-mid", 9.8, 69),
            mk("tiny", 6.8, 138),
        ]);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].tag, "Smart");
        assert_eq!(out[1].tag, "Balanced");
        assert_eq!(out[2].tag, "Fast");
        assert!(out[0].aa_score >= out[1].aa_score && out[1].aa_score >= out[2].aa_score);
        assert!(out[0].estimated_tps <= out[1].estimated_tps && out[1].estimated_tps <= out[2].estimated_tps);
    }

    #[test]
    fn parse_aa_fallback_scores_and_moe_tps() {
        let sample = r#"
            {"id":"1","release":{"slug":"gemma-4-31b","name":"Gemma 4 31B"},"name":"Gemma 4 31B (Reasoning)","shortName":"Gemma 4 31B","isOpenWeights":true,"parameters":30.7,"intelligenceIndex":null,"scores":{"aa-briefcase":378.14,"hle-diamond":0.072}}
            {"id":"2","release":{"slug":"muse-glimmer-1-5","name":"Muse Glimmer 1.5"},"name":"Muse Glimmer 1.5 (Xhigh)","isOpenWeights":true,"parameters":30,"intelligenceIndex":31.0}
        "#;
        let parsed = parse_aa_open_weights(sample, 40.0);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].name, "Muse Glimmer 1.5");
        assert_eq!(parsed[1].name, "Gemma 4 31B");
        assert!(parsed[1].aa_score > 4.0 && parsed[1].aa_score < 26.0);

        let dense_tps = estimate_tps_for_model("Apple M5 Max", 18_000_000_000, "Gemma 4 31B");
        let moe_tps = estimate_tps_for_model("Apple M5 Max", 18_000_000_000, "Qwen3.5 35B A3B");
        assert!(moe_tps > dense_tps * 2);
    }
}
