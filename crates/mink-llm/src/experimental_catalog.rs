use crate::catalog::{CURATED_MODELS, ModelKind};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpLocalModel {
    pub id: String,
    pub slug: String,
    pub name: String,
    pub creator: Option<String>,
    pub source: String, // "aa" | "curated" | "aa+curated"
    pub parameters_b: Option<f64>,
    /// Actual Artificial Analysis `intelligenceIndex` only — never estimated/fallback.
    pub aa_score: Option<f32>,
    /// Actual GGUF file size in bytes (from curated catalog or HF tree API), if known.
    pub size_bytes: Option<u64>,
    pub filename: Option<String>,
    pub quant: Option<String>,
    pub url: Option<String>,
    pub context_tokens: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpCloudModel {
    pub id: String,
    pub slug: String,
    pub name: String,
    pub creator: Option<String>,
    pub on_openrouter: bool,
    pub openrouter_id: Option<String>,
    /// Actual Artificial Analysis `intelligenceIndex` only — never estimated/fallback.
    pub aa_score: Option<f32>,
    pub context_length: Option<u64>,
    pub price_in_per_m: Option<f64>,
    pub price_out_per_m: Option<f64>,
    pub price_cache_read_per_m: Option<f64>,
    /// Blended (3*in + out) / 4 when both real input and output prices exist.
    pub price_blended_per_m: Option<f64>,
    pub pricing_source: Option<String>, // "aa" | "openrouter"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentalCatalog {
    pub fetched_at_ms: u64,
    pub aa_ok: bool,
    pub openrouter_ok: bool,
    pub aa_error: Option<String>,
    pub openrouter_error: Option<String>,
    pub local_models: Vec<ExpLocalModel>,
    pub cloud_models: Vec<ExpCloudModel>,
}

#[derive(Deserialize)]
struct AaObj {
    #[serde(default)]
    release: Option<AaRelease>,
    #[serde(default)]
    slug: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "shortName")]
    short_name: Option<String>,
    #[serde(default, rename = "modelCreatorName")]
    creator: Option<String>,
    #[serde(default, rename = "isOpenWeights")]
    is_open_weights: Option<bool>,
    #[serde(default)]
    parameters: Option<f64>,
    #[serde(default, rename = "intelligenceIndex")]
    intelligence_index: Option<f32>,
    #[serde(default, rename = "price1mInputTokens")]
    price_in: Option<f64>,
    #[serde(default, rename = "price1mOutputTokens")]
    price_out: Option<f64>,
}

#[derive(Deserialize)]
struct AaRelease {
    #[serde(default)]
    slug: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct OrResp {
    data: Vec<OrEntry>,
}

#[derive(Deserialize)]
struct OrEntry {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    context_length: Option<u64>,
    #[serde(default)]
    pricing: Option<OrPricing>,
}

#[derive(Deserialize)]
struct OrPricing {
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    completion: Option<String>,
    #[serde(default)]
    input_cache_read: Option<String>,
}

#[derive(Deserialize)]
struct HfHit {
    id: String,
}

#[derive(Deserialize)]
struct HfTreeEntry {
    path: String,
    #[serde(default)]
    size: u64,
}

/// Fetches raw live data from Artificial Analysis + OpenRouter without any estimated
/// fallback scores, guessed parameter sizes, or fabricated pricing/context numbers.
pub async fn discover_experimental_catalog(max_local_bytes: u64) -> ExperimentalCatalog {
    let client = reqwest::Client::builder()
        .user_agent("mink/0.2")
        .timeout(Duration::from_secs(12))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let aa_fut = async {
        match client
            .get("https://artificialanalysis.ai/leaderboards/models")
            .send()
            .await
        {
            Ok(resp) => match resp.error_for_status() {
                Ok(ok) => ok.text().await.map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        }
    };

    let or_fut = async {
        match client
            .get("https://openrouter.ai/api/v1/models")
            .send()
            .await
        {
            Ok(resp) => match resp.error_for_status() {
                Ok(ok) => ok.json::<OrResp>().await.map_err(|e| e.to_string()),
                Err(e) => Err(e.to_string()),
            },
            Err(e) => Err(e.to_string()),
        }
    };

    let (aa_res, or_res) = tokio::join!(aa_fut, or_fut);

    let (aa_ok, aa_error, aa_items) = match aa_res {
        Ok(html) => (true, None, parse_aa_objects(&html)),
        Err(err) => (false, Some(err), Vec::new()),
    };

    let (openrouter_ok, openrouter_error, or_items) = match or_res {
        Ok(resp) => (true, None, resp.data),
        Err(err) => (false, Some(err), Vec::new()),
    };

    let mut local_models = build_experimental_local(&client, &aa_items, max_local_bytes).await;
    local_models.sort_by(|a, b| match (b.aa_score, a.aa_score) {
        (Some(bs), Some(as_)) => bs
            .partial_cmp(&as_)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.name.cmp(&b.name)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.name.cmp(&b.name),
    });

    let mut cloud_models = build_experimental_cloud(&aa_items, &or_items);
    cloud_models.sort_by(|a, b| match (b.aa_score, a.aa_score) {
        (Some(bs), Some(as_)) => bs
            .partial_cmp(&as_)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| match (a.price_blended_per_m, b.price_blended_per_m) {
                (Some(ap), Some(bp)) => ap.partial_cmp(&bp).unwrap_or(std::cmp::Ordering::Equal),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => a.name.cmp(&b.name),
            }),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.name.cmp(&b.name),
    });

    let fetched_at_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    ExperimentalCatalog {
        fetched_at_ms,
        aa_ok,
        openrouter_ok,
        aa_error,
        openrouter_error,
        local_models,
        cloud_models,
    }
}

struct ParsedAa {
    slug: String,
    name: String,
    creator: Option<String>,
    is_open_weights: bool,
    parameters_b: Option<f64>,
    intelligence_index: Option<f32>,
    price_in: Option<f64>,
    price_out: Option<f64>,
}

fn parse_aa_objects(raw_html: &str) -> Vec<ParsedAa> {
    let unescaped = raw_html.replace("\\\"", "\"");
    let mut by_slug: HashMap<String, ParsedAa> = HashMap::new();
    let mut search_from = 0usize;

    while let Some(rel) = unescaped[search_from..].find("{\"id\":\"") {
        let start = search_from + rel;
        search_from = start + 6;
        let Some(slice) = extract_json_obj(&unescaped, start) else {
            continue;
        };
        let Ok(obj) = serde_json::from_str::<AaObj>(slice) else {
            continue;
        };
        let slug = obj
            .release
            .as_ref()
            .and_then(|r| r.slug.clone())
            .or(obj.slug)
            .filter(|s| !s.is_empty());
        let Some(slug) = slug else {
            continue;
        };
        let raw_name = obj
            .short_name
            .or(obj.release.and_then(|r| r.name))
            .or(obj.name)
            .unwrap_or_else(|| slug.clone());
        let name = strip_mode_parens(&raw_name);
        if name.is_empty() {
            continue;
        }
        let parameters_b = obj.parameters.filter(|v| v.is_finite() && *v > 0.0);
        let intelligence_index = obj.intelligence_index.filter(|v| v.is_finite() && *v > 0.0);
        let price_in = obj.price_in.filter(|v| v.is_finite() && *v >= 0.0);
        let price_out = obj.price_out.filter(|v| v.is_finite() && *v >= 0.0);

        let cand = ParsedAa {
            slug: slug.clone(),
            name,
            creator: obj.creator.filter(|s| !s.trim().is_empty()),
            is_open_weights: obj.is_open_weights.unwrap_or(false),
            parameters_b,
            intelligence_index,
            price_in,
            price_out,
        };

        by_slug
            .entry(slug)
            .and_modify(|existing| {
                // Keep the highest real intelligenceIndex variant per release slug.
                let replace_score = match (cand.intelligence_index, existing.intelligence_index) {
                    (Some(ci), Some(ei)) => ci > ei,
                    (Some(_), None) => true,
                    _ => false,
                };
                if replace_score {
                    existing.intelligence_index = cand.intelligence_index;
                    if cand.price_in.is_some() {
                        existing.price_in = cand.price_in;
                    }
                    if cand.price_out.is_some() {
                        existing.price_out = cand.price_out;
                    }
                }
                if existing.parameters_b.is_none() && cand.parameters_b.is_some() {
                    existing.parameters_b = cand.parameters_b;
                }
                if existing.creator.is_none() && cand.creator.is_some() {
                    existing.creator = cand.creator.clone();
                }
                if cand.is_open_weights {
                    existing.is_open_weights = true;
                }
            })
            .or_insert(cand);
    }

    by_slug.into_values().collect()
}

async fn build_experimental_local(
    client: &reqwest::Client,
    aa_items: &[ParsedAa],
    max_local_bytes: u64,
) -> Vec<ExpLocalModel> {
    let curated_chat: Vec<_> = CURATED_MODELS
        .iter()
        .filter(|m| m.kind == ModelKind::Chat)
        .collect();

    let mut out: Vec<ExpLocalModel> = Vec::new();
    let mut matched_curated: HashMap<&'static str, bool> = HashMap::new();
    let mut needs_hf: Vec<usize> = Vec::new();

    for aa in aa_items {
        if !aa.is_open_weights {
            continue;
        }
        // Only include live AA open-weights models that have a REAL intelligenceIndex.
        // Never invent scores from aa-briefcase / gdpval heuristics.
        let Some(score) = aa.intelligence_index else {
            continue;
        };
        let norm = normalize_slug(&aa.slug);
        let norm_name = normalize_slug(&aa.name);

        let cur_match = curated_chat.iter().copied().find(|c| {
            let cn = normalize_slug(c.display_name);
            let ci = normalize_slug(c.id);
            norm == cn || norm_name == cn || ci.starts_with(&norm)
        });

        if let Some(cur) = cur_match {
            matched_curated.insert(cur.id, true);
            out.push(ExpLocalModel {
                id: cur.id.to_string(),
                slug: aa.slug.clone(),
                name: aa.name.clone(),
                creator: aa.creator.clone(),
                source: "aa+curated".to_string(),
                parameters_b: aa.parameters_b,
                aa_score: Some(score),
                size_bytes: Some(cur.size_bytes),
                filename: Some(cur.filename.to_string()),
                quant: extract_quant(cur.filename),
                url: Some(cur.url.to_string()),
                context_tokens: Some(cur.context_tokens),
            });
        } else {
            let idx = out.len();
            out.push(ExpLocalModel {
                id: aa.slug.clone(),
                slug: aa.slug.clone(),
                name: aa.name.clone(),
                creator: aa.creator.clone(),
                source: "aa".to_string(),
                parameters_b: aa.parameters_b,
                aa_score: Some(score),
                size_bytes: None,
                filename: None,
                quant: None,
                url: None,
                context_tokens: None,
            });
            // Only query HF for models that could plausibly run locally (<= 160B params or unknown).
            if aa.parameters_b.is_none_or(|p| p <= 160.0) {
                needs_hf.push(idx);
            }
        }
    }

    // Resolve actual GGUF sizes from Hugging Face in parallel for AA open-weights models.
    // Cap at 16 concurrent lookups to keep refresh fast.
    let hf_futs = needs_hf.into_iter().take(16).map(|idx| {
        let name = out[idx].name.clone();
        let c = client.clone();
        async move {
            let res = resolve_hf_gguf_exact(&c, &name, max_local_bytes.max(32_000_000_000)).await;
            (idx, res)
        }
    });
    for (idx, found) in futures::future::join_all(hf_futs).await {
        if let Some((repo, path, size)) = found {
            let fname = path.rsplit('/').next().unwrap_or(&path).to_string();
            out[idx].quant = extract_quant(&fname);
            out[idx].filename = Some(fname);
            out[idx].size_bytes = Some(size);
            out[idx].url = Some(format!("https://huggingface.co/{repo}/resolve/main/{path}"));
        }
    }

    // Also include curated chat models whose AA score isn't live right now — with aa_score: None
    // so we NEVER display a stale hardcoded or guessed score alongside live AA scores.
    for cur in curated_chat {
        if matched_curated.contains_key(cur.id) {
            continue;
        }
        out.push(ExpLocalModel {
            id: cur.id.to_string(),
            slug: cur.id.to_string(),
            name: cur.display_name.to_string(),
            creator: None,
            source: "curated".to_string(),
            parameters_b: None,
            aa_score: None,
            size_bytes: Some(cur.size_bytes),
            filename: Some(cur.filename.to_string()),
            quant: extract_quant(cur.filename),
            url: Some(cur.url.to_string()),
            context_tokens: Some(cur.context_tokens),
        });
    }

    out
}

fn build_experimental_cloud(aa_items: &[ParsedAa], or_items: &[OrEntry]) -> Vec<ExpCloudModel> {
    let mut aa_by_norm: HashMap<String, &ParsedAa> = HashMap::new();
    for aa in aa_items {
        if aa.intelligence_index.is_some() {
            aa_by_norm.insert(normalize_slug(&aa.slug), aa);
        }
    }

    let mut seen_aa_norms: HashMap<String, bool> = HashMap::new();
    let mut out: Vec<ExpCloudModel> = Vec::new();

    for or in or_items {
        if or.id.contains(":batch")
            || or.id.contains(":free")
            || or.id.contains(":extended")
            || or.id.contains(":exacto")
            || or.id.contains(":nitro")
            || or.id.contains(":floor")
            || or.id.contains(":online")
            || or.id.contains(":thinking")
        {
            continue;
        }
        let suffix = or.id.split('/').nth(1).unwrap_or(&or.id);
        let norm = normalize_slug(suffix);
        let aa = aa_by_norm.get(&norm).copied();
        if aa.is_some() {
            seen_aa_norms.insert(norm.clone(), true);
        }

        let (or_in, or_out, or_cache) = parse_or_pricing(or.pricing.as_ref());
        // Skip clearly non-chat / zero-priced entries lacking both AA score and real pricing.
        if aa.is_none() && or_in.unwrap_or(0.0) <= 0.0 && or_out.unwrap_or(0.0) <= 0.0 {
            continue;
        }

        let creator = aa
            .and_then(|a| a.creator.clone())
            .or_else(|| or.id.split('/').next().map(|s| s.to_string()));
        let name = aa
            .map(|a| a.name.clone())
            .or_else(|| or.name.clone())
            .unwrap_or_else(|| or.id.clone());

        let (pin, pout, pricing_source) = if let Some(a) = aa {
            if a.price_in.is_some() && a.price_out.is_some() {
                (a.price_in, a.price_out, Some("aa".to_string()))
            } else if or_in.is_some() || or_out.is_some() {
                (or_in, or_out, Some("openrouter".to_string()))
            } else {
                (None, None, None)
            }
        } else if or_in.is_some() || or_out.is_some() {
            (or_in, or_out, Some("openrouter".to_string()))
        } else {
            (None, None, None)
        };

        let blended = match (pin, pout) {
            (Some(i), Some(o)) if i >= 0.0 && o >= 0.0 && (i > 0.0 || o > 0.0) => {
                Some((3.0 * i + o) / 4.0)
            }
            _ => None,
        };

        out.push(ExpCloudModel {
            id: format!("openrouter:{}", or.id),
            slug: or.id.clone(),
            name,
            creator,
            on_openrouter: true,
            openrouter_id: Some(or.id.clone()),
            aa_score: aa.and_then(|a| a.intelligence_index),
            context_length: or.context_length.filter(|v| *v > 0),
            price_in_per_m: pin,
            price_out_per_m: pout,
            price_cache_read_per_m: or_cache,
            price_blended_per_m: blended,
            pricing_source,
        });
    }

    // Include AA-scored models not matched on OpenRouter so we see the full AA cloud catalog.
    for aa in aa_items {
        let Some(score) = aa.intelligence_index else {
            continue;
        };
        let norm = normalize_slug(&aa.slug);
        if seen_aa_norms.contains_key(&norm) {
            continue;
        }
        let blended = match (aa.price_in, aa.price_out) {
            (Some(i), Some(o)) if i >= 0.0 && o >= 0.0 && (i > 0.0 || o > 0.0) => {
                Some((3.0 * i + o) / 4.0)
            }
            _ => None,
        };
        out.push(ExpCloudModel {
            id: format!("aa:{}", aa.slug),
            slug: aa.slug.clone(),
            name: aa.name.clone(),
            creator: aa.creator.clone(),
            on_openrouter: false,
            openrouter_id: None,
            aa_score: Some(score),
            context_length: None,
            price_in_per_m: aa.price_in,
            price_out_per_m: aa.price_out,
            price_cache_read_per_m: None,
            price_blended_per_m: blended,
            pricing_source: if aa.price_in.is_some() || aa.price_out.is_some() {
                Some("aa".to_string())
            } else {
                None
            },
        });
    }

    out
}

fn parse_or_pricing(pricing: Option<&OrPricing>) -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some(p) = pricing else {
        return (None, None, None);
    };
    let parse = |opt: &Option<String>| -> Option<f64> {
        let raw = opt.as_deref()?;
        let v = raw.parse::<f64>().ok()?;
        if v.is_finite() && v >= 0.0 {
            Some(v * 1e6)
        } else {
            None
        }
    };
    (parse(&p.prompt), parse(&p.completion), parse(&p.input_cache_read))
}

async fn resolve_hf_gguf_exact(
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
            ("limit", "4"),
        ])
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut hits: Vec<HfHit> = resp.json().await.ok()?;
    hits.sort_by_key(|h| {
        let lower = h.id.to_lowercase();
        if lower.starts_with("unsloth/") {
            0
        } else if lower.starts_with("ggml-org/") {
            1
        } else if lower.starts_with("bartowski/") {
            2
        } else if lower.starts_with("lmstudio-community/") {
            3
        } else {
            4
        }
    });

    for hit in hits.into_iter().take(3) {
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
        if let Some((path, size)) = crate::aa_lookup::pick_best_gguf(&pairs, max_bytes) {
            return Some((hit.id, path, size));
        }
    }
    None
}

fn extract_quant(filename: &str) -> Option<String> {
    let u = filename.to_uppercase();
    for q in [
        "UD-Q4_K_XL",
        "UD-IQ4_NL",
        "UD-IQ4_XS",
        "UD-Q3_K_XL",
        "Q5_K_M",
        "Q4_K_XL",
        "Q4_K_M",
        "Q4_K_S",
        "IQ4_NL",
        "IQ4_XS",
        "Q3_K_XL",
        "Q3_K_M",
        "Q8_0",
    ] {
        if u.contains(q) {
            return Some(q.to_string());
        }
    }
    None
}

fn extract_json_obj(s: &str, start: usize) -> Option<&str> {
    let bytes = s.as_bytes();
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

fn strip_mode_parens(name: &str) -> String {
    if let Some(idx) = name.rfind(" (")
        && name.ends_with(')')
    {
        return name[..idx].trim().to_string();
    }
    name.trim().to_string()
}

fn normalize_slug(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_aa_objects_never_fabricates_intelligence_index() {
        let sample = r#"{"id":"1","release":{"slug":"gemma-4-31b","name":"Gemma 4 31B"},"name":"Gemma 4 31B (Reasoning)","shortName":"Gemma 4 31B","isOpenWeights":true,"parameters":30.7,"intelligenceIndex":null,"scores":{"aa-briefcase":378.14,"hle-diamond":0.072}}{"id":"2","release":{"slug":"muse-glimmer-1-5","name":"Muse Glimmer 1.5"},"name":"Muse Glimmer 1.5 (Xhigh)","shortName":"Muse Glimmer 1.5","modelCreatorName":"Meta","isOpenWeights":true,"parameters":30,"intelligenceIndex":31.0}"#;
        let parsed = parse_aa_objects(sample);
        let gemma = parsed.iter().find(|m| m.slug == "gemma-4-31b").unwrap();
        assert_eq!(gemma.intelligence_index, None);
        let muse = parsed.iter().find(|m| m.slug == "muse-glimmer-1-5").unwrap();
        assert_eq!(muse.intelligence_index, Some(31.0));
        assert_eq!(muse.parameters_b, Some(30.0));
        assert_eq!(muse.creator.as_deref(), Some("Meta"));
    }

    #[test]
    fn build_experimental_cloud_keeps_unscored_openrouter_models_honest() {
        let aa = vec![ParsedAa {
            slug: "claude-sonnet-4".into(),
            name: "Claude Sonnet 4".into(),
            creator: Some("Anthropic".into()),
            is_open_weights: false,
            parameters_b: None,
            intelligence_index: Some(44.2),
            price_in: Some(3.0),
            price_out: Some(15.0),
        }];
        let or = vec![
            OrEntry {
                id: "anthropic/claude-sonnet-4".into(),
                name: Some("Claude Sonnet 4".into()),
                context_length: Some(200_000),
                pricing: Some(OrPricing {
                    prompt: Some("0.000003".into()),
                    completion: Some("0.000015".into()),
                    input_cache_read: Some("0.0000003".into()),
                }),
            },
            OrEntry {
                id: "acme/unscored-model".into(),
                name: Some("Acme Unscored".into()),
                context_length: Some(128_000),
                pricing: Some(OrPricing {
                    prompt: Some("0.000001".into()),
                    completion: Some("0.000002".into()),
                    input_cache_read: None,
                }),
            },
        ];
        let out = build_experimental_cloud(&aa, &or);
        assert_eq!(out.len(), 2);
        let claude = out.iter().find(|m| m.openrouter_id.as_deref() == Some("anthropic/claude-sonnet-4")).unwrap();
        assert_eq!(claude.aa_score, Some(44.2));
        assert_eq!(claude.context_length, Some(200_000));
        assert_eq!(claude.price_cache_read_per_m, Some(0.3));
        assert_eq!(claude.price_blended_per_m, Some(6.0));
        let unscored = out.iter().find(|m| m.openrouter_id.as_deref() == Some("acme/unscored-model")).unwrap();
        assert_eq!(unscored.aa_score, None);
        assert_eq!(unscored.price_blended_per_m, Some(1.25));
    }
}
