use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CloudModelChoice {
    pub id: String,
    pub provider: String,
    pub model_id: String,
    pub name: String,
    pub creator: String,
    pub aa_score: f32,
    pub price_per_m: f64,
    #[serde(default)]
    pub price_in_per_m: f64,
    #[serde(default)]
    pub price_out_per_m: f64,
    #[serde(default)]
    pub price_cache_read_per_m: f64,
    pub tag: String,
    pub recommended: bool,
}

#[derive(Deserialize)]
struct OrModelsResp {
    data: Vec<OrModelEntry>,
}

#[derive(Deserialize)]
struct OrModelEntry {
    id: String,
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
struct AaCloudObj {
    #[serde(default)]
    release: Option<AaRelease>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default, rename = "shortName")]
    short_name: Option<String>,
    #[serde(default, rename = "modelCreatorName")]
    creator: Option<String>,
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
}

pub async fn discover_cloud_catalog() -> (Vec<CloudModelChoice>, bool) {
    let client = reqwest::Client::builder()
        .user_agent("mink/0.1")
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());

    let aa_fut = async {
        client
            .get("https://artificialanalysis.ai/leaderboards/models")
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .text()
            .await
            .ok()
    };
    let or_fut = async {
        client
            .get("https://openrouter.ai/api/v1/models")
            .send()
            .await
            .ok()?
            .error_for_status()
            .ok()?
            .json::<OrModelsResp>()
            .await
            .ok()
    };

    let (aa_html_opt, or_resp_opt) = tokio::join!(aa_fut, or_fut);
    let mut synced_live = false;
    let mut out = Vec::new();

    if let (Some(aa_html), Some(or_resp)) = (aa_html_opt, or_resp_opt) {
        let mut or_by_slug: HashMap<String, (String, f64, f64, f64, f64)> = HashMap::new();
        for m in or_resp.data {
            if m.id.contains(":batch") || m.id.contains(":free") || m.id.contains(":extended") {
                continue;
            }
            let suffix = m.id.split('/').nth(1).unwrap_or(&m.id);
            let norm = normalize_slug(suffix);
            let (pin, pout, pcache) = m
                .pricing
                .as_ref()
                .map(|p| {
                    let pi = p.prompt.as_deref().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) * 1e6;
                    let po = p.completion.as_deref().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0) * 1e6;
                    let pc = p
                        .input_cache_read
                        .as_deref()
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|v| v.is_finite() && *v >= 0.0)
                        .unwrap_or(0.0)
                        * 1e6;
                    (pi, po, pc)
                })
                .unwrap_or((0.0, 0.0, 0.0));
            let blended = (3.0 * pin + pout) / 4.0;
            if blended > 0.0 {
                or_by_slug
                    .entry(norm)
                    .or_insert((m.id, blended, pin, pout, pcache));
            }
        }

        let aa_models = parse_aa_cloud_models(&aa_html);
        if !aa_models.is_empty() {
            synced_live = true;
        }
        for aa in aa_models {
            let norm_slug = normalize_slug(&aa.slug);
            let Some((or_id, or_price, or_in, or_out, or_cache)) = or_by_slug.get(&norm_slug) else {
                continue;
            };
            let price = if aa.price_per_m > 0.0 {
                aa.price_per_m
            } else {
                *or_price
            };
            let (price_in, price_out) = if aa.price_in_per_m > 0.0 || aa.price_out_per_m > 0.0 {
                (aa.price_in_per_m, aa.price_out_per_m)
            } else {
                (*or_in, *or_out)
            };
            out.push(CloudModelChoice {
                id: format!("openrouter:{or_id}"),
                provider: "openrouter".into(),
                model_id: or_id.clone(),
                name: aa.name.clone(),
                creator: aa.creator.clone(),
                aa_score: aa.aa_score,
                price_per_m: price,
                price_in_per_m: price_in,
                price_out_per_m: price_out,
                price_cache_read_per_m: *or_cache,
                tag: String::new(),
                recommended: false,
            });

            let suffix = or_id.split('/').nth(1).unwrap_or(or_id);
            match aa.creator.as_str() {
                "OpenAI" => out.push(CloudModelChoice {
                    id: format!("openai:{suffix}"),
                    provider: "openai".into(),
                    model_id: suffix.to_string(),
                    name: aa.name.clone(),
                    creator: aa.creator.clone(),
                    aa_score: aa.aa_score,
                    price_per_m: price,
                    price_in_per_m: price_in,
                    price_out_per_m: price_out,
                    price_cache_read_per_m: *or_cache,
                    tag: String::new(),
                    recommended: false,
                }),
                "Anthropic" => {
                    let ant_id = suffix.replace('.', "-");
                    out.push(CloudModelChoice {
                        id: format!("anthropic:{ant_id}"),
                        provider: "anthropic".into(),
                        model_id: ant_id,
                        name: aa.name.clone(),
                        creator: aa.creator.clone(),
                        aa_score: aa.aa_score,
                        price_per_m: price,
                        price_in_per_m: price_in,
                        price_out_per_m: price_out,
                        price_cache_read_per_m: *or_cache,
                        tag: String::new(),
                        recommended: false,
                    });
                }
                "Google" => out.push(CloudModelChoice {
                    id: format!("gemini:{suffix}"),
                    provider: "gemini".into(),
                    model_id: suffix.to_string(),
                    name: aa.name.clone(),
                    creator: aa.creator.clone(),
                    aa_score: aa.aa_score,
                    price_per_m: price,
                    price_in_per_m: price_in,
                    price_out_per_m: price_out,
                    price_cache_read_per_m: *or_cache,
                    tag: String::new(),
                    recommended: false,
                }),
                _ => {}
            }
        }
    }

    for fb in curated_cloud_fallbacks() {
        if !out.iter().any(|c| c.id == fb.id) {
            out.push(fb);
        }
    }

    (out, synced_live)
}

pub fn select_cloud_choices(
    catalog: &[CloudModelChoice],
    connected_providers: &[String],
) -> Vec<CloudModelChoice> {
    let filtered: Vec<CloudModelChoice> = if connected_providers.is_empty() {
        catalog.to_vec()
    } else {
        catalog
            .iter()
            .filter(|c| connected_providers.iter().any(|p| p == &c.provider))
            .cloned()
            .collect()
    };
    if filtered.is_empty() {
        return Vec::new();
    }

    // Deduplicate by normalized name, preferring direct providers over openrouter
    let mut by_name: HashMap<String, CloudModelChoice> = HashMap::new();
    for c in filtered {
        let key = c.name.to_lowercase();
        by_name
            .entry(key)
            .and_modify(|existing| {
                let c_direct = c.provider != "openrouter";
                let e_direct = existing.provider != "openrouter";
                if (c_direct && !e_direct)
                    || (c_direct == e_direct
                        && (c.aa_score > existing.aa_score
                            || (c.aa_score == existing.aa_score
                                && c.price_per_m < existing.price_per_m)))
                {
                    *existing = c.clone();
                }
            })
            .or_insert(c);
    }

    let mut pool: Vec<CloudModelChoice> = by_name.into_values().collect();
    pool.sort_by(|a, b| {
        b.aa_score
            .partial_cmp(&a.aa_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.price_per_m
                    .partial_cmp(&b.price_per_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    // Upper price cap: avoid $60-$150/M extremes when >=3 sensible <=$15/M models exist
    let under_cap: Vec<CloudModelChoice> = pool
        .iter()
        .filter(|c| c.price_per_m <= 15.0)
        .cloned()
        .collect();
    if under_cap.len() >= 3 {
        pool = under_cap;
    }

    // Drop extreme top outlier if >3x runner-up price for <2.0 extra AA points
    if pool.len() >= 3
        && pool[0].price_per_m > pool[1].price_per_m * 3.0
        && (pool[0].aa_score - pool[1].aa_score) < 2.0
    {
        pool.remove(0);
    }

    // Lower intelligence floor: keep >= 50% of top AA score when >= 3 models qualify
    let top_aa = pool.first().map(|c| c.aa_score).unwrap_or(0.0);
    let capable: Vec<CloudModelChoice> = pool
        .iter()
        .filter(|c| c.aa_score >= top_aa * 0.50)
        .cloned()
        .collect();
    if capable.len() >= 3 {
        pool = capable;
    }

    let pareto = |price_slack: f64| -> Vec<CloudModelChoice> {
        pool.iter()
            .filter(|b| {
                !pool.iter().any(|a| {
                    a.id != b.id
                        && a.aa_score >= b.aa_score
                        && a.price_per_m <= b.price_per_m * price_slack
                        && (a.aa_score > b.aa_score || a.price_per_m < b.price_per_m)
                })
            })
            .cloned()
            .collect()
    };

    let mut frontier = pareto(1.05);
    if frontier.len() < 5 && pool.len() > frontier.len() {
        let strict = pareto(1.0);
        if strict.len() > frontier.len() {
            frontier = strict;
        }
    }
    if frontier.is_empty() {
        frontier = pool.clone();
    }
    frontier.sort_by(|a, b| {
        b.aa_score
            .partial_cmp(&a.aa_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.price_per_m
                    .partial_cmp(&a.price_per_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    if frontier.len() == 1 {
        let mut only = frontier[0].clone();
        only.tag = "Smart".into();
        only.recommended = true;
        return vec![only];
    }

    let mut selected = if frontier.len() >= 5 {
        let n = frontier.len();
        let smartest = frontier[0].clone();
        let cheapest = frontier[n - 1].clone();

        // Pick Balanced as the best knee in the middle, leaving room for Smart above and Cheap below
        let balanced_rel = pick_knee_idx(&frontier[2..n - 2], &smartest, &cheapest).unwrap_or(0);
        let balanced_idx = 2 + balanced_rel;
        let balanced = frontier[balanced_idx].clone();

        let smart_rel = pick_knee_idx(&frontier[1..balanced_idx], &smartest, &balanced).unwrap_or(0);
        let smart = frontier[1 + smart_rel].clone();

        let cheap_rel =
            pick_knee_idx(&frontier[balanced_idx + 1..n - 1], &balanced, &cheapest).unwrap_or(0);
        let cheap = frontier[balanced_idx + 1 + cheap_rel].clone();

        vec![smartest, smart, balanced, cheap, cheapest]
    } else {
        // Fewer than 5 frontier models: keep all frontier models and supplement from pool across price gaps
        let mut picks = frontier.clone();
        picks.sort_by(|a, b| {
            b.price_per_m
                .partial_cmp(&a.price_per_m)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.aa_score
                        .partial_cmp(&a.aa_score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        while picks.len() < 5 && picks.len() < pool.len() {
            let unused: Vec<CloudModelChoice> = pool
                .iter()
                .filter(|c| !picks.iter().any(|p| p.id == c.id))
                .cloned()
                .collect();
            if unused.is_empty() {
                break;
            }

            // Fill the largest log-price gap between adjacent picks that has an unused candidate
            let mut best_gap = -1.0_f64;
            let mut next_pick: Option<CloudModelChoice> = None;
            for pair in picks.windows(2) {
                let hi = &pair[0];
                let lo = &pair[1];
                let in_gap: Vec<CloudModelChoice> = unused
                    .iter()
                    .filter(|c| c.price_per_m <= hi.price_per_m && c.price_per_m >= lo.price_per_m)
                    .cloned()
                    .collect();
                if in_gap.is_empty() {
                    continue;
                }
                let gap = (hi.price_per_m.max(0.005).ln() - lo.price_per_m.max(0.005).ln()).abs();
                if gap > best_gap {
                    best_gap = gap;
                    if let Some(idx) = pick_knee_idx(&in_gap, hi, lo) {
                        next_pick = Some(in_gap[idx].clone());
                    }
                }
            }

            let chosen = next_pick.unwrap_or_else(|| unused[0].clone());
            picks.push(chosen);
            picks.sort_by(|a, b| {
                b.price_per_m
                    .partial_cmp(&a.price_per_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| {
                        b.aa_score
                            .partial_cmp(&a.aa_score)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            });
        }
        picks
    };

    selected.sort_by(|a, b| {
        b.aa_score
            .partial_cmp(&a.aa_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.price_per_m
                    .partial_cmp(&a.price_per_m)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let tags = match selected.len() {
        5 => ["Smartest", "Smart", "Balanced", "Cheap", "Cheapest"].as_slice(),
        4 => ["Smartest", "Smart", "Balanced", "Cheap"].as_slice(),
        3 => ["Smart", "Balanced", "Cheap"].as_slice(),
        2 => ["Smart", "Cheap"].as_slice(),
        _ => ["Smart"].as_slice(),
    };
    for (idx, c) in selected.iter_mut().enumerate() {
        c.tag = tags[idx].to_string();
        c.recommended = c.tag == "Smart";
    }
    selected
}

fn pick_knee_idx(
    candidates: &[CloudModelChoice],
    high: &CloudModelChoice,
    low: &CloudModelChoice,
) -> Option<usize> {
    let min_aa = low.aa_score;
    let max_aa = high.aa_score;
    let min_lp = low.price_per_m.max(0.005).ln();
    let max_lp = high.price_per_m.max(0.005).ln();
    candidates
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let score = |c: &CloudModelChoice| {
                let na =
                    0.1 + 0.9 * ((c.aa_score - min_aa) / (max_aa - min_aa).max(0.01)).clamp(0.0, 1.0);
                let lp = c.price_per_m.max(0.005).ln();
                let np = 0.1 + 0.9 * ((max_lp - lp) / (max_lp - min_lp).max(0.01)).clamp(0.0, 1.0);
                (na * (np as f32)).sqrt()
            };
            score(a)
                .partial_cmp(&score(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(idx, _)| idx)
}

struct ParsedAaCloud {
    slug: String,
    name: String,
    creator: String,
    aa_score: f32,
    price_per_m: f64,
    price_in_per_m: f64,
    price_out_per_m: f64,
}

fn parse_aa_cloud_models(raw_html: &str) -> Vec<ParsedAaCloud> {
    let unescaped = raw_html.replace("\\\"", "\"");
    let mut by_slug: HashMap<String, ParsedAaCloud> = HashMap::new();
    let mut search_from = 0;
    while let Some(rel) = unescaped[search_from..].find(r#"{"id":"#) {
        let start = search_from + rel;
        search_from = start + 6;
        let Some(slice) = extract_json_obj(&unescaped, start) else {
            continue;
        };
        let Ok(obj) = serde_json::from_str::<AaCloudObj>(slice) else {
            continue;
        };
        let (Some(ii), Some(pin), Some(pout)) = (obj.intelligence_index, obj.price_in, obj.price_out) else {
            continue;
        };
        let blended = (3.0 * pin + pout) / 4.0;
        if blended <= 0.0 {
            continue;
        }
        let Some(slug) = obj.release.and_then(|r| r.slug).filter(|s| !s.is_empty()) else {
            continue;
        };
        let raw_name = obj.short_name.or(obj.name).unwrap_or_else(|| slug.clone());
        let name = strip_mode_parens(&raw_name);
        let creator = obj.creator.unwrap_or_default();
        let cand = ParsedAaCloud {
            slug: slug.clone(),
            name,
            creator,
            aa_score: ii,
            price_per_m: blended,
            price_in_per_m: pin,
            price_out_per_m: pout,
        };
        by_slug
            .entry(slug)
            .and_modify(|e| {
                if cand.aa_score > e.aa_score {
                    *e = ParsedAaCloud {
                        slug: cand.slug.clone(),
                        name: cand.name.clone(),
                        creator: cand.creator.clone(),
                        aa_score: cand.aa_score,
                        price_per_m: cand.price_per_m,
                        price_in_per_m: cand.price_in_per_m,
                        price_out_per_m: cand.price_out_per_m,
                    };
                }
            })
            .or_insert(cand);
    }
    let mut out: Vec<ParsedAaCloud> = by_slug.into_values().collect();
    out.sort_by(|a, b| {
        b.aa_score
            .partial_cmp(&a.aa_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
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

fn curated_cloud_fallbacks() -> Vec<CloudModelChoice> {
    let mk = |provider: &str, model_id: &str, name: &str, creator: &str, aa: f32, price: f64| {
        CloudModelChoice {
            id: format!("{provider}:{model_id}"),
            provider: provider.into(),
            model_id: model_id.into(),
            name: name.into(),
            creator: creator.into(),
            aa_score: aa,
            price_per_m: price,
            price_in_per_m: 0.0,
            price_out_per_m: 0.0,
            price_cache_read_per_m: 0.0,
            tag: String::new(),
            recommended: false,
        }
    };
    vec![
        mk("anthropic", "claude-opus-5-5", "Claude Opus 5.5", "Anthropic", 55.1, 8.00),
        mk("anthropic", "claude-sonnet-5-5", "Claude Sonnet 5.5", "Anthropic", 52.0, 4.00),
        mk("anthropic", "claude-haiku-5-5", "Claude Haiku 5.5", "Anthropic", 36.0, 0.20),
        mk("openai", "gpt-6.2-sol", "GPT-6.2 Sol", "OpenAI", 53.8, 4.00),
        mk("openai", "gpt-6.1-terra", "GPT-6.1 Terra", "OpenAI", 47.0, 2.00),
        mk("openai", "gpt-4o-mini", "GPT-4o Mini", "OpenAI", 32.0, 0.25),
        mk("gemini", "gemini-4-neon", "Gemini 4 Neon", "Google", 59.1, 6.00),
        mk("gemini", "gemini-helium", "Gemini Helium", "Google", 54.8, 3.00),
        mk("gemini", "gemini-2.5-flash", "Gemini 2.5 Flash", "Google", 38.0, 0.30),
        mk("openrouter", "anthropic/claude-opus-5.5", "Claude Opus 5.5", "Anthropic", 55.1, 8.00),
        mk("openrouter", "anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5", "Anthropic", 52.0, 4.00),
        mk("openrouter", "google/gemini-helium", "Gemini Helium", "Google", 54.8, 3.00),
        mk("openrouter", "openai/gpt-6.1-terra", "GPT-6.1 Terra", "OpenAI", 47.0, 2.00),
        mk("openrouter", "anthropic/claude-haiku-5.5", "Claude Haiku 5.5", "Anthropic", 36.0, 0.20),
    ]
}
