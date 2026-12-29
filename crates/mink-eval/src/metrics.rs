use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMeta {
    pub timestamp: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_dirty: Option<bool>,
    pub model: String,
    pub dataset: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tasks_file: Option<String>,
    pub task_count: usize,
    pub context_tokens: usize,
    pub max_rounds: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub timeout_secs: u64,
    pub test_timeout_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cargo_target_dir: Option<String>,
    pub host_os: String,
    pub host_arch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_mode: Option<String>,
    pub process_path: String,
}

pub fn meta_path_for(out_jsonl: &Path) -> PathBuf {
    let mut name = out_jsonl
        .file_stem()
        .unwrap_or_else(|| out_jsonl.as_os_str())
        .to_os_string();
    name.push(".meta.json");
    match out_jsonl.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

pub fn write_meta(path: &Path, meta: &RunMeta) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir {}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(meta)?;
    std::fs::write(path, json)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

pub fn read_meta(path: &Path) -> Option<RunMeta> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn format_meta_diff(base: &RunMeta, cand: &RunMeta) -> Option<String> {
    let mut lines = Vec::new();
    let mut cmp_field = |label: &str, b: String, c: String| {
        if b != c {
            lines.push(format!("  {label}: {b} -> {c}"));
        }
    };

    cmp_field(
        "git_commit",
        base.git_commit.clone().unwrap_or_else(|| "unknown".into()),
        cand.git_commit.clone().unwrap_or_else(|| "unknown".into()),
    );
    cmp_field("model", base.model.clone(), cand.model.clone());
    cmp_field("ctx", base.context_tokens.to_string(), cand.context_tokens.to_string());
    cmp_field("max_rounds", base.max_rounds.to_string(), cand.max_rounds.to_string());
    cmp_field("max_tokens", base.max_tokens.to_string(), cand.max_tokens.to_string());
    cmp_field("temp", format!("{}", base.temperature), format!("{}", cand.temperature));
    cmp_field("timeout_secs", base.timeout_secs.to_string(), cand.timeout_secs.to_string());
    cmp_field(
        "power_mode",
        base.power_mode.clone().unwrap_or_else(|| "unknown".into()),
        cand.power_mode.clone().unwrap_or_else(|| "unknown".into()),
    );
    cmp_field("process_path", base.process_path.clone(), cand.process_path.clone());

    if lines.is_empty() {
        None
    } else {
        Some(format!("Environment/config differences:\n{}\n", lines.join("\n")))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskResult {
    pub task_id: String,
    pub language: String,
    pub model: String,
    pub timestamp: DateTime<Utc>,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub wall_secs: f64,
    pub test_secs: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tok_per_sec: Option<f32>,
    pub rounds: usize,
    pub tool_calls: usize,
    pub tool_errors: usize,
    pub edit_calls: usize,
    pub edit_failures: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_prompt_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_hit_rate: Option<f64>,
    pub compactions: u32,
    pub diff_bytes: usize,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub verify_tail: String,
}

#[derive(Debug, Clone)]
pub struct SuiteSummary {
    pub total: usize,
    pub passed: usize,
    pub timed_out: usize,
    pub max_rounds_hit: usize,
    pub errors: usize,
    pub pass_rate: f64,
    pub avg_wall_secs: f64,
    pub avg_prefill_secs: Option<f64>,
    pub avg_decode_secs: Option<f64>,
    pub avg_tool_secs: Option<f64>,
    pub avg_test_secs: f64,
    pub avg_tok_per_sec: Option<f64>,
    pub avg_rounds: f64,
    pub avg_tool_calls: f64,
    pub total_tool_errors: usize,
    pub total_edit_calls: usize,
    pub total_edit_failures: usize,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub avg_kv_hit_rate: Option<f64>,
    pub total_compactions: u32,
    pub by_lang: BTreeMap<String, (usize, usize)>,
}

pub fn append_jsonl(path: &Path, result: &TaskResult) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create dir {}", parent.display()))?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    let line = serde_json::to_string(result)?;
    writeln!(file, "{line}")?;
    Ok(())
}

pub fn read_jsonl(path: &Path) -> Result<Vec<TaskResult>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: TaskResult = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL at {}:{}", path.display(), idx + 1))?;
        out.push(rec);
    }
    Ok(out)
}

pub fn completed_task_ids(path: &Path) -> HashSet<String> {
    if !path.exists() {
        return HashSet::new();
    }
    read_jsonl(path)
        .unwrap_or_default()
        .into_iter()
        .map(|r| r.task_id)
        .collect()
}

/// Keep the latest record per `task_id` (useful after `--resume` reruns).
pub fn dedup_latest(records: Vec<TaskResult>) -> Vec<TaskResult> {
    let mut map: BTreeMap<String, TaskResult> = BTreeMap::new();
    for r in records {
        map.insert(r.task_id.clone(), r);
    }
    map.into_values().collect()
}

pub fn summarize(records: &[TaskResult]) -> SuiteSummary {
    let total = records.len();
    let passed = records.iter().filter(|r| r.passed).count();
    let timed_out = records.iter().filter(|r| r.timed_out).count();
    let max_rounds_hit = records
        .iter()
        .filter(|r| r.stop_reason.as_deref() == Some("max_rounds"))
        .count();
    let errors = records.iter().filter(|r| r.error.is_some()).count();
    let sum_wall: f64 = records.iter().map(|r| r.wall_secs).sum();
    let sum_test: f64 = records.iter().map(|r| r.test_secs).sum();
    let sum_rounds: usize = records.iter().map(|r| r.rounds).sum();
    let sum_tools: usize = records.iter().map(|r| r.tool_calls).sum();
    let total_tool_errors: usize = records.iter().map(|r| r.tool_errors).sum();
    let total_edit_calls: usize = records.iter().map(|r| r.edit_calls).sum();
    let total_edit_failures: usize = records.iter().map(|r| r.edit_failures).sum();
    let total_prompt_tokens: usize = records.iter().map(|r| r.prompt_tokens).sum();
    let total_completion_tokens: usize = records.iter().map(|r| r.completion_tokens).sum();
    let total_compactions: u32 = records.iter().map(|r| r.compactions).sum();

    let opt_avg = |vals: Vec<f64>| {
        if vals.is_empty() {
            None
        } else {
            Some(vals.iter().sum::<f64>() / vals.len() as f64)
        }
    };
    let avg_prefill_secs = opt_avg(records.iter().filter_map(|r| r.prefill_secs).collect());
    let avg_decode_secs = opt_avg(records.iter().filter_map(|r| r.decode_secs).collect());
    let avg_tool_secs = opt_avg(records.iter().filter_map(|r| r.tool_secs).collect());
    let avg_tok_per_sec = opt_avg(
        records
            .iter()
            .filter_map(|r| r.tok_per_sec.map(|v| v as f64))
            .collect(),
    );

    let kv_samples: Vec<f64> = records.iter().filter_map(|r| r.kv_hit_rate).collect();
    let avg_kv_hit_rate = opt_avg(kv_samples);

    let mut by_lang: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for r in records {
        let entry = by_lang.entry(r.language.clone()).or_insert((0, 0));
        entry.1 += 1;
        if r.passed {
            entry.0 += 1;
        }
    }

    let denom = total.max(1) as f64;
    SuiteSummary {
        total,
        passed,
        timed_out,
        max_rounds_hit,
        errors,
        pass_rate: (passed as f64 / denom) * 100.0,
        avg_wall_secs: sum_wall / denom,
        avg_prefill_secs,
        avg_decode_secs,
        avg_tool_secs,
        avg_test_secs: sum_test / denom,
        avg_tok_per_sec,
        avg_rounds: sum_rounds as f64 / denom,
        avg_tool_calls: sum_tools as f64 / denom,
        total_tool_errors,
        total_edit_calls,
        total_edit_failures,
        total_prompt_tokens,
        total_completion_tokens,
        avg_kv_hit_rate,
        total_compactions,
        by_lang,
    }
}

pub fn format_summary(label: &str, s: &SuiteSummary) -> String {
    let kv = s
        .avg_kv_hit_rate
        .map(|v| format!("{:.1}%", v * 100.0))
        .unwrap_or_else(|| "n/a".to_string());
    let edit_err_pct = if s.total_edit_calls > 0 {
        format!(
            "{}/{} ({:.1}%)",
            s.total_edit_failures,
            s.total_edit_calls,
            (s.total_edit_failures as f64 / s.total_edit_calls as f64) * 100.0
        )
    } else {
        "0/0".to_string()
    };
    let tps = s
        .avg_tok_per_sec
        .map(|v| format!(" | Avg tok/s: {v:.1}"))
        .unwrap_or_default();
    let breakdown = match (s.avg_prefill_secs, s.avg_decode_secs, s.avg_tool_secs) {
        (Some(p), Some(d), Some(t)) => format!(
            "Timing avg:  prefill {p:.1}s | decode {d:.1}s | tools {t:.1}s | test {:.1}s\n",
            s.avg_test_secs
        ),
        _ => String::new(),
    };
    let max_r = if s.max_rounds_hit > 0 {
        format!(", max_rounds: {}", s.max_rounds_hit)
    } else {
        String::new()
    };
    let mut out = format!(
        "=== {label} ===\n\
         Pass rate:   {}/{} ({:.1}%)  [timeouts: {}{}, errors: {}]\n\
         Avg wall:    {:.1}s{} | Avg rounds: {:.1} | Avg tools: {:.1}\n\
         {breakdown}\
         Tool errors: {} | Edit failures: {} | Compactions: {}\n\
         Tokens:      {} prompt / {} completion | KV hit: {}\n",
        s.passed,
        s.total,
        s.pass_rate,
        s.timed_out,
        max_r,
        s.errors,
        s.avg_wall_secs,
        tps,
        s.avg_rounds,
        s.avg_tool_calls,
        s.total_tool_errors,
        edit_err_pct,
        s.total_compactions,
        s.total_prompt_tokens,
        s.total_completion_tokens,
        kv,
    );
    if !s.by_lang.is_empty() {
        out.push_str("By language: ");
        let parts: Vec<String> = s
            .by_lang
            .iter()
            .map(|(lang, (p, n))| format!("{lang} {p}/{n}"))
            .collect();
        out.push_str(&parts.join(" | "));
        out.push('\n');
    }
    out
}

#[derive(Debug, Clone)]
pub struct PairComparison {
    pub shared: usize,
    pub base_passed: usize,
    pub cand_passed: usize,
    pub gained: Vec<String>,
    pub regressed: Vec<String>,
    pub delta_pass_pct: f64,
    pub delta_avg_wall: f64,
    pub delta_avg_rounds: f64,
    pub delta_avg_tokens: f64,
    pub delta_tool_errors: isize,
    pub delta_edit_failures: isize,
}

pub fn compare_runs(baseline: &[TaskResult], candidate: &[TaskResult]) -> PairComparison {
    let base_map: BTreeMap<&str, &TaskResult> =
        baseline.iter().map(|r| (r.task_id.as_str(), r)).collect();
    let cand_map: BTreeMap<&str, &TaskResult> =
        candidate.iter().map(|r| (r.task_id.as_str(), r)).collect();

    let mut shared_pairs = Vec::new();
    for (id, b) in &base_map {
        if let Some(c) = cand_map.get(id) {
            shared_pairs.push((*b, *c));
        }
    }

    let shared = shared_pairs.len();
    let denom = shared.max(1) as f64;
    let mut base_passed = 0usize;
    let mut cand_passed = 0usize;
    let mut gained = Vec::new();
    let mut regressed = Vec::new();
    let mut sum_dwall = 0.0;
    let mut sum_drounds = 0.0;
    let mut sum_dtok = 0.0;
    let mut sum_dtool_err = 0isize;
    let mut sum_dedit_err = 0isize;

    for (b, c) in &shared_pairs {
        if b.passed {
            base_passed += 1;
        }
        if c.passed {
            cand_passed += 1;
        }
        match (b.passed, c.passed) {
            (false, true) => gained.push(b.task_id.clone()),
            (true, false) => regressed.push(b.task_id.clone()),
            _ => {}
        }
        sum_dwall += c.wall_secs - b.wall_secs;
        sum_drounds += c.rounds as f64 - b.rounds as f64;
        sum_dtok += (c.prompt_tokens + c.completion_tokens) as f64
            - (b.prompt_tokens + b.completion_tokens) as f64;
        sum_dtool_err += c.tool_errors as isize - b.tool_errors as isize;
        sum_dedit_err += c.edit_failures as isize - b.edit_failures as isize;
    }

    PairComparison {
        shared,
        base_passed,
        cand_passed,
        gained,
        regressed,
        delta_pass_pct: ((cand_passed as f64 - base_passed as f64) / denom) * 100.0,
        delta_avg_wall: sum_dwall / denom,
        delta_avg_rounds: sum_drounds / denom,
        delta_avg_tokens: sum_dtok / denom,
        delta_tool_errors: sum_dtool_err,
        delta_edit_failures: sum_dedit_err,
    }
}

pub fn format_comparison(base_name: &str, cand_name: &str, cmp: &PairComparison) -> String {
    let net = cmp.gained.len() as isize - cmp.regressed.len() as isize;
    let mut out = format!(
        "=== Paired Comparison ({} shared tasks) ===\n\
         Baseline ({base_name}): {}/{}\n\
         Candidate ({cand_name}): {}/{}\n\
         Delta pass:   {:+.1}%  (net {:+}, +{} gained, -{} regressed)\n\
         Delta wall:   {:+.1}s/task | Delta rounds: {:+.1}/task | Delta tokens: {:+.0}/task\n\
         Delta tool errors: {:+} | Delta edit failures: {:+}\n",
        cmp.shared,
        cmp.base_passed,
        cmp.shared,
        cmp.cand_passed,
        cmp.shared,
        cmp.delta_pass_pct,
        net,
        cmp.gained.len(),
        cmp.regressed.len(),
        cmp.delta_avg_wall,
        cmp.delta_avg_rounds,
        cmp.delta_avg_tokens,
        cmp.delta_tool_errors,
        cmp.delta_edit_failures,
    );
    if !cmp.gained.is_empty() {
        out.push_str(&format!("Gained:    {}\n", cmp.gained.join(", ")));
    }
    if !cmp.regressed.is_empty() {
        out.push_str(&format!("Regressed: {}\n", cmp.regressed.join(", ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk(id: &str, passed: bool, rounds: usize, tokens: usize) -> TaskResult {
        TaskResult {
            task_id: id.into(),
            language: "python".into(),
            model: "mock".into(),
            timestamp: Utc::now(),
            passed,
            exit_code: Some(if passed { 0 } else { 1 }),
            timed_out: false,
            cancelled: false,
            error: None,
            wall_secs: 10.0,
            test_secs: 0.5,
            prefill_secs: Some(1.0),
            decode_secs: Some(8.0),
            tool_secs: Some(0.5),
            stop_reason: Some("completed".into()),
            ttft_ms: Some(120),
            tok_per_sec: Some(50.0),
            rounds,
            tool_calls: rounds,
            tool_errors: 0,
            edit_calls: 1,
            edit_failures: usize::from(!passed),
            prompt_tokens: tokens,
            completion_tokens: 100,
            cached_prompt_tokens: Some(tokens / 2),
            kv_hit_rate: Some(0.5),
            compactions: 0,
            diff_bytes: 42,
            verify_tail: String::new(),
        }
    }

    #[test]
    fn paired_comparison_counts_flips() {
        let base = vec![mk("a", true, 4, 1000), mk("b", false, 8, 2000), mk("c", false, 6, 1500)];
        let cand = vec![mk("a", false, 5, 1100), mk("b", true, 5, 1400), mk("c", true, 4, 1200)];
        let cmp = compare_runs(&base, &cand);
        assert_eq!(cmp.shared, 3);
        assert_eq!(cmp.gained, vec!["b", "c"]);
        assert_eq!(cmp.regressed, vec!["a"]);
        assert_eq!(cmp.base_passed, 1);
        assert_eq!(cmp.cand_passed, 2);
        assert_eq!(cmp.delta_edit_failures, -1);
    }

    #[test]
    fn meta_path_and_diff_flag_env_mismatch() {
        assert_eq!(
            meta_path_for(Path::new("/tmp/runs/baseline.jsonl")),
            PathBuf::from("/tmp/runs/baseline.meta.json")
        );
        let base = RunMeta {
            timestamp: Utc::now(),
            git_commit: Some("abc1234".into()),
            git_dirty: Some(false),
            model: "glimmer.gguf".into(),
            dataset: "/ds".into(),
            tasks_file: None,
            task_count: 30,
            context_tokens: 16384,
            max_rounds: 25,
            max_tokens: 8192,
            temperature: 0.0,
            timeout_secs: 360,
            test_timeout_secs: 120,
            cargo_target_dir: None,
            host_os: "macos".into(),
            host_arch: "aarch64".into(),
            power_mode: Some("2".into()),
            process_path: "/usr/bin".into(),
        };
        let mut cand = base.clone();
        cand.process_path = "/opt/homebrew/opt/rustup/bin:/usr/bin".into();
        cand.power_mode = Some("1".into());

        let diff = format_meta_diff(&base, &cand).expect("should report env diff");
        assert!(diff.contains("process_path"));
        assert!(diff.contains("power_mode"));
    }
}
