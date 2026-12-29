mod aider;
mod metrics;
mod runner;

use anyhow::{Context, Result, bail};
use mink_llm::LocalLlamaEngine;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

fn next_arg(args: &[String], i: &mut usize, flag: &str) -> Result<String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .with_context(|| format!("missing value for {flag}"))
}

struct SleepGuard {
    #[cfg(target_os = "macos")]
    child: Option<std::process::Child>,
}

impl SleepGuard {
    fn acquire(enabled: bool) -> Self {
        #[cfg(target_os = "macos")]
        {
            if !enabled {
                return Self { child: None };
            }
            let pid = std::process::id().to_string();
            match std::process::Command::new("caffeinate")
                .args(["-i", "-w", &pid])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                Ok(child) => Self { child: Some(child) },
                Err(e) => {
                    eprintln!("warning: failed to start caffeinate: {e}");
                    Self { child: None }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = enabled;
            Self {}
        }
    }
}

impl Drop for SleepGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn print_usage() {
    eprintln!(
        "mink-eval — headless benchmark runner for Mink\n\n\
         USAGE:\n\
           mink-eval run-aider --model <gguf> --dataset <dir> --out <jsonl> [options]\n\
           mink-eval make-splits --dataset <dir> --out-dir <dir> [--langs python,rust] [--dev 40] [--val 60]\n\
           mink-eval summary <run.jsonl>\n\
           mink-eval compare <baseline.jsonl> <candidate.jsonl>\n\n\
         RUN-AIDER OPTIONS:\n\
           --tasks <file>            Task ID list (one per line, e.g. python/affine-cipher)\n\
           --langs <csv>             Filter languages (python,rust,javascript,go,cpp,java)\n\
           --limit <n>               Run at most N tasks\n\
           --ctx <n>                 Context window tokens (default: 16384)\n\
           --max-rounds <n>          Max agent rounds per task (default: 25)\n\
           --max-tokens <n>          Max generated tokens per round (default: 8192)\n\
           --temp <f>                Sampling temperature (default: 0.0)\n\
           --timeout-secs <n>        Per-task agent timeout (default: 600)\n\
           --test-timeout-secs <n>   Per-task verifier timeout (default: 120)\n\
           --cargo-target-dir <dir>  Shared CARGO_TARGET_DIR for Rust exercises\n\
           --save-traces <dir>       Write per-task JSON traces (tool calls, args, outputs, thoughts)\n\
           --no-caffeinate           Disable automatic macOS idle-sleep prevention\n\
           --resume                  Skip task IDs already present in --out\n"
    );
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(2);
    }

    match args[1].as_str() {
        "run-aider" => cmd_run_aider(&args[2..]).await,
        "make-splits" => cmd_make_splits(&args[2..]),
        "summary" => cmd_summary(&args[2..]),
        "compare" => cmd_compare(&args[2..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            print_usage();
            bail!("unknown subcommand: {other}");
        }
    }
}

fn git_info() -> (Option<String>, Option<bool>) {
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());
    let dirty = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty());
    (commit, dirty)
}

fn detect_power_mode() -> Option<String> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("pmset")
            .args(["-g"])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("powermode") {
                let val = rest.trim();
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

async fn cmd_run_aider(args: &[String]) -> Result<()> {
    let mut model: Option<PathBuf> = None;
    let mut dataset: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut tasks_file: Option<PathBuf> = None;
    let mut langs: Option<Vec<String>> = None;
    let mut limit: Option<usize> = None;
    let mut resume = false;
    let mut use_caffeinate = true;
    let mut cfg = runner::RunConfig::default();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--model" => model = Some(expand_tilde(&next_arg(args, &mut i, flag)?)),
            "--dataset" => dataset = Some(expand_tilde(&next_arg(args, &mut i, flag)?)),
            "--out" => out = Some(expand_tilde(&next_arg(args, &mut i, flag)?)),
            "--tasks" => tasks_file = Some(expand_tilde(&next_arg(args, &mut i, flag)?)),
            "--langs" => {
                let raw = next_arg(args, &mut i, flag)?;
                langs = Some(
                    raw.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
            }
            "--limit" => limit = Some(next_arg(args, &mut i, flag)?.parse()?),
            "--ctx" => cfg.context_tokens = next_arg(args, &mut i, flag)?.parse()?,
            "--max-rounds" => cfg.max_rounds = next_arg(args, &mut i, flag)?.parse()?,
            "--max-tokens" => cfg.max_tokens = next_arg(args, &mut i, flag)?.parse()?,
            "--temp" => cfg.temperature = next_arg(args, &mut i, flag)?.parse()?,
            "--timeout-secs" => cfg.timeout_secs = next_arg(args, &mut i, flag)?.parse()?,
            "--test-timeout-secs" => cfg.test_timeout_secs = next_arg(args, &mut i, flag)?.parse()?,
            "--cargo-target-dir" => {
                cfg.cargo_target_dir = Some(expand_tilde(&next_arg(args, &mut i, flag)?));
            }
            "--save-traces" => {
                cfg.save_traces_dir = Some(expand_tilde(&next_arg(args, &mut i, flag)?));
            }
            "--no-caffeinate" => use_caffeinate = false,
            "--resume" => resume = true,
            other => bail!("unknown flag: {other}"),
        }
        i += 1;
    }

    let model = model.context("--model is required")?;
    let dataset = dataset.context("--dataset is required")?;
    let out = out.context("--out is required")?;

    if !model.is_file() {
        bail!("model file not found: {}", model.display());
    }
    if !dataset.is_dir() {
        bail!("dataset dir not found: {}", dataset.display());
    }

    let mut tasks = aider::discover_tasks(&dataset, langs.as_deref())?;
    if let Some(ref tf) = tasks_file {
        let ids = aider::load_task_filter(tf)?;
        tasks = aider::filter_tasks(tasks, &ids);
    }
    if resume {
        let done = metrics::completed_task_ids(&out);
        let before = tasks.len();
        tasks.retain(|t| !done.contains(&t.task_id));
        eprintln!(
            "resume: skipping {} completed tasks ({} remaining)",
            before - tasks.len(),
            tasks.len()
        );
    }
    if let Some(lim) = limit {
        tasks.truncate(lim);
    }
    if tasks.is_empty() {
        eprintln!("no tasks to run");
        return Ok(());
    }

    if let Some(ref dir) = cfg.cargo_target_dir {
        std::fs::create_dir_all(dir)?;
    }

    let _sleep_guard = SleepGuard::acquire(use_caffeinate);

    let meta_path = metrics::meta_path_for(&out);
    if !resume || !meta_path.exists() {
        let (git_commit, git_dirty) = git_info();
        let meta = metrics::RunMeta {
            timestamp: chrono::Utc::now(),
            git_commit,
            git_dirty,
            model: model.display().to_string(),
            dataset: dataset.display().to_string(),
            tasks_file: tasks_file.as_ref().map(|p| p.display().to_string()),
            task_count: tasks.len(),
            context_tokens: cfg.context_tokens,
            max_rounds: cfg.max_rounds,
            max_tokens: cfg.max_tokens,
            temperature: cfg.temperature,
            timeout_secs: cfg.timeout_secs,
            test_timeout_secs: cfg.test_timeout_secs,
            cargo_target_dir: cfg.cargo_target_dir.as_ref().map(|p| p.display().to_string()),
            host_os: std::env::consts::OS.to_string(),
            host_arch: std::env::consts::ARCH.to_string(),
            power_mode: detect_power_mode(),
            process_path: std::env::var("PATH").unwrap_or_default(),
        };
        metrics::write_meta(&meta_path, &meta)?;
    }

    eprintln!(
        "running {} tasks with {} (ctx={}, max_rounds={}, temp={}, timeout={}s)",
        tasks.len(),
        model.file_name().and_then(|n| n.to_str()).unwrap_or("model"),
        cfg.context_tokens,
        cfg.max_rounds,
        cfg.temperature,
        cfg.timeout_secs,
    );

    // Load the GGUF engine once for the whole sweep so weights stay resident.
    let provider: Arc<dyn mink_llm::LlmProvider> =
        Arc::new(LocalLlamaEngine::new(model.clone(), cfg.context_tokens));

    let total = tasks.len();
    for (idx, task) in tasks.iter().enumerate() {
        let res = runner::run_aider_task(task, provider.clone(), &cfg).await?;
        metrics::append_jsonl(&out, &res)?;
        let status = if res.passed {
            "PASS"
        } else if res.timed_out {
            "TIME"
        } else {
            "FAIL"
        };
        let kv = res
            .kv_hit_rate
            .map(|v| format!("{:.0}%", v * 100.0))
            .unwrap_or_else(|| "-".into());
        let tps = res
            .tok_per_sec
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "-".into());
        eprintln!(
            "[{:3}/{:3}] {status} {:<30} {:5.1}s  tps={:<4} r={:<2} tools={:<2} err={:<2} edit_err={:<2} kv={kv}",
            idx + 1,
            total,
            res.task_id,
            res.wall_secs,
            tps,
            res.rounds,
            res.tool_calls,
            res.tool_errors,
            res.edit_failures,
        );
    }

    let all = metrics::dedup_latest(metrics::read_jsonl(&out)?);
    let summary = metrics::summarize(&all);
    print!("{}", metrics::format_summary(&out.display().to_string(), &summary));
    Ok(())
}

fn cmd_make_splits(args: &[String]) -> Result<()> {
    let mut dataset: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut langs: Option<Vec<String>> = None;
    let mut dev = 40usize;
    let mut val = 60usize;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--dataset" => dataset = Some(expand_tilde(&next_arg(args, &mut i, flag)?)),
            "--out-dir" => out_dir = Some(expand_tilde(&next_arg(args, &mut i, flag)?)),
            "--langs" => {
                let raw = next_arg(args, &mut i, flag)?;
                langs = Some(
                    raw.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
            }
            "--dev" => dev = next_arg(args, &mut i, flag)?.parse()?,
            "--val" => val = next_arg(args, &mut i, flag)?.parse()?,
            other => bail!("unknown flag: {other}"),
        }
        i += 1;
    }

    let dataset = dataset.context("--dataset is required")?;
    let out_dir = out_dir.context("--out-dir is required")?;
    std::fs::create_dir_all(&out_dir)?;

    let (dev_ids, val_ids, heldout_ids) =
        aider::generate_splits(&dataset, langs.as_deref(), dev, val)?;
    write_list(&out_dir.join("aider-dev.txt"), &dev_ids)?;
    write_list(&out_dir.join("aider-val.txt"), &val_ids)?;
    write_list(&out_dir.join("aider-heldout.txt"), &heldout_ids)?;
    println!(
        "wrote splits to {}: dev={}, val={}, heldout={}",
        out_dir.display(),
        dev_ids.len(),
        val_ids.len(),
        heldout_ids.len()
    );
    Ok(())
}

fn write_list(path: &Path, ids: &[String]) -> Result<()> {
    let mut content = ids.join("\n");
    if !content.is_empty() {
        content.push('\n');
    }
    std::fs::write(path, content)
        .with_context(|| format!("failed to write {}", path.display()))
}

fn cmd_summary(args: &[String]) -> Result<()> {
    let path = expand_tilde(args.first().context("usage: mink-eval summary <run.jsonl>")?);
    let recs = metrics::dedup_latest(metrics::read_jsonl(&path)?);
    let s = metrics::summarize(&recs);
    print!("{}", metrics::format_summary(&path.display().to_string(), &s));
    Ok(())
}

fn cmd_compare(args: &[String]) -> Result<()> {
    if args.len() < 2 {
        bail!("usage: mink-eval compare <baseline.jsonl> <candidate.jsonl>");
    }
    let base_path = expand_tilde(&args[0]);
    let cand_path = expand_tilde(&args[1]);
    let base = metrics::dedup_latest(metrics::read_jsonl(&base_path)?);
    let cand = metrics::dedup_latest(metrics::read_jsonl(&cand_path)?);
    let cmp = metrics::compare_runs(&base, &cand);
    print!(
        "{}",
        metrics::format_comparison(
            &base_path.display().to_string(),
            &cand_path.display().to_string(),
            &cmp,
        )
    );
    if let (Some(bm), Some(cm)) = (
        metrics::read_meta(&metrics::meta_path_for(&base_path)),
        metrics::read_meta(&metrics::meta_path_for(&cand_path)),
    ) && let Some(diff) = metrics::format_meta_diff(&bm, &cm)
    {
        print!("\n{diff}");
    }
    Ok(())
}
