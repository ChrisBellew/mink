use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;

pub const SUPPORTED_LANGS: &[&str] = &["python", "rust", "javascript", "go", "cpp", "java"];

#[derive(Debug, Clone)]
pub struct AiderTask {
    /// Canonical id such as `python/affine-cipher`.
    pub task_id: String,
    pub language: String,
    pub slug: String,
    pub dir: PathBuf,
    pub solution_files: Vec<String>,
    pub test_files: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
struct MetaConfig {
    #[serde(default)]
    files: MetaFiles,
}

#[derive(Debug, Default, Deserialize)]
struct MetaFiles {
    #[serde(default)]
    solution: Vec<String>,
    #[serde(default)]
    test: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct VerifyResult {
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub test_secs: f64,
    pub tail: String,
}

pub fn discover_tasks(dataset_root: &Path, langs_filter: Option<&[String]>) -> Result<Vec<AiderTask>> {
    let mut tasks = Vec::new();
    let langs: Vec<String> = match langs_filter {
        Some(list) if !list.is_empty() => list.to_vec(),
        _ => SUPPORTED_LANGS.iter().map(|s| (*s).to_string()).collect(),
    };

    for lang in langs {
        let practice = dataset_root.join(&lang).join("exercises").join("practice");
        if !practice.is_dir() {
            continue;
        }
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&practice)
            .with_context(|| format!("failed to read {}", practice.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        entries.sort();

        for dir in entries {
            let Some(slug) = dir.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
                continue;
            };
            let meta_path = dir.join(".meta").join("config.json");
            let meta: MetaConfig = if meta_path.exists() {
                let raw = std::fs::read_to_string(&meta_path)
                    .with_context(|| format!("failed to read {}", meta_path.display()))?;
                serde_json::from_str(&raw).unwrap_or_default()
            } else {
                MetaConfig::default()
            };
            tasks.push(AiderTask {
                task_id: format!("{lang}/{slug}"),
                language: lang.clone(),
                slug,
                dir,
                solution_files: meta.files.solution,
                test_files: meta.files.test,
            });
        }
    }
    tasks.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    Ok(tasks)
}

pub fn load_task_filter(path: &Path) -> Result<Vec<String>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read task list {}", path.display()))?;
    let mut ids = Vec::new();
    for line in raw.lines() {
        let t = line.split('#').next().unwrap_or("").trim();
        if !t.is_empty() {
            ids.push(t.to_string());
        }
    }
    Ok(ids)
}

pub fn filter_tasks(tasks: Vec<AiderTask>, filter_ids: &[String]) -> Vec<AiderTask> {
    let want: HashSet<&str> = filter_ids.iter().map(String::as_str).collect();
    let mut out: Vec<AiderTask> = tasks
        .into_iter()
        .filter(|t| want.contains(t.task_id.as_str()))
        .collect();
    // Preserve caller-specified ordering when possible.
    out.sort_by_key(|t| {
        filter_ids
            .iter()
            .position(|id| id == &t.task_id)
            .unwrap_or(usize::MAX)
    });
    out
}

/// Copy exercise files into `dest`, skipping `.meta` (which contains reference solutions!) and `.git`.
pub fn copy_exercise_sanitized(src: &Path, dest: &Path) -> Result<()> {
    copy_dir_filtered(src, dest, true)
}

fn copy_dir_filtered(src: &Path, dest: &Path, skip_meta: bool) -> Result<()> {
    std::fs::create_dir_all(dest)
        .with_context(|| format!("failed to create {}", dest.display()))?;
    for entry in std::fs::read_dir(src)
        .with_context(|| format!("failed to read {}", src.display()))?
    {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if skip_meta && (name_str == ".meta" || name_str == ".git") {
            continue;
        }
        let from = entry.path();
        let to = dest.join(&name);
        let ft = entry.file_type()?;
        if ft.is_dir() {
            copy_dir_filtered(&from, &to, skip_meta)?;
        } else if ft.is_file() {
            std::fs::copy(&from, &to)
                .with_context(|| format!("failed to copy {} -> {}", from.display(), to.display()))?;
        }
    }
    Ok(())
}

/// Restore canonical test files before grading so the agent cannot weaken tests.
pub fn restore_test_files(task: &AiderTask, workdir: &Path) -> Result<()> {
    for rel in &task.test_files {
        let src = task.dir.join(rel);
        let dst = workdir.join(rel);
        if src.is_file() {
            if let Some(parent) = dst.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

/// Compute total byte delta across solution files vs. starter stubs (cheap edit check).
pub fn compute_solution_diff_bytes(task: &AiderTask, workdir: &Path) -> usize {
    let mut delta = 0usize;
    for rel in &task.solution_files {
        let orig = std::fs::read(task.dir.join(rel)).unwrap_or_default();
        let curr = std::fs::read(workdir.join(rel)).unwrap_or_default();
        if orig != curr {
            delta += orig.len().abs_diff(curr.len()).max(1);
        }
    }
    delta
}

pub fn build_prompt(task: &AiderTask, workdir: &Path) -> Result<String> {
    let docs_dir = task.dir.join(".docs");
    let mut instructions = String::new();
    let main_md = docs_dir.join("instructions.md");
    if main_md.is_file() {
        instructions.push_str(&std::fs::read_to_string(&main_md)?);
    }
    let append_md = docs_dir.join("instructions.append.md");
    if append_md.is_file() {
        let extra = std::fs::read_to_string(&append_md)?;
        if !extra.trim().is_empty() {
            instructions.push_str("\n\n");
            instructions.push_str(extra.trim());
        }
    }
    if instructions.trim().is_empty() {
        bail!("missing instructions.md for {}", task.task_id);
    }

    let solution_list = if task.solution_files.is_empty() {
        "(inspect the directory)".to_string()
    } else {
        task.solution_files
            .iter()
            .map(|f| format!("`{f}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let test_list = if task.test_files.is_empty() {
        "(existing test files)".to_string()
    } else {
        task.test_files
            .iter()
            .map(|f| format!("`{f}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let test_hint = verifier_hint(&task.language);

    Ok(format!(
        "Solve this {lang} coding exercise in `{cwd}`.\n\n\
         Rules:\n\
         - Edit only the solution file(s): {solution_list}.\n\
         - Do NOT modify test file(s): {test_list}.\n\
         - Use `run_shell` with `cwd: \"{cwd}\"` to run tests ({test_hint}) and verify your solution passes before finishing.\n\
         - Keep your final message brief once tests pass.\n\n\
         ## Instructions\n\n{instructions}",
        lang = task.language,
        cwd = workdir.display(),
    ))
}

fn verifier_hint(lang: &str) -> &'static str {
    match lang {
        "python" => "python3 -m unittest discover -p '*_test.py'",
        "rust" => "cargo test -- --include-ignored",
        "javascript" => "npm test",
        "go" => "go test ./...",
        "cpp" => "cmake -S . -B build && cmake --build build",
        "java" => "./gradlew test",
        _ => "run the project tests",
    }
}

pub async fn verify_task(
    task: &AiderTask,
    workdir: &Path,
    timeout_secs: u64,
    cargo_target_dir: Option<&Path>,
) -> Result<VerifyResult> {
    let (program, args): (&str, Vec<&str>) = match task.language.as_str() {
        "python" => ("python3", vec!["-m", "unittest", "discover", "-p", "*_test.py"]),
        "rust" => ("cargo", vec!["test", "--", "--include-ignored"]),
        "javascript" => ("npm", vec!["test"]),
        "go" => ("go", vec!["test", "./..."]),
        "cpp" => (
            "sh",
            vec![
                "-c",
                "cmake -S . -B build -DEXERCISM_RUN_ALL_TESTS=ON && cmake --build build",
            ],
        ),
        "java" => ("./gradlew", vec!["test", "--no-daemon"]),
        other => bail!("unsupported language: {other}"),
    };

    let mut cmd = Command::new(program);
    cmd.args(&args)
        .current_dir(workdir)
        .env("NO_COLOR", "1")
        .env("CI", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if task.language == "rust"
        && let Some(target_dir) = cargo_target_dir
    {
        cmd.env("CARGO_TARGET_DIR", target_dir);
    }

    let t0 = Instant::now();
    let res = tokio::time::timeout(Duration::from_secs(timeout_secs), cmd.output()).await;
    let test_secs = t0.elapsed().as_secs_f64();

    match res {
        Ok(Ok(out)) => {
            let mut combined = String::from_utf8_lossy(&out.stdout).to_string();
            if !out.stderr.is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(&String::from_utf8_lossy(&out.stderr));
            }
            let exit_code = out.status.code();
            let passed = out.status.success();
            let tail = if passed {
                String::new()
            } else {
                truncate_tail(&combined, 600)
            };
            Ok(VerifyResult {
                passed,
                exit_code,
                test_secs,
                tail,
            })
        }
        Ok(Err(e)) => Ok(VerifyResult {
            passed: false,
            exit_code: None,
            test_secs,
            tail: format!("failed to spawn verifier `{program}`: {e}"),
        }),
        Err(_) => Ok(VerifyResult {
            passed: false,
            exit_code: None,
            test_secs,
            tail: format!("verifier timed out after {timeout_secs}s"),
        }),
    }
}

pub fn truncate_tail(s: &str, max_chars: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max_chars {
        return s.trim().to_string();
    }
    chars[chars.len() - max_chars..].iter().collect::<String>().trim().to_string()
}

/// Deterministic stratified dev/val/heldout splits across languages.
pub fn generate_splits(
    dataset_root: &Path,
    langs_filter: Option<&[String]>,
    dev_target: usize,
    val_target: usize,
) -> Result<(Vec<String>, Vec<String>, Vec<String>)> {
    let all = discover_tasks(dataset_root, langs_filter)?;
    let mut by_lang: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for t in all {
        by_lang.entry(t.language).or_default().push(t.task_id);
    }

    // Round-robin across languages with deterministic stride so splits are balanced.
    let mut interleaved = Vec::new();
    let max_len = by_lang.values().map(|v| v.len()).max().unwrap_or(0);
    for i in 0..max_len {
        for ids in by_lang.values() {
            if let Some(id) = ids.get(i) {
                interleaved.push(id.clone());
            }
        }
    }

    let dev_end = dev_target.min(interleaved.len());
    let val_end = (dev_end + val_target).min(interleaved.len());
    Ok((
        interleaved[..dev_end].to_vec(),
        interleaved[dev_end..val_end].to_vec(),
        interleaved[val_end..].to_vec(),
    ))
}
