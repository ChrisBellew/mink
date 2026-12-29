use crate::aider::{
    AiderTask, build_prompt, compute_solution_diff_bytes, copy_exercise_sanitized,
    restore_test_files, verify_task,
};
use crate::metrics::TaskResult;
use anyhow::Result;
use chrono::Utc;
use mink_agent::{AgentEvent, AgentRuntime, TurnOptions};
use mink_index::HybridIndex;
use mink_llm::LlmProvider;
use mink_vault::{Config, MountedFolder, TrustLevel, Vault};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

const MAX_TRACE_TEXT_CHARS: usize = 8_000;
const MAX_TRACE_TOOL_OUTPUT_CHARS: usize = 4_000;

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let prefix: String = s.chars().take(max_chars).collect();
    format!("{prefix}\n...[truncated {} chars]", s.chars().count() - max_chars)
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum TraceEvent {
    Round { round: usize },
    ToolCall {
        round: usize,
        id: String,
        name: String,
        arguments: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        output: Option<String>,
        is_error: bool,
    },
    Compaction {
        round: usize,
        used_tokens: usize,
        max_tokens: usize,
        compaction_count: u32,
    },
    Usage {
        round: usize,
        prompt_tokens: usize,
        completion_tokens: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        cached_prompt_tokens: Option<usize>,
        tok_per_sec: f32,
    },
    Error {
        round: usize,
        error: String,
    },
    Timeout {
        round: usize,
        timeout_secs: u64,
    },
}

#[derive(Debug, Clone, Serialize)]
struct TaskTrace {
    task_id: String,
    language: String,
    model: String,
    passed: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    cancelled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    wall_secs: f64,
    test_secs: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_secs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_secs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_secs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tok_per_sec: Option<f32>,
    rounds: usize,
    tool_calls: usize,
    tool_errors: usize,
    edit_calls: usize,
    edit_failures: usize,
    prompt_tokens: usize,
    completion_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    cached_prompt_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_hit_rate: Option<f64>,
    prompt: String,
    assistant_text: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    steps: Vec<mink_vault::TurnStep>,
    events: Vec<TraceEvent>,
    verify_tail: String,
}

fn write_trace(dir: &Path, trace: &TaskTrace) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let filename = format!("{}.json", trace.task_id.replace('/', "__"));
    let path = dir.join(filename);
    let json = serde_json::to_string_pretty(trace)?;
    std::fs::write(path, json)?;
    Ok(())
}

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub context_tokens: usize,
    pub max_rounds: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub timeout_secs: u64,
    pub test_timeout_secs: u64,
    pub cargo_target_dir: Option<PathBuf>,
    pub save_traces_dir: Option<PathBuf>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            context_tokens: 16_384,
            max_rounds: 25,
            max_tokens: 8_192,
            temperature: 0.0,
            timeout_secs: 600,
            test_timeout_secs: 120,
            cargo_target_dir: None,
            save_traces_dir: None,
        }
    }
}

pub async fn run_aider_task(
    task: &AiderTask,
    provider: Arc<dyn LlmProvider>,
    cfg: &RunConfig,
) -> Result<TaskResult> {
    let model_name = provider.model_name();

    // Isolated temp workspace for the exercise (no .meta/ solutions!).
    let work_tmp = tempfile::tempdir()?;
    let workdir = work_tmp.path().join(&task.slug);
    copy_exercise_sanitized(&task.dir, &workdir)?;
    let prompt = build_prompt(task, &workdir)?;

    // Isolated temp vault so eval runs never touch ~/mink or AGENTS.md/skills noise.
    let vault_tmp = tempfile::tempdir()?;
    let vault = Vault::new(vault_tmp.path());
    vault.ensure_layout()?;
    let mut vcfg = Config::default();
    let folder_id = "eval-workdir".to_string();
    vcfg.default_trust_level = TrustLevel::FullAccess;
    vcfg.default_auto_approve = true;
    vcfg.folders.push(MountedFolder {
        id: folder_id.clone(),
        name: task.slug.clone(),
        path: workdir.display().to_string(),
    });
    vcfg.save(&vault.config_path())?;

    let mut thread = vault.new_thread(&task.task_id);
    thread.meta.folder_id = Some(folder_id);
    thread.meta.trust_level = Some(TrustLevel::FullAccess);
    thread.meta.auto_approve = true;
    vault.save_thread(&mut thread)?;
    let tid = thread.meta.id.clone();

    let index = Arc::new(RwLock::new(HybridIndex::default()));
    let runtime = Arc::new(AgentRuntime::new(vault, index));
    let (tx, mut rx) = mpsc::unbounded_channel::<AgentEvent>();

    let opts = TurnOptions {
        max_rounds: cfg.max_rounds,
        max_tokens: cfg.max_tokens,
        temperature: cfg.temperature,
    };

    let prompt_for_trace = cfg.save_traces_dir.as_ref().map(|_| prompt.clone());
    let started = Instant::now();
    runtime.spawn_turn_with_options(thread, prompt, provider, cfg.context_tokens, opts, tx);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(cfg.timeout_secs);
    let mut timed_out = false;
    let mut cancelled = false;
    let mut error: Option<String> = None;
    let mut rounds = 0usize;
    let mut tool_calls = 0usize;
    let mut tool_errors = 0usize;
    let mut edit_calls = 0usize;
    let mut edit_failures = 0usize;
    let mut ttft_ms: Option<u64> = None;
    let mut decode_tokens = 0usize;
    let mut decode_secs_sum = 0.0f64;
    let mut prefill_secs_sum = 0.0f64;
    let mut has_prefill_sample = false;
    let mut tool_secs_sum = 0.0f64;
    let mut round_started_at: Option<Instant> = None;
    let mut active_tool_starts: std::collections::HashMap<String, Instant> =
        std::collections::HashMap::new();
    let mut compactions = 0u32;
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut cached_prompt_tokens: Option<usize> = None;
    let mut trace_events: Vec<TraceEvent> = Vec::new();
    let mut trace_assistant_text = String::new();
    let mut trace_steps: Vec<mink_vault::TurnStep> = Vec::new();
    let save_traces = cfg.save_traces_dir.is_some();

    loop {
        tokio::select! {
            ev_opt = rx.recv() => {
                let Some(ev) = ev_opt else {
                    break;
                };
                match ev {
                    AgentEvent::RoundStarted { .. } => {
                        rounds += 1;
                        round_started_at = Some(Instant::now());
                        if save_traces {
                            trace_events.push(TraceEvent::Round { round: rounds });
                        }
                    }
                    AgentEvent::Thinking { .. } => {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        if let Some(r0) = round_started_at.take() {
                            prefill_secs_sum += r0.elapsed().as_secs_f64();
                            has_prefill_sample = true;
                        }
                    }
                    AgentEvent::Token { delta, .. } => {
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        if let Some(r0) = round_started_at.take() {
                            prefill_secs_sum += r0.elapsed().as_secs_f64();
                            has_prefill_sample = true;
                        }
                        if save_traces && trace_assistant_text.len() < MAX_TRACE_TEXT_CHARS {
                            trace_assistant_text.push_str(&delta);
                        }
                    }
                    AgentEvent::ToolStart { call, .. } => {
                        let now = Instant::now();
                        if ttft_ms.is_none() {
                            ttft_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        if let Some(r0) = round_started_at.take() {
                            prefill_secs_sum += now.duration_since(r0).as_secs_f64();
                            has_prefill_sample = true;
                        }
                        active_tool_starts.insert(call.id, now);
                    }
                    AgentEvent::ApprovalRequested { responder, .. } => {
                        let _ = responder.send(mink_agent::ApprovalReply::AllowOnce);
                    }
                    AgentEvent::ToolFinished { record, .. } => {
                        if let Some(t0) = active_tool_starts.remove(&record.id) {
                            tool_secs_sum += t0.elapsed().as_secs_f64();
                        }
                        tool_calls += 1;
                        if record.is_error {
                            tool_errors += 1;
                        }
                        if record.name == "edit_file" {
                            edit_calls += 1;
                            if record.is_error {
                                edit_failures += 1;
                            }
                        }
                        if save_traces {
                            trace_events.push(TraceEvent::ToolCall {
                                round: rounds,
                                id: record.id,
                                name: record.name,
                                arguments: truncate_chars(&record.arguments, MAX_TRACE_TOOL_OUTPUT_CHARS),
                                output: record
                                    .output
                                    .as_deref()
                                    .map(|o| truncate_chars(o, MAX_TRACE_TOOL_OUTPUT_CHARS)),
                                is_error: record.is_error,
                            });
                        }
                    }
                    AgentEvent::ContextUpdated {
                        used_tokens,
                        max_tokens,
                        compacted,
                        compaction_count,
                        ..
                    } => {
                        compactions = compaction_count;
                        if save_traces && compacted {
                            trace_events.push(TraceEvent::Compaction {
                                round: rounds,
                                used_tokens,
                                max_tokens,
                                compaction_count,
                            });
                        }
                    }
                    AgentEvent::Usage {
                        prompt_tokens: pt,
                        completion_tokens: ct,
                        tok_per_sec: tps,
                        cached_prompt_tokens: cpt,
                        ..
                    } => {
                        prompt_tokens += pt;
                        completion_tokens += ct;
                        if let Some(c) = cpt {
                            *cached_prompt_tokens.get_or_insert(0) += c;
                        }
                        if ct > 0 && tps > 0.0 {
                            decode_tokens += ct;
                            decode_secs_sum += ct as f64 / tps as f64;
                        }
                        if save_traces {
                            trace_events.push(TraceEvent::Usage {
                                round: rounds,
                                prompt_tokens: pt,
                                completion_tokens: ct,
                                cached_prompt_tokens: cpt,
                                tok_per_sec: tps,
                            });
                        }
                    }
                    AgentEvent::TurnFinished { thread: final_thread, cancelled: c, .. } => {
                        cancelled = c;
                        if let Some(last) = final_thread.messages.iter().rev().find(|m| m.role == mink_vault::MessageRole::Assistant) {
                            if let Some(pt) = last.prompt_tokens {
                                prompt_tokens = pt;
                            }
                            if let Some(ct) = last.completion_tokens {
                                completion_tokens = ct;
                            }
                            if last.cached_prompt_tokens.is_some() {
                                cached_prompt_tokens = last.cached_prompt_tokens;
                            }
                            if save_traces {
                                trace_assistant_text = truncate_chars(&last.content, MAX_TRACE_TEXT_CHARS);
                                trace_steps = last.steps.clone();
                            }
                        }
                        break;
                    }
                    AgentEvent::TurnError { error: e, .. } => {
                        if save_traces {
                            trace_events.push(TraceEvent::Error {
                                round: rounds,
                                error: e.clone(),
                            });
                        }
                        error = Some(e);
                        break;
                    }
                    AgentEvent::Steered { .. } => {}
                }
            }
            _ = tokio::time::sleep_until(deadline) => {
                timed_out = true;
                cancelled = true;
                if save_traces {
                    trace_events.push(TraceEvent::Timeout {
                        round: rounds,
                        timeout_secs: cfg.timeout_secs,
                    });
                }
                runtime.cancel_thread(&tid);
                // Give the worker a brief chance to wind down cleanly.
                let grace = tokio::time::Instant::now() + Duration::from_secs(2);
                while let Ok(Some(ev)) = tokio::time::timeout_at(grace, rx.recv()).await {
                    if matches!(ev, AgentEvent::TurnFinished { .. } | AgentEvent::TurnError { .. }) {
                        break;
                    }
                }
                break;
            }
        }
    }

    let wall_secs = started.elapsed().as_secs_f64();
    let diff_bytes = compute_solution_diff_bytes(task, &workdir);

    // Always restore canonical tests before grading.
    let _ = restore_test_files(task, &workdir);
    let verify = verify_task(task, &workdir, cfg.test_timeout_secs, cfg.cargo_target_dir.as_deref()).await?;

    let kv_hit_rate = match (cached_prompt_tokens, prompt_tokens) {
        (Some(c), p) if p > 0 => Some((c as f64 / p as f64).min(1.0)),
        _ => None,
    };
    let tok_per_sec = if decode_secs_sum > 0.0 && decode_tokens > 0 {
        Some((decode_tokens as f64 / decode_secs_sum) as f32)
    } else {
        None
    };
    let prefill_secs = has_prefill_sample.then_some(prefill_secs_sum);
    let decode_secs = (decode_secs_sum > 0.0).then_some(decode_secs_sum);
    let tool_secs = Some(tool_secs_sum);
    let stop_reason = if timed_out {
        "timeout"
    } else if error.is_some() {
        "error"
    } else if cancelled {
        "cancelled"
    } else if rounds > cfg.max_rounds {
        "max_rounds"
    } else {
        "completed"
    }
    .to_string();

    if let Some(ref traces_dir) = cfg.save_traces_dir {
        let trace = TaskTrace {
            task_id: task.task_id.clone(),
            language: task.language.clone(),
            model: model_name.clone(),
            passed: verify.passed,
            exit_code: verify.exit_code,
            timed_out,
            cancelled,
            error: error.clone(),
            wall_secs,
            test_secs: verify.test_secs,
            prefill_secs,
            decode_secs,
            tool_secs,
            stop_reason: Some(stop_reason.clone()),
            tok_per_sec,
            rounds,
            tool_calls,
            tool_errors,
            edit_calls,
            edit_failures,
            prompt_tokens,
            completion_tokens,
            cached_prompt_tokens,
            kv_hit_rate,
            prompt: prompt_for_trace.unwrap_or_default(),
            assistant_text: truncate_chars(&trace_assistant_text, MAX_TRACE_TEXT_CHARS),
            steps: trace_steps,
            events: trace_events,
            verify_tail: verify.tail.clone(),
        };
        if let Err(e) = write_trace(traces_dir, &trace) {
            tracing::warn!(task_id = %task.task_id, error = %e, "failed to write eval trace");
        }
    }

    Ok(TaskResult {
        task_id: task.task_id.clone(),
        language: task.language.clone(),
        model: model_name,
        timestamp: Utc::now(),
        passed: verify.passed,
        exit_code: verify.exit_code,
        timed_out,
        cancelled,
        error,
        wall_secs,
        test_secs: verify.test_secs,
        prefill_secs,
        decode_secs,
        tool_secs,
        stop_reason: Some(stop_reason),
        ttft_ms,
        tok_per_sec,
        rounds,
        tool_calls,
        tool_errors,
        edit_calls,
        edit_failures,
        prompt_tokens,
        completion_tokens,
        cached_prompt_tokens,
        kv_hit_rate,
        compactions,
        diff_bytes,
        verify_tail: verify.tail,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mink_llm::{CompletionRequest, StreamEvent, ToolCall};
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Reads the working directory path out of the user prompt so the mock edits the temp copy.
    struct PromptAwareMockSolver {
        step: AtomicUsize,
    }

    impl LlmProvider for PromptAwareMockSolver {
        fn model_name(&self) -> String {
            "mock-prompt-aware".into()
        }

        fn stream_completion(
            &self,
            req: CompletionRequest,
        ) -> Pin<Box<dyn Future<Output = Result<mpsc::Receiver<StreamEvent>>> + Send + '_>> {
            let step = self.step.fetch_add(1, Ordering::SeqCst);
            let cwd = req
                .messages
                .iter()
                .find(|m| m.role == mink_llm::Role::User)
                .and_then(|m| m.content.split('`').nth(1))
                .unwrap_or("")
                .to_string();
            Box::pin(async move {
                let (tx, rx) = mpsc::channel(16);
                if step == 0 {
                    let path = format!("{cwd}/adder.py");
                    let _ = tx
                        .send(StreamEvent::ToolCall(ToolCall {
                            id: "tc_1".into(),
                            name: "write_file".into(),
                            arguments: serde_json::json!({
                                "path": path,
                                "content": "def add(a, b):\n    return a + b\n"
                            })
                            .to_string(),
                        }))
                        .await;
                    let _ = tx
                        .send(StreamEvent::Usage {
                            prompt_tokens: 200,
                            completion_tokens: 40,
                            tok_per_sec: 120.0,
                            cost_usd: None,
                            cached_prompt_tokens: Some(0),
                            reasoning_tokens: None,
                        })
                        .await;
                } else {
                    let _ = tx.send(StreamEvent::TextDelta("All set.".into())).await;
                    let _ = tx
                        .send(StreamEvent::Usage {
                            prompt_tokens: 300,
                            completion_tokens: 10,
                            tok_per_sec: 60.0,
                            cost_usd: None,
                            cached_prompt_tokens: Some(200),
                            reasoning_tokens: None,
                        })
                        .await;
                }
                let _ = tx.send(StreamEvent::Done).await;
                Ok(rx)
            })
        }
    }

    #[tokio::test]
    async fn runner_executes_and_grades_python_task() {
        let dir = tempfile::tempdir().unwrap();
        let ex_dir = dir.path();
        std::fs::create_dir_all(ex_dir.join(".docs")).unwrap();
        std::fs::create_dir_all(ex_dir.join(".meta")).unwrap();
        std::fs::write(ex_dir.join(".docs/instructions.md"), "Implement `add(a, b)`.").unwrap();
        std::fs::write(ex_dir.join(".meta/example.py"), "SECRET").unwrap();
        std::fs::write(ex_dir.join("adder.py"), "def add(a, b):\n    pass\n").unwrap();
        std::fs::write(
            ex_dir.join("adder_test.py"),
            "import unittest\nfrom adder import add\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
        )
        .unwrap();

        let task = AiderTask {
            task_id: "python/adder".into(),
            language: "python".into(),
            slug: "adder".into(),
            dir: ex_dir.to_path_buf(),
            solution_files: vec!["adder.py".into()],
            test_files: vec!["adder_test.py".into()],
        };
        let provider: Arc<dyn LlmProvider> = Arc::new(PromptAwareMockSolver {
            step: AtomicUsize::new(0),
        });
        let traces_dir = tempfile::tempdir().unwrap();
        let cfg = RunConfig {
            save_traces_dir: Some(traces_dir.path().to_path_buf()),
            ..RunConfig::default()
        };
        let res = run_aider_task(&task, provider, &cfg).await.unwrap();
        assert!(res.passed, "expected pass, verify_tail={:?}, err={:?}", res.verify_tail, res.error);
        assert_eq!(res.rounds, 2);
        assert_eq!(res.tool_calls, 1);
        assert_eq!(res.prompt_tokens, 500);
        assert_eq!(res.cached_prompt_tokens, Some(200));
        assert!((res.kv_hit_rate.unwrap() - 0.4).abs() < 1e-6);
        assert!((res.tok_per_sec.unwrap() - 100.0).abs() < 1e-3, "got {:?}", res.tok_per_sec);
        assert_eq!(res.stop_reason.as_deref(), Some("completed"));
        assert!(res.decode_secs.unwrap() > 0.0);
        assert!(res.prefill_secs.is_some());
        assert!(res.tool_secs.is_some());
        assert!(res.diff_bytes > 0);
        let trace_path = traces_dir.path().join("python__adder.json");
        assert!(trace_path.is_file(), "expected trace at {}", trace_path.display());
        let trace_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
        assert_eq!(trace_json["passed"], true);
        assert_eq!(trace_json["stop_reason"], "completed");
        assert!(
            trace_json["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kind"] == "usage" && e["cached_prompt_tokens"] == 200)
        );
        assert!(
            trace_json["events"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["kind"] == "tool_call" && e["name"] == "write_file")
        );
    }
}
