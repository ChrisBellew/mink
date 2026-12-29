use mink_agent::{
    AgentEvent, AgentRuntime, ApprovalReply, TurnPresenter, TurnView, compact_thread_history,
    generate_thread_title, notify_macos, smart_thread_title,
};
use mink_index::{HybridIndex, codec};
use mink_llm::{
    AA_INDEX_URL, AA_INDEX_VERSION, AnthropicProvider, CloudModelChoice, DL_CANCEL, DL_PAUSE,
    DL_RUNNING, DownloadOutcome, HardwareBudget, LlmProvider, LocalLlamaEngine, LocalModelChoice,
    OpenAiProvider, ProviderBalance, compute_hardware_budget, discover_cloud_catalog,
    discover_experimental_catalog, discover_local_models_with_status, download_gguf,
    download_model, fetch_openrouter_balance,
    list_local_ggufs, list_partial_downloads, local_model_choices, recommended_chat_model,
    recommended_embed_model, run_openrouter_oauth, select_cloud_choices, system_chip_brand,
    system_ram_gb,
};
use mink_vault::{
    Config, MountedFolder, ProviderKind, Thread, TrustLevel, Vault, VaultEvent,
    VaultWatcher,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
#[cfg(target_os = "macos")]
use tao::platform::macos::{ActivationPolicy, EventLoopExtMacOS, WindowBuilderExtMacOS};
use tao::window::WindowBuilder;
use tokio::sync::{mpsc, oneshot};
use wry::WebViewBuilder;

enum UserEvent {
    JsEvent(Value),
    Ipc(String),
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum UiCommand {
    Init,
    NewThread {
        #[serde(default)]
        folder_id: Option<String>,
    },
    SelectThread { id: String },
    SelectThreadByRel { rel_path: String },
    ForkThread {
        #[serde(default)]
        up_to_index: Option<usize>,
    },
    CompactThread {
        #[serde(default)]
        thread_id: Option<String>,
    },
    RenameThread { id: String, title: String },
    DeleteThread { id: String },
    RevealThread { id: String },
    OpenFilePath {
        path: String,
        #[serde(default)]
        line: Option<usize>,
    },
    PickAttachment,
    SaveAttachment {
        name: String,
        mime: String,
        data_base64: String,
    },
    RefreshBalance,
    AddFolder,
    RemoveFolder { folder_id: String },
    SetTrustLevel { level: TrustLevel },
    OpenFolderFinder { path: String },
    SaveDraft { thread_id: String, text: String },
    SendMessage { text: String },
    EditMessage {
        thread_id: String,
        message_index: usize,
        text: String,
    },
    RemoveQueued { thread_id: String, index: usize },
    SteerNow { thread_id: String, index: usize },
    StopGeneration,
    ApprovalReply { call_id: String, reply: String },
    SaveAgents { content: String },
    OpenAgentsEditor,
    OpenVaultFinder,
    OpenUrl { url: String },
    SearchPalette { query: String },
    StartDownload { model_id: String },
    PauseDownload { model_id: String },
    CancelDownload { model_id: String },
    SelectAndContinue { model_id: String },
    DownloadModel { model_id: String },
    CompleteCloudSetup { api_key: String, model: String },
    ToggleAutoApprove { auto_approve: bool },
    RerunSetup,
    LoadExperimentalCatalog,
    SelectLocalModel { filename: String },
    SwitchProvider { provider: String },
    SaveOpenai { api_key: String, model: String },
    StartProviderOauth { provider: String },
    SaveProviderKey { provider: String, api_key: String },
    DisconnectProvider { provider: String },
    SelectCloudModel { model_id: String },
    RebuildAndRestart,
    DragWindow,
    ToggleMaximize,
    CopyImageToClipboard { path: String },
    SaveImageAs { path: String },
    OpenMediaInBrowser { path: String },
    SyncState,
}

fn compact_turn_view_for_ipc(view: &TurnView) -> TurnView {
    const MAX_ARG_CHARS: usize = 2000;
    const MAX_OUT_CHARS: usize = 4000;
    const MAX_TOTAL_OUT_BYTES: usize = 48_000;
    let mut out = view.clone();
    let mut remaining_out_budget = MAX_TOTAL_OUT_BYTES;
    for step in out.steps.iter_mut().rev() {
        if let mink_vault::TurnStep::ToolGroup { calls } = step {
            for call in calls.iter_mut().rev() {
                if call.arguments.len() > MAX_ARG_CHARS {
                    let mut cut: String = call.arguments.chars().take(MAX_ARG_CHARS).collect();
                    cut.push_str("\n...[truncated for live view]");
                    call.arguments = cut;
                }
                if let Some(ref text) = call.output {
                    if remaining_out_budget == 0 {
                        call.output = Some("[omitted for live view]".to_string());
                    } else {
                        let cap = MAX_OUT_CHARS.min(remaining_out_budget);
                        if text.len() > cap {
                            let mut cut: String = text.chars().take(cap).collect();
                            cut.push_str("\n...[truncated for live view]");
                            remaining_out_budget = 0;
                            call.output = Some(cut);
                        } else {
                            remaining_out_budget = remaining_out_budget.saturating_sub(text.len());
                        }
                    }
                }
            }
        }
    }
    out
}

fn compact_tool_record_for_ipc(
    call: &mut mink_vault::ToolCallRecord,
    max_arg_chars: usize,
    max_out_chars: usize,
    remaining_out_budget: &mut usize,
) {
    if call.arguments.len() > max_arg_chars {
        let mut cut: String = call.arguments.chars().take(max_arg_chars).collect();
        cut.push_str("\n...[truncated]");
        call.arguments = cut;
    }
    if let Some(ref text) = call.output {
        if *remaining_out_budget == 0 {
            call.output = Some("[omitted for compact view]".to_string());
        } else {
            let cap = max_out_chars.min(*remaining_out_budget);
            if text.len() > cap {
                let mut cut: String = text.chars().take(cap).collect();
                cut.push_str("\n...[truncated]");
                *remaining_out_budget = 0;
                call.output = Some(cut);
            } else {
                *remaining_out_budget = remaining_out_budget.saturating_sub(text.len());
            }
        }
    }
}

fn compact_messages_for_ipc(messages: &[mink_vault::Message]) -> Vec<mink_vault::Message> {
    const MAX_ARG_CHARS: usize = 1500;
    const MAX_OUT_CHARS: usize = 3000;
    const MAX_TOTAL_OUT_BYTES: usize = 80_000;
    let mut out = messages.to_vec();
    let mut remaining_out_budget = MAX_TOTAL_OUT_BYTES;
    for msg in out.iter_mut().rev() {
        if !msg.steps.is_empty() {
            msg.tool_calls.clear();
            for step in msg.steps.iter_mut().rev() {
                if let mink_vault::TurnStep::ToolGroup { calls } = step {
                    for call in calls.iter_mut().rev() {
                        compact_tool_record_for_ipc(
                            call,
                            MAX_ARG_CHARS,
                            MAX_OUT_CHARS,
                            &mut remaining_out_budget,
                        );
                    }
                }
            }
        } else {
            for call in msg.tool_calls.iter_mut().rev() {
                compact_tool_record_for_ipc(
                    call,
                    MAX_ARG_CHARS,
                    MAX_OUT_CHARS,
                    &mut remaining_out_budget,
                );
            }
        }
    }
    out
}

fn send_sync_state(state: &Arc<Mutex<AppState>>, proxy: &EventLoopProxy<UserEvent>) {
    let payload = {
        let st = match state.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        json!({
            "type": "sync_state",
            "active_thread": st.active_thread.as_ref().map(|t| json!({
                "meta": t.meta,
                "messages": compact_messages_for_ipc(&t.messages),
            })),
            "threads": st.vault.list_threads().unwrap_or_default(),
            "running_threads": st.turn_presenters.keys().map(|k| (k.clone(), true)).collect::<HashMap<_, _>>(),
            "turn_views": st.turn_presenters.iter().map(|(k, v)| (k.clone(), compact_turn_view_for_ipc(v.view()))).collect::<HashMap<_, _>>(),
        })
    };
    send_js(proxy, payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use mink_vault::{ToolCallRecord, TurnStep};

    #[test]
    fn compact_messages_for_ipc_dedups_tool_calls_and_caps_total_budget() {
        let big = "x".repeat(50_000);
        let mk_tc = |id: &str| ToolCallRecord {
            id: id.into(),
            name: "read_file".into(),
            arguments: "a".repeat(2500),
            output: Some(big.clone()),
            is_error: false,
        };
        let msgs = vec![
            mink_vault::Message {
                role: mink_vault::MessageRole::Assistant,
                content: "old".into(),
                timestamp: chrono::Utc::now(),
                tool_calls: vec![mk_tc("1"), mk_tc("2")],
                thinking_ms: None,
                duration_ms: None,
                steps: vec![TurnStep::ToolGroup {
                    calls: vec![mk_tc("1"), mk_tc("2")],
                }],
                media: vec![],
                todos: vec![],
                cost_usd: None,
                cost_estimated: None,
                prompt_tokens: None,
                completion_tokens: None,
                cached_prompt_tokens: None,
                reasoning_tokens: None,
                cost_breakdown: None,
            },
            mink_vault::Message {
                role: mink_vault::MessageRole::Assistant,
                content: "new".into(),
                timestamp: chrono::Utc::now(),
                tool_calls: vec![mk_tc("3")],
                thinking_ms: None,
                duration_ms: None,
                steps: vec![TurnStep::ToolGroup {
                    calls: vec![mk_tc("3")],
                }],
                media: vec![],
                todos: vec![],
                cost_usd: None,
                cost_estimated: None,
                prompt_tokens: None,
                completion_tokens: None,
                cached_prompt_tokens: None,
                reasoning_tokens: None,
                cost_breakdown: None,
            },
        ];
        let compacted = compact_messages_for_ipc(&msgs);
        assert!(compacted[0].tool_calls.is_empty());
        assert!(compacted[1].tool_calls.is_empty());
        if let TurnStep::ToolGroup { calls } = &compacted[1].steps[0] {
            assert!(calls[0].arguments.ends_with("...[truncated]"));
            assert!(calls[0].output.as_deref().unwrap().len() < 3100);
        } else {
            panic!("expected ToolGroup");
        }
    }

    #[test]
    fn apply_cost_breakdown_rates_scales_to_provider_total() {
        let mut bd = mink_vault::CostBreakdown::default();
        bd.cache_reported = true;
        bd.system.cached_tokens = 1000;
        bd.tools.cached_tokens = 9000;
        bd.messages.fresh_tokens = 2000;
        bd.output.fresh_tokens = 1000;
        apply_cost_breakdown_rates(&mut bd, Some((3.0, Some(0.3), 15.0)), Some(0.048));
        assert_eq!(bd.input_rate_per_m, Some(3.0));
        assert_eq!(bd.cached_rate_per_m, Some(0.3));
        assert_eq!(bd.output_rate_per_m, Some(15.0));
        let sum = bd.system.cached_cost_usd
            + bd.tools.cached_cost_usd
            + bd.messages.fresh_cost_usd
            + bd.output.fresh_cost_usd;
        assert!((sum - 0.048).abs() < 1e-9, "got {sum}");
        assert!(bd.output.fresh_cost_usd > bd.messages.fresh_cost_usd);
    }

    #[test]
    fn apply_cost_breakdown_rates_omits_guesses_when_rates_missing() {
        let mut bd = mink_vault::CostBreakdown::default();
        bd.cache_reported = true;
        bd.system.cached_tokens = 1000;
        bd.messages.fresh_tokens = 2000;
        bd.output.fresh_tokens = 500;

        // No catalog rates at all: do not invent 1 : 0.1 : 5 splits.
        apply_cost_breakdown_rates(&mut bd, None, Some(0.05));
        assert_eq!(bd.input_rate_per_m, None);
        assert_eq!(bd.cached_rate_per_m, None);
        assert_eq!(bd.output_rate_per_m, None);
        assert_eq!(bd.system.cached_cost_usd, 0.0);
        assert_eq!(bd.messages.fresh_cost_usd, 0.0);
        assert_eq!(bd.output.fresh_cost_usd, 0.0);

        // Cached tokens present, but catalog omits cache-read rate: do not guess 0.1x.
        apply_cost_breakdown_rates(&mut bd, Some((3.0, None, 15.0)), Some(0.05));
        assert_eq!(bd.input_rate_per_m, Some(3.0));
        assert_eq!(bd.cached_rate_per_m, None);
        assert_eq!(bd.output_rate_per_m, Some(15.0));
        assert_eq!(bd.system.cached_cost_usd, 0.0);
        assert_eq!(bd.messages.fresh_cost_usd, 0.0);
        assert_eq!(bd.output.fresh_cost_usd, 0.0);

        // No cached tokens: real input/output rates still produce honest row costs.
        bd.system.cached_tokens = 0;
        apply_cost_breakdown_rates(&mut bd, Some((3.0, None, 15.0)), Some(0.02));
        let sum = bd.messages.fresh_cost_usd + bd.output.fresh_cost_usd;
        assert!((sum - 0.02).abs() < 1e-9, "got {sum}");
    }

    #[test]
    fn drafts_round_trip_and_remove_when_empty() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mink-drafts-test-{}-{nanos}", std::process::id()));
        let vault = Vault::new(dir.clone());
        vault.ensure_layout().unwrap();
        let mut map = HashMap::new();
        map.insert("t1".to_string(), "half typed message".to_string());
        save_drafts(&vault, &map);
        assert_eq!(load_drafts(&vault).get("t1").map(String::as_str), Some("half typed message"));
        map.clear();
        save_drafts(&vault, &map);
        assert!(!drafts_path(&vault).exists());
        assert!(load_drafts(&vault).is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn compact_turn_view_caps_args_and_total_output_budget() {
        let mut calls = Vec::new();
        for i in 0..20 {
            calls.push(ToolCallRecord {
                id: format!("c{i}"),
                name: "read_file".to_string(),
                arguments: "a".repeat(3000),
                output: Some("o".repeat(5000)),
                is_error: false,
            });
        }
        let view = TurnView {
            thread_id: "t1".to_string(),
            phase: mink_agent::TurnPhase::ToolRunning,
            steps: vec![TurnStep::ToolGroup { calls }],
            response_text: String::new(),
            media: Vec::new(),
            todos: Vec::new(),
            focus: None,
            pending_approvals: Vec::new(),
            error: None,
            started_at_ms: 0,
        };
        let compacted = compact_turn_view_for_ipc(&view);
        let serialized = serde_json::to_string(&compacted).unwrap();
        assert!(
            serialized.len() < 110_000,
            "expected compacted TurnView under 110KB, got {} bytes",
            serialized.len()
        );
        if let TurnStep::ToolGroup { calls } = &compacted.steps[0] {
            // Newest call keeps truncated preview; oldest calls are omitted.
            assert!(calls.last().unwrap().output.as_deref().unwrap().contains("truncated"));
            assert_eq!(calls.first().unwrap().output.as_deref(), Some("[omitted for live view]"));
            assert!(calls[0].arguments.contains("truncated"));
        } else {
            panic!("expected ToolGroup");
        }
    }
}

struct AppState {
    rt: Arc<tokio::runtime::Runtime>,
    vault: Vault,
    config: Config,
    index: Arc<RwLock<HybridIndex>>,
    agent: Arc<AgentRuntime>,
    active_thread: Option<Thread>,
    local_engine: Option<Arc<LocalLlamaEngine>>,
    pending_approvals: HashMap<String, oneshot::Sender<ApprovalReply>>,
    turn_presenters: HashMap<String, TurnPresenter>,
    suppressed_auto_dequeue: std::collections::HashSet<String>,
    event_tx: mpsc::UnboundedSender<AgentEvent>,
    active_downloads: HashMap<String, Arc<AtomicU8>>,
    restarting: bool,
    embedder_downloading: bool,
    budget: HardwareBudget,
    local_choices: Vec<LocalModelChoice>,
    discovering_models: bool,
    models_synced_live: bool,
    cloud_catalog: Vec<CloudModelChoice>,
    cloud_choices: Vec<CloudModelChoice>,
    discovering_cloud: bool,
    cloud_synced_live: bool,
    oauth_in_flight: Option<String>,
    provider_balance: Option<ProviderBalance>,
    window_focused: bool,
    drafts: HashMap<String, String>,
}

fn drafts_path(vault: &Vault) -> PathBuf {
    vault.root.join("drafts.json")
}

fn load_drafts(vault: &Vault) -> HashMap<String, String> {
    let Ok(raw) = std::fs::read_to_string(drafts_path(vault)) else {
        return HashMap::new();
    };
    serde_json::from_str::<HashMap<String, String>>(&raw).unwrap_or_default()
}

fn save_drafts(vault: &Vault, drafts: &HashMap<String, String>) {
    let path = drafts_path(vault);
    if drafts.is_empty() {
        let _ = std::fs::remove_file(path);
        return;
    }
    if let Ok(json) = serde_json::to_string_pretty(drafts) {
        let tmp = path.with_extension("json.tmp");
        if std::fs::write(&tmp, json).is_ok() {
            let _ = std::fs::rename(tmp, path);
        }
    }
}

impl AppState {
    fn active_provider(&self) -> Option<Arc<dyn LlmProvider>> {
        match self.config.provider {
            ProviderKind::Local => self
                .local_engine
                .as_ref()
                .map(|e| e.clone() as Arc<dyn LlmProvider>),
            ProviderKind::Cloud => {
                let provider = if !self.config.cloud.active_provider.is_empty() {
                    self.config.cloud.active_provider.as_str()
                } else {
                    "openai"
                };
                let model = if !self.config.cloud.active_model.is_empty() {
                    self.config.cloud.active_model.clone()
                } else {
                    self.config.openai.model.clone()
                };
                let key = self.config.resolved_provider_key(provider)?;
                match provider {
                    "openrouter" => Some(Arc::new(
                        OpenAiProvider::new(key, "https://openrouter.ai/api/v1".into(), model)
                            .with_label("OpenRouter")
                            .with_headers(vec![
                                ("HTTP-Referer".into(), "https://mink.app".into()),
                                ("X-Title".into(), "Mink".into()),
                            ]),
                    ) as Arc<dyn LlmProvider>),
                    "anthropic" => Some(Arc::new(AnthropicProvider::new(key, model)) as Arc<dyn LlmProvider>),
                    "gemini" => Some(Arc::new(
                        OpenAiProvider::new(
                            key,
                            "https://generativelanguage.googleapis.com/v1beta/openai".into(),
                            model,
                        )
                        .with_label("Google Gemini"),
                    ) as Arc<dyn LlmProvider>),
                    _ => Some(Arc::new(
                        OpenAiProvider::new(key, self.config.openai.base_url.clone(), model)
                            .with_label("OpenAI"),
                    ) as Arc<dyn LlmProvider>),
                }
            }
        }
    }

    fn init_local_engine(vault: &Vault, config: &Config) -> Option<Arc<LocalLlamaEngine>> {
        let ggufs = list_local_ggufs(&vault.models_dir());
        let chosen = if !config.local_model.is_empty() {
            let p = vault.models_dir().join(&config.local_model);
            if p.exists() {
                Some(p)
            } else {
                ggufs.into_iter().next()
            }
        } else {
            ggufs.into_iter().next()
        };
        chosen.map(|p| Arc::new(LocalLlamaEngine::new(p, config.context_tokens)))
    }

    fn set_local_engine(&mut self, path: PathBuf, context_tokens: usize) {
        if let Some(ref engine) = self.local_engine {
            engine.set_model(path, context_tokens);
        } else {
            self.local_engine = Some(Arc::new(LocalLlamaEngine::new(path, context_tokens)));
        }
    }

    fn gguf_filenames(&self) -> Vec<String> {
        list_local_ggufs(&self.vault.models_dir())
            .into_iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
            .collect()
    }

    fn folder_views(&self) -> Vec<Value> {
        self.config
            .folders
            .iter()
            .map(|f| {
                let root = Path::new(&f.path);
                let mut count = 0usize;
                let mut files = Vec::new();
                if root.is_dir() {
                    collect_folder_sample(root, root, 0, &mut count, &mut files);
                }
                json!({
                    "id": f.id,
                    "name": f.name,
                    "path": f.path,
                    "file_count": count,
                    "files": files,
                    "is_mink_repo": is_mink_repo(root),
                })
            })
            .collect()
    }

    fn snapshot_json(&self) -> Value {
        let rec = recommended_chat_model(self.budget.ram_gb);
        let threads = self.vault.list_threads().unwrap_or_default();
        let skills: Vec<Value> = self
            .vault
            .load_skills()
            .unwrap_or_default()
            .into_iter()
            .map(|s| json!({ "name": s.name, "description": s.description }))
            .collect();
        let active = self.active_thread.as_ref().map(|t| {
            json!({
                "meta": t.meta,
                "messages": compact_messages_for_ipc(&t.messages),
            })
        });
        json!({
            "config": self.config,
            "ram_gb": self.budget.ram_gb,
            "chip_brand": self.budget.chip_brand,
            "budget": self.budget,
            "local_choices": self.local_choices,
            "discovering_models": self.discovering_models,
            "models_synced_live": self.models_synced_live,
            "connected_providers": self.config.connected_cloud_providers(),
            "cloud_choices": self.cloud_choices,
            "discovering_cloud": self.discovering_cloud,
            "cloud_synced_live": self.cloud_synced_live,
            "oauth_in_flight": self.oauth_in_flight,
            "provider_balance": self.provider_balance,
            "aa_index": { "version": AA_INDEX_VERSION, "url": AA_INDEX_URL },
            "rec_model": { "display_name": rec.display_name, "filename": rec.filename },
            "local_ggufs": self.gguf_filenames(),
            "partial_downloads": list_partial_downloads(&self.vault.models_dir()),
            "threads": threads,
            "active_thread": active,
            "drafts": self.drafts,
            "agents_text": self.vault.read_agents().unwrap_or_default(),
            "skills": skills,
            "folders": self.folder_views(),
            "context_max": effective_context_tokens(&self.config),
            "turn_views": self.turn_presenters.iter().map(|(k, v)| (k.clone(), compact_turn_view_for_ipc(v.view()))).collect::<HashMap<_, _>>(),
        })
    }
}

fn effective_context_tokens(config: &Config) -> usize {
    if config.provider == ProviderKind::Cloud {
        config.context_tokens.max(128_000)
    } else {
        config.context_tokens
    }
}

fn send_js(proxy: &EventLoopProxy<UserEvent>, val: Value) {
    let _ = proxy.send_event(UserEvent::JsEvent(val));
}

fn spawn_auto_title(
    state: Arc<Mutex<AppState>>,
    proxy: EventLoopProxy<UserEvent>,
    thread: Thread,
    user_text: String,
    assistant_text: String,
) {
    let (rt, provider, expected_title, thread_id) = {
        let st = match state.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let Some(provider) = st.active_provider() else {
            return;
        };
        (
            st.rt.clone(),
            provider,
            thread.meta.title.clone(),
            thread.meta.id.clone(),
        )
    };
    rt.spawn(async move {
        let Some(new_title) = generate_thread_title(provider, &user_text, &assistant_text).await
        else {
            return;
        };
        if new_title == expected_title {
            return;
        }
        let updated = {
            let mut st = match state.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            let Some(path) = find_thread_path_by_id(&st.vault, &thread_id) else {
                return;
            };
            let Ok(mut loaded) = st.vault.load_thread(&path) else {
                return;
            };
            // Don't overwrite if the user manually renamed it in the meantime.
            if loaded.meta.title != expected_title {
                return;
            }
            loaded.meta.title = new_title;
            if st.vault.save_thread(&mut loaded).is_err() {
                return;
            }
            if st
                .active_thread
                .as_ref()
                .is_some_and(|a| a.meta.id == thread_id)
            {
                st.active_thread = Some(loaded.clone());
            }
            let threads = st.vault.list_threads().unwrap_or_default();
            let active_meta = st.active_thread.as_ref().map(|a| a.meta.clone());
            Some((threads, active_meta))
        };
        if let Some((threads, active_meta)) = updated {
            send_js(
                &proxy,
                json!({
                    "type": "threads_updated",
                    "threads": threads,
                    "active_meta": active_meta,
                }),
            );
        }
    });
}

fn spawn_balance_refresh(state: Arc<Mutex<AppState>>, proxy: EventLoopProxy<UserEvent>) {
    let (rt, key_opt) = {
        let mut st = match state.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let is_openrouter = st.config.provider == ProviderKind::Cloud
            && st.config.cloud.active_provider == "openrouter";
        if !is_openrouter {
            if st.provider_balance.take().is_some() {
                send_js(&proxy, json!({ "type": "provider_balance", "balance": null }));
            }
            return;
        }
        (st.rt.clone(), st.config.resolved_provider_key("openrouter"))
    };
    let Some(api_key) = key_opt else {
        if let Ok(mut st) = state.lock()
            && st.provider_balance.take().is_some()
        {
            send_js(&proxy, json!({ "type": "provider_balance", "balance": null }));
        }
        return;
    };
    rt.spawn(async move {
        if let Ok(bal) = fetch_openrouter_balance(&api_key).await {
            if let Ok(mut st) = state.lock() {
                let still_or = st.config.provider == ProviderKind::Cloud
                    && st.config.cloud.active_provider == "openrouter";
                if !still_or {
                    return;
                }
                st.provider_balance = Some(bal.clone());
            }
            send_js(
                &proxy,
                json!({ "type": "provider_balance", "balance": bal }),
            );
        }
    });
}

fn lookup_cloud_rates(
    config: &Config,
    catalog: &[CloudModelChoice],
    choices: &[CloudModelChoice],
) -> Option<(f64, Option<f64>, f64)> {
    if config.provider != ProviderKind::Cloud {
        return None;
    }
    let provider = if config.cloud.active_provider.is_empty() {
        "openai"
    } else {
        config.cloud.active_provider.as_str()
    };
    let model_id = if config.cloud.active_model.is_empty() {
        config.openai.model.as_str()
    } else {
        config.cloud.active_model.as_str()
    };
    let matched = catalog
        .iter()
        .chain(choices.iter())
        .find(|c| c.provider == provider && c.model_id == model_id)?;
    let (in_rate, out_rate) = if matched.price_in_per_m > 0.0 || matched.price_out_per_m > 0.0 {
        (matched.price_in_per_m, matched.price_out_per_m)
    } else if matched.price_per_m > 0.0 {
        (matched.price_per_m, matched.price_per_m)
    } else {
        return None;
    };
    let cache_rate = (matched.price_cache_read_per_m > 0.0).then_some(matched.price_cache_read_per_m);
    Some((in_rate, cache_rate, out_rate))
}

fn estimate_cloud_cost_usd(
    config: &Config,
    catalog: &[CloudModelChoice],
    choices: &[CloudModelChoice],
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
) -> Option<f64> {
    if prompt_tokens == 0 && completion_tokens == 0 {
        return None;
    }
    let (in_rate, cache_rate, out_rate) = lookup_cloud_rates(config, catalog, choices)?;
    let cached = cached_prompt_tokens.min(prompt_tokens);
    let fresh = prompt_tokens - cached;
    let cached_cost = if cached > 0 {
        cached as f64 * cache_rate?
    } else {
        0.0
    };
    let est = (fresh as f64 * in_rate + cached_cost + completion_tokens as f64 * out_rate)
        / 1_000_000.0;
    if est.is_finite() && est > 0.0 {
        Some(est)
    } else {
        None
    }
}

fn apply_cost_breakdown_rates(
    bd: &mut mink_vault::CostBreakdown,
    rates: Option<(f64, Option<f64>, f64)>,
    provider_cost_usd: Option<f64>,
) {
    let clear_costs = |bd: &mut mink_vault::CostBreakdown| {
        for row in [
            &mut bd.system,
            &mut bd.agents_md,
            &mut bd.skills,
            &mut bd.tools,
            &mut bd.summary,
            &mut bd.messages,
            &mut bd.tool_output,
            &mut bd.output,
            &mut bd.thinking,
        ] {
            row.cached_cost_usd = 0.0;
            row.fresh_cost_usd = 0.0;
        }
    };

    let Some((in_rate, cache_rate_opt, out_rate)) = rates else {
        bd.input_rate_per_m = None;
        bd.cached_rate_per_m = None;
        bd.output_rate_per_m = None;
        clear_costs(bd);
        return;
    };

    bd.input_rate_per_m = Some(in_rate);
    bd.cached_rate_per_m = cache_rate_opt;
    bd.output_rate_per_m = Some(out_rate);

    let any_cached = [
        &bd.system,
        &bd.agents_md,
        &bd.skills,
        &bd.tools,
        &bd.summary,
        &bd.messages,
        &bd.tool_output,
    ]
    .iter()
    .any(|r| r.cached_tokens > 0);

    if any_cached && cache_rate_opt.is_none() {
        clear_costs(bd);
        return;
    }

    let cache_rate = cache_rate_opt.unwrap_or(0.0);
    let mut raw_total = 0.0f64;
    for row in [
        &mut bd.system,
        &mut bd.agents_md,
        &mut bd.skills,
        &mut bd.tools,
        &mut bd.summary,
        &mut bd.messages,
        &mut bd.tool_output,
    ] {
        row.cached_cost_usd = (row.cached_tokens as f64 * cache_rate) / 1_000_000.0;
        row.fresh_cost_usd = (row.fresh_tokens as f64 * in_rate) / 1_000_000.0;
        raw_total += row.cached_cost_usd + row.fresh_cost_usd;
    }
    for row in [&mut bd.output, &mut bd.thinking] {
        row.cached_cost_usd = 0.0;
        row.fresh_cost_usd = (row.fresh_tokens as f64 * out_rate) / 1_000_000.0;
        raw_total += row.fresh_cost_usd;
    }

    if let Some(actual) = provider_cost_usd
        && actual.is_finite()
        && actual > 0.0
        && raw_total > 0.0
    {
        let scale = actual / raw_total;
        for row in [
            &mut bd.system,
            &mut bd.agents_md,
            &mut bd.skills,
            &mut bd.tools,
            &mut bd.summary,
            &mut bd.messages,
            &mut bd.tool_output,
            &mut bd.output,
            &mut bd.thinking,
        ] {
            row.cached_cost_usd *= scale;
            row.fresh_cost_usd *= scale;
        }
    }
}

fn is_mink_repo(path: &Path) -> bool {
    path.join("Cargo.toml").is_file() && path.join("crates/mink-app/Cargo.toml").is_file()
}

fn find_cargo_bin() -> PathBuf {
    let candidates = [
        "/opt/homebrew/opt/rustup/bin/cargo",
        "/usr/local/opt/rustup/bin/cargo",
    ];
    for c in candidates {
        let p = Path::new(c);
        if p.is_file() {
            return p.to_path_buf();
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(&home).join(".cargo/bin/cargo");
        if p.is_file() {
            return p;
        }
        let rustup_cargo = PathBuf::from(&home)
            .join(".rustup/toolchains/stable-aarch64-apple-darwin/bin/cargo");
        if rustup_cargo.is_file() {
            return rustup_cargo;
        }
    }
    PathBuf::from("cargo")
}

#[cfg(target_os = "macos")]
fn install_macos_menu() {
    use objc2::{MainThreadMarker, sel};
    use objc2_app_kit::{NSApplication, NSEventModifierFlags, NSMenu, NSMenuItem};
    use objc2_foundation::NSString;

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    let main_menu = NSMenu::new(mtm);

    let add_item = |menu: &NSMenu,
                    title: &str,
                    action: objc2::runtime::Sel,
                    key: &str,
                    mods: Option<NSEventModifierFlags>| {
        let item = unsafe {
            menu.addItemWithTitle_action_keyEquivalent(
                &NSString::from_str(title),
                Some(action),
                &NSString::from_str(key),
            )
        };
        if let Some(flags) = mods {
            item.setKeyEquivalentModifierMask(flags);
        }
    };

    // App menu
    let app_item = NSMenuItem::new(mtm);
    let app_menu = NSMenu::new(mtm);
    add_item(
        &app_menu,
        "About Mink",
        sel!(orderFrontStandardAboutPanel:),
        "",
        None,
    );
    app_menu.addItem(&NSMenuItem::separatorItem(mtm));
    add_item(&app_menu, "Hide Mink", sel!(hide:), "h", None);
    add_item(
        &app_menu,
        "Hide Others",
        sel!(hideOtherApplications:),
        "h",
        Some(NSEventModifierFlags::Command | NSEventModifierFlags::Option),
    );
    add_item(
        &app_menu,
        "Show All",
        sel!(unhideAllApplications:),
        "",
        None,
    );
    app_menu.addItem(&NSMenuItem::separatorItem(mtm));
    add_item(&app_menu, "Quit Mink", sel!(terminate:), "q", None);
    app_item.setSubmenu(Some(&app_menu));
    main_menu.addItem(&app_item);

    // Edit menu (enables Cmd+Z/Shift+Z/X/C/V/A in WKWebView and inputs)
    let edit_item = NSMenuItem::new(mtm);
    let edit_menu = NSMenu::new(mtm);
    edit_menu.setTitle(&NSString::from_str("Edit"));
    add_item(&edit_menu, "Undo", sel!(undo:), "z", None);
    add_item(
        &edit_menu,
        "Redo",
        sel!(redo:),
        "z",
        Some(NSEventModifierFlags::Command | NSEventModifierFlags::Shift),
    );
    edit_menu.addItem(&NSMenuItem::separatorItem(mtm));
    add_item(&edit_menu, "Cut", sel!(cut:), "x", None);
    add_item(&edit_menu, "Copy", sel!(copy:), "c", None);
    add_item(&edit_menu, "Paste", sel!(paste:), "v", None);
    add_item(
        &edit_menu,
        "Paste and Match Style",
        sel!(pasteAsPlainText:),
        "v",
        Some(
            NSEventModifierFlags::Command
                | NSEventModifierFlags::Option
                | NSEventModifierFlags::Shift,
        ),
    );
    add_item(&edit_menu, "Delete", sel!(delete:), "", None);
    add_item(&edit_menu, "Select All", sel!(selectAll:), "a", None);
    edit_item.setSubmenu(Some(&edit_menu));
    main_menu.addItem(&edit_item);

    // Window menu
    let window_item = NSMenuItem::new(mtm);
    let window_menu = NSMenu::new(mtm);
    window_menu.setTitle(&NSString::from_str("Window"));
    add_item(
        &window_menu,
        "Minimize",
        sel!(performMiniaturize:),
        "m",
        None,
    );
    add_item(&window_menu, "Zoom", sel!(performZoom:), "", None);
    window_menu.addItem(&NSMenuItem::separatorItem(mtm));
    add_item(&window_menu, "Close", sel!(performClose:), "w", None);
    window_item.setSubmenu(Some(&window_menu));
    main_menu.addItem(&window_item);

    app.setMainMenu(Some(&main_menu));
    app.setWindowsMenu(Some(&window_menu));
}

fn main() {
    tracing_subscriber::fmt::init();

    #[allow(unused_mut)]
    let mut event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    #[cfg(target_os = "macos")]
    {
        event_loop.set_activation_policy(ActivationPolicy::Regular);
        install_macos_menu();
    }

    let mut wb = WindowBuilder::new()
        .with_title("Mink")
        .with_inner_size(LogicalSize::new(1080.0, 740.0));
    #[cfg(target_os = "macos")]
    {
        wb = wb
            .with_titlebar_transparent(true)
            .with_fullsize_content_view(true)
            .with_title_hidden(true);
    }
    let window = wb.build(&event_loop).expect("failed to create window");

    let proxy = event_loop.create_proxy();
    let rt = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("tokio runtime"),
    );

    let vault = Vault::new(Vault::default_root());
    let _ = vault.ensure_layout();
    let config = vault.load_config().unwrap_or_default();
    let drafts = load_drafts(&vault);
    let mut idx = codec::load_or_new(&vault.index_path());
    if idx.sync_vault(&vault.root, None).unwrap_or(false) {
        let _ = codec::save(&vault.index_path(), &idx);
    }
    let index = Arc::new(RwLock::new(idx));
    let agent = Arc::new(AgentRuntime::new(vault.clone(), index.clone()));
    let local_engine = AppState::init_local_engine(&vault, &config);
    let threads = vault.list_threads().unwrap_or_default();
    let active_thread = threads.first().and_then(|meta| {
        let rd = std::fs::read_dir(vault.threads_dir()).ok()?;
        for entry in rd.flatten() {
            if let Ok(t) = vault.load_thread(&entry.path())
                && t.meta.id == meta.id
            {
                return Some(t);
            }
        }
        None
    });

    let budget = compute_hardware_budget(system_ram_gb(), system_chip_brand())
        .with_size_cap_gb(config.max_model_size_gb);
    let (event_tx, mut event_rx) = mpsc::unbounded_channel::<AgentEvent>();
    let state = Arc::new(Mutex::new(AppState {
        rt: rt.clone(),
        vault: vault.clone(),
        config,
        index,
        agent,
        active_thread,
        local_engine,
        pending_approvals: HashMap::new(),
        event_tx,
        active_downloads: HashMap::new(),
        restarting: false,
        embedder_downloading: false,
        budget: budget.clone(),
        local_choices: Vec::new(),
        discovering_models: true,
        models_synced_live: false,
        cloud_catalog: Vec::new(),
        cloud_choices: Vec::new(),
        discovering_cloud: true,
        cloud_synced_live: false,
        oauth_in_flight: None,
        provider_balance: None,
        window_focused: true,
        drafts,
        turn_presenters: HashMap::new(),
        suppressed_auto_dequeue: std::collections::HashSet::new(),
    }));

    spawn_balance_refresh(state.clone(), proxy.clone());

    // Non-blocking live Artificial Analysis + Hugging Face model discovery
    {
        let state_disc = state.clone();
        let proxy_disc = proxy.clone();
        let budget_disc = budget.clone();
        rt.spawn(async move {
            let (discovered, synced_live) = discover_local_models_with_status(&budget_disc).await;
            if let Ok(mut st) = state_disc.lock() {
                st.local_choices = discovered.clone();
                st.discovering_models = false;
                st.models_synced_live = synced_live;
            }
            send_js(
                &proxy_disc,
                json!({
                    "type": "models_discovered",
                    "local_choices": discovered,
                    "discovering_models": false,
                    "models_synced_live": synced_live,
                }),
            );
        });
    }

    // Non-blocking live Artificial Analysis + OpenRouter cloud model discovery
    {
        let state_cd = state.clone();
        let proxy_cd = proxy.clone();
        rt.spawn(async move {
            let (catalog, synced_live) = discover_cloud_catalog().await;
            let choices = if let Ok(mut st) = state_cd.lock() {
                let connected = st.config.connected_cloud_providers();
                let choices = select_cloud_choices(&catalog, &connected);
                st.cloud_catalog = catalog;
                st.cloud_choices = choices.clone();
                st.discovering_cloud = false;
                st.cloud_synced_live = synced_live;
                choices
            } else {
                Vec::new()
            };
            send_js(
                &proxy_cd,
                json!({
                    "type": "cloud_models_discovered",
                    "cloud_choices": choices,
                    "discovering_cloud": false,
                    "cloud_synced_live": synced_live,
                }),
            );
        });
    }

    // Forward AgentEvents to WebView
    {
        let state_ev = state.clone();
        let proxy_ev = proxy.clone();
        rt.spawn(async move {
            let mut last_token_emit: HashMap<String, std::time::Instant> = HashMap::new();
            while let Some(ev) = event_rx.recv().await {
                match ev {
                    AgentEvent::RoundStarted { ref thread_id }
                    | AgentEvent::Thinking { ref thread_id, .. }
                    | AgentEvent::Token { ref thread_id, .. }
                    | AgentEvent::ToolStart { ref thread_id, .. }
                    | AgentEvent::ToolFinished { ref thread_id, .. } => {
                        let is_token = matches!(
                            ev,
                            AgentEvent::Token { .. } | AgentEvent::Thinking { .. }
                        );
                        let view = if let Ok(mut st) = state_ev.lock() {
                            let presenter = st
                                .turn_presenters
                                .entry(thread_id.clone())
                                .or_insert_with(|| TurnPresenter::new(thread_id.clone()));
                            presenter.apply_event(&ev);
                            let should_emit = if is_token {
                                let now = std::time::Instant::now();
                                let ok = last_token_emit
                                    .get(thread_id)
                                    .is_none_or(|t| now.duration_since(*t).as_millis() >= 45);
                                if ok {
                                    last_token_emit.insert(thread_id.clone(), now);
                                }
                                ok
                            } else {
                                last_token_emit.remove(thread_id);
                                true
                            };
                            if should_emit {
                                Some(compact_turn_view_for_ipc(presenter.view()))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(view) = view {
                            send_js(
                                &proxy_ev,
                                json!({ "type": "turn_view", "thread_id": thread_id, "view": view }),
                            );
                        }
                    }
                    AgentEvent::ApprovalRequested {
                        ref thread_id,
                        ref call_id,
                        ref summary,
                        ..
                    } => {
                        let (view, should_notify) = if let Ok(mut st) = state_ev.lock() {
                            let presenter = st
                                .turn_presenters
                                .entry(thread_id.clone())
                                .or_insert_with(|| TurnPresenter::new(thread_id.clone()));
                            presenter.apply_event(&ev);
                            (Some(compact_turn_view_for_ipc(presenter.view())), !st.window_focused)
                        } else {
                            (None, false)
                        };
                        if let AgentEvent::ApprovalRequested { responder, .. } = ev {
                            if let Ok(mut st) = state_ev.lock() {
                                st.pending_approvals.insert(call_id.clone(), responder);
                            }
                        }
                        if should_notify {
                            notify_macos("Mink — Approval needed", summary);
                        }
                        if let Some(view) = view {
                            send_js(
                                &proxy_ev,
                                json!({ "type": "turn_view", "thread_id": thread_id, "view": view }),
                            );
                        }
                        send_js(
                            &proxy_ev,
                            json!({ "type": "approval_requested", "thread_id": thread_id, "call_id": call_id, "summary": summary }),
                        );
                    }
                    AgentEvent::ContextUpdated {
                        thread_id,
                        used_tokens,
                        max_tokens,
                        compacted,
                        compaction_count,
                    } => {
                        send_js(
                            &proxy_ev,
                            json!({
                                "type": "context_updated",
                                "thread_id": thread_id,
                                "used_tokens": used_tokens,
                                "max_tokens": max_tokens,
                                "compacted": compacted,
                                "compaction_count": compaction_count,
                            }),
                        );
                    }
                    AgentEvent::Usage { tok_per_sec, .. } => {
                        send_js(&proxy_ev, json!({ "type": "usage", "tok_per_sec": tok_per_sec }));
                    }
                    AgentEvent::Steered { thread_id, thread, queued } => {
                        let (threads, is_active, view) = {
                            let mut st = state_ev.lock().unwrap();
                            let presenter = TurnPresenter::new(thread_id.clone());
                            let view = presenter.view().clone();
                            st.turn_presenters.insert(thread_id.clone(), presenter);
                            let active = st
                                .active_thread
                                .as_ref()
                                .is_some_and(|t| t.meta.id == thread_id);
                            if active {
                                st.active_thread = Some(thread.clone());
                            }
                            (st.vault.list_threads().unwrap_or_default(), active, view)
                        };
                        if is_active {
                            send_js(
                                &proxy_ev,
                                json!({
                                    "type": "turn_steered",
                                    "thread_id": thread_id,
                                    "thread": { "meta": thread.meta, "messages": compact_messages_for_ipc(&thread.messages) },
                                    "threads": threads,
                                    "queued": queued,
                                    "view": view,
                                }),
                            );
                        }
                    }
                    AgentEvent::TurnFinished {
                        thread_id,
                        mut thread,
                        cancelled,
                    } => {
                        let (threads, is_active, window_focused, next_turn) = {
                            let mut st = state_ev.lock().unwrap();
                            st.turn_presenters.remove(&thread_id);
                            if let Some(last) = thread.messages.last_mut()
                                && last.role == mink_vault::MessageRole::Assistant
                            {
                                let mut dirty = false;
                                let rates = lookup_cloud_rates(
                                    &st.config,
                                    &st.cloud_catalog,
                                    &st.cloud_choices,
                                );
                                if last.cost_usd.is_none() {
                                    let pt = last.prompt_tokens.unwrap_or(0);
                                    let cached = last.cached_prompt_tokens.unwrap_or(0);
                                    let ct = last.completion_tokens.unwrap_or(0);
                                    if let Some(est) = estimate_cloud_cost_usd(
                                        &st.config,
                                        &st.cloud_catalog,
                                        &st.cloud_choices,
                                        pt,
                                        cached,
                                        ct,
                                    ) {
                                        last.cost_usd = Some(est);
                                        last.cost_estimated = Some(true);
                                        dirty = true;
                                    }
                                }
                                let final_cost = last.cost_usd;
                                if let Some(ref mut bd) = last.cost_breakdown {
                                    apply_cost_breakdown_rates(bd, rates, final_cost);
                                    dirty = true;
                                }
                                if dirty {
                                    let _ = st.vault.save_thread(&mut thread);
                                }
                            }
                            let active = st
                                .active_thread
                                .as_ref()
                                .is_some_and(|t| t.meta.id == thread_id);
                            if active {
                                st.active_thread = Some(thread.clone());
                            }
                            let suppressed = st.suppressed_auto_dequeue.remove(&thread_id);
                            let next_turn = if !cancelled && !suppressed {
                                if let Some(provider) = st.active_provider()
                                    && let Some((next_text, remaining)) =
                                        st.agent.pop_next_queued(&thread_id)
                                {
                                    st.suppressed_auto_dequeue.remove(&thread_id);
                                    let ctx_tokens = if st.config.provider == ProviderKind::Cloud {
                                        st.config.context_tokens.max(128_000)
                                    } else {
                                        st.config.context_tokens
                                    };
                                    let tx = st.event_tx.clone();
                                    let presenter = TurnPresenter::new(thread_id.clone());
                                    let view = presenter.view().clone();
                                    st.turn_presenters.insert(thread_id.clone(), presenter);
                                    let meta_preview = thread.meta.clone();
                                    let existing_msgs = thread.messages.clone();
                                    {
                                        let _guard = st.rt.enter();
                                        st.agent.spawn_turn(
                                            thread.clone(),
                                            next_text.clone(),
                                            provider,
                                            ctx_tokens,
                                            tx,
                                        );
                                    }
                                    Some((next_text, remaining, meta_preview, existing_msgs, view))
                                } else {
                                    None
                                }
                            } else {
                                None
                            };
                            (
                                st.vault.list_threads().unwrap_or_default(),
                                active,
                                st.window_focused,
                                next_turn,
                            )
                        };
                        if !cancelled && (!is_active || !window_focused) {
                            notify_macos("Mink", &format!("Finished: {}", thread.meta.title));
                        }
                        if !cancelled
                            && next_turn.is_none()
                            && thread.messages.len() == 2
                            && thread.messages[0].role == mink_vault::MessageRole::User
                            && thread.messages[1].role == mink_vault::MessageRole::Assistant
                            && !thread.messages[1].content.trim().is_empty()
                            && thread.meta.title == smart_thread_title(&thread.messages[0].content)
                        {
                            spawn_auto_title(
                                state_ev.clone(),
                                proxy_ev.clone(),
                                thread.clone(),
                                thread.messages[0].content.clone(),
                                thread.messages[1].content.clone(),
                            );
                        }
                        send_js(
                            &proxy_ev,
                            json!({
                                "type": "turn_finished",
                                "thread": { "meta": thread.meta, "messages": compact_messages_for_ipc(&thread.messages) },
                                "threads": threads,
                            }),
                        );
                        if let Some((next_text, remaining, meta_preview, existing_msgs, view)) =
                            next_turn
                        {
                            send_js(
                                &proxy_ev,
                                json!({
                                    "type": "queue_updated",
                                    "thread_id": thread_id,
                                    "queued": remaining,
                                }),
                            );
                            if is_active {
                                send_js(
                                    &proxy_ev,
                                    json!({
                                        "type": "turn_started",
                                        "thread_id": thread_id,
                                        "thread": { "meta": meta_preview, "messages": compact_messages_for_ipc(&existing_msgs) },
                                        "user_message": {
                                            "role": "user",
                                            "content": next_text,
                                            "timestamp": chrono::Utc::now().to_rfc3339(),
                                            "tool_calls": [],
                                        },
                                        "threads": threads,
                                        "view": view,
                                    }),
                                );
                            }
                        }
                        spawn_balance_refresh(state_ev.clone(), proxy_ev.clone());
                    }
                    AgentEvent::TurnError { thread_id, error } => {
                        let reloaded = if let Ok(mut st) = state_ev.lock() {
                            st.turn_presenters.remove(&thread_id);
                            st.suppressed_auto_dequeue.remove(&thread_id);
                            let found = st
                                .active_thread
                                .as_ref()
                                .filter(|a| a.meta.id == thread_id)
                                .and_then(|a| st.vault.load_thread(&a.path).ok());
                            if let Some(ref t) = found
                                && st.active_thread.as_ref().map(|a| &a.meta.id) == Some(&thread_id)
                            {
                                st.active_thread = Some(t.clone());
                            }
                            found
                        } else {
                            None
                        };
                        let mut payload = json!({ "type": "turn_error", "thread_id": thread_id, "error": error });
                        if let Some(t) = reloaded {
                            payload["thread"] = json!({ "meta": t.meta, "messages": compact_messages_for_ipc(&t.messages) });
                        }
                        send_js(&proxy_ev, payload);
                        spawn_balance_refresh(state_ev.clone(), proxy_ev.clone());
                    }
                }
            }
        });
    }

    // FSEvents watcher
    let _watcher = VaultWatcher::start(&vault.root).ok().map(|w| {
        let proxy_w = proxy.clone();
        let vault_w = vault.clone();
        let state_w = state.clone();
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_millis(250));
            let events = w.drain_debounced(Duration::from_millis(50));
            if events.is_empty() {
                continue;
            }
            let mut payload = json!({ "type": "vault_updated" });
            for ev in events {
                match ev {
                    VaultEvent::AgentsChanged => {
                        payload["agents_text"] =
                            json!(vault_w.read_agents().unwrap_or_default());
                    }
                    VaultEvent::ConfigChanged => {
                        let new_cfg = vault_w.load_config().unwrap_or_default();
                        payload["config"] = json!(new_cfg);
                        let (rt_w, new_budget) = {
                            let mut st = state_w.lock().unwrap();
                            st.config = new_cfg.clone();
                            st.budget = compute_hardware_budget(system_ram_gb(), system_chip_brand())
                                .with_size_cap_gb(new_cfg.max_model_size_gb);
                            (st.rt.clone(), st.budget.clone())
                        };
                        let st_disc = state_w.clone();
                        let px_disc = proxy_w.clone();
                        rt_w.spawn(async move {
                            let (discovered, synced_live) =
                                discover_local_models_with_status(&new_budget).await;
                            if let Ok(mut st) = st_disc.lock() {
                                st.local_choices = discovered.clone();
                                st.discovering_models = false;
                                st.models_synced_live = synced_live;
                            }
                            send_js(
                                &px_disc,
                                json!({
                                    "type": "models_discovered",
                                    "local_choices": discovered,
                                    "discovering_models": false,
                                    "models_synced_live": synced_live,
                                }),
                            );
                        });
                    }
                    VaultEvent::ThreadChanged(_) | VaultEvent::Removed(_) => {
                        payload["threads"] = json!(vault_w.list_threads().unwrap_or_default());
                    }
                    VaultEvent::SkillChanged(_) => {
                        let skills: Vec<Value> = vault_w
                            .load_skills()
                            .unwrap_or_default()
                            .into_iter()
                            .map(|s| json!({ "name": s.name, "description": s.description }))
                            .collect();
                        payload["skills"] = json!(skills);
                    }
                }
            }
            send_js(&proxy_w, payload);
        });
    });

    let ipc_proxy = proxy.clone();
    let media_dir = vault.media_dir();
    let webview = WebViewBuilder::new()
        .with_custom_protocol("mink-media".into(), move |_id, request| {
            let uri_path = request.uri().path();
            let rel = uri_path.trim_start_matches('/');
            let safe = !rel.is_empty()
                && !rel.contains("..")
                && !rel.contains('\\');
            let full = if safe {
                media_dir.join(rel)
            } else {
                std::path::PathBuf::new()
            };
            if safe && let Ok(bytes) = std::fs::read(&full) {
                let ext = full
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase());
                let mime = match ext.as_deref() {
                    Some("jpg") | Some("jpeg") => "image/jpeg",
                    Some("webp") => "image/webp",
                    Some("gif") => "image/gif",
                    Some("svg") => "image/svg+xml",
                    Some("html") | Some("htm") => "text/html; charset=utf-8",
                    _ => "image/png",
                };
                let mut builder = wry::http::Response::builder()
                    .status(200)
                    .header("Content-Type", mime);
                if matches!(ext.as_deref(), Some("html") | Some("htm")) {
                    builder = builder.header(
                        "Content-Security-Policy",
                        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:;",
                    );
                }
                builder
                    .body(std::borrow::Cow::Owned(bytes))
                    .unwrap()
            } else {
                wry::http::Response::builder()
                    .status(404)
                    .header("Content-Type", "text/plain")
                    .body(std::borrow::Cow::Borrowed(&b"Not Found"[..]))
                    .unwrap()
            }
        })
        .with_html(include_str!("../ui/index.html"))
        .with_ipc_handler(move |req| {
            let _ = ipc_proxy.send_event(UserEvent::Ipc(req.body().to_string()));
        })
        .with_devtools(cfg!(debug_assertions))
        .build(&window)
        .expect("failed to build webview");

    let mut last_unfocused_at: Option<std::time::Instant> = None;
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => *control_flow = ControlFlow::Exit,
            Event::WindowEvent {
                event: WindowEvent::Focused(focused),
                ..
            } => {
                if let Ok(mut st) = state.lock() {
                    st.window_focused = focused;
                }
                if focused {
                    if last_unfocused_at
                        .take()
                        .is_some_and(|t| t.elapsed() >= std::time::Duration::from_secs(15))
                    {
                        send_sync_state(&state, &proxy);
                    }
                } else {
                    last_unfocused_at = Some(std::time::Instant::now());
                }
            }
            Event::UserEvent(UserEvent::JsEvent(val)) => {
                let script = format!("window.__minkEvent({val})");
                let _ = webview.evaluate_script(&script);
            }
            Event::UserEvent(UserEvent::Ipc(raw)) => {
                if let Ok(cmd) = serde_json::from_str::<UiCommand>(&raw) {
                    match cmd {
                        UiCommand::DragWindow => {
                            let _ = window.drag_window();
                        }
                        UiCommand::ToggleMaximize => {
                            window.set_maximized(!window.is_maximized());
                        }
                        other => handle_command(other, &state, &proxy),
                    }
                }
            }
            _ => {}
        }
    });
}

fn handle_command(cmd: UiCommand, state: &Arc<Mutex<AppState>>, proxy: &EventLoopProxy<UserEvent>) {
    match cmd {
        UiCommand::Init => {
            let snap = state.lock().unwrap().snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::NewThread { folder_id } => {
            let mut st = state.lock().unwrap();
            let mut t = st.vault.new_thread("New Thread");
            t.meta.folder_id = folder_id.clone();
            let level = st.config.default_trust_level;
            t.meta.trust_level = Some(level);
            t.meta.auto_approve = matches!(level, TrustLevel::FullAccess);
            let _ = st.vault.save_thread(&mut t);
            st.active_thread = Some(t);
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::AddFolder => {
            let state_clone = state.clone();
            let proxy_clone = proxy.clone();
            std::thread::spawn(move || {
                let out = std::process::Command::new("osascript")
                    .arg("-e")
                    .arg("POSIX path of (choose folder with prompt \"Add folder to Mink\")")
                    .output();
                let Ok(out) = out else {
                    return;
                };
                if !out.status.success() {
                    return;
                }
                let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let clean = raw.trim_end_matches('/').to_string();
                if clean.is_empty() {
                    return;
                }
                let name = Path::new(&clean)
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .filter(|n| !n.is_empty())
                    .unwrap_or_else(|| "Folder".to_string());
                let mut st = state_clone.lock().unwrap();
                if !st.config.folders.iter().any(|f| f.path == clean) {
                    let base_id = mink_vault::thread::slugify(&name);
                    let id = if st.config.folders.iter().any(|f| f.id == base_id) {
                        format!("{base_id}-{}", st.config.folders.len() + 1)
                    } else {
                        base_id
                    };
                    st.config.folders.push(MountedFolder {
                        id,
                        name,
                        path: clean,
                    });
                    let _ = st.vault.save_config(&st.config);
                }
                let snap = st.snapshot_json();
                send_js(&proxy_clone, json!({ "type": "init", "state": snap }));
            });
        }
        UiCommand::RemoveFolder { folder_id } => {
            let mut st = state.lock().unwrap();
            st.config.folders.retain(|f| f.id != folder_id);
            let _ = st.vault.save_config(&st.config);
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::SetTrustLevel { level } => {
            let mut st = state.lock().unwrap();
            st.config.default_trust_level = level;
            let _ = st.vault.save_config(&st.config);
            let vault = st.vault.clone();
            if let Some(ref mut t) = st.active_thread {
                t.meta.trust_level = Some(level);
                t.meta.auto_approve = matches!(level, TrustLevel::FullAccess);
                let _ = vault.save_thread(t);
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::OpenFolderFinder { path } => {
            let _ = std::process::Command::new("open").arg(path).spawn();
        }
        UiCommand::CopyImageToClipboard { path } => {
            let rel = path.trim_start_matches("media/");
            if !rel.is_empty() && !rel.contains("..") && !rel.contains('/') && !rel.contains('\\') {
                let full = {
                    let st = state.lock().unwrap();
                    st.vault.media_dir().join(rel)
                };
                if full.exists() {
                    let ext = full
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|s| s.to_ascii_lowercase());
                    if matches!(ext.as_deref(), Some("html") | Some("htm")) {
                        if let Ok(bytes) = std::fs::read(&full)
                            && let Ok(mut child) = std::process::Command::new("pbcopy")
                                .stdin(std::process::Stdio::piped())
                                .spawn()
                        {
                            use std::io::Write;
                            if let Some(mut stdin) = child.stdin.take() {
                                let _ = stdin.write_all(&bytes);
                            }
                            let _ = child.wait();
                        }
                    } else {
                        let class = match ext.as_deref() {
                            Some("jpg") | Some("jpeg") => "«class JPEG»",
                            _ => "«class PNGf»",
                        };
                        let script = format!(
                            "set the clipboard to (read (POSIX file {:?}) as {class})",
                            full.to_string_lossy()
                        );
                        let _ = std::process::Command::new("osascript")
                            .arg("-e")
                            .arg(script)
                            .spawn();
                    }
                }
            }
        }
        UiCommand::OpenMediaInBrowser { path } => {
            let rel = path.trim_start_matches("media/");
            if !rel.is_empty() && !rel.contains("..") && !rel.contains('/') && !rel.contains('\\') {
                let full = {
                    let st = state.lock().unwrap();
                    st.vault.media_dir().join(rel)
                };
                let ext = full
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|s| s.to_ascii_lowercase());
                if full.exists() && matches!(ext.as_deref(), Some("html") | Some("htm")) {
                    let _ = std::process::Command::new("open").arg(full).spawn();
                }
            }
        }
        UiCommand::SyncState => send_sync_state(state, proxy),
        UiCommand::SaveImageAs { path } => {
            let rel = path.trim_start_matches("media/");
            if !rel.is_empty() && !rel.contains("..") && !rel.contains('/') && !rel.contains('\\') {
                let full = {
                    let st = state.lock().unwrap();
                    st.vault.media_dir().join(rel)
                };
                if full.exists() {
                    let is_html = full
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case("html") || s.eq_ignore_ascii_case("htm"));
                    let default_name = full
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(if is_html { "artifact.html" } else { "image.png" })
                        .to_string();
                    let prompt = if is_html {
                        "Save HTML artifact"
                    } else {
                        "Save image"
                    };
                    let script = format!(
                        "POSIX path of (choose file name with prompt \"{prompt}\" default name {:?})",
                        default_name
                    );
                    if let Ok(out) = std::process::Command::new("osascript")
                        .arg("-e")
                        .arg(script)
                        .output()
                        && out.status.success()
                    {
                        let dest = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        if !dest.is_empty() {
                            let _ = std::fs::copy(&full, dest);
                        }
                    }
                }
            }
        }
        UiCommand::SelectThread { id } => {
            let mut st = state.lock().unwrap();
            if let Ok(rd) = std::fs::read_dir(st.vault.threads_dir()) {
                for entry in rd.flatten() {
                    if let Ok(t) = st.vault.load_thread(&entry.path())
                        && t.meta.id == id
                    {
                        st.active_thread = Some(t);
                        break;
                    }
                }
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::SelectThreadByRel { rel_path } => {
            let mut st = state.lock().unwrap();
            let p = st.vault.root.join(rel_path);
            if let Ok(t) = st.vault.load_thread(&p) {
                st.active_thread = Some(t);
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::ForkThread { up_to_index } => {
            let mut st = state.lock().unwrap();
            if let Some(ref src) = st.active_thread {
                let last = src.messages.len().saturating_sub(1);
                let idx = up_to_index.map(|i| i.min(last)).unwrap_or(last);
                if let Ok(forked) = st.vault.fork_thread(src, idx) {
                    st.active_thread = Some(forked);
                }
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::CompactThread { thread_id } => {
            let (rt, vault, provider, thread, max_context_tokens, tid) = {
                let st = state.lock().unwrap();
                let target_thread = match thread_id.as_deref() {
                    Some(req_id) => st
                        .active_thread
                        .as_ref()
                        .filter(|t| t.meta.id == req_id)
                        .cloned()
                        .or_else(|| {
                            find_thread_path_by_id(&st.vault, req_id)
                                .and_then(|p| st.vault.load_thread(&p).ok())
                        }),
                    None => st.active_thread.clone(),
                };
                let Some(thread) = target_thread else {
                    return;
                };
                let tid = thread.meta.id.clone();
                if st.turn_presenters.contains_key(&tid) {
                    send_js(
                        proxy,
                        json!({
                            "type": "compact_finished",
                            "thread_id": tid,
                            "error": "Wait for the current turn to finish before compacting.",
                        }),
                    );
                    return;
                }
                let Some(provider) = st.active_provider() else {
                    send_js(
                        proxy,
                        json!({
                            "type": "compact_finished",
                            "thread_id": tid,
                            "error": "No model provider configured.",
                        }),
                    );
                    return;
                };
                (
                    st.rt.clone(),
                    st.vault.clone(),
                    provider,
                    thread,
                    effective_context_tokens(&st.config),
                    tid,
                )
            };
            send_js(proxy, json!({ "type": "compact_started", "thread_id": tid }));
            let state_c = state.clone();
            let proxy_c = proxy.clone();
            rt.spawn(async move {
                match compact_thread_history(&vault, provider, &thread, max_context_tokens).await {
                    Ok(Some(outcome)) => {
                        let updated = {
                            let mut st = state_c.lock().unwrap();
                            let Some(path) = find_thread_path_by_id(&st.vault, &tid) else {
                                return;
                            };
                            let Ok(mut loaded) = st.vault.load_thread(&path) else {
                                return;
                            };
                            if loaded.messages.len() < outcome.compact_upto {
                                None
                            } else {
                                loaded.meta.compact_summary = Some(outcome.summary);
                                loaded.meta.compact_upto = Some(outcome.compact_upto);
                                loaded.meta.context_used = Some(outcome.used_tokens);
                                loaded.meta.context_max = Some(outcome.max_tokens);
                                loaded.meta.compaction_count = Some(outcome.compaction_count);
                                if st.vault.save_thread(&mut loaded).is_ok() {
                                    if st
                                        .active_thread
                                        .as_ref()
                                        .is_some_and(|a| a.meta.id == tid)
                                    {
                                        st.active_thread = Some(loaded);
                                    }
                                    Some((
                                        outcome.used_tokens,
                                        outcome.max_tokens,
                                        outcome.compaction_count,
                                        outcome.compact_upto,
                                    ))
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some((used_tokens, max_tokens, compaction_count, compact_upto)) =
                            updated
                        {
                            send_js(
                                &proxy_c,
                                json!({
                                    "type": "context_updated",
                                    "thread_id": tid,
                                    "used_tokens": used_tokens,
                                    "max_tokens": max_tokens,
                                    "compacted": true,
                                    "compaction_count": compaction_count,
                                    "compact_upto": compact_upto,
                                }),
                            );
                        }
                        send_js(
                            &proxy_c,
                            json!({ "type": "compact_finished", "thread_id": tid }),
                        );
                    }
                    Ok(None) => {
                        send_js(
                            &proxy_c,
                            json!({ "type": "compact_finished", "thread_id": tid }),
                        );
                    }
                    Err(e) => {
                        send_js(
                            &proxy_c,
                            json!({
                                "type": "compact_finished",
                                "thread_id": tid,
                                "error": e.to_string(),
                            }),
                        );
                    }
                }
            });
        }
        UiCommand::RenameThread { id, title } => {
            let clean = title.trim().to_string();
            if !clean.is_empty() {
                let mut st = state.lock().unwrap();
                if let Some(path) = find_thread_path_by_id(&st.vault, &id)
                    && let Ok(mut t) = st.vault.load_thread(&path)
                {
                    t.meta.title = clean.clone();
                    let _ = st.vault.save_thread(&mut t);
                    if st.active_thread.as_ref().is_some_and(|a| a.meta.id == id) {
                        st.active_thread = Some(t);
                    }
                    let threads = st.vault.list_threads().unwrap_or_default();
                    let active_meta = st.active_thread.as_ref().map(|a| a.meta.clone());
                    send_js(
                        proxy,
                        json!({
                            "type": "threads_updated",
                            "threads": threads,
                            "active_meta": active_meta,
                        }),
                    );
                }
            }
        }
        UiCommand::DeleteThread { id } => {
            let mut st = state.lock().unwrap();
            st.turn_presenters.remove(&id);
            st.suppressed_auto_dequeue.insert(id.clone());
            st.agent.cancel_thread(&id);
            if st.drafts.remove(&id).is_some() {
                save_drafts(&st.vault, &st.drafts);
            }
            if let Some(path) = find_thread_path_by_id(&st.vault, &id) {
                let _ = st.vault.delete_thread(&path);
            }
            if st.active_thread.as_ref().is_some_and(|a| a.meta.id == id) {
                let next_id = st
                    .vault
                    .list_threads()
                    .unwrap_or_default()
                    .into_iter()
                    .next()
                    .map(|m| m.id);
                st.active_thread = next_id
                    .and_then(|nid| find_thread_path_by_id(&st.vault, &nid))
                    .and_then(|p| st.vault.load_thread(&p).ok());
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::RevealThread { id } => {
            let path = {
                let st = state.lock().unwrap();
                find_thread_path_by_id(&st.vault, &id)
            };
            if let Some(p) = path {
                let _ = std::process::Command::new("open").arg("-R").arg(p).spawn();
            }
        }
        UiCommand::OpenFilePath { path, line } => {
            let target = {
                let st = state.lock().unwrap();
                resolve_open_target(&st, &path)
            };
            if let Some(resolved) = target {
                open_file_in_editor_or_finder(&resolved, line);
            }
        }
        UiCommand::PickAttachment => {
            let state_clone = state.clone();
            let proxy_clone = proxy.clone();
            std::thread::spawn(move || {
                let script = r#"set chosen to choose file with prompt "Attach files or images" with multiple selections allowed
set out to ""
repeat with f in chosen
  set out to out & (POSIX path of f) & linefeed
end repeat
return out"#;
                let Ok(out) = std::process::Command::new("osascript")
                    .arg("-e")
                    .arg(script)
                    .output()
                else {
                    return;
                };
                if !out.status.success() {
                    return;
                }
                let raw = String::from_utf8_lossy(&out.stdout);
                let media_dir = {
                    let st = state_clone.lock().unwrap();
                    st.vault.media_dir()
                };
                let mut added = Vec::new();
                for line in raw.lines() {
                    let clean = line.trim();
                    if clean.is_empty() {
                        continue;
                    }
                    let src = Path::new(clean);
                    if !src.exists() {
                        continue;
                    }
                    let name = src
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "attachment".to_string());
                    let ext = src
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if is_image_ext(&ext) {
                        if let Ok(bytes) = std::fs::read(src)
                            && let Ok(item) = save_attachment_bytes(&media_dir, &name, &ext, &bytes)
                        {
                            added.push(item);
                        }
                    } else {
                        added.push(json!({
                            "id": format!("file-{}", next_attach_seq()),
                            "name": name,
                            "path": clean,
                            "is_image": false,
                            "mime": "",
                        }));
                    }
                }
                if !added.is_empty() {
                    send_js(&proxy_clone, json!({ "type": "attachments_added", "items": added }));
                }
            });
        }
        UiCommand::SaveAttachment {
            name,
            mime,
            data_base64,
        } => {
            let media_dir = {
                let st = state.lock().unwrap();
                st.vault.media_dir()
            };
            if let Ok(bytes) = decode_base64(&data_base64) {
                let ext = ext_from_name_or_mime(&name, &mime);
                if let Ok(item) = save_attachment_bytes(&media_dir, &name, &ext, &bytes) {
                    send_js(proxy, json!({ "type": "attachments_added", "items": [item] }));
                }
            }
        }
        UiCommand::RefreshBalance => {
            spawn_balance_refresh(state.clone(), proxy.clone());
        }
        UiCommand::SaveDraft { thread_id, text } => {
            let mut st = state.lock().unwrap();
            if thread_id.is_empty() {
                return;
            }
            let changed = if text.is_empty() {
                st.drafts.remove(&thread_id).is_some()
            } else if st.drafts.get(&thread_id).map(|s| s.as_str()) != Some(text.as_str()) {
                st.drafts.insert(thread_id, text);
                true
            } else {
                false
            };
            if changed {
                save_drafts(&st.vault, &st.drafts);
            }
        }
        UiCommand::SendMessage { text } => {
            let mut st = state.lock().unwrap();
            let Some(provider) = st.active_provider() else {
                return;
            };
            if st.active_thread.is_none() {
                let mut t = st.vault.new_thread("New Thread");
                t.meta.auto_approve = st.config.default_auto_approve;
                let _ = st.vault.save_thread(&mut t);
                st.active_thread = Some(t);
            }
            if let Some(thread) = st.active_thread.clone() {
                let tid = thread.meta.id.clone();
                if st.drafts.remove(&tid).is_some() {
                    save_drafts(&st.vault, &st.drafts);
                }
                if st.agent.is_running(&tid) {
                    let queued = st.agent.enqueue_steer(&tid, text);
                    send_js(
                        proxy,
                        json!({
                            "type": "queue_updated",
                            "thread_id": tid,
                            "queued": queued,
                        }),
                    );
                    return;
                }
                let ctx_tokens = if st.config.provider == ProviderKind::Cloud {
                    st.config.context_tokens.max(128_000)
                } else {
                    st.config.context_tokens
                };
                let tx = st.event_tx.clone();
                let mut meta_preview = thread.meta.clone();
                if meta_preview.title == "New Thread" || meta_preview.title.trim().is_empty() {
                    meta_preview.title = smart_thread_title(&text);
                }
                let existing_msgs = thread.messages.clone();
                let mut threads = st.vault.list_threads().unwrap_or_default();
                if let Some(entry) = threads.iter_mut().find(|m| m.id == tid) {
                    entry.title = meta_preview.title.clone();
                }
                let presenter = TurnPresenter::new(tid.clone());
                let view = presenter.view().clone();
                st.turn_presenters.insert(tid.clone(), presenter);
                {
                    let _guard = st.rt.enter();
                    st.agent.spawn_turn(thread, text.clone(), provider, ctx_tokens, tx);
                }
                send_js(
                    proxy,
                    json!({
                        "type": "turn_started",
                        "thread_id": tid,
                        "thread": { "meta": meta_preview, "messages": compact_messages_for_ipc(&existing_msgs) },
                        "user_message": {
                            "role": "user",
                            "content": text,
                            "timestamp": chrono::Utc::now().to_rfc3339(),
                            "tool_calls": [],
                        },
                        "threads": threads,
                        "view": view,
                    }),
                );
            }
        }
        UiCommand::EditMessage {
            thread_id,
            message_index,
            text,
        } => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return;
            }
            let mut st = state.lock().unwrap();
            let Some(provider) = st.active_provider() else {
                return;
            };
            if st.agent.is_running(&thread_id) {
                return;
            }
            let Some(mut thread) = st
                .active_thread
                .as_ref()
                .filter(|t| t.meta.id == thread_id)
                .cloned()
            else {
                return;
            };
            if message_index >= thread.messages.len()
                || thread.messages[message_index].role != mink_vault::MessageRole::User
            {
                return;
            }
            thread.messages.truncate(message_index);
            if thread
                .meta
                .compact_upto
                .is_some_and(|upto| upto > message_index)
            {
                thread.meta.compact_summary = None;
                thread.meta.compact_upto = None;
            }
            thread.meta.context_used = None;
            let _ = st.vault.save_thread(&mut thread);
            st.active_thread = Some(thread.clone());

            let ctx_tokens = if st.config.provider == ProviderKind::Cloud {
                st.config.context_tokens.max(128_000)
            } else {
                st.config.context_tokens
            };
            let tx = st.event_tx.clone();
            let meta_preview = thread.meta.clone();
            let existing_msgs = thread.messages.clone();
            let threads = st.vault.list_threads().unwrap_or_default();
            let presenter = TurnPresenter::new(thread_id.clone());
            let view = presenter.view().clone();
            st.turn_presenters.insert(thread_id.clone(), presenter);
            {
                let _guard = st.rt.enter();
                st.agent.spawn_turn(
                    thread,
                    trimmed.to_string(),
                    provider,
                    ctx_tokens,
                    tx,
                );
            }
            send_js(
                proxy,
                json!({
                    "type": "turn_started",
                    "thread_id": thread_id,
                    "thread": { "meta": meta_preview, "messages": compact_messages_for_ipc(&existing_msgs) },
                    "replace_messages": true,
                    "user_message": {
                        "role": "user",
                        "content": trimmed,
                        "timestamp": chrono::Utc::now().to_rfc3339(),
                        "tool_calls": [],
                    },
                    "threads": threads,
                    "view": view,
                }),
            );
        }
        UiCommand::RemoveQueued { thread_id, index } => {
            let st = state.lock().unwrap();
            let queued = st.agent.remove_queued(&thread_id, index);
            send_js(
                proxy,
                json!({
                    "type": "queue_updated",
                    "thread_id": thread_id,
                    "queued": queued,
                }),
            );
        }
        UiCommand::SteerNow { thread_id, index } => {
            let mut st = state.lock().unwrap();
            st.pending_approvals.clear();
            st.suppressed_auto_dequeue.remove(&thread_id);
            if !st.agent.steer_now(&thread_id, index) {
                if let Some((text, remaining)) = st.agent.take_queued_at(&thread_id, index) {
                    send_js(
                        proxy,
                        json!({
                            "type": "queue_updated",
                            "thread_id": thread_id,
                            "queued": remaining,
                        }),
                    );
                    if let Some(provider) = st.active_provider()
                        && let Some(thread) = st.active_thread.clone()
                        && thread.meta.id == thread_id
                    {
                        let ctx_tokens = if st.config.provider == ProviderKind::Cloud {
                            st.config.context_tokens.max(128_000)
                        } else {
                            st.config.context_tokens
                        };
                        let tx = st.event_tx.clone();
                        let meta_preview = thread.meta.clone();
                        let existing_msgs = thread.messages.clone();
                        let threads = st.vault.list_threads().unwrap_or_default();
                        let presenter = TurnPresenter::new(thread_id.clone());
                        let view = presenter.view().clone();
                        st.turn_presenters.insert(thread_id.clone(), presenter);
                        {
                            let _guard = st.rt.enter();
                            st.agent.spawn_turn(thread, text.clone(), provider, ctx_tokens, tx);
                        }
                        send_js(
                            proxy,
                            json!({
                                "type": "turn_started",
                                "thread_id": thread_id,
                                "thread": { "meta": meta_preview, "messages": compact_messages_for_ipc(&existing_msgs) },
                                "user_message": {
                                    "role": "user",
                                    "content": text,
                                    "timestamp": chrono::Utc::now().to_rfc3339(),
                                    "tool_calls": [],
                                },
                                "threads": threads,
                                "view": view,
                            }),
                        );
                    }
                }
            }
        }
        UiCommand::StopGeneration => {
            let mut st = state.lock().unwrap();
            st.pending_approvals.clear();
            let tid = st.active_thread.as_ref().map(|t| t.meta.id.clone());
            if let Some(tid) = tid {
                st.suppressed_auto_dequeue.insert(tid.clone());
                st.agent.cancel_thread(&tid);
            }
        }
        UiCommand::ApprovalReply { call_id, reply } => {
            let mut st = state.lock().unwrap();
            if let Some(tx) = st.pending_approvals.remove(&call_id) {
                let parsed = match reply.as_str() {
                    "allow_once" => ApprovalReply::AllowOnce,
                    "allow_for_thread" => ApprovalReply::AllowForThread,
                    _ => ApprovalReply::Deny,
                };
                let _ = tx.send(parsed);
            }
            for (tid, presenter) in st.turn_presenters.iter_mut() {
                if presenter.view().pending_approvals.iter().any(|p| p.call_id == call_id) {
                    presenter.resolve_approval(&call_id);
                    send_js(
                        proxy,
                        json!({
                            "type": "turn_view",
                            "thread_id": tid,
                            "view": presenter.view(),
                        }),
                    );
                    break;
                }
            }
        }
        UiCommand::SaveAgents { content } => {
            let st = state.lock().unwrap();
            let _ = st.vault.write_agents(&content);
            if let Ok(mut idx) = st.index.write()
                && idx.sync_vault(&st.vault.root, None).unwrap_or(false)
            {
                let _ = codec::save(&st.vault.index_path(), &idx);
            }
        }
        UiCommand::OpenAgentsEditor => {
            let st = state.lock().unwrap();
            let _ = std::process::Command::new("open").arg(st.vault.agents_path()).spawn();
        }
        UiCommand::OpenVaultFinder => {
            let st = state.lock().unwrap();
            let _ = std::process::Command::new("open").arg(&st.vault.root).spawn();
        }
        UiCommand::OpenUrl { url } => {
            if url.starts_with("https://") {
                let _ = std::process::Command::new("open").arg(url).spawn();
            }
        }
        UiCommand::SearchPalette { query } => {
            let st = state.lock().unwrap();
            let hits: Vec<Value> = st
                .index
                .read()
                .map(|idx| {
                    idx.search(&query, None, 8)
                        .into_iter()
                        .map(|h| {
                            json!({
                                "kind": format!("{:?}", h.chunk.kind),
                                "rel_path": h.chunk.rel_path,
                                "title": h.chunk.title,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            send_js(proxy, json!({ "type": "palette_hits", "hits": hits }));
        }
        UiCommand::PauseDownload { model_id } => {
            if let Ok(st) = state.lock()
                && let Some(sig) = st.active_downloads.get(&model_id)
            {
                sig.store(DL_PAUSE, Ordering::Relaxed);
            }
        }
        UiCommand::CancelDownload { model_id } => {
            let mut active_hit = false;
            let (ggufs, partials) = {
                let mut st = state.lock().unwrap();
                if let Some(sig) = st.active_downloads.get(&model_id) {
                    sig.store(DL_CANCEL, Ordering::Relaxed);
                    active_hit = true;
                } else if let Some(filename) = st
                    .local_choices
                    .iter()
                    .find(|c| c.id == model_id)
                    .map(|c| c.filename.clone())
                {
                    let dl_path = st
                        .vault
                        .models_dir()
                        .join(format!("{filename}.downloading"));
                    let _ = std::fs::remove_file(dl_path);
                    let gguf_path = st.vault.models_dir().join(&filename);
                    let _ = std::fs::remove_file(gguf_path);
                    if st.config.local_model == filename {
                        st.config.local_model.clear();
                        if let Some(ref e) = st.local_engine {
                            e.unload();
                        }
                        st.local_engine = None;
                        let _ = st.vault.save_config(&st.config);
                    }
                }
                (
                    st.gguf_filenames(),
                    list_partial_downloads(&st.vault.models_dir()),
                )
            };
            if !active_hit {
                send_js(
                    proxy,
                    json!({
                        "type": "download_finished",
                        "model_id": model_id,
                        "local_ggufs": ggufs,
                        "partial_downloads": partials,
                        "canceled": true,
                        "error": null,
                    }),
                );
            }
        }
        UiCommand::StartDownload { model_id } => {
            let signal = Arc::new(AtomicU8::new(DL_RUNNING));
            let (rt, vault, budget, choice_opt, already_active, should_dl_embed) = {
                let mut st = state.lock().unwrap();
                let active = if st.active_downloads.contains_key(&model_id) {
                    true
                } else {
                    st.active_downloads.insert(model_id.clone(), signal.clone());
                    false
                };
                let found = st.local_choices.iter().find(|c| c.id == model_id).cloned();
                let embed_spec = recommended_embed_model();
                let embed_exists = st.vault.models_dir().join(embed_spec.filename).exists();
                let dl_embed = !embed_exists && !st.embedder_downloading;
                if dl_embed {
                    st.embedder_downloading = true;
                }
                (
                    st.rt.clone(),
                    st.vault.clone(),
                    st.budget.clone(),
                    found,
                    active,
                    dl_embed,
                )
            };
            if already_active {
                return;
            }
            let choice = choice_opt.unwrap_or_else(|| {
                local_model_choices(budget.ram_gb, &budget.chip_brand)
                    .into_iter()
                    .next()
                    .unwrap()
            });
            let existing_len = std::fs::metadata(
                vault.models_dir().join(format!("{}.downloading", choice.filename)),
            )
            .map(|m| m.len())
            .unwrap_or(0);
            send_js(
                proxy,
                json!({
                    "type": "download_progress",
                    "model_id": model_id,
                    "downloaded": existing_len,
                    "total": choice.size_bytes.max(existing_len),
                }),
            );
            let proxy_dl = proxy.clone();
            let state_dl = state.clone();
            rt.spawn(async move {
                let models_dir = vault.models_dir();
                let mut last_emit = Instant::now() - Duration::from_secs(1);

                let res = download_gguf(
                    &choice.url,
                    &choice.filename,
                    choice.size_bytes,
                    &models_dir,
                    signal,
                    |dl, tot| {
                        if last_emit.elapsed() >= Duration::from_millis(60) || dl == tot {
                            last_emit = Instant::now();
                            send_js(
                                &proxy_dl,
                                json!({
                                    "type": "download_progress",
                                    "model_id": model_id,
                                    "downloaded": dl,
                                    "total": tot,
                                }),
                            );
                        }
                    },
                )
                .await;

                let canceled = matches!(
                    res,
                    Ok(DownloadOutcome::Paused) | Ok(DownloadOutcome::Canceled)
                );
                if !canceled && should_dl_embed {
                    let embed_spec = recommended_embed_model();
                    let _ = download_model(embed_spec, &models_dir, |_, _| {}).await;
                    if let Ok(mut st) = state_dl.lock() {
                        st.embedder_downloading = false;
                    }
                } else if should_dl_embed
                    && let Ok(mut st) = state_dl.lock()
                {
                    st.embedder_downloading = false;
                }

                let (ggufs, partials, err_opt) = {
                    let mut st = state_dl.lock().unwrap();
                    st.active_downloads.remove(&model_id);
                    (
                        st.gguf_filenames(),
                        list_partial_downloads(&st.vault.models_dir()),
                        res.err().map(|e| e.to_string()),
                    )
                };
                send_js(
                    &proxy_dl,
                    json!({
                        "type": "download_finished",
                        "model_id": model_id,
                        "local_ggufs": ggufs,
                        "partial_downloads": partials,
                        "canceled": canceled,
                        "error": err_opt,
                    }),
                );
            });
        }
        UiCommand::SelectAndContinue { model_id } => {
            let mut st = state.lock().unwrap();
            let choice_opt = st.local_choices.iter().find(|c| c.id == model_id).cloned();
            if let Some(choice) = choice_opt {
                let chat_path = st.vault.models_dir().join(&choice.filename);
                if chat_path.exists() {
                    let embed_spec = recommended_embed_model();
                    st.config.setup_complete = true;
                    st.config.provider = ProviderKind::Local;
                    st.config.local_model = choice.filename;
                    st.config.embed_model = embed_spec.filename.to_string();
                    st.config.context_tokens = st.budget.context_tokens;
                    let _ = st.vault.save_config(&st.config);
                    let ctx_tokens = st.config.context_tokens;
                    st.set_local_engine(chat_path, ctx_tokens);
                    let snap = st.snapshot_json();
                    send_js(proxy, json!({ "type": "init", "state": snap }));
                }
            }
        }
        UiCommand::DownloadModel { model_id } => {
            let signal = Arc::new(AtomicU8::new(DL_RUNNING));
            let (rt, vault, mut cfg, is_dl, budget, chosen_opt) = {
                let mut st = state.lock().unwrap();
                let was = st.active_downloads.contains_key(&model_id);
                if !was {
                    st.active_downloads.insert(model_id.clone(), signal.clone());
                }
                let found = st.local_choices.iter().find(|c| c.id == model_id).cloned();
                (
                    st.rt.clone(),
                    st.vault.clone(),
                    st.config.clone(),
                    was,
                    st.budget.clone(),
                    found,
                )
            };
            if is_dl {
                return;
            }
            let proxy_dl = proxy.clone();
            let state_dl = state.clone();
            rt.spawn(async move {
                let choice = chosen_opt.unwrap_or_else(|| {
                    local_model_choices(budget.ram_gb, &budget.chip_brand)
                        .into_iter()
                        .next()
                        .unwrap()
                });
                let embed_spec = recommended_embed_model();
                let models_dir = vault.models_dir();
                let mut last_emit = Instant::now() - Duration::from_secs(1);

                let res = download_gguf(
                    &choice.url,
                    &choice.filename,
                    choice.size_bytes,
                    &models_dir,
                    signal,
                    |dl, tot| {
                        if last_emit.elapsed() >= Duration::from_millis(60) || dl == tot {
                            last_emit = Instant::now();
                            send_js(
                                &proxy_dl,
                                json!({
                                    "type": "download_progress",
                                    "model_id": model_id,
                                    "downloaded": dl,
                                    "total": tot,
                                }),
                            );
                        }
                    },
                )
                .await;

                match res {
                    Ok(DownloadOutcome::Completed(chat_path)) => {
                        let _ = download_model(embed_spec, &models_dir, |_, _| {}).await;
                        cfg.setup_complete = true;
                        cfg.provider = ProviderKind::Local;
                        cfg.local_model = choice.filename.clone();
                        cfg.embed_model = embed_spec.filename.to_string();
                        cfg.context_tokens = budget.context_tokens;
                        let _ = vault.save_config(&cfg);

                        let snap = {
                            let mut st = state_dl.lock().unwrap();
                            st.active_downloads.remove(&model_id);
                            st.config = cfg.clone();
                            st.set_local_engine(chat_path, cfg.context_tokens);
                            st.snapshot_json()
                        };
                        send_js(&proxy_dl, json!({ "type": "download_done", "state": snap }));
                    }
                    Ok(DownloadOutcome::Paused) | Ok(DownloadOutcome::Canceled) => {
                        if let Ok(mut st) = state_dl.lock() {
                            st.active_downloads.remove(&model_id);
                        }
                    }
                    Err(e) => {
                        if let Ok(mut st) = state_dl.lock() {
                            st.active_downloads.remove(&model_id);
                        }
                        send_js(
                            &proxy_dl,
                            json!({ "type": "download_done", "error": e.to_string() }),
                        );
                    }
                }
            });
        }
        UiCommand::CompleteCloudSetup { api_key, model } => {
            let mut st = state.lock().unwrap();
            st.config.setup_complete = true;
            st.config.provider = ProviderKind::Cloud;
            st.config.set_provider_key("openai", api_key);
            if !model.trim().is_empty() {
                st.config.cloud.active_provider = "openai".into();
                st.config.cloud.active_model = model.trim().to_string();
                st.config.cloud.active_model_name = model.trim().to_string();
                st.config.openai.model = model.trim().to_string();
            }
            let _ = st.vault.save_config(&st.config);
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::StartProviderOauth { provider } => {
            let rt = {
                let mut st = state.lock().unwrap();
                if st.oauth_in_flight.is_some() {
                    return;
                }
                st.oauth_in_flight = Some(provider.clone());
                st.rt.clone()
            };
            send_js(
                proxy,
                json!({ "type": "cloud_oauth_state", "oauth_in_flight": provider }),
            );
            let state_oa = state.clone();
            let proxy_oa = proxy.clone();
            rt.spawn(async move {
                let res = run_openrouter_oauth().await;
                let payload = {
                    let mut st = state_oa.lock().unwrap();
                    st.oauth_in_flight = None;
                    match res {
                        Ok(key) => {
                            st.config.set_provider_key(&provider, key);
                            let _ = st.vault.save_config(&st.config);
                            let connected = st.config.connected_cloud_providers();
                            let choices = select_cloud_choices(&st.cloud_catalog, &connected);
                            st.cloud_choices = choices.clone();
                            json!({
                                "type": "cloud_updated",
                                "connected_providers": connected,
                                "cloud_choices": choices,
                                "oauth_in_flight": null,
                                "error": null,
                            })
                        }
                        Err(e) => {
                            let connected = st.config.connected_cloud_providers();
                            json!({
                                "type": "cloud_updated",
                                "connected_providers": connected,
                                "cloud_choices": st.cloud_choices,
                                "oauth_in_flight": null,
                                "error": e.to_string(),
                            })
                        }
                    }
                };
                send_js(&proxy_oa, payload);
                spawn_balance_refresh(state_oa.clone(), proxy_oa.clone());
            });
        }
        UiCommand::SaveProviderKey { provider, api_key } => {
            let mut st = state.lock().unwrap();
            st.config.set_provider_key(&provider, api_key);
            let _ = st.vault.save_config(&st.config);
            let connected = st.config.connected_cloud_providers();
            let choices = select_cloud_choices(&st.cloud_catalog, &connected);
            st.cloud_choices = choices.clone();
            send_js(
                proxy,
                json!({
                    "type": "cloud_updated",
                    "connected_providers": connected,
                    "cloud_choices": choices,
                    "oauth_in_flight": st.oauth_in_flight,
                    "error": null,
                }),
            );
            drop(st);
            spawn_balance_refresh(state.clone(), proxy.clone());
        }
        UiCommand::DisconnectProvider { provider } => {
            let mut st = state.lock().unwrap();
            st.config.clear_provider_key(&provider);
            let _ = st.vault.save_config(&st.config);
            let connected = st.config.connected_cloud_providers();
            let choices = select_cloud_choices(&st.cloud_catalog, &connected);
            st.cloud_choices = choices.clone();
            send_js(
                proxy,
                json!({
                    "type": "cloud_updated",
                    "connected_providers": connected,
                    "cloud_choices": choices,
                    "oauth_in_flight": st.oauth_in_flight,
                    "error": null,
                }),
            );
            drop(st);
            spawn_balance_refresh(state.clone(), proxy.clone());
        }
        UiCommand::SelectCloudModel { model_id } => {
            let mut st = state.lock().unwrap();
            if let Some(choice) = st.cloud_choices.iter().find(|c| c.id == model_id).cloned() {
                st.config.setup_complete = true;
                st.config.provider = ProviderKind::Cloud;
                st.config.cloud.active_provider = choice.provider;
                st.config.cloud.active_model = choice.model_id;
                st.config.cloud.active_model_name = choice.name;
                let _ = st.vault.save_config(&st.config);
                if let Some(ref engine) = st.local_engine {
                    engine.unload();
                }
                let snap = st.snapshot_json();
                send_js(proxy, json!({ "type": "init", "state": snap }));
                drop(st);
                spawn_balance_refresh(state.clone(), proxy.clone());
            }
        }
        UiCommand::ToggleAutoApprove { auto_approve } => {
            let mut st = state.lock().unwrap();
            st.config.default_auto_approve = auto_approve;
            let _ = st.vault.save_config(&st.config);
            let vault = st.vault.clone();
            if let Some(ref mut t) = st.active_thread {
                t.meta.auto_approve = auto_approve;
                let _ = vault.save_thread(t);
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::RerunSetup => {
            let mut st = state.lock().unwrap();
            st.config.setup_complete = false;
            let _ = st.vault.save_config(&st.config);
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::LoadExperimentalCatalog => {
            let (rt, max_bytes) = {
                let st = state.lock().unwrap();
                (st.rt.clone(), st.budget.max_model_bytes)
            };
            let proxy_exp = proxy.clone();
            send_js(
                proxy,
                json!({ "type": "experimental_catalog_loading", "loading": true }),
            );
            rt.spawn(async move {
                let catalog = discover_experimental_catalog(max_bytes).await;
                send_js(
                    &proxy_exp,
                    json!({
                        "type": "experimental_catalog_loaded",
                        "loading": false,
                        "catalog": catalog,
                    }),
                );
            });
        }
        UiCommand::SelectLocalModel { filename } => {
            let mut st = state.lock().unwrap();
            let p = st.vault.models_dir().join(&filename);
            if p.exists() {
                st.config.provider = ProviderKind::Local;
                st.config.local_model = filename;
                let _ = st.vault.save_config(&st.config);
                let ctx_tokens = st.config.context_tokens;
                st.set_local_engine(p, ctx_tokens);
                st.provider_balance = None;
                let snap = st.snapshot_json();
                send_js(proxy, json!({ "type": "init", "state": snap }));
            }
        }
        UiCommand::SwitchProvider { provider } => {
            let mut st = state.lock().unwrap();
            st.config.provider = if provider == "cloud" || provider == "openai" {
                ProviderKind::Cloud
            } else {
                st.provider_balance = None;
                ProviderKind::Local
            };
            let _ = st.vault.save_config(&st.config);
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
            drop(st);
            spawn_balance_refresh(state.clone(), proxy.clone());
        }
        UiCommand::SaveOpenai { api_key, model } => {
            let mut st = state.lock().unwrap();
            st.config.provider = ProviderKind::Cloud;
            st.config.openai.api_key = api_key.trim().to_string();
            if !model.trim().is_empty() {
                st.config.openai.model = model.trim().to_string();
            }
            let _ = st.vault.save_config(&st.config);
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
        }
        UiCommand::RebuildAndRestart => {
            let repo_path = {
                let mut st = state.lock().unwrap();
                if st.restarting {
                    return;
                }
                let active_repo = st
                    .active_thread
                    .as_ref()
                    .and_then(|t| t.meta.folder_id.as_deref())
                    .and_then(|fid| st.config.folders.iter().find(|f| f.id == fid))
                    .map(|f| PathBuf::from(&f.path))
                    .filter(|p| is_mink_repo(p));
                let Some(repo) = active_repo else {
                    send_js(
                        proxy,
                        json!({
                            "type": "restart_status",
                            "status": "error",
                            "message": "Open a chat in the Mink repo folder first.",
                        }),
                    );
                    return;
                };
                st.restarting = true;
                repo
            };
            send_js(
                proxy,
                json!({
                    "type": "restart_status",
                    "status": "building",
                    "message": "Building release...",
                }),
            );
            let state_r = state.clone();
            let proxy_r = proxy.clone();
            std::thread::spawn(move || {
                let cargo_bin = find_cargo_bin();
                let mut cmd = std::process::Command::new(&cargo_bin);
                cmd.current_dir(&repo_path)
                    .args(["build", "--release", "-p", "mink-app"]);
                if let Some(bin_dir) = cargo_bin.parent() {
                    let existing = std::env::var("PATH").unwrap_or_default();
                    let new_path = if existing.is_empty() {
                        bin_dir.display().to_string()
                    } else {
                        format!("{}:{existing}", bin_dir.display())
                    };
                    cmd.env("PATH", new_path);
                }
                let out = cmd.output();
                match out {
                    Ok(output) if output.status.success() => {
                        let bin = repo_path.join("target/release/mink");
                        match std::process::Command::new(&bin)
                            .current_dir(&repo_path)
                            .spawn()
                        {
                            Ok(_) => {
                                send_js(
                                    &proxy_r,
                                    json!({
                                        "type": "restart_status",
                                        "status": "restarting",
                                        "message": "Restarting...",
                                    }),
                                );
                                std::thread::sleep(Duration::from_millis(120));
                                std::process::exit(0);
                            }
                            Err(e) => {
                                if let Ok(mut st) = state_r.lock() {
                                    st.restarting = false;
                                }
                                send_js(
                                    &proxy_r,
                                    json!({
                                        "type": "restart_status",
                                        "status": "error",
                                        "message": format!("Failed to launch {}: {e}", bin.display()),
                                    }),
                                );
                            }
                        }
                    }
                    Ok(output) => {
                        if let Ok(mut st) = state_r.lock() {
                            st.restarting = false;
                        }
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        let tail = stderr
                            .lines()
                            .rev()
                            .find(|l| !l.trim().is_empty())
                            .unwrap_or("cargo build failed");
                        send_js(
                            &proxy_r,
                            json!({
                                "type": "restart_status",
                                "status": "error",
                                "message": tail,
                            }),
                        );
                    }
                    Err(e) => {
                        if let Ok(mut st) = state_r.lock() {
                            st.restarting = false;
                        }
                        send_js(
                            &proxy_r,
                            json!({
                                "type": "restart_status",
                                "status": "error",
                                "message": format!("Failed to run cargo: {e}"),
                            }),
                        );
                    }
                }
            });
        }
        UiCommand::DragWindow | UiCommand::ToggleMaximize => {}
    }
}

static ATTACH_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_attach_seq() -> u64 {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let seq = ATTACH_SEQ.fetch_add(1, Ordering::Relaxed);
    ms.wrapping_mul(1000).wrapping_add(seq % 1000)
}

fn find_thread_path_by_id(vault: &Vault, id: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(vault.threads_dir()).ok()?;
    for entry in rd.flatten() {
        let p = entry.path();
        if let Ok(t) = vault.load_thread(&p)
            && t.meta.id == id
        {
            return Some(p);
        }
    }
    None
}

fn resolve_open_target(st: &AppState, raw: &str) -> Option<PathBuf> {
    let cleaned = raw.trim();
    if cleaned.is_empty() {
        return None;
    }
    let expanded = if let Some(rest) = cleaned.strip_prefix("~/") {
        let home = std::env::var("HOME").ok()?;
        PathBuf::from(home).join(rest)
    } else {
        PathBuf::from(cleaned)
    };
    if expanded.is_absolute() && expanded.exists() {
        return Some(expanded);
    }
    if let Some(ref t) = st.active_thread
        && let Some(ref fid) = t.meta.folder_id
        && let Some(folder) = st.config.folders.iter().find(|f| f.id == *fid)
    {
        let cand = Path::new(&folder.path).join(cleaned);
        if cand.exists() {
            return Some(cand);
        }
    }
    for folder in &st.config.folders {
        let cand = Path::new(&folder.path).join(cleaned);
        if cand.exists() {
            return Some(cand);
        }
    }
    let in_vault = st.vault.root.join(cleaned);
    if in_vault.exists() {
        return Some(in_vault);
    }
    None
}

fn open_file_in_editor_or_finder(path: &Path, line: Option<usize>) {
    if path.is_dir() {
        let _ = std::process::Command::new("open").arg(path).spawn();
        return;
    }
    if let Some(ln) = line {
        for (bin, arg_fmt) in [
            ("zed", format!("{}:{ln}", path.display())),
            ("cursor", format!("{}:{ln}", path.display())),
            ("code", format!("{}:{ln}", path.display())),
        ] {
            let mut cmd = std::process::Command::new(bin);
            if bin == "zed" {
                cmd.arg(&arg_fmt);
            } else {
                cmd.arg("-g").arg(&arg_fmt);
            }
            if cmd.spawn().is_ok() {
                return;
            }
        }
    }
    let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
}

fn is_image_ext(ext: &str) -> bool {
    matches!(ext, "png" | "jpg" | "jpeg" | "webp" | "gif" | "svg")
}

fn ext_from_name_or_mime(name: &str, mime: &str) -> String {
    if let Some(ext) = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s.len() <= 8 && s.chars().all(|c| c.is_ascii_alphanumeric()))
    {
        return ext;
    }
    match mime.to_ascii_lowercase().as_str() {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/svg+xml" => "svg",
        "application/pdf" => "pdf",
        "text/plain" => "txt",
        "text/markdown" => "md",
        _ => "bin",
    }
    .to_string()
}

fn save_attachment_bytes(media_dir: &Path, name: &str, ext: &str, bytes: &[u8]) -> anyhow::Result<Value> {
    std::fs::create_dir_all(media_dir)?;
    let seq = next_attach_seq();
    let is_img = is_image_ext(ext);
    let safe_ext = if ext.is_empty() { "bin" } else { ext };
    let stem_clean: String = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("file")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(24)
        .collect();
    let stem = if stem_clean.is_empty() { "attach" } else { &stem_clean };
    let filename = format!("{stem}-{seq}.{safe_ext}");
    let full = media_dir.join(&filename);
    std::fs::write(&full, bytes)?;
    let mime = match safe_ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        _ => "",
    };
    let display_path = if is_img {
        format!("media/{filename}")
    } else {
        full.to_string_lossy().to_string()
    };
    Ok(json!({
        "id": format!("att-{seq}"),
        "name": name,
        "path": display_path,
        "is_image": is_img,
        "mime": mime,
    }))
}

fn decode_base64(input: &str) -> Result<Vec<u8>, &'static str> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    let val = |b: u8| -> Result<u8, &'static str> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            b'=' => Ok(0),
            _ => Err("invalid base64 character"),
        }
    };
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    for chunk in clean.chunks(4) {
        if chunk.len() < 4 {
            return Err("truncated base64 input");
        }
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let c = val(chunk[2])?;
        let d = val(chunk[3])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            out.push((b << 4) | (c >> 2));
        }
        if chunk[3] != b'=' {
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

fn collect_folder_sample(
    root: &Path,
    dir: &Path,
    depth: usize,
    count: &mut usize,
    samples: &mut Vec<String>,
) {
    if depth > 3 || *count >= 500 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        if *count >= 500 {
            break;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if matches!(
            name.as_str(),
            ".git" | "target" | "node_modules" | ".venv" | "venv" | ".DS_Store" | "__pycache__"
        ) {
            continue;
        }
        let p = entry.path();
        if p.is_dir() {
            collect_folder_sample(root, &p, depth + 1, count, samples);
        } else {
            *count += 1;
            if samples.len() < 60 {
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .to_string();
                samples.push(rel);
            }
        }
    }
}
