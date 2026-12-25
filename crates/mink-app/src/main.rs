use mink_agent::{AgentEvent, AgentRuntime, ApprovalReply, TurnPresenter, TurnView, notify_macos};
use mink_index::{HybridIndex, codec};
use mink_llm::{
    AA_INDEX_URL, AA_INDEX_VERSION, AnthropicProvider, CloudModelChoice, DL_CANCEL, DL_PAUSE,
    DL_RUNNING, DownloadOutcome, HardwareBudget, LlmProvider, LocalLlamaEngine, LocalModelChoice,
    OpenAiProvider, ProviderBalance, compute_hardware_budget, discover_cloud_catalog,
    discover_local_models_with_status, download_gguf, download_model, fetch_openrouter_balance,
    list_local_ggufs, list_partial_downloads, local_model_choices, recommended_chat_model,
    recommended_embed_model, run_openrouter_oauth, select_cloud_choices, system_chip_brand,
    system_ram_gb,
};
use mink_vault::{
    Config, FolderAccess, MountedFolder, ProviderKind, Thread, TrustLevel, Vault, VaultEvent,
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
    ForkThread,
    AddFolder,
    RemoveFolder { folder_id: String },
    ToggleFolderAccess { folder_id: String },
    SetTrustLevel { level: TrustLevel },
    OpenFolderFinder { path: String },
    SendMessage { text: String },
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

#[cfg(test)]
mod tests {
    use super::*;
    use mink_vault::{ToolCallRecord, TurnStep};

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
                    "access": f.access,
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
                "messages": t.messages,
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

fn estimate_cloud_cost_usd(
    config: &Config,
    catalog: &[CloudModelChoice],
    choices: &[CloudModelChoice],
    prompt_tokens: usize,
    completion_tokens: usize,
) -> Option<f64> {
    if config.provider != ProviderKind::Cloud || (prompt_tokens == 0 && completion_tokens == 0) {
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
    let est = if matched.price_in_per_m > 0.0 || matched.price_out_per_m > 0.0 {
        (prompt_tokens as f64 * matched.price_in_per_m
            + completion_tokens as f64 * matched.price_out_per_m)
            / 1_000_000.0
    } else if matched.price_per_m > 0.0 {
        ((prompt_tokens + completion_tokens) as f64 * matched.price_per_m) / 1_000_000.0
    } else {
        return None;
    };
    if est.is_finite() && est > 0.0 {
        Some(est)
    } else {
        None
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
                    | AgentEvent::Token { ref thread_id, .. }
                    | AgentEvent::ToolStart { ref thread_id, .. }
                    | AgentEvent::ToolFinished { ref thread_id, .. } => {
                        let is_token = matches!(ev, AgentEvent::Token { .. });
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
                        let view = if let Ok(mut st) = state_ev.lock() {
                            let presenter = st
                                .turn_presenters
                                .entry(thread_id.clone())
                                .or_insert_with(|| TurnPresenter::new(thread_id.clone()));
                            presenter.apply_event(&ev);
                            Some(compact_turn_view_for_ipc(presenter.view()))
                        } else {
                            None
                        };
                        if let AgentEvent::ApprovalRequested { responder, .. } = ev {
                            if let Ok(mut st) = state_ev.lock() {
                                st.pending_approvals.insert(call_id.clone(), responder);
                            }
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
                                    "thread": { "meta": thread.meta, "messages": thread.messages },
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
                        let (threads, is_active, next_turn) = {
                            let mut st = state_ev.lock().unwrap();
                            st.turn_presenters.remove(&thread_id);
                            if let Some(last) = thread.messages.last_mut()
                                && last.role == mink_vault::MessageRole::Assistant
                                && last.cost_usd.is_none()
                            {
                                let pt = last.prompt_tokens.unwrap_or(0);
                                let ct = last.completion_tokens.unwrap_or(0);
                                if let Some(est) = estimate_cloud_cost_usd(
                                    &st.config,
                                    &st.cloud_catalog,
                                    &st.cloud_choices,
                                    pt,
                                    ct,
                                ) {
                                    last.cost_usd = Some(est);
                                    last.cost_estimated = Some(true);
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
                            (st.vault.list_threads().unwrap_or_default(), active, next_turn)
                        };
                        if !is_active {
                            notify_macos("Mink", &format!("Finished: {}", thread.meta.title));
                        }
                        send_js(
                            &proxy_ev,
                            json!({
                                "type": "turn_finished",
                                "thread": { "meta": thread.meta, "messages": thread.messages },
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
                                        "thread": { "meta": meta_preview, "messages": existing_msgs },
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
                            payload["thread"] = json!({ "meta": t.meta, "messages": t.messages });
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
                let mime = match full.extension().and_then(|e| e.to_str()) {
                    Some("jpg") | Some("jpeg") => "image/jpeg",
                    Some("webp") => "image/webp",
                    _ => "image/png",
                };
                wry::http::Response::builder()
                    .status(200)
                    .header("Content-Type", mime)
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

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => *control_flow = ControlFlow::Exit,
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
                        access: FolderAccess::ReadWrite,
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
        UiCommand::ToggleFolderAccess { folder_id } => {
            let mut st = state.lock().unwrap();
            let mut new_access = None;
            for f in &mut st.config.folders {
                if f.id == folder_id {
                    f.access = match f.access {
                        FolderAccess::ReadOnly => FolderAccess::ReadWrite,
                        FolderAccess::ReadWrite => FolderAccess::ReadOnly,
                    };
                    new_access = Some(f.access);
                    break;
                }
            }
            let _ = st.vault.save_config(&st.config);
            let vault = st.vault.clone();
            if new_access == Some(FolderAccess::ReadOnly)
                && let Some(ref mut t) = st.active_thread
                && t.meta.folder_id.as_deref() == Some(folder_id.as_str())
            {
                t.meta.trust_level = Some(TrustLevel::ReadOnly);
                t.meta.auto_approve = false;
                let _ = vault.save_thread(t);
            }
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
                    let class = match full
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|s| s.to_ascii_lowercase())
                        .as_deref()
                    {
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
        UiCommand::SaveImageAs { path } => {
            let rel = path.trim_start_matches("media/");
            if !rel.is_empty() && !rel.contains("..") && !rel.contains('/') && !rel.contains('\\') {
                let full = {
                    let st = state.lock().unwrap();
                    st.vault.media_dir().join(rel)
                };
                if full.exists() {
                    let default_name = full
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("image.png")
                        .to_string();
                    let script = format!(
                        "POSIX path of (choose file name with prompt \"Save image\" default name {:?})",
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
        UiCommand::ForkThread => {
            let mut st = state.lock().unwrap();
            if let Some(ref src) = st.active_thread {
                let last = src.messages.len().saturating_sub(1);
                if let Ok(forked) = st.vault.fork_thread(src, last) {
                    st.active_thread = Some(forked);
                }
            }
            let snap = st.snapshot_json();
            send_js(proxy, json!({ "type": "init", "state": snap }));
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
                    let title: String = text.lines().next().unwrap_or("Chat").chars().take(48).collect();
                    if !title.is_empty() {
                        meta_preview.title = title;
                    }
                }
                let existing_msgs = thread.messages.clone();
                let threads = st.vault.list_threads().unwrap_or_default();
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
                        "thread": { "meta": meta_preview, "messages": existing_msgs },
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
                                "thread": { "meta": meta_preview, "messages": existing_msgs },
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
