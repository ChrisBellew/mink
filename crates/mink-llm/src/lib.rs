pub mod aa_lookup;
pub mod anthropic;
pub mod catalog;
pub mod cloud_catalog;
pub mod context;
pub mod experimental_catalog;
pub mod llama_local;
pub mod oauth;
pub mod openai;
pub mod tags;
pub mod types;

pub use aa_lookup::{discover_local_models, discover_local_models_with_status};
pub use anthropic::AnthropicProvider;
pub use catalog::{
    AA_INDEX_URL, AA_INDEX_VERSION, CURATED_MODELS, DL_CANCEL, DL_PAUSE, DL_RUNNING,
    DownloadOutcome, HardwareBudget, LocalModelChoice, ModelKind, ModelSpec,
    compute_hardware_budget, download_gguf, download_model, estimate_tps,
    estimate_tps_for_model, find_model_by_id, list_local_ggufs, list_partial_downloads,
    local_model_choices, local_model_choices_for_budget, recommended_chat_model,
    recommended_embed_model, system_chip_brand, system_ram_gb,
};
pub use cloud_catalog::{CloudModelChoice, discover_cloud_catalog, select_cloud_choices};
pub use experimental_catalog::{
    ExpCloudModel, ExpLocalModel, ExperimentalCatalog, discover_experimental_catalog,
};
pub use context::{
    CompactStats, compact_messages, compact_messages_detailed,
    compact_messages_detailed_calibrated, compact_messages_detailed_with_tools,
    estimate_messages_tokens, estimate_request_tokens, estimate_tokens,
    estimate_tool_schema_tokens,
};
pub use llama_local::{
    ChatFormat, GgufHeaderMeta, LlamaEmbedder, LocalLlamaEngine, StreamNormalizer,
    compute_prefix_reuse_len, detect_chat_format, format_chatml_prompt, format_prompt_for_format,
    inspect_local_gguf_meta, is_supported_architecture, is_supported_gguf_meta,
    is_supported_pre_tokenizer, parse_gguf_header_meta, parse_tool_calls,
    parse_tool_calls_with_tools,
};
pub use oauth::{pkce_s256_challenge, run_openrouter_oauth};
pub use openai::{OpenAiProvider, fetch_openrouter_balance};
pub use tags::{
    ParsedThoughts, THINK_TAG_PAIRS, TOOL_CALL_TAG_PAIRS, might_contain_think_tag,
    parse_think_tags, strip_think_tags, strip_tool_call_tags, trailing_tag_prefix_len_ci,
};
pub use types::{
    ChatMessage, CompletionRequest, LlmProvider, ProviderBalance, Role, StreamEvent, ToolCall,
    ToolDefinition,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_local_tool_calls() {
        let raw = "Let me check.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"Cargo.toml\"}}\n</tool_call>";
        let calls = parse_tool_calls(raw);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert!(calls[0].arguments.contains("Cargo.toml"));

        let arr = "<tool_call>\n[{\"name\":\"list_dir\",\"parameters\":{\"path\":\"~\"}}]\n</tool_call>";
        let calls2 = parse_tool_calls(arr);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "list_dir");
        assert!(calls2[0].arguments.contains("~"));

        let inside_think = "<think>Use <tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\"x\"}}</tool_call> or <tool_call></tool_call></think>\n<tool_call>{\"name\":\"list_dir\",\"arguments\":{\"path\":\"~\"}}</tool_call>";
        let calls3 = parse_tool_calls(inside_think);
        assert_eq!(calls3.len(), 1);
        assert_eq!(calls3[0].name, "list_dir");

        assert!(parse_tool_calls("Use <tool_call></tool_call> XML tags.").is_empty());
    }

    #[test]
    fn recovers_trailing_tool_call_inside_unclosed_think() {
        let raw = "<think>Let me inspect the file first.\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"src/lib.rs\"}}\n</tool_call>";
        let calls = parse_tool_calls_with_tools(raw, &["read_file", "run_shell"]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        assert!(calls[0].arguments.contains("src/lib.rs"));

        let multi = "<think>Need both.\n<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call>\n<tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"b.rs\"}}</tool_call>\n";
        let calls2 = parse_tool_calls_with_tools(multi, &["read_file"]);
        assert_eq!(calls2.len(), 2);
        assert!(calls2[0].arguments.contains("a.rs"));
        assert!(calls2[1].arguments.contains("b.rs"));

        // Must NOT trigger when followed by more reasoning prose or for unknown tool names.
        let prose_after = "<think>Example <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}}</tool_call> then keep thinking";
        assert!(parse_tool_calls_with_tools(prose_after, &["read_file"]).is_empty());

        let unknown = "<think>Oops\n<tool_call>{\"name\":\"made_up\",\"arguments\":{}}</tool_call>";
        assert!(parse_tool_calls_with_tools(unknown, &["read_file"]).is_empty());

        // Closed think blocks still ignore inner tool_call mentions.
        let closed = "<think>Maybe <tool_call>{\"name\":\"read_file\",\"arguments\":{\"path\":\"wrong.rs\"}}</tool_call></think>\nDone.";
        assert!(parse_tool_calls_with_tools(closed, &["read_file"]).is_empty());
    }

    #[test]
    fn ram_tier_selection() {
        assert_eq!(recommended_chat_model(36).min_ram_gb, 32);
        assert_eq!(recommended_chat_model(16).id, "qwen3-14b-q4");
        let choices = local_model_choices(36, "Apple M5 Max");
        assert_eq!(choices.len(), 3);
        assert_eq!(choices[0].tag, "Smart");
        assert_eq!(choices[1].tag, "Balanced");
        assert_eq!(choices[2].tag, "Fast");
        assert!(choices.iter().all(|c| c.estimated_tps > 0 && c.aa_score > 0.0));
    }

    #[test]
    fn gguf_pre_tokenizer_compatibility() {
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "muse-glimmer");
        push_str(&mut buf, "tokenizer.ggml.pre");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "inkling2");

        let meta = parse_gguf_header_meta(&buf).expect("valid gguf header");
        assert_eq!(meta.architecture.as_deref(), Some("muse-glimmer"));
        assert_eq!(meta.pre_tokenizer.as_deref(), Some("inkling2"));
        assert!(is_supported_pre_tokenizer("inkling2"));
        assert!(is_supported_pre_tokenizer("qwen4"));
        assert!(is_supported_pre_tokenizer("k2-horizon"));
        assert!(is_supported_pre_tokenizer("qwen2"));
        assert!(is_supported_gguf_meta(&meta));

        assert!(is_supported_architecture("muse-glimmer"));
        assert!(is_supported_architecture("inkling2_loop"));
        assert!(is_supported_architecture("k2-horizon"));
        assert!(is_supported_architecture("minicpm5_moe"));
        assert!(is_supported_architecture("gemma4"));
        assert!(is_supported_architecture("qwen35moe"));
        assert!(!is_supported_pre_tokenizer("future-pre-99"));
        assert!(!is_supported_architecture("future-arch-99"));
        assert!(!is_supported_gguf_meta(&GgufHeaderMeta {
            architecture: Some("future-arch-99".into()),
            pre_tokenizer: Some("qwen2".into()),
        }));
    }

    #[test]
    fn native_chat_format_and_stream_normalization() {
        assert_eq!(
            detect_chat_format(Some("<|start|>system<|message|>hi<|eot|>")),
            ChatFormat::Muse
        );
        assert_eq!(
            detect_chat_format(Some("<|turn>user\nhi<turn|>")),
            ChatFormat::Gemma4
        );
        assert_eq!(
            detect_chat_format(Some("<|start_header_id|>user<|end_header_id|><|eot_id|>")),
            ChatFormat::Llama3
        );
        assert_eq!(detect_chat_format(None), ChatFormat::ChatMl);

        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "Be concise.".into(),
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: Role::User,
                content: "Hello".into(),
                tool_calls: vec![],
                tool_call_id: None,
            },
        ];
        let prompt = format_prompt_for_format(ChatFormat::Muse, &msgs, &[]);
        assert!(prompt.starts_with("<|start|>system<|message|>Be concise."));
        assert!(prompt.ends_with("<|eot|><|start|>user<|message|>Hello<|eot|><|start|>assistant"));

        let mut muse_norm = StreamNormalizer::new(ChatFormat::Muse);
        let mut collected = String::new();
        let mut stopped = false;
        for chunk in [
            " to=self<|mess",
            "age|>plan",
            "<|eom|><|start|>ass",
            "istant to=user<|message|>hello",
            "<|eo",
            "t|><|start|>user",
        ] {
            let (out, stop) = muse_norm.push(chunk);
            collected.push_str(&out);
            if stop {
                stopped = true;
                break;
            }
        }
        collected.push_str(&muse_norm.finish());
        assert!(stopped);
        assert_eq!(collected, "<think>plan</think>hello");

        let mut chatml_norm = StreamNormalizer::new(ChatFormat::ChatMl);
        let (a, s1) = chatml_norm.push("Answer<|im_");
        let (b, s2) = chatml_norm.push("end|><|im_start|>user");
        assert!(!s1);
        assert!(s2);
        assert_eq!(format!("{a}{b}"), "Answer");

        let bare = r#"<think>internal</think>
{"name": "web_search", "arguments": {"query": "test", "limit": 5}}
{"name": "not_a_tool", "arguments": {"x": 1}}"#;
        let bare_calls = parse_tool_calls_with_tools(bare, &["web_search"]);
        assert_eq!(bare_calls.len(), 1);
        assert_eq!(bare_calls[0].name, "web_search");

        let mut muse_rcp1 = StreamNormalizer::new(ChatFormat::Muse);
        let (o1, st1) = muse_rcp1.push(" to=web_search<|message|>{\"query\":\"rust\"}<|eot|>");
        assert!(st1);
        let c1 = parse_tool_calls(&o1);
        assert_eq!(c1.len(), 1);
        assert_eq!(c1[0].name, "web_search");

        let mut muse_rcp2 = StreamNormalizer::new(ChatFormat::Muse);
        let (o2, st2) = muse_rcp2
            .push(" to=tool_call<|message|>{\"name\":\"web_search\",\"arguments\":{\"query\":\"rust\"}}<|eot|>");
        assert!(st2);
        let c2 = parse_tool_calls(&o2);
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].name, "web_search");
    }

    #[test]
    fn muse_native_atem_and_leaked_kv_regression() {
        let tools = vec![ToolDefinition {
            name: "generate_image".into(),
            description: "Generate an image.".into(),
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "prompt": { "type": "string" },
                    "aspect_ratio": { "type": "string" }
                },
                "required": ["prompt"]
            }),
        }];
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "Be concise.".into(),
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: Role::User,
                content: "Draw mockups".into(),
                tool_calls: vec![],
                tool_call_id: None,
            },
            ChatMessage {
                role: Role::Assistant,
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "tc_1".into(),
                    name: "generate_image".into(),
                    arguments: r#"{"prompt":"cat","aspect_ratio":"16:9"}"#.into(),
                }],
                tool_call_id: None,
            },
            ChatMessage {
                role: Role::Tool,
                content: "saved media/1.png".into(),
                tool_calls: vec![],
                tool_call_id: Some("tc_1".into()),
            },
        ];

        // Prompt matches Muse Glimmer's native atem template (no conflicting <tool_call> instructions)
        let prompt = format_prompt_for_format(ChatFormat::Muse, &msgs, &tools);
        assert!(prompt.contains("<atem:function_calls>"));
        assert!(!prompt.contains("<tool_call>"));
        assert!(prompt.contains("# Valid recipients:"));
        assert!(prompt.contains("<|start|>assistant to=generate_image<|message|><atem:function_calls>"));
        assert!(prompt.contains("<atem:parameter name=\"prompt\">cat</atem:parameter>"));
        assert!(prompt.contains("<|start|>tool generate_image<|message|><tool_output name=\"generate_image\">\nsaved media/1.png\n</tool_output><|eot|>"));

        // Exact leaked Muse Glimmer output from the bug report, fed in small chunks
        let leaked = concat!(
            "generate_image<|message|>prompt=\"Clean dark-mode UI\"\n",
            "aspect_ratio=\"16:9\"\n",
            "generate_image<|message|>generate_image<|message|>prompt=\"Modern dark panel\"\n",
            "aspect_ratio=\"16:9\"\n",
            "generate_image<|message|>prompt=\"Minimal \\\"Raycast\\\" popover\"\n",
            "aspect_ratio=\"16:9\""
        );
        let mut norm = StreamNormalizer::new_with_tools(ChatFormat::Muse, &["generate_image"]);
        let mut out = String::new();
        for ch in leaked.as_bytes().chunks(7) {
            let s = std::str::from_utf8(ch).unwrap();
            let (piece, stop) = norm.push(s);
            out.push_str(&piece);
            if stop {
                break;
            }
        }
        out.push_str(&norm.finish());
        assert!(!out.contains("<|message|>"), "leaked marker in: {out}");
        let calls = parse_tool_calls(&out);
        assert_eq!(calls.len(), 3, "expected 3 tool calls, got: {calls:?}");
        assert!(calls.iter().all(|c| c.name == "generate_image"));
        let a0: serde_json::Value = serde_json::from_str(&calls[0].arguments).unwrap();
        let a1: serde_json::Value = serde_json::from_str(&calls[1].arguments).unwrap();
        let a2: serde_json::Value = serde_json::from_str(&calls[2].arguments).unwrap();
        assert_eq!(a0["prompt"], "Clean dark-mode UI");
        assert_eq!(a0["aspect_ratio"], "16:9");
        assert_eq!(a1["prompt"], "Modern dark panel");
        assert_eq!(a2["prompt"], "Minimal \"Raycast\" popover");

        // Native <atem:function_calls> inside to=<tool><|message|>
        // Parameter values in Muse's atem format are raw text (not XML-escaped); attribute names are escaped.
        let native = concat!(
            " to=self<|message|>I'll generate an image.<|eom|>",
            "<|start|>assistant to=generate_image<|message|>",
            "<atem:function_calls>\n",
            "<atem:invoke name=\"generate_image\">\n",
            "<atem:parameter name=\"prompt\">A \"minimal\" logo & icon</atem:parameter>\n",
            "<atem:parameter name=\"aspect_ratio\">1:1</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eot|>"
        );
        let mut norm_native = StreamNormalizer::new_with_tools(ChatFormat::Muse, &["generate_image"]);
        let (n_out, n_stop) = norm_native.push(native);
        assert!(n_stop);
        let n_calls = parse_tool_calls(&n_out);
        assert_eq!(n_calls.len(), 1);
        assert_eq!(n_calls[0].name, "generate_image");
        let n_args: serde_json::Value = serde_json::from_str(&n_calls[0].arguments).unwrap();
        assert_eq!(n_args["prompt"], "A \"minimal\" logo & icon");
        assert_eq!(n_args["aspect_ratio"], "1:1");

        // Bare <atem:function_calls> outside recipient routing is also parsed
        let bare_atem = "<atem:function_calls>\n<atem:invoke name=\"web_search\">\n<atem:parameter name=\"query\">rust</atem:parameter>\n<atem:parameter name=\"limit\">5</atem:parameter>\n<atem:parameter name=\"meta\">{\"k\":true}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let b_calls = parse_tool_calls(bare_atem);
        assert_eq!(b_calls.len(), 1);
        let b_args: serde_json::Value = serde_json::from_str(&b_calls[0].arguments).unwrap();
        assert_eq!(b_args["query"], "rust");
        assert_eq!(b_args["limit"], "5");
        assert_eq!(b_args["meta"], serde_json::json!({"k": true}));
    }

    #[test]
    fn kv_prefix_reuse_len_cases() {
        assert_eq!(compute_prefix_reuse_len::<i32>(&[], &[1, 2, 3]), 0);
        assert_eq!(compute_prefix_reuse_len(&[1, 2, 3], &[4, 5, 6]), 0);
        assert_eq!(compute_prefix_reuse_len(&[1, 2, 3], &[1, 2, 3, 4, 5]), 3);
        assert_eq!(compute_prefix_reuse_len(&[1, 2, 3, 9], &[1, 2, 3, 4, 5]), 3);
        assert_eq!(compute_prefix_reuse_len(&[1, 2, 3], &[1, 2, 3]), 2);
        assert_eq!(compute_prefix_reuse_len(&[7], &[7]), 0);
    }

    #[test]
    fn pkce_rfc7636_challenge_matches_vector() {
        assert_eq!(
            pkce_s256_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
    }

    #[test]
    fn cloud_choices_selects_five_sensible_tiers_and_filters_extremes() {
        let mk = |provider: &str, id: &str, name: &str, aa: f32, price: f64| CloudModelChoice {
            id: format!("{provider}:{id}"),
            provider: provider.into(),
            model_id: id.into(),
            name: name.into(),
            creator: provider.into(),
            aa_score: aa,
            price_per_m: price,
            price_in_per_m: price,
            price_out_per_m: price,
            price_cache_read_per_m: 0.0,
            tag: String::new(),
            recommended: false,
        };
        let catalog = vec![
            mk("openai", "gpt-pro", "GPT Pro", 62.0, 60.0),
            mk("anthropic", "claude-opus", "Claude Opus", 58.0, 10.0),
            mk("gemini", "gemini-pro", "Gemini Pro", 55.0, 4.0),
            mk("anthropic", "claude-sonnet", "Claude Sonnet", 52.0, 2.5),
            mk("openai", "gpt-mid", "GPT Mid", 49.0, 1.0),
            mk("gemini", "gemini-flash", "Gemini Flash", 44.0, 0.35),
            mk("openai", "gpt-mini", "GPT Mini", 38.0, 0.12),
            mk("openai", "gpt-nano", "GPT Nano", 15.0, 0.03),
        ];
        let choices = select_cloud_choices(
            &catalog,
            &["openai".into(), "anthropic".into(), "gemini".into()],
        );
        assert_eq!(choices.len(), 5);
        assert_eq!(choices[0].tag, "Smartest");
        assert_eq!(choices[0].name, "Claude Opus");
        assert_eq!(choices[1].tag, "Smart");
        assert!(choices[1].recommended);
        assert_eq!(choices[2].tag, "Balanced");
        assert_eq!(choices[3].tag, "Cheap");
        assert_eq!(choices[4].tag, "Cheapest");
        assert_eq!(choices[4].name, "GPT Mini");
        // Strictly descending in both price and AA score along the Pareto frontier
        for w in choices.windows(2) {
            assert!(w[0].price_per_m >= w[1].price_per_m);
            assert!(w[0].aa_score >= w[1].aa_score);
        }

        // Smaller provider pool still filters extremes and falls back cleanly to 3 tiers
        let small = vec![
            mk("openai", "gpt-pro", "GPT Pro", 62.0, 60.0),
            mk("anthropic", "claude-opus", "Claude Opus", 55.1, 8.0),
            mk("anthropic", "claude-sonnet", "Claude Sonnet", 52.0, 3.0),
            mk("openai", "gpt-mini", "GPT Mini", 42.0, 0.25),
            mk("openai", "gpt-nano", "GPT Nano", 15.0, 0.05),
        ];
        let trio = select_cloud_choices(&small, &["openai".into(), "anthropic".into()]);
        assert_eq!(trio.len(), 3);
        assert_eq!(trio[0].tag, "Smart");
        assert_eq!(trio[0].name, "Claude Opus");
        assert_eq!(trio[1].tag, "Balanced");
        assert_eq!(trio[1].name, "Claude Sonnet");
        assert_eq!(trio[2].tag, "Cheap");
        assert_eq!(trio[2].name, "GPT Mini");

        // When frontier < 5 and pool supplements a dominated model, AA score stays descending
        let dominated_pool = vec![
            mk("openrouter", "opus", "Opus", 55.1, 8.0),
            mk("openrouter", "helium", "Helium", 54.8, 3.0),
            mk("openrouter", "sonnet", "Sonnet", 52.0, 4.0),
            mk("openrouter", "terra", "Terra", 47.0, 2.0),
            mk("openrouter", "haiku", "Haiku", 36.0, 0.2),
        ];
        let five = select_cloud_choices(&dominated_pool, &["openrouter".into()]);
        assert_eq!(five.len(), 5);
        assert_eq!(five[0].name, "Opus");
        assert_eq!(five[1].name, "Helium");
        assert_eq!(five[2].name, "Sonnet");
        for w in five.windows(2) {
            assert!(w[0].aa_score >= w[1].aa_score);
        }
    }

    #[test]
    fn http_error_unwraps_provider_json() {
        let or_err = r#"{"error":{"message":"Insufficient credits","code":402}}"#;
        let msg = openai::format_http_error(
            "OpenRouter",
            "google/gemini-4-neon",
            reqwest::StatusCode::PAYMENT_REQUIRED,
            or_err,
        );
        assert!(msg.contains("Insufficient OpenRouter credits"));
        assert!(!msg.contains('{'));

        let rl_err = r#"{"error":{"message":"Rate limit exceeded"}}"#;
        let rl = openai::format_http_error(
            "OpenAI",
            "gpt-4o-mini",
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            rl_err,
        );
        assert!(rl.contains("OpenAI rate limit or quota exceeded"));
        assert!(!rl.contains('{'));
    }

    #[test]
    fn context_compaction_never_orphans_tool_messages() {
        let mk_msg = |role: Role, content: &str, tc: Vec<ToolCall>, tcid: Option<&str>| ChatMessage {
            role,
            content: content.into(),
            tool_calls: tc,
            tool_call_id: tcid.map(str::to_string),
        };
        let big = "x".repeat(1200);
        let msgs = vec![
            mk_msg(Role::System, "sys", vec![], None),
            mk_msg(
                Role::Assistant,
                "<think>long reasoning</think>calling tool",
                vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: "{}".into(),
                }],
                None,
            ),
            mk_msg(Role::Tool, &big, vec![], Some("c1")),
            mk_msg(Role::User, "next", vec![], None),
            mk_msg(Role::Assistant, "ok1", vec![], None),
            mk_msg(Role::User, "next2", vec![], None),
            mk_msg(Role::Assistant, "ok2", vec![], None),
        ];
        let (compacted, _) = compact_messages(&msgs, 120);
        assert!(compacted.len() >= 2);
        assert_ne!(compacted[1].role, Role::Tool);
    }

    #[test]
    fn context_compaction_shrinks_old_tool_output() {
        let big = "x".repeat(2000);
        let msgs = vec![
            ChatMessage { role: Role::System, content: "sys".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::Tool, content: big, tool_call_id: Some("1".into()), tool_calls: vec![] },
            ChatMessage { role: Role::User, content: "u1".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::Assistant, content: "a1".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::User, content: "u2".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::Assistant, content: "a2".into(), tool_call_id: None, tool_calls: vec![] },
        ];
        let (compacted, _) = compact_messages(&msgs, 200);
        assert!(compacted[1].content.contains("compacted"));
    }

    #[test]
    fn context_compaction_drops_oldest_when_still_over_budget() {
        let mut msgs = vec![ChatMessage {
            role: Role::System,
            content: "sys".into(),
            tool_call_id: None,
            tool_calls: vec![],
        }];
        for i in 0..10 {
            msgs.push(ChatMessage {
                role: Role::User,
                content: format!("msg {i} {}", "x".repeat(400)),
                tool_call_id: None,
                tool_calls: vec![],
            });
        }
        let (compacted, used) = compact_messages(&msgs, 600);
        assert!(used <= 600);
        assert!(compacted.len() < msgs.len());
        assert!(compacted[0].content.contains("compacted to fit"));
    }

    #[test]
    fn context_compaction_protects_active_turn_and_stops_once_under_budget() {
        let big = "x".repeat(1200);
        let msgs = vec![
            ChatMessage { role: Role::System, content: "sys".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::User, content: "turn 1".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::Tool, content: big.clone(), tool_call_id: Some("old1".into()), tool_calls: vec![] },
            ChatMessage { role: Role::Assistant, content: "done 1".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::User, content: "turn 2 active".into(), tool_call_id: None, tool_calls: vec![] },
            ChatMessage { role: Role::Tool, content: "active_tool_output_must_stay_intact".into(), tool_call_id: Some("act1".into()), tool_calls: vec![] },
        ];
        // Budget enough for compacted old1 + intact act1
        let (compacted, _) = compact_messages(&msgs, 250);
        assert!(compacted[2].content.contains("compacted"));
        assert_eq!(compacted.last().unwrap().content, "active_tool_output_must_stay_intact");
    }

    #[test]
    fn format_chatml_uses_json_tools_and_preserves_calls() {
        let tools = vec![ToolDefinition {
            name: "list_dir".into(),
            description: "List dir".into(),
            parameters: serde_json::json!({"type": "object"}),
        }];
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "sys".into(),
                tool_call_id: None,
                tool_calls: vec![],
            },
            ChatMessage {
                role: Role::Assistant,
                content: "".into(),
                tool_call_id: None,
                tool_calls: vec![ToolCall {
                    id: "1".into(),
                    name: "list_dir".into(),
                    arguments: r#"{"path":"."}"#.into(),
                }],
            },
            ChatMessage {
                role: Role::Tool,
                content: "a.txt".into(),
                tool_call_id: Some("1".into()),
                tool_calls: vec![],
            },
        ];
        let prompt = format_chatml_prompt(&msgs, &tools);
        assert!(prompt.contains("<tools>"));
        assert!(prompt.contains("\"type\":\"function\""));
        assert!(prompt.contains("<tool_call>"));
        assert!(prompt.contains("<tool_response>"));
    }
}
