<div align="center">
  <img src="assets/logo.svg" alt="Mink logo" width="84" height="84" />
  <h1>mink</h1>
  <p>A fast, minimal, local-first AI engineering assistant for macOS.</p>

  <p>
    <a href="https://github.com/ChrisBellew/mink/releases/latest">
      <img src="https://img.shields.io/badge/Download_for_macOS-Apple_Silicon-58a6ff?style=for-the-badge&logo=apple&logoColor=white" alt="Download for macOS (Apple Silicon)" />
    </a>
  </p>

  <p>
    <img src="https://img.shields.io/github/v/release/ChrisBellew/mink?style=flat-square&label=release&color=58a6ff&labelColor=161b22" alt="Latest release" />
    <img src="https://img.shields.io/badge/Rust-2024%20edition-0d1117?style=flat-square&logo=rust&logoColor=e6edf3&labelColor=161b22" alt="Rust 2024" />
    <img src="https://img.shields.io/badge/macOS-native%20webview-0d1117?style=flat-square&logo=apple&logoColor=e6edf3&labelColor=161b22" alt="macOS" />
    <img src="https://img.shields.io/badge/local--first-llama.cpp%20%2B%20cloud-0d1117?style=flat-square&labelColor=161b22" alt="Local-first" />
    <img src="https://img.shields.io/badge/license-MIT-58a6ff?style=flat-square&labelColor=161b22" alt="MIT License" />
  </p>

  <p>
    <a href="#download"><strong>Download</strong></a>
    &nbsp;·&nbsp;
    <a href="#build-from-source">Build from Source</a>
    &nbsp;·&nbsp;
    <a href="#features">Features</a>
    &nbsp;·&nbsp;
    <a href="#policy-levels">Policy Levels</a>
    &nbsp;·&nbsp;
    <a href="#providers">Providers</a>
    &nbsp;·&nbsp;
    <a href="#architecture">Architecture</a>
  </p>

  <br />

  <img src="assets/hero.jpg" alt="Mink desktop app showcase" width="900" />
</div>

<br />

## Features

<table>
  <tr>
    <td width="33%" valign="top">
      <h3>Local + Cloud Models</h3>
      <p>Run GGUF models directly on Apple Silicon via <code>llama.cpp</code> with KV prefix reuse, or switch seamlessly to OpenRouter, OpenAI, Anthropic, and Google Gemini.</p>
    </td>
    <td width="33%" valign="top">
      <h3>Three Clear Policy Levels</h3>
      <p>Keep the agent predictable with <strong>Read-only</strong>, <strong>Approve for me</strong>, and <strong>Full access</strong>—folder access limits always apply.</p>
    </td>
    <td width="33%" valign="top">
      <h3>Quiet, Rich Chat UI</h3>
      <p>Collapsible <em>Working for Xs</em> traces, live todo dock, Markdown tables and task lists, image generation tiles with lightbox, and message queuing/steering.</p>
    </td>
  </tr>
</table>

- **Honest Cost & Usage Display** — Live balance and provider-reported per-message cost on OpenRouter, plus catalog-estimated spend and token counts when direct APIs omit balance endpoints.
- **Persistent Local Vault** — Conversations, configs, reusable skills, and `AGENTS.md` live as readable files in `~/mink/`, searchable with hybrid indexing.
- **Built-in Folder Indexing** — Attach any project folder for fast regex search, line-bounded file reads, and scoped edits.
- **Native macOS Polish** — Built on `tao` + `wry` (`WKWebView`) with native AppKit menus (`⌘C`, `⌘V`, `⌘A`, `⌘Z`, `⌘Q`) and a one-click **Restart** rebuild button when opened inside the Mink repo.

---

## Download

Download the latest Apple Silicon `.dmg` from [**GitHub Releases**](https://github.com/ChrisBellew/mink/releases/latest), open it, and drag **Mink** into **Applications**.

> **First launch (unsigned build):** Because releases are ad-hoc signed without an Apple Developer ID, macOS Gatekeeper will warn on first launch. Right-click **Mink.app** → **Open** (or in macOS Sequoia, allow it under **System Settings → Privacy & Security → Open Anyway**), or clear quarantine once:
> ```sh
> xattr -cr /Applications/Mink.app
> ```

---

## Build from Source

### Prerequisites
- macOS (Apple Silicon recommended for local Metal acceleration)
- Rust toolchain (2024 edition) — e.g. via `rustup`

### Run
```sh
git clone https://github.com/ChrisBellew/mink.git
cd mink
cargo run --release -p mink-app
```

> If Homebrew installed `rustup` as keg-only on your machine, add `/opt/homebrew/opt/rustup/bin` to your `PATH` (or `~/.zprofile`).

### Test
```sh
cargo test --workspace
```

The workspace test suite covers unit tests across every crate plus `offline_presenter_conformance` (including a Node smoke check against the real UI script in `crates/mink-app/ui/index.html`).

---

## Policy Levels

| Level | Reads, Search & Web | Edits in Active Folder / Skills | Shell & Outside Writes |
| :--- | :---: | :---: | :---: |
| **Read-only** | Allowed | Blocked / Ask | Ask |
| **Approve for me** *(default)* | Allowed | Allowed | Ask |
| **Full access** | Allowed | Allowed *(respects read-only folders)* | Allowed |

Sensitive path access always requires explicit approval outside full access.

---

## Providers

| Provider | Auth | Cost / Balance Transparency |
| :--- | :--- | :--- |
| **Local (`llama.cpp`)** | None (GGUF on disk) | `$0` · local inference |
| **OpenRouter** | OAuth | Live remaining balance (`/api/v1/key`) & exact provider-reported per-message cost |
| **OpenAI** | API key | Real token counts + catalog-estimated per-message cost |
| **Anthropic** | API key | Real token counts (including cache tokens) + catalog-estimated cost |
| **Google Gemini** | API key | Real token counts + catalog-estimated cost |

---

## Built-in Tools

- **Files & Shell:** `read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`, `run_shell`
- **Vault & Skills:** `vault_search`, `vault_read`, `skill_create`
- **Web & Media:** `web_search`, `web_fetch`, `generate_image`
- **Planning:** `update_todos`

---

## Architecture

Mink is organized as a focused 6-crate Rust workspace:

| Crate | Responsibility |
| :--- | :--- |
| `crates/mink-app` | Desktop app (`mink` binary), native macOS menu bar, Tauri-free `tao`/`wry` bridge, and single-file UI (`ui/index.html`) |
| `crates/mink-agent` | Streaming agent loop, turn views, steering/queue semantics, todo tracking, and conformance tests |
| `crates/mink-llm` | Local `llama.cpp` engine + cloud adapters (OpenRouter, OpenAI, Anthropic, Gemini), catalogs, and balance polling |
| `crates/mink-tools` | Tool definitions, execution, policy enforcement, web fetching, and shell runner |
| `crates/mink-index` | Folder scanning, file watching, and hybrid search indexing |
| `crates/mink-vault` | Config, thread JSONL persistence, trust levels, and `~/mink/` layout |

---

## License

MIT
