<p align="center">
  <img src="docs/assets/logo.svg" width="112" height="112" alt="AIO Local icon">
</p>

<h1 align="center">AIO Local</h1>

<p align="center">
  <strong>A local, memory-first AI workspace for Intel laptops.</strong><br>
  Chat, image generation, documents, code and reverse engineering — all on
  <code>127.0.0.1</code>, with no cloud calls.
</p>

<p align="center">
  <a href="#requirements"><img alt="Intel x86-64 only" src="https://img.shields.io/badge/Intel%C2%AE-x86--64-0b74c4"></a>
  <a href="#data-and-privacy"><img alt="100% local, no cloud" src="https://img.shields.io/badge/100%25_local-no_cloud-2ea043"></a>
  <a href="#requirements"><img alt="OpenVINO and OVMS" src="https://img.shields.io/badge/OpenVINO-OVMS-5c2d91"></a>
  <a href="#what-works-in-v049"><img alt="REA embedded, 274 tools" src="https://img.shields.io/badge/REA-274_tools-8957e5"></a>
  <a href="#what-works-in-v049"><img alt="Local image generation" src="https://img.shields.io/badge/Image_generation-Stable_Diffusion-e85d75"></a>
  <a href="#what-works-in-v049"><img alt="Inpainting and image editing" src="https://img.shields.io/badge/Inpainting-DreamShaper_8-d29922"></a>
  <a href="#what-works-in-v049"><img alt="GIMP 3 dock with the Intel OpenVINO plugin" src="https://img.shields.io/badge/GIMP_3-OpenVINO_dock-5c5543"></a>
  <a href="#requirements"><img alt="Windows 10 and 11 x64" src="https://img.shields.io/badge/Windows-10_%7C_11_x64-0078d4"></a>
  <a href="LICENSE"><img alt="AGPL-3.0-or-later" src="https://img.shields.io/badge/licence-AGPL--3.0--or--later-3da639"></a>
</p>

<p align="center">
  <img src="docs/assets/ui-preview.png" width="920"
       alt="AIO Local chat view: sidebar workspace, local Ornith model loaded, memory on, and a live REA tool result">
</p>

**This is v0.4.9.** It is a real, working product: chat, memory, a knowledge/reference
library, local image generation and inpainting, an embedded coding agent, a reverse-engineering
console, a GIMP dock, and a source-build path for Linux. What exists is listed below; what does
not exist is listed just as plainly.

---

## Why AIO Local

- **Intel-only, on purpose.** Everything runs on Intel CPUs, integrated GPUs and NPUs through
  [OpenVINO](https://github.com/openvinotoolkit/openvino) and the Intel OpenVINO Model Server
  (OVMS). There is no CUDA path, no cloud fallback and no “just use an API” escape hatch.
- **Truly local.** The server binds `127.0.0.1`, every API call needs a per-install token, and
  prompts, memories, documents and generated images stay on your disk. No telemetry, analytics,
  remote logging or auto-update.
- **Memory-first, not top-k.** Conversations and documents live in an append-only tree: chunks
  roll up into summaries, summaries roll up again, and retrieval walks back down to the exact
  source text, so an answer can show where it came from. Chat memory and document memory are
  separate trees and neither can crowd out the other.
- **Local image generation and inpainting.** Stable Diffusion 1.5 for text-to-image and
  DreamShaper 8 for inpainting/editing, exposed through the same local model switch and stored in
  a local gallery.
- **REA is embedded.** The Reverse Engineering Agent runs as a local MCP server with 274 tools
  for PE/ELF/Mach-O, Electron, JavaScript, Android and managed artifacts. OpenCode reaches all of
  them through one proxy tool, so a local 8k-token model is not buried under a 200k-token tool
  catalog. The separate **Reverse engineering** view keeps the full console.
- **Documents keep their structure.** PDFs are stored page by page with headings, tables,
  equations and figures, with optional MinerU or Docling layout parsing, VGSP figure recovery and
  a vision model for scanned pages.
- **Code and images in one workspace.** An embedded OpenCode agent works in its own view with
  per-conversation tool permissions, while a GIMP 3 dock hosts the Intel OpenVINO AI plugins for
  denoise, super-resolution, style transfer and more.
- **One switch for the local model.** Chat, Code, document vision, memory summaries, filing,
  knowledge enrichment, image generation and editing all share one loaded model and one
  process-wide gate, so they queue instead of racing.

---

## What's new in 0.4.9

`0.4.9` is the first release since `0.4.6`; it includes everything from `0.4.7`, `0.4.8` and the
current security fixes.

- **REA reaches OpenCode through one proxy tool, not the MCP catalog.** Registering the raw REA
  catalog exposed 274 tools (~200k tokens) to an 8k-token local model. The AIO plugin now adds a
  single native `rea` tool that forwards `{tool, arguments}` to AIO's existing `/api/v1/re/call`;
  `{action:"tools", query}` lists matching names on demand. The proxy starts AIO's one REA
  process on first use, keeps every call on the Tools checklist, and compacts the 16–42 KB
  evidence envelope before it reaches the model.
- **The embedded agent gets the code prompt.** Requests that carry tools are assembled with the
  Code-view system prompt, and the provider sends `x-aio-mode: code`, so the model is not told it
  has no file, shell or REA tools.
- **A compact REA knowledge base.** `rea-kb.md` teaches the proxy, the common PE/Electron/
  JavaScript/Android tools and the Ghidra boundary in under 4 KB.
- **Chat has local tools.** `memory_search`, `document_list` and `document_read` are callable
  from chat, on the same per-conversation checklist as OpenCode, with a three-round cap and a
  graceful fallback when the upstream rejects tool definitions.
- **One model slot.** Every generation takes a process-wide gate; a second request waits (or
  gets a clear `503 model_busy`) instead of racing the model server.
- **Message actions and focus mode.** Copy, reply and a right-click menu on every message; the
  sidebar and composer options collapse into labelled toggles.
- **Security.** The strict-index regex is now linear on hostile whitespace input
  (`py/polynomial-redos`), and error responses no longer stringify exceptions
  (`py/stack-trace-exposure`). REA's own JSON-RPC messages are still passed through as data so the
  model can correct a bad call.

Earlier release notes are in [`CHANGELOG.md`](CHANGELOG.md).

---

## What works in v0.4.9

| Area | Status |
|---|---|
| Local server + browser UI | ✅ |
| Chat with streaming through any OpenAI-compatible upstream (OVMS by default) | ✅ |
| Exact memory DB (append-only, deduplicated, SQLite WAL) | ✅ |
| Append-only memory tree (chunks → degree-1 → degree-2 …), beam back-trace to exact units | ✅ |
| Separate chat and document trees, browsable in the Memory view with provenance | ✅ |
| Summary memory + topics + many-to-many links | ✅ |
| Hybrid retrieval (BM25 + local hashed embeddings + reciprocal rank fusion) as a fallback | ✅ |
| Optional OVMS semantic embeddings fused with hash retrieval, with re-embed job | ✅ |
| Optional LLM filing with deterministic heuristic fallback | ✅ |
| Token-budgeted prompt assembly with the documented trim order | ✅ |
| Memory Inspector (see exactly what the model saw) | ✅ |
| Model catalog, device choice, load/unload via OVMS config reload | ✅ |
| Custom OpenVINO IR import (Hugging Face URL or local folder) with role-based auto-configuration | ✅ |
| Stable Diffusion 1.5 text-to-image + local gallery | ✅ |
| DreamShaper 8 inpainting and image editing | ✅ |
| Image attachments to a vision chat model (Qwen3-VL 4B) | ✅ |
| PDF chat attachments: every page rendered and analysed one page per vision call, stored as ordered pages with incremental notes | ✅ |
| Optional MinerU and Docling layout parsers, imported as per-page Markdown | ✅ |
| Per-chat document opt-in and direct page queries ("page 12", "pages 3-5") | ✅ |
| Resumable background tasks for exhaustive document work (pause, resume, append-only draft) | ✅ |
| Offline math rendering (bundled KaTeX) and PDF text extraction (pypdf) | ✅ |
| Local-only security: loopback bind, per-install token, origin/host checks, CSP | ✅ |
| Windows build (PyInstaller onedir) and Linux source build | ✅ |
| Independent Knowledge library (separate DB, FTS5 + vectors, nested folders, automatic routing, inbox, opt-in per message) | ✅ |
| Code workspace (OpenCode lifecycle + workspace preview) | ✅ |
| Chat tools (`memory_search`, `document_list`, `document_read`) on the per-conversation checklist | ✅ |
| Session tools checklist: four tool groups switched per conversation (`on`, readable `soft_off`, catalog-removing `hard_off`) | ✅ |
| Separate Code view: the embedded OpenCode session has its own UI and never answers normal chat turns | ✅ |
| Embedded OpenCode agent with one `rea` proxy tool that reaches all 274 REA tools on demand | ✅ |
| Per-message web search checkbox (opt-in in Settings, injected as clearly labelled untrusted text) | ✅ |
| Per-block document inspection: outline, page blocks and the exact text run inside one bbox | ✅ |
| VGSP parser (opt-in): delta-vision crops of uncovered figures, described once and stored as figure blocks | ✅ |
| Reverse engineering (REA MCP stdio client, tool console, lifecycle) — its own surface plus the proxy tool | ✅ |
| Embedded GIMP dock (Win32 host + embed + external fallback) | ✅ |
| Intel OpenVINO AI plugins for GIMP: denoise, super-resolution, style transfer, segmentation and more | ✅ |
| GIMP diagnostics: log capture, plugin port/weight checks, model-list repair | ✅ |
| Optional PhotoGIMP installer from the official GPL-3.0 release (Windows) | ✅ |
| Audio / video | ⛔ planned (v2 — Stable Diffusion-class model for 16 GB) |

The UI groups Knowledge, Code, Reverse engineering and GIMP under **Workspace** because they are
real views. Only **Audio & video** is under **Planned modules**.

---

## Requirements

- **Intel x86-64 only.** A CPU with AVX2, plus an Intel iGPU and/or NPU for the useful models.
  AMD and ARM are not supported. There is no NVIDIA/CUDA path.
- Windows 10/11 x64, 8 GB RAM minimum (16 GB recommended for the 9B model).
- Linux x86_64 is supported as a **source build** (Python 3.11+). Only Windows binaries are
  published.
- **App bundle** includes server, UI, memory, KB, web search, image proxy, and the GIMP/REA/
  OpenCode lifecycle managers. It does **not** include OVMS/GIMP/REA/OpenCode binaries or model
  weights (those are GB-scale or externally licensed).
- **Automatic setup**: every launch checks the six runtime components (OVMS, portable Node.js,
  OpenCode, private Python, GIMP 3, Intel OpenVINO GIMP plugin). The Setup page downloads,
  verifies and unpacks anything missing into app-owned folders under the data directory, with
  per-component progress and logs. No system-wide install is required.
- **Automatic hosting**: the app can start/stop/reload its own server (`uvicorn`), manage the GIMP
  dock (`Win32 SetParent`), and launch REA when the user presses Start. An installed `rea-agents`
  package is started directly with the app's portable Node; `npx -y rea-agents mcp` is only the
  first-run fallback. Settings allow custom executable paths.
- **Specs-aware model notes**: the Models page shows licence tag, size (`~X GB`), install/load
  status, and device options for each model. The 9B chat model is recommended for 16 GB +
  GPU/NPU; the small filing model (`LFM2.5-1.2B`) fits easily alongside.
- **Models** are not bundled (several GB each). Pull them from the Models page; Stable
  Diffusion-class generation and inpainting need their own disk budget.

Without OVMS the app still starts, the UI works, and memory is fully testable — chat returns a
clear `UPSTREAM_UNAVAILABLE` message instead of a fake answer.

---

## Run from source

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"

# start (opens your browser)
python -m aiolocal

# or without opening a browser
python -m aiolocal --no-browser --port 7317
```

Then open <http://127.0.0.1:7317>.

### Linux source build

There is no Linux binary release. Build from source on Linux x86_64:

```bash
git clone https://github.com/Mohammad-Abdur-Rahman/AIOLocal.git aiolocal
cd aiolocal
chmod +x packaging/run-linux.sh
./packaging/run-linux.sh
```

Or manually:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
python -m aiolocal --no-browser --port 7317
```

Install the external pieces with your distribution instead of the Windows Setup downloaders:

- **OVMS**: install the Intel OpenVINO Model Server package or container, then point
  **Settings → Upstream URL** at it. The app does not ship a Linux OVMS binary.
- **Node / OpenCode**: install Node 20+ and OpenCode with your package manager; set their paths
  in Settings if they are not on `PATH`.
- **GIMP**: install GIMP 3. The Intel OpenVINO GIMP plugin is Windows-oriented; on Linux, install
  it manually into your own GIMP profile. GIMP launches in its own window on Linux (the Win32
  dock is Windows-only).
- **PhotoGIMP**: use the official manual instructions from
  <https://github.com/Diolinux/PhotoGIMP>; the managed installer is Windows-only.

Data lives under `~/.local/share/AIOLocal/` (or `$XDG_DATA_HOME/AIOLocal`).

### First-launch setup

OVMS is required for local models and is **not bundled** (it is a separate, externally licensed
server). Open **Setup** on first launch and press **Install all**. The app downloads and verifies
its own copies of OVMS, Node.js, OpenCode, Python, GIMP and the Intel OpenVINO GIMP plugin into
`data\tools` under its data folder. You can also install or repair one component at a time and
read its full log from the same page.

Then:

1. Open **Models**, download a model, choose a device and press **Load**. Model weights are the
   only large downloads you choose explicitly; they are never bundled.
2. To add a model that is not in the catalog, paste a Hugging Face URL in **Custom OpenVINO
   models** or copy its folder into the models directory. Only OpenVINO IR layouts are accepted
   (`.xml` + `.bin` plus `config.json`, `openvino_config.json`, `model_index.json` or
   `graph.pbtxt`); ONNX, GGUF and SafeTensors are rejected. Choose its role and the app wires up
   Chat/OpenCode, memory summaries, embeddings, or image generation/editing.
3. Press **Start**. The app writes the OVMS config itself, reproduces OVMS's `setupvars`
   environment (its bundled Python backend needs `PYTHONHOME`/`PATH`), and shows a live startup
   status with the log tail if anything fails.
4. Model downloads show real byte progress; server startup shows an indeterminate progress bar
   plus the current stage (starting → loading model → ready).

The previous build wrote a config with a `task` key, which OVMS 2026 rejects, and launched
`ovms.exe` without its Python environment. Both are fixed: GenAI models are configured with
`graph_path`, and the generated graph is patched per device so GPU/CPU/NPU changes actually take
effect.

### Direct OpenVINO GenAI (no server)

OpenVINO GenAI does have an in-process Python API (`openvino_genai.LLMPipeline`) that needs no
OVMS server. This build does **not** bundle that engine; OVMS remains the default because it
provides one OpenAI-compatible endpoint for chat, embeddings and image generation, plus model
reload without restarting the app. Bundling a second engine would add another large native
dependency and a different streaming API, so it is not claimed here.

---

## Build the Windows binary

```powershell
.\packaging\build.ps1
```

Output: `dist\AIOLocal\AIOLocal.exe` (and a zip next to it). The build is a `onedir` bundle so
startup is fast and the web assets are visible for auditing. Copy the whole `dist\AIOLocal`
folder to another Windows PC; there is no installer. The first launch creates its own data and
tool folders, then the Setup page installs anything the machine is missing.

---

## Data and privacy

Everything lives in `%LOCALAPPDATA%\AIOLocal\` on Windows and
`~/.local/share/AIOLocal/` on Linux:

```
config\app.json      settings (no secrets)
config\token.bin     DPAPI-encrypted local API token
config\secrets.bin   DPAPI-encrypted optional keys (Brave Search, etc.)
data\memory.db       conversations, summaries, jobs, embeddings
data\knowledge.db    separate knowledge base (FTS5 + chunk vectors)
knowledge\inbox\    raw JSON/MD files picked up by the filing LLM
artifacts\images\    generated images
logs\                rotating logs (prompts are not logged at info level)
models\              OVMS model repository (relocatable)
tools\               app-owned runtimes installed by Setup (OVMS, Node, OpenCode, Python, GIMP)
opencode\            isolated OpenCode data, config, cache and state
workspace\           code workspace
```

- The server binds **127.0.0.1 only** and rejects non-local `Host`/`Origin` headers.
- Every API call needs the per-install token; the UI receives it in a same-origin page.
- Model downloads, Setup component downloads, and explicit web-search or knowledge-sync requests
  are the only outbound traffic. There is no telemetry, analytics, remote logging, or auto-update.

See [`SECURITY.md`](SECURITY.md) for the threat model and reporting instructions.

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) for the development setup,
test rules and pull request process, and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) for community
expectations. Bug reports and feature requests use the issue forms in `.github/ISSUE_TEMPLATE`.

---

## Licence

AIO Local is licensed under **AGPL-3.0-or-later**. See [`LICENSE`](LICENSE) for the full text and
[`NOTICE`](NOTICE) for the third-party components and their obligations.

If you modify AIO Local and distribute it — including as a hosted service — the AGPL requires you
to offer the corresponding source under the same licence. Every binary release links the exact
source tag it was built from, and GitHub's auto-generated source archives for that tag satisfy the
source-offer requirement.

---

## Acknowledgements and third-party components

AIO Local stands on a lot of other people's work. Nothing below is claimed as original, and no
third-party code is copied into this repository unless the table says it is bundled.

| Component | What AIO Local uses it for | Licence | Distribution |
|---|---|---|---|
| **Intel OpenVINO** and **OpenVINO Model Server (OVMS)** | Inference runtime and the OpenAI-compatible model server for chat, embeddings and image models | Apache-2.0 | Not bundled; installed by Setup or by the user |
| **OpenCode** | Embedded code agent and its server, run in an isolated workspace | MIT | Not bundled; installed by Setup |
| **REA** (`rea-agents` by morluto) | Reverse-engineering MCP server: PE/ELF/Mach-O, Electron, JavaScript, Android, managed artifacts, Ghidra bridge | MIT | Not bundled; installed by Setup or started with `npx` |
| **MinerU** (OpenDataLab) | Optional external PDF/document layout and OCR parser. AIO Local imports its `content_list.json` / `middle.json` output as per-page Markdown. MinerU is not modified, bundled or served by AIO Local. | Apache-2.0 plus MinerU's additional terms | Not bundled; the user points `mineru_path` at their own install |
| **Docling** (IBM Research and contributors) | Optional external PDF layout parser. AIO Local imports a `DoclingDocument` JSON export as per-page Markdown. | MIT | Not bundled; the user points `docling_path` at their own install |
| **RAPTOR** (Parth Sarthi) | Design inspiration for recursive summarisation over a tree of text. AIO Local's memory tree is an independent implementation: it is append-only and does **not** use RAPTOR's UMAP + Gaussian-mixture clustering or its code. | MIT | No RAPTOR code is bundled |
| **GIMP** | Image editor that hosts the docked plugin UI | GPL-3.0 | Separate application; not bundled |
| **Intel OpenVINO AI Plugins for GIMP** | Denoise, super-resolution, style transfer, segmentation and other GIMP filters | Apache-2.0 | Not bundled; installed by Setup |
| **PhotoGIMP** (Diolinux) | Optional GIMP layout/shortcut pack, installed from the official release | GPL-3.0 | Optional download; not bundled |
| **KaTeX** | Offline math rendering in chat | MIT | **Bundled** under `aiolocal/web/vendor/katex` |
| **pypdf**, **pypdfium2** / **PDFium** | PDF text extraction, page rendering and character boxes | BSD-3-Clause / Apache-2.0 / BSD-3-Clause | Python dependencies |
| **FastAPI**, **Uvicorn**, **HTTPX**, **NumPy**, **Pillow**, **huggingface_hub** | Web server, HTTP client, arrays, images and model downloads | MIT / BSD-3-Clause / Apache-2.0 | Python dependencies |
| **Node.js** | Portable runtime used by REA and OpenCode | MIT | Installed by Setup; not bundled in the app archive |
| **Python 3.12 standalone** | Private runtime for the GIMP plugin sidecar | PSF-2.0 | Installed by Setup; not bundled |
| **PyInstaller** | Build tool for the Windows onedir bundle | GPL-2.0-with-exception | Build-time only |
| **Stable Diffusion 1.5** and **DreamShaper 8** weights | Local text-to-image and inpainting/editing | CreativeML OpenRAIL-M | User downloads; **not bundled**. Use restrictions pass through to the user |

**Model weights are never redistributed by this repository.** Model names are listed only to
describe compatibility. Check each model card before downloading.

**No affiliation or endorsement.** AIO Local is an independent project. It is not affiliated
with, sponsored by, or endorsed by Intel, IBM, OpenDataLab, the RAPTOR authors, OpenCode, the REA
authors, GIMP, PhotoGIMP or any model publisher. Their names are used only to describe
interoperability and to credit their work.

If you believe something is credited incorrectly or a licence obligation is missing, please open
an issue so it can be corrected. `NOTICE` is the authoritative list and is updated with each
release.

---

## Project layout

```
aiolocal/
  __main__.py        launcher (server + browser)
  app.py             FastAPI app, middleware, static files
  config.py          paths, settings, token bootstrap
  db.py              SQLite, migrations, single-writer transactions
  security.py        DPAPI, token checks, origin/host validation, safe paths
  gateway.py         OpenAI-compatible /v1/chat/completions + memory
  control.py         /api/v1 control plane
  llm.py             upstream client and SSE tee
  models.py          OVMS catalog, config generation, load/unload
  images.py          image proxy and gallery
  reverse.py         REA MCP stdio client and lifecycle
  extract.py         native, Docling and MinerU document parsers
  events.py          server-sent events
  memory/            text, store, retrieve, assemble, filing, jobs, semantic
  documents.py       PDF pages -> vision model -> durable document memory
  knowledge.py       separate reference library, folder routing, scan/enrich jobs
  gimp.py            GIMP 3 Win32 dock and diagnostics
  photogimp.py       optional PhotoGIMP manager (Windows)
  web/               no-build HTML/CSS/JS UI
docs/assets/         logo and UI preview used by this README
tests/               unit + integration tests (fake upstream, no GPU needed)
tools/               kb_sync.py and kb_eval.py for the reference corpus
packaging/           PyInstaller spec and build script
PLAN/                the full architecture plan (design source of truth)
```
