# Changelog

All notable changes to AIO Local are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.9] - 2026-12-04

### Changed

- **REA now reaches OpenCode through one proxy tool, not the MCP catalog.**
  The 0.4.8 `mcp.servers.rea` registration exposed a catalog that is far too
  large for the local 8k-token model (274 tools, ~200k tokens), and hot/cold
  discovery could not register newly discovered tools mid-session. The AIO
  plugin now adds a single native `rea` tool that forwards `{tool, arguments}`
  to AIO's existing `/api/v1/re/call`, so any REA tool is callable without
  catalog discovery. `{action:"tools", query}` lists matching names on demand.
  The proxy starts AIO's one REA process on first use, keeps every call on the
  Tools checklist, and compacts the 16–42 KB evidence envelope before it reaches
  the model. The generated config no longer contains an `mcp` key.
- **The embedded agent gets a code prompt.** A request that carries tools is
  assembled with the Code-view system prompt instead of the chat prompt that
  says the model has no file, shell or REA tools. The provider also sends
  `x-aio-mode: code`, so the correct prompt is used even without the heuristic.
- **The REA knowledge base is now compact.** `rea-kb.md` teaches the proxy,
  the common PE/Electron/JavaScript/Android tools and the Ghidra boundary in
  under 4 KB, so it fits next to the tool schemas.

### Fixed

- REA tool errors now return the MCP server's message (for example a bad path
  or `provider_unavailable`) instead of a generic failure, so the model can
  correct the call.

### Security

- **The strict index line regex is linear on hostile input.** The topic and
  pages groups ended in an ambiguous whitespace repetition, so a pasted line of
  spaces or tabs could make matching take polynomial time (CodeQL
  `py/polynomial-redos`). Both groups now end on a non-space, and the page list
  only accepts whitespace between page tokens.
- **Error responses never stringify an exception.** REA's JSON-RPC error is
  returned as data, so the model still gets the server's actionable message
  while transport failures and tool-state errors use a curated line (CodeQL
  `py/stack-trace-exposure`). The REA status response logs the exception and
  shows a fixed line instead of the exception text.

### Documentation

- README now leads with the sidebar icon, a UI preview, feature badges (Intel-only,
  100% local, OpenVINO, REA, image generation, inpainting, GIMP plugin), and a
  third-party acknowledgements table covering MinerU, Docling, RAPTOR, REA,
  OpenCode, OpenVINO/OVMS, GIMP, PhotoGIMP and KaTeX.
- `NOTICE` gained MinerU and RAPTOR entries, model-weight notes and a
  no-affiliation statement. `pyproject.toml` now reports the released version.

## [0.4.8] - 2026-12-03

### Added

- **OpenCode can call REA tools.** REA is now registered as an MCP server in the
  generated OpenCode config (`mcp.servers.rea`), so the embedded coding agent can
  inspect binaries, decompile, trace and analyse artifacts directly instead of
  sending the user to a separate panel. REA is a pure analysis server — it never
  calls a model — so it adds no second consumer of the local model and cannot
  race it. The server starts with OpenCode using the app's own Node and the
  hot/cold catalog profile: five hot tools are registered at first and the model
  loads the rest on demand with `rea_discover_tools`, so a local model is not
  buried under 300+ tool schemas. The tools stay on OpenCode's native tool list
  (not Code Mode), so every call passes through the Tools checklist. A new
  **Build REA knowledge base** button (Code view → Provider config)
  generates `rea-kb.md` from the live REA catalog; OpenCode loads it as ambient
  instructions so the model knows what each tool does and the order to call them.
  A new **Reverse engineering (REA)** checklist group disables the tools
  end-to-end: unchecking it hides `rea_*` from the model (shift-click) or returns
  a readable refusal when a call still arrives.

### Fixed

- **The chat no longer sends people hunting for a “Code view”.** The system
  prompt claimed chat had *no* tool access (stale since chat tools landed) and
  pointed at a “Code view / REA panel” that does not exist under those names.
  It now states the real boundary (read-only memory/document tools; no file,
  shell or REA access) and names the actual sidebar items, **Code** and
  **Reverse engineering**. The chat toolbar also gains one-click **Code view**
  and **REA panel** buttons so the places the model mentions are reachable.

## [0.4.7] - 2026-12-02

### Added

- **Chat can call local tools.** A vague question ("what did we decide about
  the port?", "what does the pricing PDF say?") is no longer answered from
  passive context alone. The chat model may call `memory_search`,
  `document_list` and `document_read`; the gateway runs the call on a worker
  thread, appends the result to the same streamed answer, and archives one
  assistant message. Tools are on by default, switchable per message with the
  composer's **Tools** checkbox and globally in Settings, and follow the same
  per-conversation checklist as OpenCode (memory/documents groups). A server
  that rejects tool definitions falls back to a normal answer, and the loop is
  capped at three rounds. OpenCode requests never take this path (it sends its
  own tool loop), so its behaviour is unchanged.
- **One model slot.** The gateway now serialises every generation that reaches
  the local model: chat, the embedded OpenCode agent, document vision, task
  drafts, memory filing, knowledge enrichment and tree summaries take a single
  process-wide gate. A second request waits up to
  `model_queue_timeout_seconds` (default 300; `0` fails immediately) and then
  gets a clear `503 model_busy` answer instead of racing the model server. This
  removes the concurrent-generation slowdown/crash when chat and Code are used
  together.
- **Message actions.** Every chat message has copy and reply buttons plus a
  right-click menu (copy, reply, select text). Reply quotes the chosen message
  into the next turn and can be cancelled from the composer.
- **Focus mode.** The sidebar and the composer's message options (attach image,
  add document, document memory, web search, knowledge) collapse into labelled
  toggles so the conversation fills the window. The sidebar state is remembered.

### Changed

- **Web UI restyled on OpenCode's design language.** The same screens now use
  OpenCode's `oc-2` dark palette, layered surfaces, 13px type scale, square
  accent checkboxes, elevation shadows and short motion. Every existing control,
  bound element id and feature is preserved; nothing was removed.
- **Streaming no longer fights the reader.** Tokens are appended to one text
  node instead of re-rendering the whole message on every frame, so text can be
  selected while an answer arrives. The view only follows the bottom while the
  reader is already there, and a "Latest" button returns when they scroll up.

### Fixed

- **Clean shutdown.** The knowledge worker was started but never stopped, and
  the startup backfill/auto-start threads were not joined, so shutdown could
  close SQLite while a background thread was still using it (a hard crash on
  Windows). All background workers now stop and the startup threads are joined
  before the database closes.

## [0.4.6] - 2026-12-02

### Removed

- **REA is no longer part of OpenCode.** The embedded Code session no longer
  starts REA as an MCP server, the generated `opencode.json` contains no `mcp`
  section, and the "Reverse engineering" tool group is gone from the Code view
  checklist. REA remains a separate surface reached from its own panel; it and
  OpenCode never share a process tree or tool catalog.

## [0.4.5] - 2026-12-01

Separation pass: normal chat is a direct-model surface again, the Code view keeps
OpenCode to itself, and a finished long task is read from its saved draft instead
of being started a second time.

### Changed

- **Chat no longer delegates to OpenCode.** The Tools switch, the `X-AIO-Code`
  header and the gateway's `_code_turn` path are gone. A normal chat turn always
  uses the assembled memory prompt and the direct model. The Code view and its
  embedded OpenCode session are unchanged and remain a separate surface.
- **Web search is an explicit per-message checkbox.** It is separate from
  OpenCode, off by default, and only runs when *both* the global
  `web_search_enabled` setting and the message's `X-AIO-Web: 1` header are set.
  Results are injected as clearly labelled untrusted text for that turn only.
- **Image generation left the tools checklist.** OpenCode's model cannot create
  images, so the group only promised a capability the surface does not have. The
  chat's own image generator is untouched.

### Fixed

- **The chat describes its own limits correctly.** When asked about file, shell,
  web or REA tools, the chat now says plainly that it has none and points to the
  Code view and the REA panel, instead of listing tools it cannot call.
- **Knowledge and web results actually reach the model.** The prompt budget
  counted `extra_context` but the renderer never appended it, so a web-search or
  knowledge turn could pass the token check and still show the model nothing.
- **REA starts in about a second.** An installed `rea-agents` package is now
  launched directly with the app's portable Node instead of through `npx`. The
  npx shim was selecting the unsupported system Node (26.7.0) and a first-run
  install could exceed the old 90-second initialize timeout. OpenCode's REA
  entry uses the same direct command and gets the portable Node first on
  `PATH`; the initialize timeout is 240 seconds for the fallback.
- **OpenCode 2.2 actually receives the REA server.** The generated
  `opencode.json` nested REA under `mcp.servers`, a 2.4 shape that 2.2.5
  silently ignores, so the Code view started with no MCP tools. The config now
  follows the installed binary: flat `mcp.rea` for 2.2.x and
  `mcp.servers.rea` for 2.4+.
- **A slow model server is no longer called unreachable.** A read timeout while
  waiting for OVMS (it accepted the connection and stayed silent) was reported
  as "cannot reach the local model server / start OVMS", which points at the
  wrong problem. A timeout now says the server did not answer in time and
  suggests waiting or choosing a smaller model; only a real connection failure
  keeps the unreachable wording.
- **A finished task is served, not re-run.** A follow-up such as "check your
  memory, you already made a draft" or "give me the final list" now returns the
  saved folded result for the same documents and topics. Duplicate long tasks are
  refused, and an explicit `X-AIO-Task: 1` still forces a fresh run.
- **A strict-index task's stored summary is the folded deliverable.** Page lists
  are sorted and de-duplicated per topic before the summary and the task file are
  written, so later retrieval cannot hand the model raw duplicate page numbers.
- **Memory reads every tree within the budget.** Retrieval now interleaves tree
  hits (one per tree per depth) instead of letting one large document tree crowd
  out the chat tree, and finished task results get their own guaranteed prompt
  slice labelled as the authoritative result.

## [0.4.4] - 2026-11-30

Post-0.4.3 correctness pass: the memory view now shows everything, roll-ups
cover every page in their range, and the parser detects figures on dark or
coloured pages and re-reads broken math with the vision model.

### Fixed

- **The Tools button no longer disappears when switched on.** `.btn.ghost`
  was declared after `.btn.primary` at equal specificity, so the primary
  gradient was replaced with a transparent background while the dark accent
  text stayed. Ghost now only applies when the button is not primary.
- **Memory is no longer silently truncated.** The Memory view requests up to
  1 000 summaries (server cap 5 000), the tree outline returns every chunk
  (not 60) with its full text (not 200 characters), node summaries render in
  full (not 600 characters), and summary bodies are no longer cut at 240
  characters.
- **A roll-up covers its whole page range.** The prompt now forbids dropping a
  note and forbids meta-commentary ("note 1 says..."). After the model answers,
  the builder verifies that every input left a distinctive token in the result
  and appends a lossless digest of any it missed. Per-note truncation was raised
  from 4 000 to 6 000 characters and the output budget from 700 to 1 200 tokens.
- **Section summaries list one line per page** instead of joining the first 420
  characters and cutting the whole section at 2 200 characters, so later pages
  in a range are no longer lost. `document_page_notes` keeps the full page
  (not 2 000 characters), and tree backfill prefers the full `document_pages`
  text over the old truncated note.
- **Rows already stored can be rebuilt.** `POST /memory/trees/{id}/rebuild`
  drops the old parents and re-rolls from the stored chunks; the tree detail
  panel has a **Rebuild summaries** button.
- **Retrying a failed long task can no longer be undone by the old worker.**
  The failure state is written before the worker thread has fully exited, so a
  quick resume could race its `finally` block and stay stuck on `error`. The
  retiring worker is now detached and cannot overwrite the fresh run.

### Parser

- **VGSP is background-aware.** The page margin is sampled to estimate the
  background and its polarity, then content is thresholded relative to that
  background. Dark-mode and tinted pages (light ink on a dark ground) are now
  detected, not just white pages.
- **Thin lines survive.** Downscaling now dilates the ink colour before
  thresholding, and nearby components are merged, so number lines, axes,
  dashed graphs and Venn/cylinder outlines become one crop instead of noise.
- **Embedded images count as figures.** pdfium image objects are measured
  separately (`image_area`, `image_objects`); a pure picture on a text page
  triggers the vision pass even when there are no vector paths. The figure
  union/area floors were lowered so a 6-8 % triangle or number line is found.
- **Broken math is detected and re-read.** A line with a math keyword, digits
  and letters but no real operator (the `-32 1 x G` pattern from a broken
  symbolic-font `ToUnicode` map) sets `math_garbled`. That page is transcribed
  from the image in full, not "patched" from the wrong text layer. `<` and `>`
  and the inequality variants were added to the math character set, and
  Unicode dashes are normalised before Markdown/KaTeX rendering.

### Notes

- The tree is a deterministic fixed-fan-out roll-up (groups of three, page
  aligned), **not** RAPTOR's UMAP + Gaussian-mixture clustering. RAPTOR groups
  semantically similar nodes; this tree groups adjacent pages so a page range
  and its provenance stay exact. Both preserve every leaf; only the parent
  grouping differs.

## [0.4.3] - 2026-11-30

Hard-off enforcement, the unified chat turn, per-block document inspection, and
an opt-in VGSP parser. The database schema moves to v8 and adds a `layout`
column to `document_pages`.

### Added

- **Hard-off removes a tool from the catalog.** The checklist keeps three states
  per group: `on`, `soft_off` (a readable refusal, tool still visible) and
  `hard_off` (a deny rule pushed to the OpenCode session, so the tool disappears
  from the model's list). Plain-click toggles on/soft-off; shift-click toggles
  on/hard-off. `tools.rules()` builds the deny rules; `CodeWorkspace.apply_permissions()`
  PATCHes them onto the session.
- **Unified chat turn.** A chat message with the new `Tools` toggle sends
  `X-AIO-Code: 1`; the gateway then hands the assembled turn and the checklist
  rules to a per-conversation OpenCode session and archives OpenCode's answer in
  AIO memory like any other reply. OpenCode not running falls back to the direct
  model path.
- **Per-block document inspection.** `document_pages` now stores the extractor's
  block payload. `GET /documents/{id}/outline`, `/pages/{n}` and
  `/pages/{n}/blocks/{block_id}` return sections, ordered blocks and the exact
  text run inside one bbox (or one figure description).
- **VGSP parser (opt-in).** `Document vision mode = vgsp` subtracts the regions
  already covered by text/table blocks, crops only the surviving figures and asks
  the vision model to describe each crop as JSON. Descriptions become `figure`
  blocks at the crop bbox with `source: vgsp` provenance.

### Changed

- The AIO OpenCode plugin also registers an `aio.local` web-search provider, so
  both AIO and OpenCode use the same free/private backend and one switch.
- `websearch` can be turned off without telling OpenCode: the plugin refuses the
  call with a plain sentence instead of removing the tool.

## [0.4.2] - 2026-11-30

Unified tool checklist, REA over MCP, a real MinerU adapter, and a block-level
parser merge. Upgrade from 0.4.1 keeps the same data folder; the database schema
moves to v7 and adds `conversation_tools`.

### Added

- **Session tools checklist.** A compact panel in the Code view lists six tool
  groups (Coding, Reverse engineering, Web search, Memory, Documents, Image
  generation) with one checkbox each. A group can be on or off per OpenCode
  session. Off groups keep their tools in the catalog and a call returns one
  readable sentence, so the model can adapt instead of losing the tool.
  `GET`/`POST /api/v1/tools/state` back the panel; state lives in the new
  `conversation_tools` table and is removed when its conversation is deleted.
- **REA over native MCP.** `opencode.json` gains `mcp.servers.rea` with the
  portable Node/npx command and `GHIDRA_INSTALL_DIR` +
  `REA_MCP_TOOL_FAMILIES`, so OpenCode's coding tools can call REA directly.
  REA tool families are now a setting.
- **AIO OpenCode plugin.** A local plugin directory is written next to
  `opencode.json` and enforces the checklist through `execute.before`, taking
  the AIO base URL from its options so a non-default port works, reading the
  AIO conversation id from session metadata, and failing open if the lookup
  breaks.

### Changed

- MinerU now calls the stateless `mineru-kit … -f zip` parser and reads
  `middle_json.json` (with a `content_list` fallback) instead of the doclib
  client.
- Parsers merge per block by bbox overlap and keep per-block provenance, so a
  short diagram description can win over plain text on the same region.
- Re-parsing a document invalidates its stale rolled-up parents and rebuilds
  them from the new leaves.

## [0.4.1] - 2026-11-28

Security hardening. No new model or external service is required; upgrade from
0.4.0 is a drop-in replacement.

### Security

- Topic-list parsing no longer uses a pattern that could backtrack polynomially on
  crafted input (CodeQL `py/polynomial-redos`). A pasted line is capped at 400
  characters and the name now starts on a non-space character, so matching stays
  linear.
- Error replies no longer echo exception text (CodeQL `py/stack-trace-exposure` in
  `aiolocal/gateway.py` and `aiolocal/control.py`). Model-server failures are
  classified into known categories (missing graph, out of memory, timeout, HTTP
  status) and the raw reply is logged instead of returned; task-start failures use a
  curated message. The context-overflow reply still reports its token counts, now
  taken from a plain dict rather than exception attributes.

## [0.4.0] - 2026-11-23

Fast document analysis, strict page classification, and complete memory deletion.

### Added

- **Text-layer fast path.** PDF pages are read from their embedded text layer first;
  only pages with less than 200 characters (scans, diagrams) fall back to a single-page
  vision call. A born-digital 204-page document is read in under a second instead of one
  vision call per page.
- **Strict index mode.** "Classify every page into these topics" jobs now emit one
  aggregated line per topic (`Topic Name: 1, 4, 9`, `None` when empty), pages sorted and
  deduplicated. Pages the model cannot place are reported separately instead of being
  silently dropped or invented.
- **Per-page analysis log.** Every page logs its source (text layer or vision), the
  amount of text produced, and job progress, so a long upload is legible while it runs.
- **Memory tree deletion tests.** Coverage for tree deletion, ref tombstones, cascade
  deletion from conversations/documents, and backfill skipping deleted refs.
- **Self-healing page classifier.** Strict-index jobs classify a batch first, then
  re-ask about any page the batch skipped or looped on, so an occasional empty or
  repetitive model answer no longer leaves a page unclassified.

### Changed

- Response-task instruction cap raised from 8,000 to 12,000 characters so a full topic
  list fits without truncation.
- Strict-index jobs use their own 10-page segment size and token budget.
- A shortened topic in the model's answer ("Number: Arithmetic") is folded into the
  user's full topic instead of being dropped, while a bare ambiguous word such as
  "Geometry" is never guessed.
- A topic the model names in its own words ("Exponential Equations & Logarithms",
  "Standard Form", "Matrices") is mapped onto the user's topic by a keyword alias or
  the unique closest topic by shared words, so a correct page is no longer lost just
  because the model did not reuse the exact label.

### Fixed

- A deleted document/session tree no longer reappears after a restart.
- Unassigned pages in an index are reported rather than lost.
- A trailing full stop after a page number ("Statistics: 12.") no longer discards the
  line.
- A transient empty answer from a busy local model server is retried, and its HTTP
  status is logged instead of being swallowed.
- The embedded OpenCode workspace no longer picks a broken `opencode` on PATH. When
  npm installs `@opencode/cli` without its postinstall step it leaves a tiny text
  placeholder at `bin\opencode.exe`; Windows refuses it with an "Unsupported 16-Bit
  Application" dialog. Discovery now checks that a candidate is a real program, prefers
  the portable copy in `tools\opencode`, and reports a clear message instead of trying
  to run the placeholder.

## [0.3.0] - 2026-11-20

A memory redesign. The flat top-k index is still present as a fallback, but long-term
memory now uses an append-only tree that never prunes and can be back-traced from a
question to exact source units. Documents are stored as ordered pages with incremental
notes, and exhaustive document tasks run as resumable background jobs. No new model or
external service is required; existing databases are upgraded in place.

### Added

- **Append-only memory tree.** Every three complete units roll up into one summary
  (chunks to degree-1, three degree-1 nodes to degree-2, and so on). Nodes and chunks
  are immutable; a consumed unit keeps its row and its parent link forever.
- **Beam back-trace retrieval.** A query is scored across several branches at each
  level and descends to the exact chunk, returning the provenance path. Chat trees and
  document trees are separate, so one cannot crowd out the other.
- **Per-chat document opt-in.** A chat only sees documents the user attaches in the
  chat menu. Document summaries and page excerpts are filtered at retrieval time, and
  the Memory view lists the same document scope the model received.
- **Page-addressed document memory.** A document is an ordered array of pages. Each
  page note is appended with the previous note as context instead of rewriting the
  whole document, and the overview is a roll-up of tree roots plus uncovered page
  notes, giving every page exactly one place in the summary.
- **Direct page queries.** "page 12", "pages 3-5" and inline forms resolve exact page
  text, including several ranges in one request (capped at 200 pages).
- **Resumable long tasks.** Exhaustive document jobs ("categorise every question")
  route to a background worker that appends draft sections, stores the draft, keeps
  only the unfinished segment in context, and continues from a persisted cursor after
  pause, failure or restart. A final pass makes the accumulated draft presentable.
- **Document pause.** Analyse jobs can be paused as well as cancelled, and resume
  contiguously from the last completed page.
- **Tree and task views.** The Memory view can browse tree outlines, node relevance and
  provenance; the chat shows task progress with a draft viewer and pause/resume/cancel.
- **Startup backfill.** Conversations and documents created before this release enter
  their trees once, in the background, without blocking startup.

### Changed

- **Roll-ups never invent text.** If the model returns nothing, the chunks stay
  unconsumed and a later drain retries. When a model is unavailable entirely, a
  deterministic lossless digest preserves wording and provenance instead of guessing.
- **Tree usage is recorded separately.** Retrieval feedback updates `tree_node_usage`,
  so relevance can grow without rewriting a node.
- **OVMS stops with the app.** The app-owned OVMS process is held in a Windows job
  object with kill-on-close, plus a PID file, `atexit` and console-control handlers.
  An external OVMS the app did not start is left running.
- **Document analysis spends its time on facts, not formatting.** Each page is read
  with streaming already off and thinking disabled; the prompt now asks for compact,
  non-repetitive notes and no longer generates a redundant per-page "Visible points"
  list. The PDF is opened once per job instead of once per page. Output is unchanged
  in substance - every visible fact is still transcribed - with less generation per
  page, so large documents finish sooner.

### Fixed

- A failed task segment no longer advances the cursor or silently skips work; retry
  continues from the same unit and appends to the existing draft.
- A paused task no longer restarts from the wrong ordinal; draft sections are numbered
  by what was written, not by cursor position.
- Document overviews no longer re-summarise the whole document (the main source of
  invented content) and partial jobs report honestly which pages are missing.
- Restored document jobs now wait until OVMS has started before resuming, so a launch
  against a stopped model server produces one clean failure instead of a race on every
  start.

## [0.2.1] - 2026-11-18

A bug-fix release for memory deletion, document storage, knowledge folders and
automatic routing. No new model or external service is required.

### Fixed

- **Memory deletion now cascades.** Deleting a memory also removes its summaries,
  topic links, raw messages, FTS rows and vectors, and prunes topics that become
  empty. A forgotten conversation can no longer reappear through derived data.
- **Every PDF page is stored.** Documents keep all pages with no storage cap;
  cancelling a job no longer discards finished pages or the uploaded PDF, and
  interrupted jobs resume from the last completed page.
- **Document memory is reliable in chat.** Pages are grouped into sections (about
  8 pages each, about 80 pages per part) with one durable summary row, and the
  document body is guaranteed a context budget instead of being trimmed away.
- **Document jobs are always one page per vision call.** The saved settings can no longer
  reintroduce three-page batches or a page cap; an old `app.json` is migrated to
  `document_pages_per_batch: 1` and `document_max_pages: 0` on first load.
- **Cancelled document jobs can be dismissed.** The progress bar now shows a **Hide** button
  for cancelled, failed, interrupted and completed jobs.
- **The memory badge matches the Memory view.** It reports "memory items" with a tooltip and
  inspector breakdown for summary rows, page/section excerpts and history, so "5 items" next
  to two summary rows is explained rather than looking like a counting bug.
- **The chat dropdown now controls the whole app.** Choosing a model saves `chat_model`,
  updates the header pill immediately, rewrites `opencode.json`, and is used by chat,
  document analysis, memory summaries, images and OpenCode. If the chosen model is installed
  but not loaded, the app loads it for you instead of asking for a manual unload/load.
- **Removed custom models stay removed.** Removing a model clears its role references in
  `chat_model`, `filing_model`, `embedding_model`, `image_model` and `image_edit_model`,
  drops it from auto-load, regenerates the OVMS and OpenCode configs, and records the folder
  as ignored so a restart or status poll cannot re-add it. The explicit **Scan models folder**
  button is still able to bring it back. Delete an OpenVINO folder by hand and the next start
  repairs the stale references automatically.
- **Missing custom folders are visible and removable.** Custom models whose folder was moved
  or deleted are flagged "folder missing" with a **Remove from list** button (pending models
  have one in the role prompt too), and are no longer offered in the chat dropdown or in
  pending-role prompts.
- **A stale or unloaded vision model can no longer fail every document job.** Document
  analysis only uses an assigned, installed custom model, prefers a vision model OVMS is
  actually serving, and turns the opaque
  `Mediapipe graph definition with requested name is not found` response into an actionable
  "load it in Models or pick a loaded model in Chat" error. The same translation applies to
  chat and OpenCode requests through the gateway.
- **Nested knowledge folders work end to end.** Inbox folders map to nested
  collection slugs (`ai/papers`), missing parents are created automatically, and
  deleting a folder recursively removes child folders, documents, pages,
  sections, vectors and jobs.
- **Inbox scans no longer stop at 40 files.** Scans are unlimited by default,
  support `.mdx`, count only new ingests toward an optional limit, and report
  live progress.
- **Automatic routing finds the right folder.** Folder summaries now include a
  rarity-weighted term profile built from every chunk, and routing matches query
  terms with bounded morphology and inverse-folder-frequency weighting. For
  example, a pypdfium2 rendering question routes to `dev/pdfium` instead of an
  unrelated framework that merely mentions "page".
- **Weak matches can abstain.** Candidates are re-ranked by query-term coverage;
  unrelated questions return nothing instead of the least-bad chunk.
- **Folder search is bounded.** Vector candidates are prefiltered and fetched in
  batches, so a large knowledge base does not load every chunk vector for one
  query.

### Added

- `tools/kb_sync.py` and `tools/kb_manifest.json` install a curated Tier-1
  reference corpus with Git commit, source URL and licence metadata.
- `tools/kb_eval.py` and `tools/kb_eval_queries.json` verify folder routing,
  chunk retrieval and negative controls after a sync.
- Knowledge UI: nested folder tree with summaries and document counts, **Auto**
  routing, rebuild index, enrich now, worker status, scan progress and delete.
- Control endpoints for folder rebuild, immediate enrichment, automatic search,
  worker status and optional scan limits.
- The gateway accepts `X-AIO-Knowledge: auto`, reports the chosen route in the
  plan, and wraps knowledge excerpts as untrusted reference data.
- **Custom OpenVINO models.** The Models view accepts a Hugging Face repository URL
  or a folder copied into the models directory. Only OpenVINO IR layouts are
  registered; ONNX, GGUF and SafeTensors folders are ignored with a reason. A new
  folder stays pending until a role is chosen (chat, memory summary, embedding,
  image generation or image editing), then settings, OVMS config, dropdowns and
  `opencode.json` are updated automatically. Models are scanned at startup and on
  demand; removing one keeps the folder on disk and persists the removal.

### Changed

- PDF vision analysis now uses one page per model call for accuracy instead of
  batching three pages together.
- `document_max_pages` defaults to `0` and is no longer a cap; every PDF page is
  analysed.
- **Pillow is raised to 13.0.0** (`Pillow>=13,<14`), clearing the three
  Dependabot alerts for CVE-2026-112902, CVE-2026-128066 and CVE-2026-128067
  (TIFF libtiff encoder memory disclosure, TIFF scanline overflow, and TIFF/EXIF
  IFD memory amplification).
- Folder summaries are rebuilt automatically after a scan that adds documents.

### Security

- **API errors no longer echo exception text.** Internal failures are logged with
  a traceback and every endpoint returns a short, curated message, so file
  paths, library details and stack traces cannot leak to the browser
  (`py/stack-trace-exposure`, CWE-209).
- **DuckDuckGo redirect checks parse the host.** The result unwrapper compares
  the URL hostname (`duckduckgo.com` or `*.duckduckgo.com`) instead of using a
  substring test on the netloc, closing
  `py/incomplete-url-substring-sanitization` (CWE-20).

### Validation

- Full test suite: 145 passed.
- Corpus check on the reference library (385 documents, 6,072 chunks, 56
  folders): folder hit@3 100%, chunk hit@5 100%, negative control 100%.

## [0.2.0] - 2026-11-10

First public release: local chat through OVMS, exact and summary memory, the
Knowledge library, image generation, model management, the GIMP dock, and a
Linux source-build path.

[0.3.0]: https://github.com/Mohammad-Abdur-Rahman/AIOLocal/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/Mohammad-Abdur-Rahman/AIOLocal/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Mohammad-Abdur-Rahman/AIOLocal/releases/tag/v0.2.0
