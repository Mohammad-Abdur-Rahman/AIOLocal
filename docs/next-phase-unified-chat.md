# Next phase — tool-calling surfaces (v2, source-verified)

Status: **through the unreleased 0.4.7 work.** P0-1 through P0-4, the checklist
(including live `hard_off` catalog removal), the AIO plugin, REA over MCP, the
opt-in VGSP parser, the single model gate and the read-only chat tool loop are
all in the tree and covered by tests. **Chat and Code remain separate
surfaces:** a normal chat turn uses AIO's direct model path (and may call
`memory_search` / `document_*` tools), while the embedded OpenCode session lives
only in the Code view and keeps the file, shell and code tools. What remains
opt-in or ahead is noted per section. Every claim below was checked against the
actual sources on this machine; the evidence is cited inline as `file:line`.
Anything not backed by a citation is marked **unverified**.

Supersedes v1 of this document. Two v1 assumptions were wrong and are corrected
here:

1. v1 proposed a Python agent loop that re-implements file/shell tools. That
   would fork OpenCode's permission, diff and codemode machinery. v2 delegated
   chat turns to the embedded OpenCode session; 0.4.5 reverses that delegation
   because replies leaked into the normal chat. The Code view keeps OpenCode and
   the chat keeps the direct model.
2. v1 assumed `merge_pages` picks the best source per page. It picks per *page*
   by character count, which structurally cannot prefer a richer *diagram*
   description. Parsing needs a block-level merge.

---

## 0. Verification table

| Claim | Evidence |
| --- | --- |
| `docling <path> --to json --output <dir>` is a valid call | `docling/cli/main.py:447-462` (`_DefaultCommandGroup`, `default_command="convert"`), `:574`; `--output` is a directory `Path` at `:1535-1537`; `--output-file` for an exact path at `:1538-1547` |
| Docling `json` is a real output format | `OutputFormat.JSON = "json"` in `docling/datamodel/*` |
| AIO's Docling call is correct | `aiolocal/extract.py:899` — matches the CLI contract above |
| `mineru` is the **doclib** CLI, not a batch parser | `pyproject.toml [project.scripts]` → `mineru = mineru.cli.main:main`; commands are `parse/read/show/search` over a running server (`mineru/cli/commands/*.py`) |
| `mineru parse` defaults to the first 10 pages and prints text | README:154 ("defaults to the first 10 PDF pages"), `mineru/cli/commands/parse.py:79-101` |
| `mineru-kit parse` is the stateless batch parser | `pyproject.toml` → `mineru-kit = mineru.kit.main:main`; `mineru/kit/commands/parse.py:32-50` (`-o` required, `-p/--pages`, `-f markdown\|middle_json\|zip`) |
| `content_list.json` only exists in the `zip` artifact | `mineru/parser/base.py:80-97` writes `markdown.md`, `middle_json.json`, `structured_content.json` + assets; renderer is `mineru/render/content_list.py` |
| AIO's MinerU call was **wrong** and is now fixed | was `aiolocal/extract.py:918-920` invoking the doclib client; now calls `mineru-kit … -f zip` and reads `middle_json` with a `content_list` fallback |
| MCP servers are configured as `mcp.servers.<name>` in 2.4+; OpenCode 2.2.x reads the flat `mcp.<name>` map | `schema/src/config/mcp.ts:14-19`; `schema/src/mcp.ts:26-35` (`LocalConfig`: `type`, `command[]`, `cwd?`, `environment?`, `disabled?`, `codemode?`). The app writes the shape the installed `opencode --version` reads, because 2.2.5 silently ignores `mcp.servers` |
| Config file changes are picked up live (no restart) | `core/src/config/plugin/source.ts:46-73` watches configured sources; `core/src/plugin/supervisor.ts:124-166` reloads |
| Config **cannot** be patched over HTTP except `shell` | `schema/src/config.ts:123-126` (`Patch = { shell }`); `protocol/src/groups/config.ts:35-44` |
| Per-session permissions **can** be patched over HTTP | `protocol/src/groups/session.ts:306-317` (`session.update` payload includes `permissions: Permission.Ruleset`) |
| Permission rules: `{action, resource, effect}`, last match wins | `schema/src/permission.ts:59-66`; `core/src/tool.ts:500-503` (`findLast` + `Wildcard.match`) |
| A `resource:"*"` + `deny` rule **removes** the tool from the catalog | `core/src/tool.ts:500-506` (`whollyDisabled`), `:325-333` (snapshot filter) |
| `execute.before` can reject one call with a friendly error | `plugin/src/effect/tool.ts:44-60` (`ToolFailures`), `plugin/src/promise/adapter.ts:265-297` |
| MCP tool action name is `namespace_tool`, dots → underscores | `core/src/tool/mcp.ts:23-25`; `core/src/tool/runtime.ts:300-305` |
| A local plugin is a **directory** with a `package.json` (`name` + `exports`) or conventional `<dir>/server` / `<dir>/index` | `core/src/config/plugin/source.ts:151-160` (rejects a file path); `plugin/src/host.ts:25-64` (`resolve` uses `exports` subpaths) |
| Plugin module shape: default export `{id, effect}` or `{id, setup}` | `core/src/plugin/module.ts:81-94` |
| `websearch: false` in config **hides** the tool | `core/src/config/plugin/websearch.ts:13-16`; `core/src/session/context.ts:164,180`; `core/src/tool/model-policy.ts:16` |
| OpenCode's own websearch is provider-plugin based, and `websearch_disabled` is an HTTP 400 | `core/src/tool/plugin/websearch.ts`; `server/src/handlers/websearch.ts:37-38` |
| AIO already has deterministic strict-index folding | `aiolocal/tasks.py:1388-1394` (`_STRICT_LINE_RE`), `:1618` (`_topic_key`), `:1685-1711` (`_aggregate_strict`) |
| Re-appending a page updates the tree chunk in place, ordinal preserved | `aiolocal/memory/tree.py:341-409`; key is `page:{n}` at `treebuild.py:387` |
| Rolled-up parents are consumed and never re-read | `aiolocal/memory/tree.py:485-513` (`_next_group` takes only `parent_id IS NULL` children) |

---

## 1. Defects to fix before any new feature

Ordered by user-visible impact. P0 blocks the rest.

### P0-1 — The "compile the draft" answer breaks the strict format

Diagnosed from the live database (`%LOCALAPPDATA%\AIOLocal\data\memory.db`,
conversation `179561804829334e51deac9ad123f`).

The final assistant message (5,879 chars, 17 topic lines) violates the user's
own rules three ways:

1. numbered prefixes (`1. `, `2. ` …) where the spec says output *only*
   `Topic Name: x, y, z`;
2. two topics are not ascending — `Graphs & Kinematics` ends `… 575, 76, 77`
   and `Legacy / Out-of-Current-Syllabus` contains `270, 269`;
3. topic names were shortened (`Number:` instead of
   `Number: Arithmetic, Fractions, Decimals, Percentages & Ratio`).

Root cause is not the parser and not truncation: the turn was a **plain chat
completion**. Sorting, dedupe and exact naming were being requested from the
model in prose. `tasks.py` already does all three deterministically, and
`_STRICT_LINE_RE` already tolerates the `1. ` prefix.

**Fix.** In the chat path, classify the turn (reuse
`looks_like_bulk_task` at `tasks.py:174` and add a "compile/aggregate" variant),
and when it matches, post-process the model's text through `_aggregate_strict`
before it is streamed and stored. Never trust prose for ordering. Same fold for
`draft()` (already done) and for the final answer (currently not).

### P0-2 — MinerU never actually runs

`aiolocal/extract.py:918-920` invokes the doclib client. On a machine with no
`mineru server` this fails, and `_find_json` then falls back to "any `*.json` in
the temp dir", which can read the wrong artifact.

**Fix.** Call `mineru-kit parse <path> -o <out>/result.zip -f zip`, unzip
`content_list.json` (fall back to `*content_list*.json`, then `middle_json.json`
through a new `parse_mineru_middle_json`). Keep `mineru parse` only as an
explicit, documented opt-in for users who run the doclib server.

### P0-3 — `merge_pages` cannot prefer a better diagram description

`extract.py:940-956` compares `page.chars`. A page whose diagram is described in
a dozen words loses to native text every time.

**Fix.** Merge at block level: normalise each source into `Block` records with a
bbox, union them per page by bbox IOU, keep the richer text per region, and keep
source provenance (`native|docling|mineru|vlm`) on every block so the UI can show
where a line came from.

### P0-4 — Re-parsing a document leaves stale parent summaries

`append_document_page` updates `page:{n}` in place (`tree.py:341-409`), which is
correct, but `rollup` has already consumed those children into parents
(`tree.py:485-513`). Richer text therefore never reaches the tree above the leaf
level.

**Fix.** Before re-appending a document's pages, delete that document's
`tree_nodes` + `tree_node_usage` rows in the same transaction, leaving chunks
intact, then `kick` the tree so parents regenerate from the new leaves.

---

## 2. Two separate surfaces

The 0.4.5 user decision is explicit: normal chat must not be answered by
OpenCode. A reply from the Code session appearing in the chat was unacceptable,
even when tool execution worked. The surfaces are therefore split:

```
┌ AIO chat ───────────────────────────────────────────┐
│ message → /v1/chat/completions (gateway)            │
│ memory + KB + per-message web search → direct model │
│ read-only tools: memory_search, document_list/read  │
└─────────────────────────────────────────────────────┘

┌ Code view ──────────────────────────────────────────┐
│ embedded OpenCode UI → opencode serve (loopback)    │
│ file/shell/code tools + REA over MCP                │
└─────────────────────────────────────────────────────┘
```

**Delegation rule.** A tool belongs to exactly one surface:

| Tool group | Executor | Why |
| --- | --- | --- |
| `read/grep/glob/edit/patch/write/bash`, skills, subagents | OpenCode (Code view only) | Permission model, diffs, codemode already exist |
| REA families (19) | AIO's own REA console only | REA is its own surface and is deliberately not exposed to OpenCode |
| `document.*` (page text, regions, index) | AIO chat | Owned by `documents.py`; exposed to the chat model read-only as `document_list` / `document_read` |
| `memory.*` (recall, outline) | AIO chat | Owned by `memory/`; exposed as `memory_search` |
| `image.generate`, knowledge search | AIO chat | Owned by `images.py`, `knowledge.py` |
| `websearch` | AIO chat per-message checkbox; OpenCode's own provider in the Code view | The two switches are independent; the chat header is `X-AIO-Web: 1` |

**Transport.** `CodeWorkspace` still starts `opencode serve` on a loopback port
with a password (`code.py`), writes its config, and exposes the embedded UI. The
gateway no longer calls its prompt API, so no Code reply can enter the chat.

**Chat tools (implemented after 0.4.6).** The direct-model chat now has a small
read-only tool loop of its own, so a vague message can reach local data without
delegating to OpenCode:

- Catalog: `memory_search`, `document_list`, `document_read` (`chattools.py`).
  File, shell and code tools stay in the Code view; there is no second file
  agent and no REA exposure.
- Gate: the browser sends `X-AIO-Tools: 1` (composer **Tools** switch, on by
  default, plus the `chat_tools_enabled` setting). OpenCode never sends it, so
  its own tool loop is never wrapped twice. Tool groups follow the same
  `conversation_tools` checklist; a group that is not `on` contributes no tool.
- Streaming: the gateway consumes tool-call deltas, runs the tool while the
  model gate is released, appends the tool result to the conversation and
  continues the **same** SSE response. The client sees one continuous answer
  and the turn is archived once. Capped at three tool rounds.
- Compatibility: if the upstream rejects `tools` (400/404/422) the gateway
  retries once without them and answers normally.

---

## 3. The checklist (one control, three states)

The user asked for check/uncheck that does not clutter the UI and does not lie to
OpenCode. Three states per group, stored per conversation:

| State | Mechanism | Model sees |
| --- | --- | --- |
| `on` | no rule | tool in catalog, call works |
| `soft_off` | `execute.before` hook throws a plain `Error`; OpenCode turns it into `Tool.Error` | tool in catalog, call returns a friendly message |
| `hard_off` | deny rule `{action, resource:"*", effect:"deny"}` pushed to the session | tool absent from catalog |

Default: every group `on` except `websearch` (`soft_off`). `bash`/`edit` do not
need a checklist state: OpenCode's own agent policy already asks before a write
or a command, and the checklist only models what the user can switch off.

- `soft_off` is what the user asked for search: **OpenCode is never told search
  is off**, it just gets a clean refusal text. This is why `websearch: false`
  must **not** be written to the OpenCode config (§0, and §4).
- `hard_off` exists because some users genuinely want the tool gone; it is the
  only state that shrinks the catalog. It is enforced live: the checklist emits
  one deny rule per pattern and `CodeWorkspace.apply_permissions()` PATCHes the
  session at `/code/start`, `/code/embed` and on every checklist change.
- The permission bridge is `PATCH /api/session/:id {permissions}`. The delegated
  chat session carries the AIO conversation id in `metadata.aio_conversation`, so
  the same rules follow the chat; the Code view panel uses its OpenCode session
  id, which is the same surface the plugin reads.

**Storage.** A `conversation_tools` table: `(conversation_id, group_name, state,
updated_at)`. Written by `POST /api/v1/tools/state`, read by the plugin. Absent
rows mean the group default.

**UI (no clutter).** The Code view has one compact **Session tools** card under
the embedded OpenCode frame. Its header shows `N of 4 groups on`; the card lists
one checkbox row per group with a one-line description. A checkbox maps to
`on` / `soft_off`. Tool names are matched by glob patterns in `tools.py`, and
the most specific pattern wins, so `document_read` belongs to Documents rather
than Coding. Image generation is **not** a group: OpenCode's model cannot create
images, so the chat's image view owns that capability alone.

---

## 4. Search: one switch, two surfaces

Requirements: free/private engine, works in both AIO chat and OpenCode, and
disabling must not inform OpenCode.

- AIO side already implements DuckDuckGo HTML, SearXNG and Brave with rate
  limits and host validation (`websearch.py`), settings `web_search_enabled`,
  `web_search_backend`, `searxng_url` (`config.py:135-139`).
- OpenCode side: its built-in `websearch` tool is provider-plugin based and
  reports `websearch_disabled` as an HTTP 400 when unavailable
  (`server/src/handlers/websearch.ts:37-38`). We do **not** set
  `websearch: false`; that hides the tool and would be "telling OpenCode".
- Instead the AIO plugin (§5) registers `execute.before` for `websearch`
  (and any `*_search` action) and, when the checklist says search is off,
  throws a plain `Error` with: *"Web search is turned off in AIO Local. Turn it
  on in the Tools panel to search."* OpenCode turns it into a normal tool error,
  so the model can adapt.
- When the switch is on, OpenCode keeps using its own configured websearch
  provider. Sharing AIO's engine (calling `POST /api/v1/web/search` with the
  local token) is still **not implemented**; the two switches are independent.
  In the chat, a per-message **Web search** checkbox sends `X-AIO-Web: 1`, and
  the turn only searches when the global `web_search_enabled` setting is also
  on. Results are injected as untrusted reference text for that turn only.

---

## 5. The AIO OpenCode plugin

A small local plugin directory, written by `CodeWorkspace.write_config()` next to
`opencode.json`, then referenced from a `plugins` entry with options.

Shape (verified against `core/src/plugin/module.ts:168-186` and
`plugin/src/host.ts:25-64`):

```
%LOCALAPPDATA%\AIOLocal\config\aio-plugin\
  package.json     { "name": "aio-tools", "type": "module", "version": "1.0.0",
                     "exports": { "./server": "./server.js" } }
  server.js        export default { id: "aio.tools", async setup(ctx) { … } }
```

`opencode.json` references it as an object, not a bare path:

```json
"plugins": [
  { "package": "<abs path to aio-plugin>",
    "options": { "apiKey": "<aio token>", "baseUrl": "http://127.0.0.1:<aio port>" } }
]
```

The base URL must be passed because AIO may pick a port other than 7317.

`setup(ctx)` uses only verified hooks:

- `ctx.tool.hook("execute.before", …)` — resolves the conversation's tool
  state and throws `new Error(message)` when a group is `soft_off` (or
  `hard_off`). The promise adapter wraps any thrown error as `Tool.Error`
  (`plugin/src/promise/adapter.ts:265-297,731-734`); `ctx.tool.Error` does not
  exist.
- `ctx.session.get({ sessionID })` — reads `metadata.aio_conversation` when
  present and falls back to the session id. The input is an object
  (`plugin/src/promise/adapter.ts:679`, `protocol/src/groups/session.ts:237`).
- `ctx.tool.transform` exists in the 2.4.1 reference (`plugin/src/effect/tool.ts`
  and `core/src/plugin/host.ts`), and the same editor/transform container already
  runs on the installed 2.2.5 for `ctx.websearch.transform`; the shipped plugin
  does not use the tool transform yet. `hard_off` still removes tools from the
  catalog via `PATCH /api/session/{id}`.

The plugin reads the current checklist from AIO over loopback
(`GET /api/v1/tools/state?conversation=…`) with the `X-AIO-Token` header and
caches the answer for a few seconds. It never writes AIO state; the panel does.
A lookup failure fails open (the tool runs), so a checklist problem cannot
block work.

**MCP.** None. `opencode.json` writes no `mcp` section, and the Code view's
checklist has no "Reverse engineering" group. REA is launched only from its own
panel, in its own process, so OpenCode and REA never share a tool catalog or a
model connection.

---

## 6. Parser — VGSP (visual-grounded structured parsing)

Goal: diagrams, tables and structure accurate; every individual text run
inspectable; tree memory unaffected in shape.

**Implemented today:** the default `native` parser, Docling JSON, the MinerU
`zip`/`middle_json` adapter, a per-block merge with bbox IOU and
`source`/`confidence` provenance, and the opt-in VGSP crop step
(`document_vision_mode = vgsp`). `native` stays the default until the VGSP golden
pages are signed off.

Per page:

1. **Native layout** (`LayoutDocument`, pypdfium2) — always. Gives exact text
   runs with bboxes: the ground truth for "inspect individual text".
2. **Structured consensus** — Docling JSON and MinerU `content_list.json`,
   converted to the same `PageResult`/`Block` shape (already partly there:
   `parse_docling_json`, `parse_mineru_content_list`).
3. **Delta vision** — subtract every region already covered by text/table blocks.
   What remains *and* is non-background is a candidate figure region. The page
   margin is sampled to estimate the **background luminance and polarity**
   (`vgsp._background_level`), so a white page, a tinted page and a dark-mode
   page (light ink on a dark ground, as on papacambridge) share one rule:
   content is whatever differs from the background by a real margin. Hairlines
   survive a `MaxFilter`/`MinFilter` dilation before thresholding and nearby
   components are merged, so a one-pixel number line or a dashed axis becomes
   one crop instead of noise. This is the cheap step: it costs one page raster
   and no model call for text-only pages.
4. **Crop → VLM** — send only the surviving crops (plus a page-scale reference)
   to the vision model with a schema: `{kind: chart|diagram|photo|table-fragment,
   title, description, extracted_labels[], confidence}`. OCR labels come from the
   crop, not the whole page, so small annotations survive.
5. **Reassemble** — insert each description as a `figure` block at the crop's
   bbox position, keeping reading order. Store crops as assets so the chat can
   show them.
6. **Provenance** — every block records `source` and `confidence`; the merged
   page keeps a per-block audit trail.

**Inspection API** (the "model can inspect individual text" requirement):

- `document.outline(doc_id)` → sections, pages, block counts.
- `document.page(doc_id, n, {blocks: "text|all"})` → ordered blocks with bbox and
  source.
- `document.block(doc_id, n, block_id)` → exact text of one run (native box) or
  one crop description (vision), never a re-summary.

**Status.** `GET /documents/{id}/outline`, `GET /documents/{id}/pages/{n}` and
`GET /documents/{id}/pages/{n}/blocks/{block_id}` read the per-block payload
stored in `document_pages.layout`, so the model can address one exact text run
(or one figure description) instead of re-summarising the page.

**Figures without vector paths.** pdfium image objects are measured separately
(`image_objects`, `image_area`); a pure embedded picture on a text page triggers
the vision pass even when the page has no paths at all. The union/area floors
were lowered so a 6-8 % triangle, histogram or number line is found.

**Broken math.** A page whose text layer has a math keyword and digits but no
real operator — the `-32 1 x G` left by a broken symbolic-font `ToUnicode` map —
sets `math_garbled`. That page is transcribed from the image in full
(`source="vision-math"`) rather than "patched" from the wrong characters, with a
fallback to the visual-notes pass if the model cannot re-read it. `<`, `>` and
the inequality variants are in the math character set, and Unicode dashes are
normalised before Markdown/KaTeX rendering.

All three would read the same `document_pages` rows the tree is built from, so
inspection and memory cannot disagree.

**Cost control.** Steps 3-5 run only on pages that `needs_vision`
(`extract.py:997-1020`) already flags, plus pages where Docling and MinerU
disagree about structure. A 583-page paper is ~90 flagged pages, not 583.

---

## 7. Tree memory

Unchanged in shape: `kind="document"`, `ref_id=summary_id`, chunks `page:{n}`,
rollup fan-out 3 (`tree.py:485+`). Required changes:

1. Re-parse → delete that document's nodes/usage, re-append chunks, `kick`
   (P0-4). Leaves keep their ordinals, so `page_from`/`page_to` stay monotonic.
2. `append_document_page` gains the rendered blocks as an optional payload field
   so a later `document.block` call can serve details without re-parsing. This
   does **not** change `chunk_text` output, so retrieval scores are unaffected.
3. Nothing in `retrieve.py` changes. Its document path
   (`retrieve.py:386-495`) already reads page text by page number.

**RAPTOR.** The RAPTOR sources (`raptor-master/…/cluster_utils.py`,
`tree_builder.py`, `cluster_tree_builder.py`) were read directly. This tree is
**not** RAPTOR's clustering tree: RAPTOR embeds every node, reduces with UMAP and
groups with a Gaussian mixture model, so a parent can summarise semantically
similar pages from anywhere in the document. Here a parent is a fixed group of
three adjacent, page-aligned children, which keeps `page_from`/`page_to` exact
and monotonic and never loses a leaf. Both are recursive and lossless; only the
grouping differs. A future `cluster` roll-up mode could add the UMAP+GMM
grouping behind a setting without changing the leaves.

**Reading several trees in one budget.** RAPTOR selects relevant nodes and then
follows them down to leaves. `_tree_items` now does the same across the *whole*
memory set: it takes one hit per tree per depth (chat tree, each opted-in
document tree), best first, instead of sorting every hit globally and letting a
large PDF crowd out the conversation. The assembler still trims the combined
list by token budget, so breadth never costs the current message.

**Finished task results.** A strict task's summary is the folded index, not the
raw chunk text. Retrieval gives `summary_kind="task"` items their own budget
slice (like document summaries) and labels them as the authoritative deliverable.
A follow-up that mentions a draft, index or final list is intercepted before a
new task starts and answered from `ResponseTaskWorker.draft()`, which re-folds
the saved chunks deterministically.

---

## 8. Rollout

1. **P0-1** strict-index fold in the chat path + fixture test — **done**.
2. **P0-2** MinerU `mineru-kit … -f zip`; zip reader test — **done**.
3. **P0-3** block-level merge; provenance — **done**.
4. **P0-4** node invalidation on re-parse — **done**.
5. AIO plugin + MCP config in `write_config()` — **done**. The unified chat turn
   was removed in 0.4.5: the Code view owns OpenCode, and chat always uses the
   direct model.
6. Checklist table + Code-view panel — **done**, including live `hard_off`
   catalog removal.
7. VGSP pipeline behind `document_vision_mode = vgsp` — **done and opt-in**;
   `native` remains the default.

Author: Mohammad Abdur Rahman. No push, tag or release until asked.
