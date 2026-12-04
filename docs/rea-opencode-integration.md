# REA × OpenCode Integration — Architecture Reference & Single-Layer Plan

Status: **investigation / design only**. No product code has been changed. This is the durable
record of how OpenCode and REA work at their core and how to put everything under **one server with
one model gate, one memory, one UI, and one tool catalog**.

- Written: 2026-12-02
- AIO Local repo version: **0.4.6**
- OpenCode reference source: `opencode-2.4.1/opencode-2.4.1` (Bun/TypeScript/Effect monorepo, v2.4.1)
- OpenCode installed binary: `%LOCALAPPDATA%\AIOLocal\tools\opencode\opencode.exe` → **v2.2.5**
  (verified: `opencode.exe --version` → `opencode v2.2.5`)
- REA reference source: `rea-rea-agents-6.10.1/rea-rea-agents-6.10.1`
- REA installed runtime: `%LOCALAPPDATA%\npm-cache\_npx\9b9809298fe40d2c\node_modules\rea-agents` → **v7.0.0**

---

## 0. How to recover context after compaction (read this first)

You are resuming a design task with no prior context. Read these points, then §1 and §7.

1. **The user's actual requirement.** Do **not** let chat, code (OpenCode), and REA call the same
   local model at the same time. They want everything "under one server with the same memory, UI,
   and tools." The crash/slowdown came from concurrent model access, not from MCP itself.
2. **The three systems.**
   - **OpenCode** = the agent runtime (HTTP server + SDK + plugin container). It is **not** an MCP
     server. It is an OpenAI-compatible model *client* and an MCP *client*.
   - **REA** = an MCP **server** (274 tools, 6 prompts, resources, progress, completion). It has **no
     LLM of its own**; it runs reverse-engineering engines (Ghidra/IDA/Hopper/Frida/…).
   - **AIO Local** = the desktop app (FastAPI). It owns the model gateway (`/v1`), the memory DB, the
     UI, a Code view that runs `opencode serve`, and a REA panel that runs REA over MCP stdio.
3. **The single chokepoint that already exists:** **every** model call from both AIO chat and
   OpenCode goes through AIO's `POST /v1/chat/completions` (`aiolocal/gateway.py:1231`). It currently
   does **no serialization**, which is the bug. Adding one gate here is the primary fix.
4. **The single most important OpenCode seam** is the plugin **tool container**:
   `ctx.tool.transform((editor) => editor.add({...}))`. It is exactly how OpenCode installs MCP tools
   (`packages/core/src/tool/mcp.ts:53`). A plugin can also register an MCP server with
   `ctx.mcp.transform(...)` (`packages/plugin/src/effect/mcp.ts:6-17`).
5. **Recommended direction:** §7 — keep AIO as the one server; add a single **model gate** in the
   gateway; make OpenCode the one tool-using agent; surface REA's tools into it through the existing
   AIO plugin (proxy to AIO's one REA process); extend the checklist to cover REA. Alternatives in §6.
6. **Must stay intact** (user requirement): REA, the document extractor, `document_vision_mode`, and
   VGSP behaviour. Do not regress them.
7. **Do not** add a second REA process, a second model path, or re-add the removed static `mcp` block
   without consciously overriding the 0.4.6 decision and its tests (§4.3).

---

## 1. Executive summary and the governing principle

There are effectively **one MCP server (REA)**, **one agent server (OpenCode)**, and **one model
gateway (AIO `/v1`)** today — plus a history of spawning REA twice. The design goal is:

> **One server (AIO) · one model gate · one memory · one UI · one agent tool catalog.**

"One tool catalog" means OpenCode is the only agent that owns file, shell and code tools and executes
them. A separate **read-only** catalog lets a vague chat message reach saved memory or an attached PDF
without delegating to OpenCode: `memory_search`, `document_list`, `document_read`
(`aiolocal/chattools.py`). It never exposes file, shell, code or REA tools, and OpenCode's own
tool loop is untouched. The chat prompt names the real sidebar destinations (**Code** and
**Reverse engineering**) so the model never sends the user to a nonexistent "Code view".

The primary lever is the **model gate**. AIO's gateway is already the only path the model is reached
through (both chat and OpenCode use `baseURL http://127.0.0.1:7317/v1`). It originally did **no**
serialization:

- `gateway.py` awaited `ctx.upstream.start_stream/complete` directly; concurrent callers raced.
- `aiolocal/tasks.py:1248` already noted: *"A busy or reloading local model server can drop a request
  (HTTP 404 …)"* — the observed failure mode.

**This is now implemented** (see §7.1 and `aiolocal/modelgate.py`): every model path — the gateway
(chat and OpenCode) and the background document/memory workers — takes one process-wide gate. A
second request waits up to `model_queue_timeout_seconds` (default 300, `0` = fail fast) and then gets
a clear `503 model_busy` instead of racing the model server. Everything else (tools, memory, UI) is
then about removing seams, not adding machinery.

**Recommended target (§7):** AIO becomes the single host that owns the model gate, the memory, the
UI, and the one REA process. OpenCode remains the one tool-using agent and receives REA's tools
through the AIO plugin, so a single checklist governs code and REA together. This preserves the 0.4.6
"no static `mcp` in `opencode.json`" contract and avoids both OpenCode-version config branching and
interop with REA's forked MCP SDK.

---

## 1.5 Can OpenCode run without a separate server? (self-investigated, 2026-12-02)

A delegated research agent was launched for the OpenCode chat-UI internals and embeddability
question, but it could not run: the `:free` model allowance was exhausted until 2026-12-07 13:07 UTC
(`deepseek-v4.1-flash` on the plan/balance would be needed). Rather than wait, this section records
what the on-disk sources already establish. Line numbers are from the reference 2.4.1 tree unless
noted; anything inferred rather than read directly is marked **inferred**.

**Short answer: not as a library inside the Python process.** OpenCode can run without a *visible*
separate window (AIO already embeds its UI at `/server/<b64>/session/<id>`), but it always runs as
its own **Bun** process. What AIO can remove is the separate *window*, not the separate *server*.

**Evidence**

- **Runtime is Bun, not Python.** Installed app is a self-contained Bun-compiled `opencode.exe`
  (§2.1; `packageManager: bun@1.4.4`). AIO is CPython/FastAPI. There is no supported way to load a
  Bun `serve` inside a Python worker; the supported seam is loopback HTTP.
- **The server graph is an Effect service graph, not an importable function.** `createServer(source,
  options)` and the `applicationServiceNodes` composition (§2.1, §3.5 for REA's analogue) are wired
  through `AppNodeBuilder`/`HttpApiBuilder`. The SDK composes client+core+server (`sdk` package,
  §2.1 layering rule); there is no documented "call one prompt in-process" entry point.
- **The session loop is explicitly not an in-memory loop.** "Each step is one explicit `llm.stream`
  call … Do not add an in-memory tool loop" (§2.2). The loop is bound to `SessionExecution`
  (process-global, session-id based) and durable `session_inbox` rows. Re-hosting it in Python would
  mean reimplementing admission, step, tool-fiber, cancellation and permission machinery.
- **AIO already embeds it.** `embed_url()` builds `/server/<b64url(server)>/session/<id>?auth_token=…`
  and `start()` spawns `opencode serve --hostname 127.0.0.1 --port <port>` (§4). So "no separate
  server" is already true from the user's point of view: one window, one loopback child.

**Options if the child process itself must go**

1. **Keep the child, hide it further** (current + optional tray/embedded frame only). Lowest risk;
   preserves permissions, diffs, codemode, cancellation.
2. **Call OpenCode's HTTP API from Python and drop the embedded UI.** Still a Bun child; removes the
   frame, not the process. Useful only if the frame is the problem.
3. **Reimplement the agent loop in Python** (the old v1 idea). Rejected in §0/v2: forks permission,
   diff and codemode behaviour and was the source of replies leaking into chat.
4. **Ship a newer OpenCode that exposes a library seam.** `ctx.tool.transform`/`ctx.mcp.transform`
   exist in 2.4.1 (§5); even then the runtime is Bun, so Python still talks HTTP.

**Decision recorded:** keep OpenCode as a loopback child embedded in the Code view. Chat's own
read-only tools (§2 of `next-phase-unified-chat.md`) remove the need to route chat through it. If a
future requirement is "one OS process", the only honest path is option 3, with the reimplementation
cost accepted explicitly.

**Update (2026-12-03) — REA is now an OpenCode MCP server.** The "no static `mcp` in
`opencode.json`" contract above is deliberately superseded for REA. `CodeWorkspace.write_config`
now emits `mcp.servers.rea` (`type: local`, the app's bundled Node on PATH via `_env`, hot/cold
catalog + compact schemas) whenever REA's command resolves, so the OpenCode agent calls
`rea_<tool>` directly. Hot/cold registers five tools at first (`open_binary`, `binary_session`,
`discover_tools`, `get_evidence_bundle`, `close_binary`); the model loads the rest with
`rea_discover_tools`, and REA sends `notifications/tools/list_changed`, which OpenCode's MCP client
re-lists (verified on the installed 2.2.5 binary and against a live REA server). The server sets
`codemode: false` so the tools stay native: a local model calls them directly and every call goes
through the AIO checklist hook. This does **not** add a second REA process in normal use: OpenCode
spawns the one REA server as its MCP child, and
the Reverse engineering view's manual Start reuses the same package. REA never calls a model (no
OpenAI/Anthropic URLs in its source), so it is not a second consumer of the model gate. The
checklist gains a `rea` group (`rea_*`, `rea`) so unchecking it hides the tools or refuses calls
with one readable sentence. `POST /api/v1/code/rea-kb` builds `rea-kb.md` from the live catalog;
OpenCode loads it via `instructions`, and the file explains the two-stage discovery flow.

**Still unverified (would need a live 2.2.5 probe):** whether `ctx.tool.transform` exists on the
installed 2.2.5 binary (2.4.1 reference only; `ctx.websearch.transform` is already used on 2.2.5).

**Update (2026-12-03, later) — the MCP catalog is replaced by one proxy tool.** The 0.4.8 MCP
registration was measured against the real model: the local model's context is **8192 tokens**, the
full REA catalog is 274 tools / ~804 KB (~201k tokens), and the hot/cold initial list is still
~3k tokens. More importantly, `rea_discover_tools` did not make newly discovered tools visible to
OpenCode mid-session (`No tool named "rea_inspect_desktop_application" is currently available`). The
generated config therefore **no longer contains an `mcp` key**. `AIO_PLUGIN_SOURCE` registers one
native tool, `rea`, with `options.codemode: false`, a small raw JSON Schema, and an execute function
that:

- `{action:"tools", query, limit}` → `GET /api/v1/re/tools`, filtered to name + short description;
- `{action:"status"}` → `GET /api/v1/re/status`;
- `{action:"call", tool, arguments}` → `POST /api/v1/re/call`, after starting AIO's single REA
  process on demand (`GET /re/status`, then `POST /re/start`).

The proxy strips an optional `rea_` prefix, accepts `arguments` as an object or a JSON string,
restarts REA once if the process died, and compacts the evidence envelope (16–42 KB) to the subject,
summary, checks, limitations, unknowns and evidence id before it reaches the model. The checklist
`rea` group (`rea_*`, `rea`) still gates it. Because OpenCode's system prompt is dropped by the AIO
gateway, the proxy's tool description and the compact `rea-kb.md` carry the usage guidance; the
gateway now assembles a Code-view prompt when a request carries `tools`, and `write_config` sends
`x-aio-mode: code` as a provider header.

---

## 2. System A — OpenCode internals (reference 2.4.1; installed 2.2.5)

### 2.1 Monorepo / process layout

Root `package.json`: `version 2.4.1`, `private`, `type: module`, `packageManager: bun@1.4.4`.

Packages (`packages/`): `ai, app, cli, cli-rs, client, codemode, core, data, desktop,
effect-drizzle-sqlite, gui-plugins, http-recorder, httpapi-codegen, identity, latex, merman,
nav-menus, patchmark, plugin, plugin-browser, plugins, process-daemon, protocol, schema, script, sdk,
server, session-ui, simulation, stories, theme, tui, ui, util`.

Layering rule (root `AGENTS.md`, `packages/schema/AGENTS.md`):
`@opencode/schema ← @opencode/protocol ← @opencode/server`; client may depend on schema+protocol but
never core/server; `sdk` composes client+core+server.

Server composition: `packages/server/src/routes.ts` builds the app graph
(`applicationServiceNodes` includes App, Database, Bus, Session, Instance, MCP, PluginUpdate, …),
merges overrides through `AppNodeBuilder.build`, and mounts `HttpApiBuilder.layer(Api, …)` plus
auth and V1 migration.

Installed app is a single self-contained Bun-compiled `opencode.exe` (259 MB). Version is confirmed
**2.2.5** via `--version` (file metadata shows only the embedded Bun 1.4.4 runtime, not the OpenCode
build, which is why a source-only inspection can miss it).

### 2.2 Session / agent loop

Per `packages/core/AGENTS.md` and root `AGENTS.md`:

- Prompt **admission** is separate from execution: `Session.prompt(...)` publishes
  `session.inbox.enqueued` (one durable `session_inbox` row) then wakes `SessionExecution` unless
  `resume: false`; delivery publishes `session.inbox.delivered`.
- **Each step is one explicit `llm.stream` call** continuing from reloaded history. "Do not add an
  in-memory tool loop."
- `SessionExecution` is process-global and session-id based; `SessionRunCoordinator` joins
  same-session resumes and runs different sessions concurrently.

Step loop:

- `packages/core/src/session/runner/llm.ts` — step limit (`:261`), injects `MAX_STEPS_PROMPT` (`:277`),
  sets `toolChoice: "none"` when the limit is reached (`:280`).
- `packages/core/src/session/runner/step.ts` — one `llm.stream(...)` (`:135`); per `tool-call` event
  it creates a cancel handle and pushes a tool fiber (`:146-148`); cooperative stop then interrupt
  (`:109-117`); `COOPERATIVE_STOP = "5 seconds"` (`:370`); `makeCancel()` (`:378-398`).
- `packages/core/src/session/model-request.ts` — `Prepared` request/options/retry/executeTool
  (`:70-78`), `Interface = primary | compaction | generate | title` (`:256-261`), hooks
  `session.model.request` (`:359`) and `http.request`/`http.response` (`:374-394`), `retry` (`:438`).

### 2.3 Tool system (the core seam)

**Tool contract** — `packages/schema/src/tool.ts`:

- `Info` (`:114-130`): `{ name, input, freeform?, description, execute, output?, options? }`, where
  `execute(input, context) => Effect<Result<Output>, Error>`.
- `input`/`output` are `ValueSchema` = Effect `Schema.Codec` **or** `StandardSchemaV1` **or** raw
  `JsonSchema.JsonSchema` (`:64`). **Zod v4 is a StandardSchema**, so REA Zod schemas are accepted.
- `Context` (`:26-39`): `sessionID, agent, messageID, id, progress, cancel?, codemode?`.
- `Options` (`:46-62`): `namespace?, permission?, codemode?: boolean | {pinned?,description?,input?,output?}`.
- `Result` (`:108-112`); `Content` (`:89-106`) text/file; images inlined as `data:` URIs.
- `Freeform` (`:12-17`): `{type:"text"} | {type:"regex",pattern} | {type:"lark",grammar}`.

**Registry** — `packages/core/src/tool.ts`:

- `Editor` (`:39-53`): `list`, `get`, `namespace(ns)`, `add`, `update`, `remove`.
- `Service`/`Interface` (`:79-121`) is Location-scoped. Registrations replay in order; `reload()`
  rebuilds without changing precedence; the latest valid registration for an effective name wins.
- `Snapshot.execute(...)` (`:105-119`) is the local execution boundary.
- Execution hooks: `beforeExecute` → `hooks.trigger("tool","execute.before",…)` (`:161-171`);
  `executeTool` wraps execution and sets OTel-style span attributes `gen_ai.tool.name`,
  `gen_ai.tool.call.id`, `session.id`, `gen_ai.agent.name` (`:173-188`).

**Naming + schema conversion** — `packages/core/src/tool/runtime.ts`:

- `normalizedName` (`:300`): `name.replace(/[^a-zA-Z0-9_-]/g, "_")`.
- `effectiveName` (`:302-305`): `namespace` → `"<namespace>_<normalizedName>"`.
- `defaultCodeMode` (`:307`): tools default into Code Mode unless `codemode: false`.
- Input conversion: raw JSON Schema → `JsonSchema.fromSchemaDraft2020_12`/`fromSchemaDraft07`; Effect
  schemas → `toJsonSchema`; StandardSchema/Zod → `toJSONSchema` (`:169-201`). Declared output is
  encoded/validated (`.execute` `:40-74`); foreign thrown errors normalize to `Tool.Error` (`:49-57`).

`packages/core/src/tool/AGENTS.md` is explicit: built-ins, plugins, and MCP all install through
`Tool.Service.transform`; MCP owns **one stable transform** reading its latest discovered tools; the
registry performs **no** execution authorization (each leaf calls `permission.assert`).

### 2.4 Plugin system

Public SDK (`packages/plugin`): promise + effect variants; `package.json` exports `.`,
`./effect`, `./host`, `./runtime`, `./tui`, `./gui`, `./gui/* = null`.

`ToolEditor`/`ToolDomain` — `packages/plugin/src/promise/tool.ts:34-89` and
`packages/plugin/src/effect/tool.ts:8-69`:

```ts
interface ToolEditor { list(); get(id); namespace(ns); add(tool); update(id, fn); remove(id) }
interface ToolDomain { transform: Transform<ToolEditor>; reload(); list(); hook: Hooks<ToolHooks> }
interface ToolHooks {
  "execute.before": { tool, info?, codemode, sessionID, agent, messageID, id, input }
  "execute.after":  { ...above, status: "completed"|"error", result|error }
}
```

The plugin `ToolContext` (promise variant) exposes `signal: AbortSignal` and
`progress(update): Promise<void>`.

Host wiring (`packages/core/src/plugin/host.ts`): `tool` → `{ transform, reload, list, hook }`
(`:510-515`); `mcp` → `{ list, reload, transform }` (`:433-445`); `websearch` (`:527-538`); plus
agents, aisdk, provider, model, session, permission, reference, skill, command, credential, event,
generate, integration, `experimental.artifact`/`automation`.

**MCP editor** — `packages/plugin/src/effect/mcp.ts:6-17`:
`MCPEditor { list()[name,config][], get, set(name, config), update, remove }`,
`MCPDomain { transform, reload }`. Promise equivalent: `packages/plugin/src/promise/adapter.ts:524-527`.

Plugin config schema: `packages/schema/src/config.ts:110` `plugins?: ConfigPlugin.Plugins`;
`packages/schema/src/config/plugin.ts:6-14` entry = `string | { package: string, options?: object }`
(a `package` may be a **directory**). Loading is asynchronous (root `AGENTS.md`).

### 2.5 MCP client (Option A/F uses it; Option D bypasses it)

Schemas:

- `packages/schema/src/mcp.ts`: `TimeoutConfig { startup?, catalog?, execution? }` (`:7-17`);
  `Protocol = "legacy" | "auto" | "2026-07-28"` (`:19-24`, auto probes newest first);
  `LocalConfig { type:"local", command:string[], cwd?, environment?, disabled?, codemode?,
  timeout?, protocol?, pool? }` (`:26-43`); `RemoteConfig { type:"remote", url, headers?, oauth?,
  disabled?, codemode?, timeout?, protocol?, pool? }` (`:57-72`); `ServerConfig` tagged union
  (`:74`); `Status` (`:77-96`).
- `packages/schema/src/config/mcp.ts:19-22`: `Config.MCP { timeout?, servers?:
  Record<string, ServerConfig> }` → servers live at **`mcp.servers.<name>`**.

**Config shape is version-proof:** `packages/core/src/config/normalize.ts:269-325` `normalizeMcp`
accepts the legacy flat **`mcp.<name>`** form (2.2.x), the `mcp.servers` form (2.4.x), and
`experimental.mcp_timeout`, and rewrites everything to `mcp.servers`. **A flat `mcp.rea` entry works
on both the installed 2.2.5 and 2.4.1** — no version branching is needed for a static REA entry.

Core client: `packages/core/src/mcp/index.ts` — `Interface { servers, add, connect, disconnect,
remove, attach, tools, awaitStartup, callTool, instructions, prompts, prompt, resourceCatalog,
resources, readResource, events, follow }` (`:163-215`); `STARTUP_GRACE_MS = 2_000` (`:127`);
attached client servers shadow configured ones by `${server}\0${name}` (`:1044-1051`).

Timeouts (`packages/core/src/mcp/client.ts:55-60`): startup 30 s, catalog 30 s, execution 12 h
(attached 10 min), terminate 1 s, probe 5 s. Protocol negotiation at `:399-415`.

**Tool registration bridge** — `packages/core/src/tool/mcp.ts`:

- `namespace(server)=normalizedName`, `name(server,tool)=effectiveName({name:tool,
  options:{namespace}})` (`:23-25`).
- One stable transform reads `discovered` and `editor.add`s each tool with
  `options: { namespace, codemode: tool.codemode !== false }` (`:53-118`).
- Each call: `permission.assert({ action: name(...), resources:["*"], save:["*"],
  metadata:{input}, ...Permission.invocation(context) })` (`:63-69`) then
  `mcp.callTool({ server, name, args, sessionID: context.sessionID })` (`:70-76`).
- Content mapping `toContent` (`:155-171`); tool-list changes debounced 100 ms then `tools.reload()`.

HTTP management routes (`packages/protocol/src/groups/mcp.ts`): `GET /api/mcp` list (`:26`),
`PUT /api/experimental/mcp/:server` add (`:40`), remove/connect/disconnect (`:58/:74/:90`),
`POST /api/experimental/client-mcp/token` (`:120`), `GET /api/experimental/client-mcp` WebSocket
upgrade (`:139`). Handler `packages/server/src/handlers/mcp.ts`; `mcp.attach` (`:127`).

### 2.6 Agents / subagents

`packages/schema/src/agent.ts`: `Info { id, name, model?, request, system?, description, steps?,
permissions?, … }` (`:22-29`). Subagents run through `packages/core/src/tool/plugin/subagent.ts`:
they **always run in the background and return their session ID immediately** (CHANGELOG v2.3.0);
depth limit via `experimental.subagent_depth`; permission action `subagent`. Sessions carry
`parentID?`, `agent?`, `model?`, `permissions?` (`packages/schema/src/session.ts:32-63`).

### 2.7 Configuration

- Root schema: `packages/schema/src/config.ts` (`model`, `default_agent`, `mcp`, `tool_output`,
  `experimental`, `watcher`, `plugins`, …).
- Discovery: `packages/core/src/config/discovery.ts` — names `opencode.json`/`opencode.jsonc` (`:13`);
  system dir (`:29`); walks up from the working directory through `.claude`, `.agents`, `.opencode`.
- Load order (`packages/core/src/config.ts:382-404`): managed policies → integrations → wellknown →
  global → explicit file → direct files → project dirs → **project_overlay** → content → managed
  settings (low→high priority). Reload re-discovers and publishes `Config.Event.Updated`
  (`:417-458`).
- Migrations (`packages/core/src/config/normalize.ts`): legacy `tools`/`permission` → native
  `permissions` (`:191-201`); legacy `plugin` + native `plugins` (`:203-208`); `normalizeMcp`
  (`:269-325`).

### 2.8 Provider / model layer

`packages/core/src/provider.ts` maintains the provider registry (bundled native providers under
`@opencode/ai/providers/*` plus AI-SDK packages; header timeout 300 s, chunk timeout 900 s).
`packages/schema/src/config/provider.ts` defines `Info { name, env[], package?, models }` and
per-model config/capabilities/cost/limit. An OpenAI-compatible provider is declared with
`npm: "@ai-sdk/openai-compatible"`, `options.baseURL`, `options.apiKey`, and a `models` map; the
top-level `model` selects `"<provider>/<model>"`. Multiple providers coexist. This is exactly what
AIO writes (§4.2), so OpenCode never needs its own model.

### 2.9 HTTP / server API and SDK

`packages/protocol/src/api.ts` composes groups (Generate, Message, Model, Provider, Session,
Permission, FileSystem, Form, Command, Skill, Rpc, Event, Agent, Plugin, …). Session routes
(`packages/protocol/src/groups/session.ts`): `session.list` `GET /api/session` (`:128`),
`session.prompt` `POST /api/session/:sessionID/prompt` (`:342`), `session.interrupt` (`:679`),
inbox list/cancel/update (`:545-572`), `session.message` (`:712`), `session.view` (`:817`).

Auth (`packages/server/src/auth.ts`, `middleware/authorization.ts`): username `"opencode"`, password
or signed session cookie (`SESSION_TTL_SECONDS = 30 days`); `auth_token` query and Basic both
accepted; bypass for PTY tickets / `MCP_CLIENT_PATH` / pairing. Location scoping via
`location[directory]` query or `x-opencode-directory` header.

SDK: generated from the `HttpApi` (`packages/client/script/generate.ts`), promise + effect variants.

### 2.10 Permissions

`packages/core/src/permission.ts`: `evaluate(action, resource, …rulesets)` (`:102-112`, default
`ask`); configured **denies win because they are evaluated first**; `evaluateInput` triggers
`hooks.trigger("permission","evaluate",…)` (`:218`); `Unattended` (`:61-63`, `:227-231`) makes
plugin/HTTP asks settle unattended; declines tunnel as defects (`:306`). Rule sources are merged
(configured/migrated + native) and session rules evaluate after agent rules. Crucially, tool-catalog
filtering is **visibility**, not authorization (`tool/AGENTS.md`).

### 2.11 Code Mode

`packages/core/src/codemode/tool.ts` creates the reserved tool `execute` (`:146-156`), freeform text
input (`:159`), default timeout 2 min and `background` (`:135-144`), throttled progress ≥100 ms
(`:167-189`). Registry gating: when Code Mode is on and the name is `execute` or a catalog tool, it
runs through `CodeModeJob` (`packages/core/src/tool.ts:400-415`). MCP tools default into Code Mode;
set `codemode:false` on a server to keep them on the native tool list.

### 2.12 Output/tool limits and other integration concerns

- `packages/core/src/tool-output.ts`: `MAX_LINES = 2_000`, `MAX_BYTES = 50 KiB`, retention 7 days;
  configurable via `tool_output`.
- Cancellation: cooperative stop then interrupt, `COOPERATIVE_STOP = "5 seconds"` (`step.ts`).
- Progress: `Tool.Context.progress` → `publisher.progress` (`step.ts:126`).
- Artifacts: experimental, flag-gated (`packages/core/src/artifact.ts`).
- Telemetry: Effect spans; `gen_ai.tool.*` attributes on tool execution.

### 2.13 Installed 2.2.5 vs reference 2.4.1 (what matters here)

| Concern | Installed 2.2.5 | Reference 2.4.1 |
|---|---|---|
| MCP config in file | flat `mcp.<name>` | `mcp.servers.<name>` (but **flat is normalized**, `normalize.ts:269-325`) |
| MCP protocol | legacy handshake | `auto` probes `2026-07-28`, falls back |
| MCP → automations events | absent | present (CHANGELOG 2.4.0) |
| Plugin `websearch.transform` | **proven working** (our plugin) | present |
| Plugin `tool.transform` / `mcp.transform` | very likely (same container); **verify** | present |
| Subagents | earlier behavior | always background, return session id (2.3.0) |

`CHANGELOG.md` starts at v2.4.1, so it cannot date the introduction of the plugin tool container;
that is why §10 marks it for empirical confirmation.

---

## 3. System B — REA internals (reference 6.10.1; installed 7.0.0)

### 3.1 Entrypoints, CLI, transports

- `bin` maps `rea` and `rea-agents` → `scripts/rea.mjs` (`package.json:42-45`). `rea.mjs` routes
  before importing the CLI: Node-engine guard, then `classifyCliEntrypoint(args, env)` →
  `mcp-stdio` (`dist/mcp/main.js runEntrypoint()`), `mcp-http` (`runMcpHttpEntrypoint`), `mcp-doctor`,
  or one-shot CLI. **Production runs compiled `dist/`, never `src/`.**
- MCP entrypoint (`src/main.ts`) parses config, then chooses a **deferred** runtime (recorded catalog
  digest present) or the **eager** runtime. HTTP listener imported lazily.
- 217 CLI commands derive from contracts marked `cli?: true`.

### 3.2 MCP server construction

`RequestTrackingMcpServer` (`src/server/RequestTrackingMcpServer.ts:13`) tracks/drains in-flight
calls for HTTP session handover → `EvidenceMcpServerCore` (`src/server/EvidenceMcpServerCore.ts:300`;
compact input schema, validation capture, progressive catalog, transport wrapper intercepting
`tools/call`, `tools/list`, `completion/complete`, `notifications/cancelled`) → `EvidenceMcpServer`
(`:23`) and `DeferredEvidenceMcpServer`. Composition: `createServer(source, options)`
(`src/server/createServer.ts:133-645`) → `createCapabilityServices` → `createMcpServer` →
`registerToolFamilies` (19 families) → `registerGuidedPrompts` → optional `enableProgressiveCatalog`.
Transports: stdio (`@modelcontextprotocol/server/stdio serveStdio`); HTTP `serveStreamableHttp` at
**`/mcp`**.

### 3.3 Tool catalog (274 tools / 6 prompts / 217 CLI commands)

Verified from installed 7.0.0 `dist/mcp-catalog.json`:
`toolCount 274`, `promptCount 6`, `counts.cli_commands 217`.

- Contract (`src/contracts/toolContractTypes.ts:38-78`): `name, title, description, kind,
  availability?, cli?, requiresActiveTarget?, retainedSummary?, inputSchema, outputSchema, effects,
  sessionEffects, annotations, returnsTargetContent, examples`.
- Canonical ordered inventory: `TOOL_CONTRACTS` = flatten of 53 groups
  (`src/contracts/toolContracts.ts`).
- 19 families in catalog order (`src/contracts/toolFamilyIds.ts:8-28`): `direct, enhanced, native,
  artifact, managed, firmware, uefi, android, pcap, flutter, frida, apktool, jeb, adb, browser,
  electron, javascript-runtime, application, session`.
- **Family filter**: `REA_MCP_TOOL_FAMILIES` (`src/config/mcpToolFamilies.ts`) advertises a subset —
  the natural knob when folding REA into a larger catalog.
- Progressive catalog: hot tools always visible (`binary_session, open_binary, close_binary,
  get_evidence_bundle`); `DISCOVER_TOOLS` pages ≤20 schemas; profile
  `REA_MCP_TOOL_CATALOG_PROFILE ∈ {full, hot-cold}`.
- Schema profiles: `REA_MCP_INPUT_SCHEMA_PROFILE`, `REA_MCP_OUTPUT_SCHEMA_PROFILE`.

Prompts: `investigate_feature, compare_application_versions, verify_reconstruction, trace_crash,
audit_residual_unknowns, prepare_bounded_process_capture`.

### 3.4 Execution pipeline

`ContractToolBinding` union (`src/server/contractToolBindings.ts:390-409`) + dispatcher
`registerContractTools` (`:504-668`) iterate `TOOL_CONTRACTS`, select a handler by discriminant, and
`server.registerTool`. Service table `SERVICE_TOOL_BINDINGS` (`src/server/serviceToolBindings.ts`)
maps service keys to `{ toolName: { admission, run|summary|value|query|… } }`. Admission is
`"sdk" | "application"`. Requests run in an `AsyncLocalStorage`-scoped `McpToolRequest`; per-call
signals are `AbortSignal.any([request.cancellation.signal, mcpReq.signal])`. Result delivery
(`src/server/ToolResultDelivery.ts`) enforces `maximumResponseBytes - 1024` and returns a recovery
envelope with `next_operation` on overflow.

### 3.5 In-process reuse seam

`createServer(source, options)` accepts `options.mcpServer` (reuse an existing SDK server) and
`attachRuntime(...)` — the documented "fixed-target seam used by focused tests and embedders". One
server instance serves every HTTP session in turn and opens providers once. **But** `package.json`
has **no `exports` field** (only an `imports` map): REA is published as a CLI/MCP binary, not an
importable library, so embedding its internals in another Node process is unsupported territory.

### 3.6 State and storage

`homeDirectoryFromEnvironment` (`src/config/homeDirectory.ts`): Windows `USERPROFILE` →
`HOMEDRIVE+HOMEPATH` → `HOME`. Session state: active target (`BinarySessionPort`), evidence ledger
(`EvidenceWriter`/`EvidenceLookup`), runtime-tunable `AnalysisSettings` scoped via
`AsyncLocalStorage`. `parseConfig(environment)` is fail-closed. Ownership algebra `runOwned`
(`src/providers/runOwned.ts`): `completed | completed-cleanup-retained | cancelled | failed`.

### 3.7 REA has **no LLM** (the key merge fact)

"Choosing a deep-analysis provider" in REA's README means **reverse-engineering engines** (Hopper,
Ghidra, IDA, Kuna, objdump, Rizin, Cutter), not chat models. Provider adapters live in
`src/providers/` and supervise owned subprocess engines. **OpenCode is a *client target* of REA, not
a provider inside it:** `scripts/verify-opencode-client.mjs` locates the `opencode` binary, sets
`OPENCODE_CONFIG_DIR`, writes an OpenCode config, and checks that OpenCode can consume REA's MCP
tools. REA's setup path even writes OpenCode's MCP table (`src/application/McpRegistrationCatalog.ts`,
`src/application/ClientConfigurationDocument.ts`).

**Consequence:** folding REA into OpenCode is a *tool-transport* problem, not a *model-provider*
problem. There is no second model client to remove; the concurrency pain is about agent surfaces,
and it is addressed by the single model gate (§1, §7).

### 3.8 Evidence, artifacts, workflows

Evidence model `src/domain/evidence.ts`; inline referencing; untrusted target content marked via
`TARGET_CONTENT_RESULT_META` and `src/server/serverInstructions.ts`. 6 guided prompts with argument
completion and `prompts/list_changed`. Retained summaries / `inspect_analysis_view` page large
results. Bundled bridge artifacts (Python/Java/Swift) under `bridge/…`, `third_party/…`.

### 3.9 Permissions / security / effects

`ToolEffects` (`src/contracts/toolEffects.ts`): `mutatesTarget, mutatesSession, writesFilesystem,
launchesProcess, accessesNetwork, changesUiState, mayDiscardData, executesForeignCode, mutatesDevice,
idempotent`; `annotationsFromEffects` derives `readOnlyHint`, `destructiveHint`, `idempotentHint`,
`openWorldHint`. `TARGET_CONTENT_FREE_TOOLS` is the fail-closed exception list. HTTP hardening:
non-loopback bind requires `allowedHosts`; host/origin validation; session handover 404 `-32001` /
503 `-32000`; default concurrent dispatch bound **8**; 10 s session drain timeout.

### 3.10 Non-tool MCP protocol

Prompts, resources (`resources.listChanged`), `completion/complete`, `notifications/progress`,
`notifications/cancelled` → `CallerAbort`. `mcpClientMetadata.ts` reconciles the 2026-era per-request
envelope and the 2025-era `initialize` handshake.

### 3.11 Packaging constraints

ESM, **no `exports`**, `imports` map for `#dist/*` workers. Node `^22.23.4 || ^24.22.1 || >=26.12.1`
(matches AIO's `check_rea_node`). Bundled Windows native addon
`native/windows/build/rea-windows-x64.node`; optional `frida`. `@modelcontextprotocol/server` +
`/client` pinned to 2.3.1 (source) / 2.4.0 (installed 7.0.0) — **not** the stock 1.x SDK; REA imports
non-standard symbols (e.g. `ScopeChallengeHandler`, `StandardSchemaWithJSON`, `envelope`,
`hasPerRequestStream`). Treat as a **forked/private SDK** (§10).

---

## 4. System C — AIO Local integration today (0.4.6)

### 4.1 Current architecture (text)

```
Browser UI ──(X-AIO-Token)──► AIO FastAPI (loopback, default 7317)
   │                             ├── /api/v1/*  control.py  (UI control plane)
   │                             └── /v1/*       gateway.py  (OpenAI-compatible model gateway)  ← SINGLE MODEL ENTRY
   │
   ├─ Code view ─► CodeWorkspace (code.py) ─spawns─► opencode serve ─ model calls → /v1
   └─ REA panel ─► ReverseEngineering (reverse.py) ─spawns─► `rea mcp` (MCP stdio)
                                                                  ▲
AIO chat ──────────────────────────────────► /v1/chat/completions ─┘ (REA never calls the model)
```

Only **one MCP server (REA)** exists today; OpenCode is a separate HTTP agent server. Historically
OpenCode also spawned REA (`mcp.rea` / `mcp.servers.rea`) → two REA processes; removed in 0.4.6.

### 4.2 Integration points (file:line)

**`aiolocal/code.py` — CodeWorkspace**

- `executable()` (151-198): configured → portable `tools/opencode/…` → PATH → desktop CLI.
- `node_executable()` (200-214).
- `_env()` (277-303): XDG dirs → `data/opencode/{data,config,cache,state}`; `OPENCODE_CONFIG`;
  `OPENCODE_SERVER_PASSWORD`; telemetry off; strips Python env; prepends portable Node to `PATH`.
- `_server_password()` (305-324): stable password at `runtime_dir()/server-password.txt`.
- `_api()` (326-355): Basic `opencode:<password>`.
- `start()` (622-708): `_pick_port(opencode_port)`, `write_config()`, spawn `serve --hostname
  127.0.0.1 --port <port>`; wait for password; `_register_project` + `_ensure_session`.
- `apply_permissions(rules, session_id)` (412-442): `PATCH /api/session/{id}` `{permissions: rules}`.
- `embed_url()` (752-771): `/server/<b64url(server)>/session/<id>?auth_token=<b64url("opencode:<pw>")>`.
- `write_config()` (820-865): `provider.aiolocal` (`@ai-sdk/openai-compatible`, baseURL `{base}/v1`,
  apiKey token), model map, default model, `plugins: [{package, options:{apiKey, baseUrl}}]`.
  **No `mcp` key.**
- `_write_plugin()` (867-897): directory `config/aio-plugin/` with `package.json` (`type: module`,
  `exports: {"./server":"./server.js"}`) and `server.js = AIO_PLUGIN_SOURCE`.
- `check_node_version` (1071-1081), `check_rea_node` (1084-1107).

**Generated plugin (`AIO_PLUGIN_SOURCE`, code.py 955-1068)** — `{ id:"aio.tools", async setup(ctx) }`:

- `conversationFor(sessionID)` (963-980): `ctx.session.get({sessionID})`, reads
  `metadata.aio_conversation || metadata.conversation`.
- `getToolInfo(...)` (982-1006): `GET {baseUrl}/api/v1/tools/state?…` with `X-AIO-Token`; fails open.
- `ctx.tool.hook("execute.before", …)` (1012-1020): refuse `soft_off`/`hard_off` tools.
- `ctx.websearch.transform(…)` (1025-1065): provider `aio.local` → `POST /api/v1/web/search`;
  `editor.default.set("aio.local")`.

The plugin therefore already proves the container `transform` pattern works on the installed 2.2.5
(for `websearch`). It does **not** yet use `ctx.tool.transform` or `ctx.mcp.transform`.

**`aiolocal/reverse.py` — REA MCP client**

- `MCPClient` (39-273): stdio Popen; `initialize` (`aiolocal/0.2.0`, protocol `2025-06-18`);
  `notifications/initialized`; one blocking request at a time; `tools/list`; `tools/call` flattening
  text/resource parts; 180 s default; 256 KB cap; `stop()` → terminate + `taskkill /T /F`.
- Command resolution: `portable_node` (276-289), `_rea_package_candidates` (302-348),
  `resolve_rea_package` (351-368), `_rea_direct_command` (`[node, <pkg>/scripts/rea.mjs, "mcp"]`),
  `npx_prefix` (380-410), `rea_command` (413-435: custom → installed → `npx -y rea-agents[@version] mcp`).
- `rea_environment` (438-465): `GHIDRA_INSTALL_DIR`/`GHIDRA_HOME`, `REA_MCP_TOOL_FAMILIES`, portable
  Node first on `PATH`.
- `ReverseEngineering` (468-581): one `self.client`; `start()` (240 s init; caches `list_tools()`),
  `tools(refresh)`, `call(name,args)`, `status()`.

**`aiolocal/tools.py` — checklist**

- States `on | soft_off | hard_off` (40-43). Groups (88-135): `code`, `search` (default `soft_off`),
  `memory`, `documents`. `rules()` (212-231) emits `deny` rules only for `hard_off`. `snapshot`
  (234-250), `tool_states` (253-260), `refusal` (263-270). REA is deliberately **not** a group
  (`rea_decompile → ""`).

**`aiolocal/control.py` — routes**

- Code: `/api/v1/code/{status,start,embed,stop,workspace,config,files,file}` (1177-1334).
- Tools: `_sync_code_permissions` (1338-1350) + `GET/POST /api/v1/tools/state` (1353-1389).
- REA: `/api/v1/re/{status,start,stop,tools,call}` (1392-1479).
- All `/api/` and `/v1/` require the token (`app.py`).

**`aiolocal/gateway.py` + `llm.py` — model gateway (the gate target)**

- `POST /v1/chat/completions` (`gateway.py:1231-1363`): classifies `side`/`probe` → `_passthrough`
  (`:1435-1460`); otherwise `_prepare` (memory + opt-in KB/web, `:449-664`) then
  `ctx.upstream.start_stream/complete` (`:1268`, `:1296`) and `_stream_and_archive` (`:1373-1432`).
  `X-AIO-Mode` selects `chat|code|document|re|medical` assembly.
- **No concurrency control anywhere on this path** — this is the bug (§1).
- `llm.py` `Upstream` (`:64-145`) posts to `{root}{prefix}/chat/completions`; `split_api_base`
  supports OVMS `/v3` or `/v1`.

**Web UI** — Code view (`view-code`, `code-tools-list`, `code-frame`, …) and REA view (`view-re`,
`re-tools`, `re-call`, `re-result`); settings `set-opencode-path/port`, `set-workspace`,
`set-rea-command/version/families`, `set-ghidra`.

### 4.3 Invariants / tests that must not break silently

1. `opencode.json` contains **no `mcp` key** (`tests/test_code_embed.py:79-89`).
2. Plugin is a directory `{package, options}`; keeps `ctx.session.get`, `X-AIO-Token`,
   `ctx.websearch.transform`, `/api/v1/web/search`, `editor.default.set("aio.local")`
   (`test_code_embed.py:92-112`).
3. OpenCode environment isolation (`test_code_embed.py:15-28`).
4. Embed URL/auth-token format (`test_code_embed.py:31-56`).
5. `apply_permissions` PATCH body and no-op when stopped (`test_code_embed.py:247-293`).
6. Checklist semantics: only `hard_off` denies `*`; `search` defaults `soft_off` (`test_tools.py`).
7. `/tools/state` API shape (`test_tools.py:97-127`).
8. REA command resolution (`test_reverse_portable.py`).
9. Model swap rewrites `opencode.json` (`test_api.py:535-559`).
10. Chat never delegates to OpenCode (`test_gateway_code.py:85-112`).

### 4.4 Friction / duplication

1. Historically **two REA processes**, with OpenCode-version MCP-config branching.
2. Duplicated **Node/npx plumbing** (`code.py` vs `reverse.py`).
3. Two **auth/secret** channels (OpenCode Basic + embed token vs AIO DPAPI `token.bin`).
4. Two independent **lifecycles** with no shared supervision or port allocation.
5. Checklist **does not span REA**.
6. Two "conversation" key spaces (OpenCode session id vs AIO conversation id).
7. **REA is an island**: it never calls the gateway, so REA output is not captured into AIO memory
   and REA calls do not see AIO context.
8. **No model admission control** — the actual cause of the user's crash/slowdown.
9. Doc drift: `docs/next-phase-unified-chat.md` says "No `ctx.tool.transform`" and omits the shipped
   `websearch.transform`.

---

## 5. The problem, stated precisely

The user wants no two modules to call the same model at the same time, and wants one host with shared
memory, UI, and tools. Translated:

1. **One model gate.** All model calls must serialise (or bound concurrency) at one place. Today they
   do not, even though they already share one URL.
2. **One agent runtime.** Only OpenCode runs a tool loop.
3. **One REA process.** Never two.
4. **One tool catalog + checklist.** code and REA governed together.
5. **One memory + UI.** Already AIO's; keep it that way.

Only (1) is a new mechanism; (2)–(5) are about removing seams.

---

## 6. Options

### Option A — Static `mcp.rea` in `opencode.json`; OpenCode owns REA

Write a **flat** `mcp.rea` entry (`type:"local"`, `command` = AIO-resolved REA command,
`environment` = AIO's REA env). 2.4.1 normalizes flat → `mcp.servers` (`normalize.ts:269-325`), so it
works on 2.2.5 **and** 2.4.1 with no branching. OpenCode spawns REA and installs its tools natively
(`rea_<tool>`) with progress/resources/prompts.

- **Pros:** least new code; native MCP features; version-proof config.
- **Cons:** OpenCode owns a REA process → conflicts with the AIO REA panel (would be a second
  process, or the panel must be retired/proxied); re-adds an `mcp` block (breaks a pinned test, a
  conscious contract change); depends on OpenCode's stock MCP client interoperating with REA's forked
  SDK (unverified).

### Option D — Plugin tool proxy; AIO owns REA (RECOMMENDED)

Keep `mcp` removed. Extend the AIO plugin to register REA's tools via `ctx.tool.transform` and
execute them through AIO's single REA process:

```
tools = GET /api/v1/re/tools
ctx.tool.transform(editor => {
  editor.namespace({ name: "rea", description: "Reverse engineering (REA)" })
  for (t of tools) editor.add({
    name: t.name,                       // → effective name "rea_<name>"
    description: t.description,
    input: t.inputSchema,               // raw JSON Schema accepted (runtime.ts:169-201)
    output: t.outputSchema ?? {},
    options: { namespace: "rea", codemode: true, permission: "rea" },
    execute: (input, context) =>
      POST /api/v1/re/call { name: t.name, arguments: input }
        .then(r => ({ output: r.output, content: r.content }))   // honor context.signal
  })
})
```

- **Pros:** exactly one REA process (AIO's) and one model path; no `mcp` config (keeps the 0.4.6
  contract); no OpenCode-version branching; reuses AIO's tested REA client; avoids interop with
  REA's forked SDK; the checklist can gain a `rea` group.
- **Cons:** catalog size (mitigate with `REA_MCP_TOOL_FAMILIES`); progress/cancel must be bridged
  (cancel is easy via `context.signal`; progress optional); depends on `ctx.tool.transform` existing
  on 2.2.5 (verify).

### Option F — Plugin registers the MCP server (`ctx.mcp.transform`)

The plugin calls `ctx.mcp.transform(editor => editor.set("rea", {type:"local", command, environment}))`.
OpenCode spawns REA at runtime with **native** MCP features and **no config key**.

- **Pros:** native MCP features; no config change; version-proof.
- **Cons:** OpenCode owns the REA process (same two-process caveat as A); depends on `mcp.transform`
  on 2.2.5 (verify).

### Option G — One shared REA HTTP MCP server

Run REA once via `mcp-http` (`/mcp`); OpenCode connects as a **remote** MCP server (`RemoteConfig`,
`url`), and the AIO panel connects as an HTTP MCP client. Literally one MCP server process, two
consumers.

- **Pros:** exactly one REA process serving everyone; native MCP features for OpenCode.
- **Cons:** most work on the AIO side (new HTTP MCP client; REA's host/origin checks and concurrency
  bound 8; session model); PROTOCOL interop with REA's forked SDK still applies to OpenCode.

### Option E (rejected) — Put REA tools into the direct-model chat path

Gives chat its own tool loop and reintroduces two model tool paths; contrary to the goal.

---

## 7. Recommendation

**Adopt Option D, plus a single model gate, plus single-process/memory/UI housekeeping.**

Ordered by impact:

1. **Add a model admission gate in AIO's gateway.** ✅ **Implemented.** `aiolocal/modelgate.py` holds
   one process-wide `threading.Lock`; the gateway acquires it for `start_stream` (released by the
   response's streaming background task) and `complete`, and the background direct callers
   (`documents.py`, `tasks.py`, `memory/filing.py`, `knowledge.py`, `memory/treebuild.py`) take the
   same lock. Async waiters poll with a non-blocking acquire so the event loop never blocks and
   cancellation cannot leak the lock. `settings.model_queue_timeout_seconds` (default 300; `0` =
   fail fast) bounds the wait and the gateway answers `503 model_busy` when it expires. Tests:
   `tests/test_model_gate.py`.
2. **Keep OpenCode as the one tool-using agent** and surface REA's tools into it with the **Option D
   plugin proxy** so there is one agent catalog and one checklist. This preserves the 0.4.6 "no `mcp` key"
   contract and avoids both config branching and forked-SDK interop.
3. **One REA process**, owned by AIO (`reverse.py`). The plugin never spawns REA.
4. **One memory**: keep the gateway's memory/doc/KB injection (already mode-aware) and record REA
   tool activity into AIO memory so REA work is visible to chat.
5. **One UI**: AIO stays the surface; the Code view keeps OpenCode, the REA panel keeps its console,
   and the checklist gains a `rea` group.

**When to choose differently:** if `ctx.tool.transform` proves unavailable on the installed 2.2.5
binary *and* shipping a newer OpenCode is undesirable, fall back to **Option A** (flat `mcp.rea`,
version-proof) and retire/proxy the AIO REA panel's independent execution so only OpenCode's one REA
process remains. Choose **Option G** only if the AIO REA console must stay independent *and* you want
a single REA process without OpenCode owning it.

**Explicit consequence:** Option D shares REA tools with OpenCode through AIO, superseding the 0.4.6
"fully separate" *spirit* while preserving its *letter* (no `mcp` key, OpenCode still owns no REA
process). REA, the document extractor, `document_vision_mode`, and VGSP must remain intact.

---

## 8. Migration plan (phased; no code yet)

**Phase 0 — verify (no product code).**

- Confirm the installed 2.2.5 exposes `ctx.tool.transform` + `editor.add/namespace` (throwaway plugin
  + `opencode run`).
- Confirm REA's `inputSchema`/`outputSchema` (as returned by `tools/list`) pass OpenCode validation
  (`runtime.ts`), including `$ref`/`$defs`.
- Measure catalog cost of exposing REA tools; pick a `REA_MCP_TOOL_FAMILIES` subset.

**Phase 1 — model gate (independent, ship first).**

- Add a semaphore/queue around upstream calls in `gateway.py` (and `llm.py` if needed); make the
  bound configurable in `config.py`; add a `429/503` path with a clear message.
- Test: concurrent chat + code requests serialise; no drops; throughput regression acceptable.

**Phase 2 — bridge.**

- Add an AIO endpoint returning the REA tool catalog shaped for the plugin (reuse
  `ReverseEngineering.tools()`).
- Ensure `/api/v1/re/call` returns `{ output, content, isError }` suitable for `Tool.Result`.

**Phase 3 — plugin.**

- Extend `AIO_PLUGIN_SOURCE` to register REA tools under namespace `rea`, `execute` → `/api/v1/re/call`,
  honoring `context.signal`; keep fail-open semantics; keep `websearch.transform` intact.

**Phase 4 — checklist.**

- Add a `rea` group (soft-off default for destructive families), map REA tool names, extend
  `rules()`/`snapshot`; update the UI group list.

**Phase 5 — memory.**

- Record REA tool calls/results into the AIO conversation memory so chat sees REA work.

**Phase 6 — docs/tests.**

- Update `docs/next-phase-unified-chat.md` (§5 claims) and README/CHANGELOG. Add tests mirroring
  `test_code_embed.py` for REA registration and `test_tools.py` for the new group.

**Risks & mitigations**

- *Catalog bloat* → curated family subset; a plugin-registered catalog is static per transform, so
  prefer a curated subset over `hot-cold`.
- *Schema rejection* → validate at the bridge; drop/repair problem tools.
- *Long-running tools / cancellation* → map `context.signal` to aborting the HTTP request; REA already
  supports cancellation.
- *Progress* → optional; start without it.
- *Forked-SDK interop* → avoided by Option D.

---

## 9. Where each side is authoritative (quick map)

| Question | Source of truth |
|---|---|
| OpenCode tool registry / plugin API | `packages/core/src/tool.ts`, `tool/runtime.ts`, `plugin/src/{promise,effect}/tool.ts` |
| OpenCode MCP config shape (+ normalize) | `packages/schema/src/{mcp,config/mcp}.ts`, `core/src/config/normalize.ts:269-325` |
| OpenCode plugin MCP editor | `packages/plugin/src/effect/mcp.ts`, `core/src/plugin/host.ts:433-445` |
| OpenCode plugin config | `packages/schema/src/config.ts:110`, `config/plugin.ts` |
| OpenCode session loop | `core/src/session/runner/{llm,step}.ts`, `session/model-request.ts` |
| REA catalog/contracts | `src/contracts/toolContracts.ts`, `toolContractTypes.ts`, `toolFamilies.ts` |
| REA server lifecycle | `src/main.ts`, `src/server/createServer.ts`, `EvidenceMcpServerCore.ts` |
| REA transports/security | `src/server/http/serveStreamableHttp.ts` |
| REA families knob | `src/config/mcpToolFamilies.ts` (`REA_MCP_TOOL_FAMILIES`) |
| AIO OpenCode lifecycle | `aiolocal/code.py` |
| AIO REA client | `aiolocal/reverse.py` |
| AIO checklist | `aiolocal/tools.py` |
| AIO routes | `aiolocal/control.py` |
| AIO model gateway (gate target) | `aiolocal/gateway.py`, `aiolocal/llm.py` |

---

## 10. Open questions / unverified (confirm before implementing)

1. **Does installed OpenCode 2.2.5 expose `ctx.tool.transform` (and `ctx.mcp.transform`)?**
   Strongly implied (2.4.1 has both; our plugin already uses `websearch.transform` on 2.2.5) but
   **not proven**. This decides D vs A.
2. **REA's MCP SDK is non-standard** (`@modelcontextprotocol/{server,client}` 2.3.1/2.4.0, non-public
   symbols). Whether OpenCode's stock MCP client can initialise/tool-call it is **unverified**. D
   sidesteps this; A/F/G depend on it.
3. **Catalog counts are verified for installed 7.0.0 only** (274/6/217); the 6.10.1 compiled catalog
   may differ.
4. **Per-tool admission/effects** beyond sampled examples are unverified (not all 53 groups read).
5. **REA `dist/mcp/main.js` ← `src/main.ts`** mapping is inferred from naming, not byte-verified.
6. **REA has no internal LLM provider** — high confidence, not exhaustively proven.
7. **OpenCode 2.4.1 line numbers** come from the deep-dive; a few were marked approximate (e.g. the
   `_meta` sessionID line in `mcp/client.ts`).
8. **Gateway gate parameters** (concurrency bound, queue depth, probe bypass) need product input.

---

## 11. Recorded deep-dive source maps

- **OpenCode internals** (subagent `ses_dcbcd0db3ffezdlwLDeK415ZNX`): package/process map, session
  loop (`session/runner/{llm,step}.ts`, `model-request.ts`), tool system, MCP lifecycle + HTTP routes,
  plugin hooks/domains + config, agents/subagents, permissions, code mode, provider layer, HTTP/SDK,
  tool-output limits. Integrated into §2.
- **REA internals** (subagent `ses_dcbcd0dacffev28CpnV5ytqXww`): entrypoints, server classes,
  catalog/families, execution pipeline, in-process seam, state, "no LLM", evidence, security,
  protocol, packaging. Integrated into §3.
- **AIO integration** (subagent `ses_dcbcd0da3ffeBZeeKON845vNn7`): CodeWorkspace/plugin/reverse/tools/
  control/gateway/web map, invariants, friction. Integrated into §4.

---

## 12. Immediate next action

Do **Phase 0** verification (§8), then **Phase 1** (the model gate) — it is independent, low-risk,
and directly fixes the reported crash/slowdown. No other code changes until Phase 0 results are in.
