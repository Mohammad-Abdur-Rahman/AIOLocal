"""REA integration over MCP stdio.

REA is an external agent server (`npx -y rea-agents mcp`). This module speaks the MCP
stdio transport directly: newline-delimited JSON-RPC 2.0, one request at a time.

Safety choices:

* the process is only started when the user presses Start;
* tools are listed, never auto-invoked; every call is an explicit action with JSON
  arguments;
* output and stderr are capped, and the command is never passed through a shell.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from .code import check_rea_node
from .errors import safe_failure

PROTOCOL_VERSION = "2025-06-18"
MAX_ARGS_BYTES = 24 * 1024
MAX_RESULT_BYTES = 256 * 1024
TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,80}$")


class MCPError(Exception):
    pass


class MCPClient:
    """Minimal MCP stdio client with one blocking request at a time."""

    def __init__(self, command: list[str], env: dict | None = None) -> None:
        self.command = command
        self.env = env or {}
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._stderr: threading.Thread | None = None
        self._lock = threading.RLock()
        self._pending: dict[int, dict] = {}
        self._next_id = 1
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._closed = threading.Event()
        self.server_info: dict = {}

    # ------------------------------------------------------------------ process
    def start(self, timeout: float = 180.0) -> dict:
        if self.running():
            return {"ok": True, "already_running": True}
        env = dict(os.environ)
        env.update(self.env)
        env.setdefault("NO_COLOR", "1")
        env.setdefault("CI", "1")
        try:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
        except OSError as exc:
            raise MCPError(f"could not start REA ({type(exc).__name__}: {exc})") from exc

        self._closed.clear()
        self._reader = threading.Thread(target=self._read_stdout, name="rea-stdout", daemon=True)
        self._reader.start()
        self._stderr = threading.Thread(target=self._read_stderr, name="rea-stderr", daemon=True)
        self._stderr.start()

        result = self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "aiolocal", "version": "0.2.0"},
            },
            timeout=timeout,
        )
        if isinstance(result, dict):
            self.server_info = {
                "serverInfo": result.get("serverInfo") or {},
                "protocolVersion": result.get("protocolVersion") or "",
                "capabilities": result.get("capabilities") or {},
            }
        self._notify("notifications/initialized", {})
        return {"ok": True, "server": self.server_info}

    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def stop(self) -> dict:
        proc = self._proc
        self._proc = None
        self._closed.set()
        if not proc or proc.poll() is not None:
            return {"ok": True, "already_stopped": True}
        try:
            proc.terminate()
            proc.wait(timeout=6)
        except (subprocess.TimeoutExpired, OSError):
            if os.name == "nt":
                try:
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                        timeout=10,
                        creationflags=0x08000000,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
            else:
                try:
                    proc.kill()
                except OSError:
                    pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except OSError:
                pass
        return {"ok": True, "stopped": True}

    # ------------------------------------------------------------------ transport
    def _write(self, payload: dict) -> None:
        proc = self._proc
        if not proc or proc.poll() is not None or not proc.stdin:
            raise MCPError("REA is not running")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise MCPError("REA closed the connection") from exc

    def _notify(self, method: str, params: dict) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict, timeout: float = 180.0) -> object:
        result, error = self._request_raw(method, params, timeout)
        if error:
            raise MCPError(error)
        return result

    def _request_raw(
        self, method: str, params: dict, timeout: float = 180.0
    ) -> tuple[object, str]:
        """Return ``(result, error_message)``; transport failures still raise.

        A JSON-RPC error is returned as data so a caller that shows the server's
        message to the model does not have to stringify a caught exception
        (CodeQL ``py/stack-trace-exposure``). The message comes from the server's
        JSON response, not from a Python traceback.
        """
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
            event = threading.Event()
            slot: dict = {"event": event}
            self._pending[request_id] = slot
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            if not event.wait(timeout):
                tail = " | ".join(self._stderr_tail[-4:])[:600]
                detail = f"; stderr: {tail}" if tail else ""
                raise MCPError(
                    f"REA did not answer {method} within {int(timeout)}s{detail}"
                )
            if "error" in slot:
                return None, str(slot["error"])
            return slot.get("result"), ""
        finally:
            self._pending.pop(request_id, None)

    def _read_stdout(self) -> None:
        proc = self._proc
        if not proc or not proc.stdout:
            return
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(message, dict):
                continue
            if "id" in message and message["id"] in self._pending:
                slot = self._pending[message["id"]]
                if "error" in message:
                    err = message["error"]
                    if isinstance(err, dict):
                        slot["error"] = str(err.get("message") or err)[:800]
                    else:
                        slot["error"] = str(err)[:800]
                else:
                    slot["result"] = message.get("result")
                slot["event"].set()
        self._closed.set()
        # Unblock any waiting request so the UI gets a clear failure.
        for slot in list(self._pending.values()):
            slot.setdefault("error", "REA exited")
            slot["event"].set()

    def _read_stderr(self) -> None:
        proc = self._proc
        if not proc or not proc.stderr:
            return
        for line in proc.stderr:
            text = line.strip()
            if text:
                self._stderr_tail.append(text[:500])

    def stderr_tail(self) -> list[str]:
        return list(self._stderr_tail)

    # ------------------------------------------------------------------ tools
    def list_tools(self) -> list[dict]:
        result = self._request("tools/list", {}, timeout=45)
        tools = result.get("tools") if isinstance(result, dict) else []
        out = []
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            name = str(tool.get("name") or "")
            if not TOOL_NAME_RE.fullmatch(name):
                continue
            out.append(
                {
                    "name": name,
                    "description": str(tool.get("description") or "")[:1500],
                    "inputSchema": tool.get("inputSchema") or {},
                }
            )
        return out

    def call_tool(self, name: str, arguments: dict, timeout: float = 180.0) -> dict:
        result, error = self.call_tool_safe(name, arguments, timeout)
        if error:
            raise MCPError(error)
        return result or {}

    def call_tool_safe(
        self, name: str, arguments: dict, timeout: float = 180.0
    ) -> tuple[dict | None, str]:
        """Run a tool, returning a tool error as data instead of raising."""
        if not TOOL_NAME_RE.fullmatch(name or ""):
            return None, "invalid tool name"
        if not isinstance(arguments, dict):
            return None, "arguments must be a JSON object"
        encoded = json.dumps(arguments, ensure_ascii=False)
        if len(encoded.encode("utf-8")) > MAX_ARGS_BYTES:
            return None, "arguments are too large"
        result, error = self._request_raw(
            "tools/call", {"name": name, "arguments": arguments}, timeout=timeout
        )
        if error:
            return None, error
        text_parts: list[str] = []
        truncated = False
        if isinstance(result, dict):
            content = result.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        text_parts.append(str(part.get("text") or ""))
                    elif part.get("type") == "resource":
                        text_parts.append(str(part.get("resource") or ""))
            if result.get("isError"):
                text_parts.insert(0, "The REA tool reported an error.")
        text = "\n".join(text_parts)
        if len(text.encode("utf-8")) > MAX_RESULT_BYTES:
            text = text[: MAX_RESULT_BYTES // 4]
            truncated = True
        return {
            "ok": not (isinstance(result, dict) and result.get("isError")),
            "text": text,
            "truncated": truncated,
            "raw": result if not truncated else None,
        }, ""


def portable_node(tools_dir) -> Path | None:
    """Return the app's own node.exe, never a system install."""
    if tools_dir is None:
        return None
    node_root = Path(tools_dir) / "node"
    candidates = [node_root / "node.exe"]
    try:
        candidates += sorted(node_root.glob("node-*/node.exe"))
    except OSError:
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _package_meta(directory: Path) -> dict:
    try:
        import json as _json

        data = _json.loads((directory / "package.json").read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _rea_package_candidates(tools_dir) -> list[Path]:
    """Every place an already-installed ``rea-agents`` package may live.

    The npx cache is the common one: the first launch installs REA there, and
    running its entry script directly avoids both the slow ``npx`` shim and the
    shim's habit of picking an unsupported system Node.
    """
    roots: list[Path] = []
    if tools_dir:
        base = Path(tools_dir)
        roots += [
            base / "rea" / "node_modules" / "rea-agents",
            base / "node_modules" / "rea-agents",
            base / "rea",
        ]
    roots.append(Path.cwd() / "node_modules" / "rea-agents")
    for env_name in ("LOCALAPPDATA", "APPDATA"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value) / "npm-cache" / "_npx")
    roots.append(Path.home() / ".npm" / "_npx")

    found: list[Path] = []
    for root in roots:
        try:
            if root.name == "rea-agents":
                if (root / "package.json").is_file():
                    found.append(root)
            elif root.name == "_npx":
                if root.is_dir():
                    found.extend(sorted(root.glob("*/node_modules/rea-agents")))
            elif root.is_dir():
                found.extend(sorted(root.glob("node_modules/rea-agents")))
        except OSError:
            continue

    unique: list[Path] = []
    seen: set[str] = set()
    for package in found:
        try:
            key = str(package.resolve())
        except OSError:
            key = str(package)
        if key not in seen:
            seen.add(key)
            unique.append(package)
    return unique


def resolve_rea_package(tools_dir, version: str = "") -> Path | None:
    """Find a usable installed REA package, optionally a specific version."""
    wanted = str(version or "").strip().lstrip("v")
    best_key: tuple[int, ...] | None = None
    best: Path | None = None
    for package in _rea_package_candidates(tools_dir):
        meta = _package_meta(package)
        if str(meta.get("name") or "") != "rea-agents":
            continue
        if not (package / "scripts" / "rea.mjs").is_file():
            continue
        got = str(meta.get("version") or "")
        if wanted and wanted not in ("latest", "*") and got != wanted:
            continue
        key = tuple(int(part) for part in re.findall(r"\d+", got)) or (0,)
        if best is None or key > (best_key or (0,)):
            best, best_key = package, key
    return best


def _rea_direct_command(settings, tools_dir) -> list[str] | None:
    """Launch the installed REA entry script with the app's own Node."""
    package = resolve_rea_package(tools_dir, getattr(settings, "rea_version", ""))
    node = portable_node(tools_dir)
    if package is None or node is None:
        return None
    return [str(node), str(package / "scripts" / "rea.mjs"), "mcp"]


def npx_prefix(tools_dir) -> list[str]:
    """Build a command that runs npx without touching a system Node.

    The portable Node archive includes ``npx-cli.js``; running it through the
    portable ``node.exe`` avoids the usual Windows ``.cmd``/shell quoting trap.
    A system npx is only a last-resort fallback.
    """
    node = portable_node(tools_dir)
    if node:
        for cli in (
            node.parent / "node_modules" / "npm" / "bin" / "npx-cli.js",
            node.parent / "node_modules" / "npm" / "bin" / "npm-cli.js",
        ):
            if cli.is_file():
                return [str(node), str(cli)]
    npx = shutil.which("npx") or shutil.which("npx.cmd")
    if not npx and node:
        for name in ("npx.cmd", "npx.bat", "npx"):
            candidate = node.parent / name
            if candidate.is_file():
                npx = str(candidate)
                break
    if not npx:
        raise MCPError(
            "Node.js/npx was not found. Open Setup and install the portable Node.js "
            "(REA needs 22.23.4+, 24.22.1+ or 26.12.1+)."
        )
    if os.name == "nt" and npx.lower().endswith((".cmd", ".bat")):
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        return [comspec, "/d", "/s", "/c", npx]
    return [npx]


def rea_command(settings, tools_dir) -> tuple[list[str], str]:
    """The command that starts REA's MCP server, and a printable version.

    An installed package is launched directly with the portable Node. That is
    faster than ``npx`` on every start and, more importantly, it never lets the
    npm shim pick a system Node that REA rejects. ``npx`` remains the fallback
    for a first run that has not been installed yet.
    """
    custom = (settings.rea_command or "").strip()
    if custom:
        parts = shlex.split(custom, posix=os.name != "nt")
        return [p.strip('"') for p in parts], custom
    direct = _rea_direct_command(settings, tools_dir)
    if direct:
        return direct, "rea-agents (installed package, bundled Node)"
    target = "rea-agents"
    if settings.rea_version.strip():
        version = settings.rea_version.strip()
        if not re.fullmatch(r"[0-9][0-9A-Za-z.\-+]{0,30}", version):
            raise MCPError("the REA version looks invalid")
        target = f"rea-agents@{version}"
    prefix = npx_prefix(tools_dir)
    return [*prefix, "-y", "--prefer-offline", target, "mcp"], f"npx -y {target} mcp"


def rea_environment(
    settings, families: list[str] | None = None, tools_dir=None
) -> dict[str, str]:
    """Environment REA needs: where Ghidra lives, and which tool families to load.

    ``tools_dir`` is optional for callers that only want the Ghidra/family
    variables, but passing it also puts the app's Node first on PATH so any
    helper process REA spawns uses the supported runtime.
    """
    env: dict[str, str] = {}
    ghidra = (settings.ghidra_path or "").strip().strip('"')
    if ghidra:
        env["GHIDRA_INSTALL_DIR"] = ghidra
        env["GHIDRA_HOME"] = ghidra
    chosen = [str(name).strip() for name in (families or []) if str(name).strip()]
    if not chosen:
        chosen = [
            str(name).strip()
            for name in (getattr(settings, "rea_tool_families", "") or "").split(",")
            if str(name).strip()
        ]
    if chosen:
        env["REA_MCP_TOOL_FAMILIES"] = ",".join(chosen)
    node = portable_node(tools_dir) if tools_dir is not None else None
    if node is not None:
        current = os.environ.get("PATH") or ""
        env["PATH"] = str(node.parent) + (os.pathsep + current if current else "")
    return env


class ReverseEngineering:
    """Lifecycle + policy wrapper around :class:`MCPClient`."""

    def __init__(self, settings_store, paths=None) -> None:
        self.settings_store = settings_store
        self.paths = paths
        self.client: MCPClient | None = None
        self._lock = threading.RLock()
        self._last_error = ""
        self._tools: list[dict] = []

    def _portable_node(self) -> Path | None:
        """Return the app's own node.exe, never a system install."""
        return portable_node(getattr(self.paths, "tools_dir", None))

    def _node_executable(self) -> str | None:
        portable = self._portable_node()
        if portable:
            return str(portable)
        return shutil.which("node") or shutil.which("node.exe")

    def _npx_prefix(self) -> list[str]:
        return npx_prefix(getattr(self.paths, "tools_dir", None))

    def _command(self) -> tuple[list[str], str]:
        return rea_command(self.settings_store.load(), getattr(self.paths, "tools_dir", None))

    def _env(self) -> dict:
        return rea_environment(
            self.settings_store.load(), None, getattr(self.paths, "tools_dir", None)
        )

    def status(self) -> dict:
        settings = self.settings_store.load()
        node_version = None
        node = self._node_executable()
        if node:
            try:
                proc = subprocess.run(
                    [node, "--version"],
                    capture_output=True,
                    timeout=8,
                    creationflags=0x08000000 if os.name == "nt" else 0,
                )
                node_version = (proc.stdout or proc.stderr).decode("ascii", "replace").strip() or None
            except (OSError, subprocess.SubprocessError):
                node_version = None
        node_ok, node_message = check_rea_node(node_version)
        try:
            command, display = self._command()
            command_error = ""
        except MCPError as exc:
            command, display = [], ""
            # Log the detail; the status response carries a curated line.
            command_error = safe_failure(
                exc,
                "resolving the REA command",
                "REA is not installed or its command could not be resolved.",
            )
        client = self.client
        return {
            "node_version": node_version or "",
            "node_ok": node_ok,
            "node_message": node_message,
            "node_path": node or "",
            "node_portable": self._portable_node() is not None,
            "command": display,
            "command_error": command_error,
            "running": bool(client and client.running()),
            "server": (client.server_info if client else {}),
            "tools_cached": len(self._tools),
            "last_error": self._last_error,
            "stderr": client.stderr_tail() if client else [],
            "ghidra_path": settings.ghidra_path,
            "rea_version": settings.rea_version,
        }

    def start(self) -> dict:
        with self._lock:
            if self.client and self.client.running():
                return {"ok": True, "already_running": True}
            command, display = self._command()
            client = MCPClient(command, env=self._env())
            try:
                result = client.start(timeout=240.0)
            except Exception as exc:
                client.stop()
                # Log the detail; the status response carries a curated line.
                self._last_error = safe_failure(
                    exc, "starting REA", "REA did not start. Check the app log."
                )
                raise
            self.client = client
            self._last_error = ""
            try:
                self._tools = client.list_tools()
            except Exception:
                self._tools = []
            return {"ok": True, "command": display, "server": result.get("server") or {}, "tools": len(self._tools)}

    def stop(self) -> dict:
        with self._lock:
            if not self.client:
                return {"ok": True, "already_stopped": True}
            result = self.client.stop()
            self.client = None
            self._tools = []
            return result

    def tools(self, refresh: bool = False) -> list[dict]:
        client = self.client
        if not client or not client.running():
            raise MCPError("REA is not running")
        if refresh or not self._tools:
            self._tools = client.list_tools()
        return self._tools

    def call(self, name: str, arguments: dict) -> dict:
        client = self.client
        if not client or not client.running():
            raise MCPError("REA is not running")
        arguments = normalise_tool_arguments(name, arguments)
        return client.call_tool(name, arguments)

    def call_safe(self, name: str, arguments: dict) -> tuple[dict | None, str]:
        """Like :meth:`call`, but a tool error is returned as data."""
        client = self.client
        if not client or not client.running():
            return None, "REA is not running"
        arguments = normalise_tool_arguments(name, arguments)
        return client.call_tool_safe(name, arguments)


def normalise_tool_arguments(name: str, arguments: dict) -> dict:
    """Fix a common REA mistake before it reaches the tool.

    ``inspect_desktop_application`` wants the application *folder* (the artifact
    root), but the UI example and most users naturally pass the .exe. REA rejects
    that with ``Artifact root must be a directory``. Converting a file path to its
    parent is unambiguous for this tool and leaves every other tool untouched.
    """
    if name != "inspect_desktop_application" or not isinstance(arguments, dict):
        return arguments
    for key in ("path", "artifact_root", "app_path", "target"):
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            continue
        candidate = Path(value.strip().strip('"')).expanduser()
        if candidate.is_file():
            fixed = dict(arguments)
            fixed[key] = str(candidate.parent)
            return fixed
    return arguments
