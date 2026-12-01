from __future__ import annotations

from pathlib import Path

from aiolocal.config import Paths, Settings, SettingsStore
from aiolocal.reverse import MCPError, ReverseEngineering, mcp_server_spec, rea_environment


def _stub(path: Path, text: str = "stub") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_rea_uses_portable_node_and_npx_cli(tmp_path: Path):
    paths = Paths.create(tmp_path / "data")
    store = SettingsStore(paths)
    store.save(Settings(rea_version="1.2.3"))
    node = _stub(paths.tools_dir / "node" / "node-v24.22.2-win-x64" / "node.exe")
    cli = _stub(
        paths.tools_dir
        / "node"
        / "node-v24.22.2-win-x64"
        / "node_modules"
        / "npm"
        / "bin"
        / "npx-cli.js"
    )
    reverse = ReverseEngineering(store, paths)
    command, display = reverse._command()
    assert command == [
        str(node), str(cli), "-y", "--prefer-offline", "rea-agents@1.2.3", "mcp"
    ]
    assert display == "npx -y rea-agents@1.2.3 mcp"
    assert reverse._portable_node() == node


def test_installed_rea_package_runs_directly_with_portable_node(tmp_path: Path):
    paths = Paths.create(tmp_path / "data")
    store = SettingsStore(paths)
    store.save(Settings())
    node = _stub(paths.tools_dir / "node" / "node-v24.22.2-win-x64" / "node.exe")
    package = paths.tools_dir / "rea" / "node_modules" / "rea-agents"
    _stub(
        package / "package.json",
        '{"name": "rea-agents", "version": "7.0.0"}',
    )
    script = _stub(package / "scripts" / "rea.mjs")

    command, display = ReverseEngineering(store, paths)._command()

    assert command == [str(node), str(script), "mcp"]
    assert "installed" in display


def test_rea_package_is_found_in_the_npx_cache(tmp_path: Path, monkeypatch):
    from aiolocal.reverse import resolve_rea_package

    local = tmp_path / "local"
    package = local / "npm-cache" / "_npx" / "abc123" / "node_modules" / "rea-agents"
    _stub(package / "package.json", '{"name": "rea-agents", "version": "9.9.9"}')
    _stub(package / "scripts" / "rea.mjs")
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("APPDATA", str(tmp_path / "roaming"))

    assert resolve_rea_package(None) == package
    assert resolve_rea_package(None, "9.9.9") == package
    assert resolve_rea_package(None, "1.0.0") is None


def test_rea_environment_puts_portable_node_first(tmp_path: Path):
    paths = Paths.create(tmp_path / "data")
    node = _stub(paths.tools_dir / "node" / "node-v24.22.2-win-x64" / "node.exe")
    env = rea_environment(Settings(), None, paths.tools_dir)
    assert env["PATH"].split(";")[0].endswith("node-v24.22.2-win-x64")
    assert str(node.parent) in env["PATH"]


def test_rea_status_marks_portable_node(tmp_path: Path):
    paths = Paths.create(tmp_path / "data")
    store = SettingsStore(paths)
    store.save(Settings())
    _stub(paths.tools_dir / "node" / "node-v24.22.2-win-x64" / "node.exe")
    reverse = ReverseEngineering(store, paths)
    status = reverse.status()
    assert status["node_portable"] is True
    assert status["node_path"].endswith("node.exe")


def test_rea_prefers_app_node_over_path_node(tmp_path: Path, monkeypatch):
    paths = Paths.create(tmp_path / "data")
    store = SettingsStore(paths)
    store.save(Settings())
    portable = _stub(paths.tools_dir / "node" / "node-v24.22.2-win-x64" / "node.exe")
    monkeypatch.setattr(
        "aiolocal.reverse.shutil.which",
        lambda name: str(tmp_path / "system-node.exe") if name in ("node", "node.exe") else None,
    )
    reverse = ReverseEngineering(store, paths)
    assert reverse._node_executable() == str(portable)


def test_mcp_server_spec_uses_opencode_local_shape(tmp_path: Path):
    settings = Settings(
        rea_command="npx -y rea-agents@6.10.1 mcp",
        ghidra_path=r"C:\Program Files\Ghidra",
        rea_tool_families="native, enhanced",
    )
    spec = mcp_server_spec(settings, None)
    assert spec is not None
    assert spec["type"] == "local"
    assert spec["command"] == ["npx", "-y", "rea-agents@6.10.1", "mcp"]
    assert "enabled" not in spec
    assert spec["environment"]["GHIDRA_INSTALL_DIR"] == r"C:\Program Files\Ghidra"
    assert spec["environment"]["REA_MCP_TOOL_FAMILIES"] == "native,enhanced"


def test_mcp_server_spec_is_omitted_when_rea_cannot_start(tmp_path: Path, monkeypatch):
    settings = Settings(rea_command="")

    def no_npx(tools_dir):
        raise MCPError("npx missing")

    monkeypatch.setattr("aiolocal.reverse.npx_prefix", no_npx)
    assert mcp_server_spec(settings, None) is None


def test_rea_environment_only_names_families_when_chosen():
    assert rea_environment(Settings()) == {}
