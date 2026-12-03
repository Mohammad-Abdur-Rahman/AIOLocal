from __future__ import annotations

from pathlib import Path

from aiolocal import tools
from aiolocal.db import Database


def make_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "memory.db")


def test_defaults_are_on_except_search(tmp_path: Path):
    db = make_db(tmp_path)
    assert tools.state_for(db, "conv-1", "websearch") == tools.SOFT_OFF
    assert tools.state_for(db, "conv-1", "read") == tools.ON
    assert tools.state_for(db, "conv-1", "document_read") == tools.ON
    assert tools.state_for(db, "conv-1", "something_unknown") == tools.ON


def test_patterns_map_tool_names_to_groups():
    # Names verified against OpenCode 2.4.1's tool plugins.
    for name in ("read", "grep", "glob", "edit", "patch", "write", "shell", "subagent", "skill", "todowrite"):
        assert tools.group_for(name) == "code", name
    assert tools.group_for("opencode_session_search") == "code"
    assert tools.group_for("websearch") == "search"
    assert tools.group_for("docs_search") == "search"
    # REA rides inside OpenCode as MCP tools named rea_<tool>.
    assert tools.group_for("rea_decompile") == "rea"
    assert tools.group_for("rea_binary_overview") == "rea"
    assert tools.group_for("document_read") == "documents"
    # Image generation is not in the checklist: OpenCode's model cannot produce
    # images, so the group would only promise something the surface cannot do.
    assert tools.group_for("generate_image") == ""
    assert tools.group_for("generate_video") == ""
    assert tools.group_for("no_such_tool") == ""


def test_state_is_per_conversation_and_resets_to_default(tmp_path: Path):
    db = make_db(tmp_path)
    tools.set_state(db, "conv-1", "search", "on")
    assert tools.state_for(db, "conv-1", "websearch") == tools.ON
    # Another conversation keeps the default.
    assert tools.state_for(db, "conv-2", "websearch") == tools.SOFT_OFF
    # Storing the default removes the row, so a future default change applies.
    tools.set_state(db, "conv-1", "search", tools.SOFT_OFF)
    assert tools.rows(db, "conv-1") == {}


def test_snapshot_lists_groups_and_patterns_only(tmp_path: Path):
    db = make_db(tmp_path)
    data = tools.snapshot(db, "conv-1")
    names = [group["name"] for group in data["groups"]]
    assert names == list(tools.GROUP_NAMES)
    search = next(group for group in data["groups"] if group["name"] == "search")
    assert search["state"] == tools.SOFT_OFF
    assert "websearch" in search["patterns"]
    assert "tools" not in data
    for group in data["groups"]:
        assert "tools" not in group


def test_set_state_rejects_unknown_group_and_state(tmp_path: Path):
    db = make_db(tmp_path)
    for group, state in (("nope", "on"), ("search", "sometimes")):
        try:
            tools.set_state(db, "conv-1", group, state)
        except tools.ToolsError:
            pass
        else:
            raise AssertionError(f"{group}/{state} should have been rejected")


def test_refusal_names_the_group(tmp_path: Path):
    assert "Web search is turned off" in tools.refusal("websearch")
    assert "Reverse engineering (REA) is turned off" in tools.refusal("rea_decompile")
    assert "This tool is turned off" in tools.refusal("unknown_tool")


def test_only_hard_off_becomes_a_catalog_deny_rule(tmp_path: Path):
    db = make_db(tmp_path)
    # An on or soft-off checklist produces no permission rule: the tool must
    # stay visible so the plugin can answer a call with a sentence.
    assert tools.rules(db, "conv-1") == []
    tools.set_state(db, "conv-1", "search", tools.SOFT_OFF)
    assert tools.rules(db, "conv-1") == []

    tools.set_state(db, "conv-1", "search", tools.HARD_OFF)
    rules = tools.rules(db, "conv-1")
    assert {"action": "websearch", "resource": "*", "effect": "deny"} in rules
    # Every pattern of the group is covered, including globs.
    assert {"action": "*_search", "resource": "*", "effect": "deny"} in rules

    # Clearing back to on removes every rule.
    tools.set_state(db, "conv-1", "search", tools.ON)
    assert tools.rules(db, "conv-1") == []


def test_tools_api_round_trip(client, env):
    headers = {"X-AIO-Token": env["token"]}
    base = "/api/v1/tools/state"

    payload = client.get(base, headers=headers).json()["data"]
    assert payload["conversation"] == ""
    assert any(group["name"] == "search" and group["state"] == "soft_off" for group in payload["groups"])

    # A tool lookup resolves through the group patterns.
    lookup = client.get(f"{base}?conversation=conv-api&tool=websearch", headers=headers).json()["data"]
    assert lookup["state"] == "soft_off"
    assert "Web search is turned off" in lookup["refusal"]

    changed = client.post(
        base,
        headers=headers,
        json={"conversation": "conv-api", "group": "search", "state": "on"},
    ).json()["data"]
    search = next(group for group in changed["groups"] if group["name"] == "search")
    assert search["state"] == "on"

    lookup = client.get(f"{base}?conversation=conv-api&tool=websearch", headers=headers).json()["data"]
    assert lookup["state"] == "on"
    assert lookup["refusal"] == ""

    bad = client.post(
        base,
        headers=headers,
        json={"conversation": "conv-api", "group": "search", "state": "maybe"},
    )
    assert bad.status_code == 400
