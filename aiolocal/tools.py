"""Which tools a conversation may use, and how a refusal is expressed.

One checklist governs two surfaces: AIO's own gateway catalog and the tools
OpenCode executes for the embedded coding session. A user checks a group on or
off; the model is told the truth in both cases.

Three states, because "off" is not one thing:

``on``
    No rule. The tool is in the catalog and a call runs.

``soft_off``
    The tool stays in the catalog and a call returns one readable sentence.
    This is what "turn search off" means: OpenCode is never told search is
    unavailable, so nothing in its own configuration changes and the model can
    adapt instead of losing the tool mid-session.

``hard_off``
    The group's tools leave the catalog: :func:`rules` turns each pattern into a
    deny rule, and OpenCode's catalog filter reads a deny with resource ``*`` as
    "do not offer this tool", so the model never sees it. The bridge that pushes
    those rules onto the running session lives in :class:`aiolocal.code.CodeWorkspace`.

Only ``soft_off`` keeps a tool visible. ``hard_off`` is for a capability the
model should not even know it has; a call that still arrives (for example one
in flight when the user switched) is refused by the plugin exactly like
``soft_off``.

The state is per conversation, because a checklist is a decision about one
piece of work, not a global preference. Missing rows mean the group default.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass

from .db import Database, now_ms

ON = "on"
SOFT_OFF = "soft_off"
HARD_OFF = "hard_off"
STATES = (ON, SOFT_OFF, HARD_OFF)


@dataclass(frozen=True)
class Group:
    """One checklist row: a capability a user can switch as a unit."""

    name: str
    label: str
    description: str
    # OpenCode wire names or glob patterns (``*`` matches any run of characters).
    patterns: tuple[str, ...] = ()
    # Default state for a conversation with no stored decision.
    default: str = ON

    def match_score(self, tool: str) -> int:
        """How specifically this group claims ``tool``; ``-1`` means no match.

        A bare glob such as ``*_read`` is broad, while ``document_*`` names a
        prefix. Scoring by the literal prefix (and giving exact names a large
        bonus) makes the more specific group win, so ``document_read`` belongs
        to Documents rather than Coding.
        """
        name = (tool or "").strip()
        if not name:
            return -1
        best = -1
        for pattern in self.patterns:
            if not fnmatch.fnmatchcase(name, pattern):
                continue
            if pattern == name:
                score = 10_000
            else:
                score = len(pattern.split("*", 1)[0])
            if score > best:
                best = score
        return best

    def matches(self, tool: str) -> bool:
        return self.match_score(tool) >= 0


# OpenCode's own agent decides whether a file write needs confirmation, so the
# checklist does not need to model "ask". It only models what the user can
# switch off entirely.
GROUPS: tuple[Group, ...] = (
    Group(
        name="code",
        label="Coding tools",
        description="Read, search, edit and run commands in the workspace.",
        patterns=(
            "read",
            "grep",
            "glob",
            "edit",
            "patch",
            "write",
            "shell",
            "subagent",
            "skill",
            "question",
            "todowrite",
            "webfetch",
            "machine",
            "interrupt",
            "automation",
            "artifact_*",
            "list_mcp_resources",
            "read_mcp_resource",
            "list_mcp_events",
            "opencode_*",
        ),
    ),
    Group(
        name="search",
        label="Web search",
        description="Look up current information on the web.",
        patterns=("websearch", "*_search", "search_*"),
        default=SOFT_OFF,
    ),
    Group(
        name="memory",
        label="Memory",
        description="Recall earlier conversations and document history.",
        patterns=("memory_*", "recall", "remember"),
    ),
    Group(
        name="documents",
        label="Documents",
        description="Read the analysed pages of attached documents.",
        patterns=("document_*",),
    ),
    Group(
        name="rea",
        label="Reverse engineering (REA)",
        description=(
            "REA tools inside OpenCode: inspect binaries, decompile, trace and "
            "analyse artifacts. The server starts with OpenCode and exposes a "
            "large catalog; turn this off to hide it from the model."
        ),
        # OpenCode flattens an MCP tool to ``<namespace>_<tool>`` and REA's own
        # tool names already contain underscores, so the wire name is
        # ``rea_<tool>``. The bare ``rea`` pattern also covers the Code Mode
        # namespace form.
        patterns=("rea_*", "rea"),
        default=ON,
    ),
)

GROUP_NAMES = tuple(group.name for group in GROUPS)
DEFAULTS: dict[str, str] = {group.name: group.default for group in GROUPS}


class ToolsError(ValueError):
    """A checklist decision that cannot be stored."""


def normalize_state(state: object) -> str:
    value = str(state or "").strip().lower()
    if value not in STATES:
        raise ToolsError("state must be on, soft_off or hard_off")
    return value


def group_for(tool: str) -> str:
    """Return the group a tool name belongs to, or ``""`` when unknown.

    Unknown tools are left alone: a plugin or MCP server that AIO has never
    heard of must not be switched off by a pattern that happens to match. When
    several groups match, the most specific pattern wins.
    """
    best_name = ""
    best_score = -1
    for group in GROUPS:
        score = group.match_score(tool)
        if score > best_score:
            best_score = score
            best_name = group.name
    return best_name


def rows(db: Database, conversation_id: str) -> dict[str, str]:
    """Stored states for one conversation. Missing groups are not included."""
    if not conversation_id:
        return {}
    with db.read() as c:
        found = c.execute(
            "SELECT group_name, state FROM conversation_tools WHERE conversation_id=?",
            (conversation_id,),
        ).fetchall()
    return {str(r["group_name"]): str(r["state"]) for r in found}


def state_for(db: Database, conversation_id: str, tool: str) -> str:
    """Effective state of one tool name in one conversation."""
    name = group_for(tool)
    if not name:
        return ON
    return rows(db, conversation_id).get(name, DEFAULTS.get(name, ON))


def set_state(db: Database, conversation_id: str, group: str, state: str) -> None:
    """Store one group's decision. ``on`` deletes the row so defaults apply."""
    if not conversation_id:
        raise ToolsError("conversation id is required")
    if group not in GROUP_NAMES:
        raise ToolsError("unknown tool group")
    value = normalize_state(state)
    with db.write() as c:
        if value == DEFAULTS.get(group, ON):
            c.execute(
                "DELETE FROM conversation_tools WHERE conversation_id=? AND group_name=?",
                (conversation_id, group),
            )
            return
        c.execute(
            """INSERT INTO conversation_tools(conversation_id, group_name, state, updated_at)
               VALUES(?,?,?,?)
               ON CONFLICT(conversation_id, group_name) DO UPDATE SET
                   state=excluded.state, updated_at=excluded.updated_at""",
            (conversation_id, group, value, now_ms()),
        )


def rules(db: Database, conversation_id: str) -> list[dict]:
    """OpenCode permission rules for the groups a conversation hard-off'd.

    A ``hard_off`` group becomes one ``deny`` rule per pattern with resource
    ``*``. That is exactly what OpenCode's catalog filter reads as "do not show
    this tool", so the group disappears from the model's tool list. ``soft_off``
    produces no rule on purpose: the tool must stay visible so the plugin can
    answer a call with a readable sentence.

    Patterns may contain ``*`` (``*_search``), which OpenCode's wildcard matcher
    understands, so one rule covers a whole family without enumerating tools.
    """
    stored = rows(db, conversation_id)
    out: list[dict] = []
    for group in GROUPS:
        if stored.get(group.name, group.default) != HARD_OFF:
            continue
        for pattern in group.patterns:
            out.append({"action": pattern, "resource": "*", "effect": "deny"})
    return out


def snapshot(db: Database, conversation_id: str) -> dict:
    """Everything a client needs to draw the checklist."""
    stored = rows(db, conversation_id)
    return {
        "conversation": conversation_id,
        "groups": [
            {
                "name": group.name,
                "label": group.label,
                "description": group.description,
                "state": stored.get(group.name, group.default),
                "default": group.default,
                "patterns": list(group.patterns),
            }
            for group in GROUPS
        ],
    }


def tool_states(db: Database, conversation_id: str, tools: list[str]) -> dict[str, str]:
    """Resolve a list of tool names to states, for the plugin's hook."""
    stored = rows(db, conversation_id)
    out: dict[str, str] = {}
    for tool in tools:
        name = group_for(tool)
        out[tool] = stored.get(name, DEFAULTS.get(name, ON)) if name else ON
    return out


def refusal(tool: str) -> str:
    """The one sentence the model sees when a soft-off tool is called."""
    group = group_for(tool)
    label = next((g.label for g in GROUPS if g.name == group), "This tool")
    return (
        f"{label} is turned off in AIO Local. Ask the user to enable it in the "
        "Tools panel, then try again."
    )
