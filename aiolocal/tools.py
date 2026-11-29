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
    A deny rule removes the tool from the catalog. Only this state shrinks the
    catalog, and only a user asking for it should reach it.

The state is per conversation, because a checklist is a decision about one
piece of work, not a global preference. Missing rows mean ``on``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    # Exact tool names (OpenCode wire names) or prefixes ending in ``*``.
    patterns: tuple[str, ...] = ()
    # Default state for a conversation with no stored decision.
    default: str = ON
    tools: tuple[str, ...] = field(default_factory=tuple)

    def matches(self, tool: str) -> bool:
        name = (tool or "").strip()
        if not name:
            return False
        for pattern in self.patterns:
            if pattern.endswith("*"):
                if name.startswith(pattern[:-1]):
                    return True
            elif name == pattern:
                return True
        return False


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
            "read_file",
            "grep",
            "glob",
            "list",
            "edit",
            "write",
            "patch",
            "bash",
            "apply_patch",
            "multiedit",
            "task",
            "todowrite",
            "todoread",
            "webfetch",
            "*_read",
        ),
        tools=("read_file", "grep", "glob", "list", "edit", "write", "bash", "webfetch"),
    ),
    Group(
        name="rea",
        label="Reverse engineering",
        description="REA's disassembly, decompilation and binary analysis tools.",
        patterns=("rea_*",),
        tools=("rea_disassemble", "rea_decompile", "rea_analyze"),
    ),
    Group(
        name="search",
        label="Web search",
        description="Look up current information on the web.",
        patterns=("websearch", "*_search", "search_*"),
        default=SOFT_OFF,
        tools=("websearch",),
    ),
    Group(
        name="memory",
        label="Memory",
        description="Recall earlier conversations and document history.",
        patterns=("memory_*", "recall", "remember"),
        tools=("memory_recall", "memory_remember"),
    ),
    Group(
        name="documents",
        label="Documents",
        description="Read the analysed pages of attached documents.",
        patterns=("document_*",),
        tools=("document_read",),
    ),
    Group(
        name="images",
        label="Image generation",
        description="Create or edit images.",
        patterns=("image_*",),
        tools=("image_generate",),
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
    heard of must not be switched off by a pattern that happens to match.
    """
    for group in GROUPS:
        if group.matches(tool):
            return group.name
    return ""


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


def snapshot(db: Database, conversation_id: str) -> dict:
    """Everything a client needs to draw the checklist, plus a tool map."""
    stored = rows(db, conversation_id)
    data = {
        "conversation": conversation_id,
        "groups": [
            {
                "name": group.name,
                "label": group.label,
                "description": group.description,
                "state": stored.get(group.name, group.default),
                "default": group.default,
                "tools": list(group.tools),
            }
            for group in GROUPS
        ],
        "tools": {},
    }
    for group in GROUPS:
        state = stored.get(group.name, group.default)
        for tool in group.tools:
            data["tools"][tool] = state
    return data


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
