from __future__ import annotations

from types import SimpleNamespace

from aiolocal.gateway import (
    _existing_done_task,
    _looks_like_task_followup,
    _same_task_scope,
)


class FakeTasks:
    def __init__(self, rows):
        self.rows = rows

    def list(self, *, conversation_id: str = "", limit: int = 50):
        return [
            row for row in self.rows
            if not conversation_id or row.get("conversation_id") == conversation_id
        ][:limit]


def _ctx(rows):
    return SimpleNamespace(tasks=FakeTasks(rows))


def test_followup_phrases_are_recognised():
    assert _looks_like_task_followup(
        "dude check your memory you already made a draft just use that"
    )
    assert _looks_like_task_followup("so the draft is done give me the final list")
    assert _looks_like_task_followup("use the finished index, do not run it again")
    # A normal document question must never be treated as a task follow-up.
    assert not _looks_like_task_followup("what does page 12 say about integrals?")


def test_same_scope_accepts_a_followup_without_a_topic_list():
    task = {
        "document_ids": ["doc-1"],
        "topics": ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
    }
    assert _same_task_scope(task, ["doc-1"], [])
    # A subset is still the same job: the user restated a few topic names.
    assert _same_task_scope(task, ["doc-1"], ["Alpha", "Beta"])
    # Numbering added by the user ("1. Alpha") must not look like a new topic.
    assert _same_task_scope(task, ["doc-1"], ["1. Alpha", "2. Beta"])


def test_same_scope_rejects_new_documents_or_new_topics():
    task = {"document_ids": ["doc-1"], "topics": ["Alpha", "Beta"]}
    assert not _same_task_scope(task, ["doc-2"], [])
    assert not _same_task_scope(task, ["doc-1"], ["Zeta", "Eta"])


def test_existing_done_task_skips_running_and_wrong_conversation():
    rows = [
        {"id": "t-run", "conversation_id": "c1", "state": "running",
         "document_ids": ["doc-1"], "topics": [], "total_units": 10},
        {"id": "t-other", "conversation_id": "c2", "state": "done",
         "document_ids": ["doc-1"], "topics": [], "total_units": 10},
        {"id": "t-done", "conversation_id": "c1", "state": "done",
         "document_ids": ["doc-1"], "topics": [], "total_units": 10},
    ]
    found = _existing_done_task(_ctx(rows), "c1", ["doc-1"], [])
    assert found is not None and found["id"] == "t-done"
    assert _existing_done_task(_ctx(rows), "c1", ["doc-2"], []) is None
