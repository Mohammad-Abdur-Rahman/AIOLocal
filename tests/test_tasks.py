from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from aiolocal.config import Paths, Settings, SettingsStore
from aiolocal.db import Database
from aiolocal.memory import store
from aiolocal.tasks import ResponseTask, ResponseTaskWorker, looks_like_bulk_task


def make_env(tmp_path: Path) -> tuple[ResponseTaskWorker, Database, Paths]:
    paths = Paths.create(tmp_path / "data")
    settings_store = SettingsStore(paths)
    settings_store.save(Settings(chat_model="qwen3.5-9b"))
    db = Database(paths.db_path)
    worker = ResponseTaskWorker(paths, settings_store, db)
    return worker, db, paths


def add_document(db: Database, pages: int, *, title: str = "Questions") -> str:
    summary_id = store.insert_summary(
        db,
        title=f"Document: {title}",
        body="# Document\n\n## Overview\n_analysis complete_",
        topic_slug="documents",
        kind="document",
        source="document",
    )
    with db.write() as c:
        for page in range(1, pages + 1):
            c.execute(
                """INSERT INTO document_pages(document_id, page_no, text, tokens, created_at)
                   VALUES(?,?,?,?,?)""",
                (summary_id, page, f"Page {page}: question {page} about topic {page % 3}", 8, 1),
            )
            c.execute(
                """INSERT INTO document_page_notes(document_id, page_no, note, prev_summary,
                       tokens, complete, created_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (summary_id, page, f"Page {page}: question {page}", None, 8, 1, 1),
            )
    return summary_id


def wait_for(worker: ResponseTaskWorker, task_id: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        current = worker.get(task_id)
        assert current is not None
        last = current
        if current["state"] in ("done", "error", "cancelled", "interrupted"):
            return current
        time.sleep(0.02)
    raise AssertionError(f"task did not finish: {last}")


def test_bulk_detector_only_fires_on_exhaustive_document_jobs():
    assert looks_like_bulk_task(
        "Categorise every question in this document by topic", total_pages=80
    )
    assert looks_like_bulk_task(
        "Go through all pages and list each question", total_pages=30
    )
    # A normal question about a big document must stay single-shot.
    assert not looks_like_bulk_task("What does page 12 say?", total_pages=584)
    assert not looks_like_bulk_task("Categorise every question", total_pages=5)


def test_task_appends_sections_and_never_rewrites(tmp_path: Path):
    worker, db, _ = make_env(tmp_path)
    document_id = add_document(db, 12)
    prompts: list[str] = []

    def fake_ask(settings, model, prompt, *, max_tokens):
        prompts.append(prompt)
        if "table of contents" in prompt.lower():
            return "## Introduction\n\nThis draft groups the questions by topic."
        return "COVERED: 1-6\n\n## Topic A\n- question"

    worker._ask = fake_ask
    task = worker.start(
        conversation_id="chat-1",
        instruction="Categorise every question by topic",
        topics=["A", "B"],
        document_ids=[document_id],
        batch=6,
    )
    current = wait_for(worker, task["id"])
    assert current["state"] == "done", current
    assert current["cursor"] == 12
    assert current["summary_id"]

    draft = worker.draft(task["id"])
    assert draft is not None
    assert len(draft["chunks"]) == 2
    # The draft is the concatenation of what was produced, in order.
    assert draft["text"].count("## Topic A") == 2
    assert "COVERED:" not in draft["text"]

    # The final section prompt only ever contains the unfinished segment, never
    # the whole document.
    assert all(len(prompt) < 12_000 for prompt in prompts)

    summary = store.get_summary(db, current["summary_id"])
    assert summary is not None
    assert summary["kind"] == "task"
    assert "Section index" in summary["body"]

    path = worker.paths.artifact_dir / "tasks" / f"task-{task['id']}.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "## Draft" in text
    # The draft body itself: two sections, no leftover marker.
    body = text.split("## Draft", 1)[1]
    assert body.count("## Topic A") == 2
    assert "COVERED:" not in body


def test_a_failed_segment_does_not_advance_the_cursor(tmp_path: Path):
    worker, db, _ = make_env(tmp_path)
    document_id = add_document(db, 6)

    worker._ask = lambda settings, model, prompt, *, max_tokens: ""
    task = worker.start(
        conversation_id="chat-2",
        instruction="List every question",
        document_ids=[document_id],
        batch=3,
    )
    current = wait_for(worker, task["id"])
    assert current["state"] == "error"
    assert current["cursor"] == 0  # nothing was skipped

    # A later good run resumes from the same unit and appends.
    worker._ask = lambda settings, model, prompt, *, max_tokens: "COVERED: 4-6\n- item"
    assert worker.resume(task["id"], batch=3)
    current = wait_for(worker, task["id"])
    assert current["state"] == "done"
    assert current["cursor"] == 6
    assert len(worker.draft(task["id"])["chunks"]) == 2


def test_resume_retires_a_worker_that_is_still_unwinding(tmp_path: Path):
    """A failing worker's ``finally`` must not undo the resume.

    The error state is written before the worker thread has fully exited. If the
    user retries in that window, the old thread may still be registered; resuming
    must retire it and start a fresh continuation instead of letting the old
    ``finally`` flip the task back to ``error``.
    """
    worker, db, _ = make_env(tmp_path)
    document_id = add_document(db, 6)

    worker._ask = lambda settings, model, prompt, *, max_tokens: ""
    task = worker.start(
        conversation_id="chat-4",
        instruction="List every question",
        document_ids=[document_id],
        batch=3,
    )
    current = wait_for(worker, task["id"])
    assert current["state"] == "error"
    assert current["cursor"] == 0

    # Pretend the failing worker is still alive inside its ``finally`` block.
    stop = threading.Event()
    stale = threading.Thread(target=stop.wait, name="task-stale")
    stale.start()
    with worker._lock:
        worker._threads[task["id"]] = stale

    worker._ask = lambda settings, model, prompt, *, max_tokens: "COVERED: 4-6\n- item"
    assert worker.resume(task["id"], batch=3)
    stop.set()
    stale.join(timeout=2.0)

    current = wait_for(worker, task["id"])
    assert current["state"] == "done", current
    assert current["cursor"] == 6


def test_strict_index_summary_is_the_folded_deliverable(tmp_path: Path):
    worker, db, paths = make_env(tmp_path)
    settings = worker.settings_store.load()
    topics = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
    task = ResponseTask(
        id="task-strict-1",
        conversation_id="chat-strict",
        instruction="Classify every page by topic",
        topics=topics,
        total_units=24,
    )
    assert task.strict
    # Raw per-segment output: duplicate pages, unsorted tails, repeated lines.
    worker._append_chunk(task, 0, 8, 1, 8, "Alpha: 3, 1, 2\nBeta: 2, 2\n")
    worker._append_chunk(task, 8, 16, 9, 16, "Alpha: 5, 5, 1\nGamma: 4, 9, 4\n")
    worker._append_chunk(task, 16, 24, 17, 24, "Delta: 20\nEpsilon: 24, 20\n")

    summary_id = worker._present_strict(task, settings)
    assert summary_id
    summary = store.get_summary(db, summary_id)
    assert summary is not None
    body = summary["body"]
    index = body.split("## Index", 1)[1]
    assert "Alpha: 1, 2, 3, 5\n" in index
    assert "Beta: 2\n" in index
    assert "Gamma: 4, 9\n" in index
    assert "Delta: 20\n" in index
    assert "Epsilon: 20, 24\n" in index
    # The stored draft is already folded: no duplicate page numbers survive.
    assert "235, 235" not in body
    assert "Beta: 2, 2" not in index

    path = paths.artifact_dir / "tasks" / f"task-{task.id}.md"
    assert path.read_text(encoding="utf-8").startswith("Alpha: 1, 2, 3, 5\n")

    # `draft()` is what a follow-up reads. It must re-fold the stored chunks
    # rather than replay the raw, duplicated per-segment output.
    with db.write() as c:
        c.execute(
            """INSERT INTO response_tasks(id, conversation_id, title, instruction,
                   topics, document_ids, units, model, cursor, total_units, state,
                   created_at, updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                task.id,
                task.conversation_id,
                "Strict index",
                task.instruction,
                json.dumps(topics),
                "[]",
                "[]",
                "",
                24,
                24,
                "done",
                1,
                1,
            ),
        )
    draft = worker.draft(task.id)
    assert draft is not None
    assert draft["text"] == (
        "Alpha: 1, 2, 3, 5\nBeta: 2\nGamma: 4, 9\nDelta: 20\nEpsilon: 20, 24"
    )


def test_pause_stops_the_run_and_resume_appends(tmp_path: Path):
    worker, db, _ = make_env(tmp_path)
    document_id = add_document(db, 6)

    paused = {"id": ""}
    calls = {"n": 0}

    def pause_after_first(settings, model, prompt, *, max_tokens):
        calls["n"] += 1
        if calls["n"] == 1 and paused["id"]:
            worker.pause(paused["id"])
        return "COVERED: 1-3\n- item"

    worker._ask = pause_after_first
    task = worker.start(
        conversation_id="chat-3",
        instruction="List every question",
        document_ids=[document_id],
        batch=3,
    )
    paused["id"] = task["id"]

    deadline = time.time() + 10
    state = None
    while time.time() < deadline:
        state = worker.get(task["id"])
        assert state is not None
        if state["state"] == "paused":
            break
        time.sleep(0.02)
    assert state["state"] == "paused", state

    # A paused run is stopped, not auto-resumed.
    time.sleep(0.1)
    assert worker.get(task["id"])["state"] == "paused"
    first = worker.draft(task["id"])
    assert first is not None
    assert len(first["chunks"]) == 1

    worker._ask = lambda settings, model, prompt, *, max_tokens: "COVERED: 4-6\n- item"
    assert worker.resume(task["id"], batch=3)
    current = wait_for(worker, task["id"])
    assert current["state"] == "done"
    second = worker.draft(task["id"])
    assert [c["ordinal"] for c in second["chunks"]] == [0, 1]
    assert [c["unit_from"] for c in second["chunks"]] == [1, 4]
    assert second["chunks"][0]["content"] == first["chunks"][0]["content"]
