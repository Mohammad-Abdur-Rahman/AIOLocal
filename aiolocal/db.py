"""SQLite storage: schema, migrations, and a single-writer transaction helper.

The Exact DB is append-only: no code path updates ``messages.content``. Edits and
regenerations are new rows linked by ``revises_id``; supersession is a forward pointer.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 8

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
  id          TEXT PRIMARY KEY,
  title       TEXT,
  source      TEXT NOT NULL DEFAULT 'native',
  external_id TEXT,
  started_at  INTEGER NOT NULL,
  last_at     INTEGER NOT NULL,
  meta        TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_conv_ext
  ON conversations(source, external_id) WHERE external_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS messages (
  id              TEXT PRIMARY KEY,
  conversation_id TEXT NOT NULL,
  role            TEXT NOT NULL,
  content         TEXT NOT NULL,
  content_hash    TEXT NOT NULL,
  tokens          INTEGER NOT NULL DEFAULT 0,
  modality        TEXT NOT NULL DEFAULT 'text',
  source          TEXT NOT NULL DEFAULT 'native',
  client_msg_id   TEXT,
  request_id      TEXT,
  revises_id      TEXT,
  superseded_by   TEXT,
  duplicate_of    TEXT,
  injected        INTEGER NOT NULL DEFAULT 0,
  created_at      INTEGER NOT NULL,
  meta            TEXT
);
CREATE INDEX IF NOT EXISTS ix_msg_conv ON messages(conversation_id, created_at);
CREATE INDEX IF NOT EXISTS ix_msg_time ON messages(created_at);
CREATE INDEX IF NOT EXISTS ix_msg_hash ON messages(content_hash);
CREATE UNIQUE INDEX IF NOT EXISTS ux_msg_dedupe
  ON messages(conversation_id, role, content_hash, IFNULL(revises_id, ''));

CREATE TABLE IF NOT EXISTS topics (
  id          TEXT PRIMARY KEY,
  slug        TEXT NOT NULL UNIQUE,
  name        TEXT NOT NULL,
  parent_id   TEXT,
  description TEXT,
  created_at  INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS summaries (
  id          TEXT PRIMARY KEY,
  topic_id    TEXT,
  title       TEXT NOT NULL,
  body        TEXT NOT NULL,
  kind        TEXT NOT NULL DEFAULT 'episodic',
  entities    TEXT,
  salience    REAL NOT NULL DEFAULT 0.5,
  confidence  REAL NOT NULL DEFAULT 0.7,
  valid_from  INTEGER,
  valid_to    INTEGER,
  merged_into TEXT,
  source      TEXT NOT NULL DEFAULT 'heuristic',
  created_at  INTEGER NOT NULL,
  updated_at  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_sum_topic ON summaries(topic_id, salience DESC);
CREATE INDEX IF NOT EXISTS ix_sum_time ON summaries(created_at);

CREATE TABLE IF NOT EXISTS summary_messages (
  summary_id TEXT NOT NULL,
  message_id TEXT NOT NULL,
  weight     REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (summary_id, message_id)
);
CREATE INDEX IF NOT EXISTS ix_sm_msg ON summary_messages(message_id);

CREATE TABLE IF NOT EXISTS summary_edges (
  src TEXT NOT NULL,
  dst TEXT NOT NULL,
  rel TEXT NOT NULL,
  weight REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (src, dst, rel)
);

CREATE TABLE IF NOT EXISTS embeddings (
  owner_type TEXT NOT NULL,
  owner_id   TEXT NOT NULL,
  model      TEXT NOT NULL,
  dim        INTEGER NOT NULL,
  vec        BLOB NOT NULL,
  norm       REAL NOT NULL,
  PRIMARY KEY (owner_type, owner_id, model)
);

CREATE TABLE IF NOT EXISTS memory_jobs (
  id         TEXT PRIMARY KEY,
  kind       TEXT NOT NULL,
  payload    TEXT NOT NULL,
  state      TEXT NOT NULL DEFAULT 'queued',
  attempts   INTEGER NOT NULL DEFAULT 0,
  run_after  INTEGER,
  last_error TEXT,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_jobs_state ON memory_jobs(state, run_after);

CREATE TABLE IF NOT EXISTS images (
  id         TEXT PRIMARY KEY,
  prompt     TEXT NOT NULL DEFAULT '',
  negative   TEXT,
  model      TEXT,
  path       TEXT NOT NULL,
  width      INTEGER,
  height     INTEGER,
  seed       INTEGER,
  created_at INTEGER NOT NULL,
  meta       TEXT
);
CREATE INDEX IF NOT EXISTS ix_images_time ON images(created_at DESC);

CREATE TABLE IF NOT EXISTS document_jobs (
  id          TEXT PRIMARY KEY,
  filename    TEXT NOT NULL,
  path        TEXT NOT NULL,
  title       TEXT NOT NULL,
  model       TEXT,
  state       TEXT NOT NULL DEFAULT 'queued',
  summary_id  TEXT,
  pages_total INTEGER NOT NULL DEFAULT 0,
  pages_done  INTEGER NOT NULL DEFAULT 0,
  error       TEXT,
  created_at  INTEGER NOT NULL,
  updated_at  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_docjob_state ON document_jobs(state, updated_at DESC);

CREATE TABLE IF NOT EXISTS document_pages (
  document_id TEXT NOT NULL,
  page_no     INTEGER NOT NULL,
  text        TEXT NOT NULL,
  tokens      INTEGER NOT NULL DEFAULT 0,
  -- Per-block payload from the extractor: kinds, bboxes, provenance. The page
  -- text is what the tree indexes; this is what lets the model address one
  -- exact text run instead of re-summarising the page.
  layout      TEXT NOT NULL DEFAULT '{}',
  created_at  INTEGER NOT NULL,
  PRIMARY KEY (document_id, page_no)
);

CREATE TABLE IF NOT EXISTS document_sections (
  document_id TEXT NOT NULL,
  ordinal     INTEGER NOT NULL,
  level       INTEGER NOT NULL DEFAULT 1,
  page_from   INTEGER NOT NULL,
  page_to     INTEGER NOT NULL,
  summary     TEXT NOT NULL,
  tokens      INTEGER NOT NULL DEFAULT 0,
  created_at  INTEGER NOT NULL,
  PRIMARY KEY (document_id, level, ordinal)
);

-- Opt-in document scope per chat. A conversation sees only the documents the
-- user attached in the chat menu; document memory is never global.
CREATE TABLE IF NOT EXISTS conversation_documents (
  conversation_id TEXT NOT NULL,
  document_id     TEXT NOT NULL,
  added_at        INTEGER NOT NULL,
  PRIMARY KEY (conversation_id, document_id)
);
CREATE INDEX IF NOT EXISTS ix_convdoc_doc ON conversation_documents(document_id);

CREATE TABLE IF NOT EXISTS document_page_notes (
  document_id   TEXT NOT NULL,
  page_no       INTEGER NOT NULL,
  note          TEXT NOT NULL,
  prev_summary  TEXT,
  tokens        INTEGER NOT NULL DEFAULT 0,
  complete      INTEGER NOT NULL DEFAULT 0,
  created_at    INTEGER NOT NULL,
  PRIMARY KEY (document_id, page_no)
);

-- Long-term tree memory. A tree is an ordered set of immutable chunks
-- (one complete exchange, or one document page) summarised into degree-1
-- nodes (3 children), degree-2 nodes (3 degree-1 nodes), and so on. Old
-- nodes are never pruned; a re-summarisation creates a new node and flips
-- the parent's active child pointer.
CREATE TABLE IF NOT EXISTS memory_trees (
  id          TEXT PRIMARY KEY,
  kind        TEXT NOT NULL DEFAULT 'chat',  -- chat | document
  title       TEXT NOT NULL,
  ref_id      TEXT,                          -- document summary id when kind=document
  root_id     TEXT,
  node_count  INTEGER NOT NULL DEFAULT 0,
  leaf_count  INTEGER NOT NULL DEFAULT 0,
  created_at  INTEGER NOT NULL,
  updated_at  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_tree_kind ON memory_trees(kind, updated_at DESC);

-- A deleted tree leaves a tombstone so the startup backfill cannot recreate it
-- from chat messages or document pages the user asked to forget. Live activity
-- after the delete still creates a fresh tree; only automatic re-import is off.
CREATE TABLE IF NOT EXISTS memory_tree_tombstones (
  kind       TEXT NOT NULL,                  -- chat | document
  ref_id     TEXT NOT NULL,                  -- conversation id or document summary id
  deleted_at INTEGER NOT NULL,
  PRIMARY KEY (kind, ref_id)
);

CREATE TABLE IF NOT EXISTS tree_nodes (
  id          TEXT PRIMARY KEY,
  tree_id     TEXT NOT NULL,
  parent_id   TEXT,
  degree      INTEGER NOT NULL DEFAULT 1,
  ordinal     INTEGER NOT NULL DEFAULT 0,
  summary     TEXT NOT NULL,
  unit_keys   TEXT NOT NULL DEFAULT '[]',    -- JSON list of chunk keys or child node ids
  page_from   INTEGER,
  page_to     INTEGER,
  tokens      INTEGER NOT NULL DEFAULT 0,
  state       TEXT NOT NULL DEFAULT 'complete', -- pending | complete | stale
  active      INTEGER NOT NULL DEFAULT 1,
  source_hash TEXT,
  created_at  INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_node_tree ON tree_nodes(tree_id, degree, ordinal);
CREATE INDEX IF NOT EXISTS ix_node_parent ON tree_nodes(parent_id);

CREATE TABLE IF NOT EXISTS tree_chunks (
  tree_id    TEXT NOT NULL,
  chunk_key  TEXT NOT NULL,
  ordinal    INTEGER NOT NULL,
  payload    TEXT NOT NULL,                  -- JSON: role/content refs or page ref
  tokens     INTEGER NOT NULL DEFAULT 0,
  complete   INTEGER NOT NULL DEFAULT 0,
  parent_id  TEXT,                           -- set when rolled into a degree-1 node
  created_at INTEGER NOT NULL,
  PRIMARY KEY (tree_id, chunk_key)
);
CREATE INDEX IF NOT EXISTS ix_chunk_tree ON tree_chunks(tree_id, ordinal);

CREATE TABLE IF NOT EXISTS tree_embeddings (
  owner_type TEXT NOT NULL,
  owner_id   TEXT NOT NULL,
  model      TEXT NOT NULL,
  dim        INTEGER NOT NULL,
  vec        BLOB NOT NULL,
  norm       REAL NOT NULL,
  PRIMARY KEY (owner_type, owner_id, model)
);

-- Usage feedback for tree nodes. Node rows stay immutable; how often a branch
-- proved useful lives here so retrieval can prefer proven paths without ever
-- rewriting a summary.
CREATE TABLE IF NOT EXISTS tree_node_usage (
  tree_id    TEXT NOT NULL,
  node_id    TEXT NOT NULL,
  hits       INTEGER NOT NULL DEFAULT 0,
  relevance  REAL NOT NULL DEFAULT 0.0,
  last_used  INTEGER NOT NULL,
  PRIMARY KEY (tree_id, node_id)
);

-- Iterative response drafting for tasks that cannot fit in one context window.
-- Each batch appends one chunk; nothing already written is rewritten.
CREATE TABLE IF NOT EXISTS response_tasks (
  id             TEXT PRIMARY KEY,
  conversation_id TEXT NOT NULL,
  request_id     TEXT,
  title          TEXT NOT NULL,
  instruction    TEXT NOT NULL,
  topics         TEXT NOT NULL DEFAULT '[]',
  document_ids   TEXT NOT NULL DEFAULT '[]',
  units          TEXT NOT NULL DEFAULT '[]',
  model          TEXT,
  cursor         INTEGER NOT NULL DEFAULT 0,
  total_units    INTEGER NOT NULL DEFAULT 0,
  state          TEXT NOT NULL DEFAULT 'queued',
  error          TEXT,
  summary_id     TEXT,
  created_at     INTEGER NOT NULL,
  updated_at     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_task_conv ON response_tasks(conversation_id, created_at DESC);

CREATE TABLE IF NOT EXISTS response_task_chunks (
  task_id    TEXT NOT NULL,
  ordinal    INTEGER NOT NULL,
  unit_from  INTEGER NOT NULL,
  unit_to    INTEGER NOT NULL,
  content    TEXT NOT NULL,
  tokens     INTEGER NOT NULL DEFAULT 0,
  created_at INTEGER NOT NULL,
  PRIMARY KEY (task_id, ordinal)
);

CREATE TABLE IF NOT EXISTS retrieval_log (
  id         TEXT PRIMARY KEY,
  request_id TEXT NOT NULL,
  conversation_id TEXT,
  query      TEXT,
  plan       TEXT,
  latency_ms INTEGER,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_rlog_request ON retrieval_log(request_id);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  message_id UNINDEXED,
  content,
  tokenize = 'unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS summaries_fts USING fts5(
  summary_id UNINDEXED,
  title,
  body,
  tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS trg_msg_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(message_id, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS trg_sum_ai AFTER INSERT ON summaries BEGIN
  INSERT INTO summaries_fts(summary_id, title, body) VALUES (new.id, new.title, new.body);
END;

CREATE TRIGGER IF NOT EXISTS trg_sum_au AFTER UPDATE OF title, body ON summaries BEGIN
  DELETE FROM summaries_fts WHERE summary_id = old.id;
  INSERT INTO summaries_fts(summary_id, title, body) VALUES (new.id, new.title, new.body);
END;

-- Per-conversation tool permission checklist. A group is on, soft-off (the tool
-- stays in the catalog but refuses with a readable message) or hard-off (meant to
-- remove the tool from the catalog; the plugin currently refuses it like
-- soft-off until the permission bridge exists). Absent rows mean the group
-- default, which is "on" except web search.
CREATE TABLE IF NOT EXISTS conversation_tools (
  conversation_id TEXT NOT NULL,
  group_name      TEXT NOT NULL,
  state           TEXT NOT NULL DEFAULT 'on',  -- on | soft_off | hard_off
  updated_at      INTEGER NOT NULL,
  PRIMARY KEY (conversation_id, group_name)
);
"""


class Database:
    """Thread-safe-by-connection SQLite wrapper with a single writer lock."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._conns_lock = threading.Lock()
        self._write_lock = threading.RLock()
        self._setup()

    # -- connections -------------------------------------------------------
    def _setup(self) -> None:
        conn = sqlite3.connect(self.path, timeout=10.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"database schema v{version} is newer than this build (v{SCHEMA_VERSION})"
                )
            if version < SCHEMA_VERSION:
                conn.executescript(_SCHEMA)
                if version < 8:
                    # v8 adds the per-block payload. ``_SCHEMA`` uses CREATE
                    # TABLE IF NOT EXISTS, so an existing table keeps its old
                    # columns; add the new one explicitly.
                    columns = {
                        str(row[1])
                        for row in conn.execute("PRAGMA table_info(document_pages)")
                    }
                    if "layout" not in columns:
                        conn.execute(
                            "ALTER TABLE document_pages "
                            "ADD COLUMN layout TEXT NOT NULL DEFAULT '{}'"
                        )
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                conn.commit()
        finally:
            conn.close()

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA foreign_keys=ON")
            c.execute("PRAGMA busy_timeout=8000")
            self._local.conn = c
            with self._conns_lock:
                self._conns.append(c)
        return c

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        yield self.conn()

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        conn = self.conn()
        with self._write_lock:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def close(self) -> None:
        with self._conns_lock:
            for c in self._conns:
                try:
                    c.close()
                except sqlite3.Error:
                    pass
            self._conns.clear()
        self._local = threading.local()

    # -- convenience -------------------------------------------------------
    def scalar(self, sql: str, args: tuple = ()) -> object:
        with self.read() as c:
            row = c.execute(sql, args).fetchone()
            return row[0] if row else None

    def stats(self) -> dict:
        with self.read() as c:
            def one(q: str) -> int:
                row = c.execute(q).fetchone()
                return int(row[0]) if row else 0

            return {
                "messages": one("SELECT COUNT(*) FROM messages"),
                "conversations": one("SELECT COUNT(*) FROM conversations"),
                "summaries": one("SELECT COUNT(*) FROM summaries WHERE merged_into IS NULL"),
                "topics": one(
                    "SELECT COUNT(*) FROM topics t WHERE EXISTS "
                    "(SELECT 1 FROM summaries s WHERE s.topic_id=t.id AND s.merged_into IS NULL)"
                ),
                "jobs_pending": one("SELECT COUNT(*) FROM memory_jobs WHERE state='queued'"),
                "jobs_failed": one("SELECT COUNT(*) FROM memory_jobs WHERE state='failed'"),
            }


def now_ms() -> int:
    return int(time.time() * 1000)


def json_dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
