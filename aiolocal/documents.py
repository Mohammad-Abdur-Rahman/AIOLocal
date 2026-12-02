"""PDF page vision analysis into durable, page-level document memory.

A document is analysed one page per vision call and every page is stored as its own
row before the next page is read. That makes the analysis resumable, cancellable
and complete: the model-visible summary is a small index, while the pages and
section summaries stay searchable on disk.

The pipeline is hierarchical, in the same shape as the knowledge base:

* ``document_pages`` - the exact text produced for every page;
* ``document_sections`` - summaries of ~8 pages (and ~80 pages for long documents);
* one ``summaries`` row of kind ``document`` - the root overview and page map.

Nothing is thrown away because a context window is full. Only what is injected
into a prompt is budgeted, and that happens in ``memory/assemble.py``.

Rendering needs ``pypdfium2`` and Pillow. The uploaded PDF is kept until the job
finishes successfully so a crash or restart can resume; it is deleted afterwards
unless ``document_keep_pages`` is enabled.
"""

from __future__ import annotations

import base64
import io
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from .config import Paths, Settings, SettingsStore
from .db import Database, now_ms
from . import vgsp
from .extract import (
    blocks_for,
    flags_for,
    furniture,
    is_furniture,
    needs_vision,
    read_page,
    render_markdown,
    PageResult,
)
from .llm import api_url
from .modelgate import MODEL_GATE
from .memory import store
from .memory import semantic
from .memory import tree, treebuild
from .memory.text import embed, estimate_tokens, new_id
from .models import CATALOG, load_custom_models

log = logging.getLogger(__name__)

VISION_SYSTEM = (
    "You are the document indexing engine of a local AI workspace. You read PDF "
    "page images carefully and write durable memory notes. Never invent content: "
    "when a page is unclear, say so. Preserve exact names, numbers, dates, units, "
    "definitions, equations and code.\n\n"
    "Describe only what is visible on the page. Do not solve, answer, simplify or "
    "evaluate any problem, exercise, question or equation. For any problem or "
    "equation, transcribe it exactly as printed, including its number and every "
    "shown step; never add steps that are not printed. Describe layout and "
    "positioning precisely: where each block sits (top, bottom, left, right, "
    "centre), what diagrams contain (axes, labels, arrows, relative positions), "
    "table row/column order, and the overall visual structure. If a region is "
    "cut off, blurry or unreadable, say which region and do not guess.\n\n"
    "Write compactly: plain Markdown with no blank lines between points, no "
    "decorative headings and no repetition. Spend the words on facts, not "
    "formatting, and state each fact once."
)

BATCH_PROMPT = """Index page(s) {first}-{last} of "{title}" for long-term memory.

Start directly with the "Page {first}" heading; no preamble.

For EACH page, write a section exactly like "Page N" and cover only what is visible:
- transcribe the printed text of every question, exercise or paragraph, keeping
  its numbering, sub-parts and wording; do not summarise it into a description
  and never replace it with phrases like "the page asks the examinee to...";
- key facts, names, dates, numbers, definitions and conclusions as printed;
- tables: transcribe rows and columns as printed, in order;
- diagrams, charts: describe axes, labels, values, positions and relationships;
- equations or code: transcribe them exactly; do not solve or complete them;
- inequalities and symbols: read <, >, ≤ and ≥ from the image, never guess them
  from a broken text layer;
- anything a reader would need to find this page again (terms, titles, headings).

Write each fact once, in the place it belongs; do not repeat it in a separate
summary or bullet list. Do not infer beyond the page. If a page is blank or
illegible, say so instead of guessing."""

HYBRID_PROMPT = """Page {page} of "{title}" is attached as an image. Its text layer
has already been transcribed below, and that transcription is kept.

The transcription is usually right about the prose but often breaks tables,
splits equations and says nothing about diagrams. Add only what it is missing
or got wrong:
- describe each diagram or chart: kind, axes, labels, values, positions;
- repair table rows and columns when the transcription flattened them;
- transcribe equations exactly as printed;
- if a transcribed line has broken math symbols (stray letters, missing
  <, >, ≤, ≥ or =), write the correct printed line exactly, including the
  inequality or equation.

Do not repeat the transcription, add a heading, or write a preamble. If it is
already complete and correct, reply with exactly: Nothing missing.

TRANSCRIPTION:
{native}"""

VGSP_CROP_PROMPT = """This is one cropped region from page {page} of a PDF. The page's
prose has already been transcribed; only this region was not covered by text.

Answer with one JSON object and nothing else:
{{"kind": "chart|diagram|photo|table-fragment|other", "title": "short label",
  "description": "what is visible: axes, labels, values, arrows, relative positions",
  "labels": ["exact text read inside the region"], "confidence": 0.0-1.0}}

Transcribe every visible label, number and axis tick exactly; do not solve, infer
or add anything that is not printed. If the region is blank or unreadable, use
kind "other" and say so."""

PARTIAL_PROMPT = """This document analysis was interrupted after {done} of {total} pages.

Summarise only the notes below. Do not invent or infer content for the missing
pages. Start with the line "Partial analysis: {done} of {total} pages." and list
which page ranges are missing.

NOTES:
{notes}"""

SECTION_PAGES = 8
SECTION_GROUP = 10
MAX_SECTION_CHARS = 12_000
MAX_BODY_CHARS = 120_000
# A PDF text layer shorter than this is treated as absent (page number, watermark,
# or an empty scan) and the page is sent to the vision model instead.
MIN_TEXT_LAYER_CHARS = 200


@dataclass
class PageExtract:
    """Native reading of one page, plus whether a picture pass should follow.

    ``needs_vision`` is advisory: the page's text layer is good enough to keep
    (``native`` is True) and only a short visual pass is needed for diagrams and
    tables. When ``native`` is False the text layer cannot carry the page at all,
    so the whole page must be read from the image.
    """

    markdown: str = ""
    needs_vision: bool = False
    native: bool = True
    # True when at least one page's math text layer is broken, so the whole page
    # must be re-read from the image instead of trusting the native characters.
    math_garbled: bool = False
    # Per-page structured result, keyed by page number. Stored alongside the
    # text so ``document.block`` can return one exact run later.
    pages: dict[int, PageResult] = field(default_factory=dict)


@dataclass
class DocumentJob:
    id: str
    filename: str
    path: str
    title: str
    state: str = "queued"
    model: str = ""
    summary_id: str = ""
    pages_total: int = 0
    pages_done: int = 0
    batches_total: int = 0
    batches_done: int = 0
    final: str = ""
    error: str = ""
    created_at: int = field(default_factory=now_ms)
    updated_at: int = field(default_factory=now_ms)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    pause: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "title": self.title,
            "state": self.state,
            "model": self.model,
            "summary_id": self.summary_id,
            "pages_total": self.pages_total,
            "pages_done": self.pages_done,
            "batches_total": self.batches_total,
            "batches_done": self.batches_done,
            "final": self.final,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class DocumentError(Exception):
    """The document job could not be started or completed."""


class DocumentAnalyzer:
    """Runs PDF jobs on private worker threads."""

    def __init__(
        self,
        paths: Paths,
        settings_store: SettingsStore,
        db: Database,
        *,
        publish: Callable[[str, dict], None] | None = None,
        models=None,
        trees=None,
        deferred: bool = False,
    ) -> None:
        self.paths = paths
        self.settings_store = settings_store
        self.db = db
        self.publish = publish
        # Optional ModelManager, used to avoid calling a model whose folder was
        # deleted or that is not active in OVMS (which returns a MediaPipe 404).
        self.models = models
        # TreeBuilder: page notes are also written into an append-only document
        # tree so summaries roll up and queries can back-trace to one page.
        self.trees = trees
        # A restored analyzer must not resume jobs until OVMS has had a chance to
        # start: otherwise every launch fires vision calls at a stopped server.
        self.deferred = bool(deferred)
        self.dir = paths.data_dir / "documents"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._jobs: dict[str, DocumentJob] = {}
        self._threads: dict[str, threading.Thread] = {}
        # One open PDF per analysed path, reused across pages instead of
        # reopening the file for every page (a 584-page job opened it 584 times).
        self._pdf_docs: dict[str, object] = {}
        # Running headers/footers detected per document path, computed once by
        # sampling a few pages and reused for every page of that job.
        self._running_cache: dict[str, set[str]] = {}
        self._closing = False
        self._pending: list[DocumentJob] = []
        if not self.deferred:
            self._restore()

    def resume_pending(self) -> None:
        """Start restored jobs once the app's startup sequence allows it."""
        with self._lock:
            if not self.deferred or self._closing:
                return
            self.deferred = False
            pending, self._pending = self._pending, []
        for job in pending:
            job.state = "queued"
            with self._lock:
                thread = threading.Thread(
                    target=self._run, args=(job,), name=f"doc-{job.id}", daemon=True
                )
                self._threads[job.id] = thread
            thread.start()

    # ------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._lock:
            self._closing = True
            for job in self._jobs.values():
                job.cancel.set()
            threads = list(self._threads.values())
        for thread in threads:
            thread.join(timeout=2.0)
        for path in list(self._pdf_docs):
            self._release_pdf(path)
        with self._lock:
            for job in self._jobs.values():
                if job.state in ("queued", "running"):
                    job.state = "interrupted"
                    job.updated_at = now_ms()
                    self._save_job(job)

    def recent(self, limit: int = 20) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.public() for j in jobs[: max(1, min(int(limit), 100))]]

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.public() if job else None

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            job.cancel.set()
            job.pause.clear()
            return True

    def pause(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.state not in ("queued", "running"):
                return False
            job.pause.set()
            if job.state == "queued":
                job.state = "paused"
                job.updated_at = now_ms()
                self._save_job(job)
            self._emit(job)
            return True

    def resume(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job.state != "paused":
                return False
            job.pause.clear()
            job.state = "running"
            job.updated_at = now_ms()
            self._save_job(job)
            self._emit(job)
            thread = self._threads.get(job.id)
            if thread is None or not thread.is_alive():
                thread = threading.Thread(
                    target=self._run, args=(job,), name=f"doc-{job.id}", daemon=True
                )
                self._threads[job.id] = thread
                thread.start()
            return True

    def _restore(self) -> None:
        """Reload persisted jobs so a restart can resume instead of starting over."""
        try:
            with self.db.read() as c:
                rows = c.execute(
                    "SELECT * FROM document_jobs ORDER BY created_at DESC LIMIT 50"
                ).fetchall()
        except Exception:
            return
        resumable: list[DocumentJob] = []
        for row in rows:
            job = DocumentJob(
                id=row["id"],
                filename=row["filename"],
                path=row["path"],
                title=row["title"],
                state=row["state"],
                model=row["model"] or "",
                summary_id=row["summary_id"] or "",
                pages_total=int(row["pages_total"] or 0),
                pages_done=int(row["pages_done"] or 0),
                error=row["error"] or "",
                created_at=int(row["created_at"]),
                updated_at=int(row["updated_at"]),
            )
            with self._lock:
                self._jobs[job.id] = job
            if job.state == "paused":
                # A job the user paused before closing stays paused after a
                # restart; it is resumed explicitly from the UI.
                continue
            if job.state in ("queued", "running", "interrupted"):
                if Path(job.path).is_file():
                    resumable.append(job)
                else:
                    job.state = "interrupted"
                    job.error = "the uploaded file is no longer available; attach it again to continue"
                    self._save_job(job)
        if self.deferred:
            # The caller resumes these after OVMS has started; starting them now
            # would race the model server during launch.
            with self._lock:
                self._pending = resumable
            return
        for job in resumable:
            job.state = "queued"
            with self._lock:
                thread = threading.Thread(
                    target=self._run, args=(job,), name=f"doc-{job.id}", daemon=True
                )
                self._threads[job.id] = thread
            thread.start()

    # ------------------------------------------------------------------ start
    def start(self, upload: Path, filename: str) -> dict:
        """Take ownership of an uploaded PDF and return the queued job."""
        settings = self.settings_store.load()
        model = self._vision_model(settings)
        if not model:
            try:
                upload.unlink(missing_ok=True)
            except OSError:
                pass
            raise DocumentError(
                "No vision model is available. Load Qwen3.5 9B or Qwen3-VL 4B in "
                "the Models view, then select it in Chat."
            )
        suffix = Path(filename or upload.name).suffix.lower()
        if suffix != ".pdf":
            try:
                upload.unlink(missing_ok=True)
            except OSError:
                pass
            raise DocumentError("only PDF files can be analysed page by page")
        try:
            import pypdfium2 as pdfium  # noqa: F401
        except ImportError as exc:
            try:
                upload.unlink(missing_ok=True)
            except OSError:
                pass
            raise DocumentError(
                "PDF rendering is not installed in this build (pypdfium2/Pillow missing)."
            ) from exc

        job_id = new_id()
        clean = Path(filename or upload.name).name[:180] or "document.pdf"
        job = DocumentJob(
            id=job_id,
            filename=clean,
            path=str(upload),
            title=clean.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip() or clean,
            model=model,
        )
        with self._lock:
            self._jobs[job_id] = job
            self._save_job(job)
            thread = threading.Thread(target=self._run, args=(job,), name=f"doc-{job_id}", daemon=True)
            self._threads[job_id] = thread
        thread.start()
        self._emit(job)
        return job.public()

    def _save_job(self, job: DocumentJob) -> None:
        job.updated_at = now_ms()
        try:
            with self.db.write() as c:
                c.execute(
                    """INSERT INTO document_jobs(id, filename, path, title, model, state,
                           summary_id, pages_total, pages_done, error, created_at, updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                       ON CONFLICT(id) DO UPDATE SET
                           state=excluded.state, summary_id=excluded.summary_id,
                           pages_total=excluded.pages_total, pages_done=excluded.pages_done,
                           error=excluded.error, updated_at=excluded.updated_at""",
                    (
                        job.id, job.filename, job.path, job.title, job.model, job.state,
                        job.summary_id, job.pages_total, job.pages_done,
                        (job.error or "")[:1000], job.created_at, job.updated_at,
                    ),
                )
        except Exception:
            pass

    # ------------------------------------------------------------------ worker
    def _run(self, job: DocumentJob) -> None:
        settings = self.settings_store.load()
        try:
            pdf = self._get_pdf(job.path)
            total = len(pdf)
            if total <= 0:
                raise DocumentError("this PDF has no pages")
            # Every page is analysed. There is deliberately no page cap: a large
            # document is resumable, so stopping at an arbitrary page loses value.
            job.pages_total = total
        except DocumentError as exc:
            self._release_pdf(job.path)
            self._fail(job, str(exc))
            return
        except Exception as exc:
            self._release_pdf(job.path)
            self._fail(job, f"could not open the PDF ({type(exc).__name__}: {exc})")
            return

        # One page per call is the accuracy setting, not a preference.
        step = 1
        job.batches_total = job.pages_total
        if job.state != "running":
            job.state = "running"
        log.info(
            "document %s started: %r, %d pages, model %s",
            job.id, job.filename, job.pages_total, job.model,
        )
        self._save_job(job)
        self._emit(job)

        try:
            if not job.summary_id:
                job.summary_id = store.insert_summary(
                    self.db,
                    title=f"Document: {job.title}"[:200],
                    body=self._status_body(job, None),
                    topic_slug="documents",
                    kind="document",
                    salience=0.72,
                    confidence=0.8,
                    source="document",
                    entities=["document", job.title],
                    embed_dim=settings.embed_dim,
                )
                self._save_job(job)
            elif self._pages_done(job.summary_id) == 0:
                # Only reset the body when nothing has been analysed yet. A
                # resume must never overwrite a partial summary with a fresh
                # "Analysis in progress" placeholder.
                store.update_summary_body(
                    self.db, job.summary_id, self._status_body(job, None),
                    title=f"Document: {job.title}", embed_dim=settings.embed_dim,
                )
        except Exception as exc:
            self._fail(job, f"could not create the memory entry ({type(exc).__name__}: {exc})")
            return

        completed = self._pages_done(job.summary_id)
        job.pages_done = completed
        self._save_job(job)
        self._emit(job)

        try:
            for start in range(completed + 1, job.pages_total + 1, step):
                if job.cancel.is_set():
                    break
                if job.pause.is_set():
                    job.state = "paused"
                    self._save_job(job)
                    self._emit(job)
                    while job.pause.is_set() and not job.cancel.is_set():
                        job.pause.wait(timeout=0.25)
                    if job.cancel.is_set():
                        break
                    job.state = "running"
                    self._save_job(job)
                    self._emit(job)
                end = min(job.pages_total, start + step - 1)
                # Fast path: a born-digital page is read through the layout-aware
                # extractor (questions, headings, tables, equations, figures) and
                # stored as structured Markdown. A page whose text layer cannot
                # carry it (a scan) is transcribed from the image; a good page
                # with drawings gets a short visual pass for the drawings only,
                # so the reliable text layer is never thrown away.
                extracted = self._extract_text(
                    job.path, start, end, vision_mode=settings.document_vision_mode
                )
                parser_mode = (settings.document_vision_mode or "auto").strip().lower()
                if parser_mode == "vgsp":
                    extracted = self._vgsp_pass(settings, job, start, end, extracted)
                text = extracted.markdown
                source = "text"
                # VGSP already described the figures on a native page, so the
                # expensive whole-page picture pass is redundant there.
                vgsp_handled = parser_mode == "vgsp" and extracted.native
                if vgsp_handled:
                    source = "text+vgsp"
                # A broken math text layer needs a full re-read, not the short
                # "add what is missing" pass: the native characters are wrong,
                # so only the page image has the real inequality/equation.
                force_full = bool(extracted.math_garbled)
                if (extracted.needs_vision and not vgsp_handled) or force_full:
                    images = self._render_pages(job.path, start, end, settings.document_dpi)
                    if not images:
                        raise DocumentError(f"could not render pages {start}-{end}")
                    if force_full:
                        try:
                            text = self._vision_batch(
                                settings, job.model, job.title, start, end, images
                            )
                            source = "vision-math"
                        except DocumentError:
                            # Keep the native reading rather than fail the job;
                            # the visual notes pass still repairs what it can.
                            notes = self._vision_notes(
                                settings, job.model, job.title, start, images[0], text
                            )
                            if notes and "nothing missing" not in notes.lower():
                                text = f"{text}\n\n**Visual notes.** {notes}"
                            source = "text+vision"
                    elif extracted.native and text.strip():
                        notes = self._vision_notes(
                            settings, job.model, job.title, start, images[0], text
                        )
                        if notes and "nothing missing" not in notes.lower():
                            text = f"{text}\n\n**Visual notes.** {notes}"
                        source = "text+vision"
                    else:
                        text = self._vision_batch(
                            settings, job.model, job.title, start, end, images
                        )
                        source = "vision"
                self._store_pages(
                    job, start, end, text, settings.embed_dim,
                    layouts={page_no: page.layout_json() for page_no, page in extracted.pages.items()},
                )
                job.pages_done = end
                job.batches_done = (end + step - 1) // step
                job.state = "running"
                self._save_job(job)
                self._emit(job)
                self._log_page(job, start, end, source, text)

            if job.cancel.is_set() or job.pause.is_set():
                job.state = "interrupted" if self._closing else (
                    "paused" if job.pause.is_set() else "cancelled"
                )
                self._write_partial(job, settings, final=False)
                self._save_job(job)
                self._emit(job)
                return

            self._build_sections(job, settings)
            final = self._compose_overview(job, settings, partial=False)
            job.final = final
            body = self._compose_body(job, final)
            store.update_summary_body(
                self.db, job.summary_id, body,
                title=f"Document: {job.title}", embed_dim=settings.embed_dim,
            )
            try:
                semantic.index_summary(
                    self.db, settings, job.summary_id, f"Document: {job.title}", body
                )
            except Exception:
                pass
            job.state = "done"
            job.error = ""
            log.info("document %s done: %d/%d pages", job.id, job.pages_done, job.pages_total)
            self._save_job(job)
            self._emit(job)
        except Exception as exc:
            job.error = f"{type(exc).__name__}: {exc}"[:1000]
            log.warning(
                "document %s failed at page %d/%d: %s",
                job.id, job.pages_done, job.pages_total, job.error,
            )
            pages = self._pages_done(job.summary_id)
            try:
                if job.summary_id and pages:
                    self._build_sections(job, settings)
                    self._write_partial(job, settings, final=False)
                elif job.summary_id:
                    store.delete_summary(self.db, job.summary_id)
                    job.summary_id = ""
            except Exception:
                pass
            job.state = "error"
            self._save_job(job)
            self._emit(job)
        finally:
            # Release the cached PDF handle before the file can be deleted so
            # Windows does not keep a lock on the uploaded document.
            self._release_pdf(job.path)
            with self._lock:
                self._threads.pop(job.id, None)
            if job.state == "done" and not settings.document_keep_pages:
                try:
                    Path(job.path).unlink(missing_ok=True)
                except OSError:
                    pass

    # ------------------------------------------------------------------ pages
    def _log_page(
        self, job: DocumentJob, first: int, last: int, source: str, text: str
    ) -> None:
        """One line per analysed page so a running job is legible in the log.

        The user can watch the upload progress without reading the database:
        which page was read, whether it came from the text layer or vision, how
        much text it produced and how far the job has got.
        """
        chars = len(text or "")
        log.info(
            "document %s page %s-%s via %s: %d chars (%d/%d pages)",
            job.id, first, last, source, chars, job.pages_done, job.pages_total,
        )

    def _running_furniture_for(self, path: str, pdf) -> set[str]:
        """Running headers/footers for one document, sampled once and cached.

        Furniture removal keeps repeating page numbers and "Page N of M" lines
        out of the per-page text so they are not stored as content.
        """
        key = str(path)
        with self._lock:
            cached = self._running_cache.get(key)
        if cached is not None:
            return cached
        sample: dict[int, list] = {}
        total = len(pdf)
        step = max(1, total // 24)
        for page_no in range(1, total + 1, step):
            try:
                sample[page_no] = read_page(pdf, page_no).lines
            except Exception:
                continue
        if total > 2:
            for page_no in (1, total):
                try:
                    sample[page_no] = read_page(pdf, page_no).lines
                except Exception:
                    pass
        running = furniture(sample)
        with self._lock:
            self._running_cache[key] = running
        return running

    def _extract_text(
        self, path: str, first: int, last: int, *, vision_mode: str = "auto"
    ) -> PageExtract:
        """Read pages through the native layout extractor.

        Each page is split into typed blocks (question, heading, table, equation,
        figure, text) and rendered as structured Markdown. A page with a good
        text layer is kept even when it has drawings: the caller only adds a
        short visual pass for the drawings. A page whose text layer cannot
        carry it (a scan, a chart sheet) is marked ``native=False`` and read
        entirely from the image. Reusing the already-open document avoids
        reopening the file once per page.
        """
        try:
            pdf = self._get_pdf(path)
        except Exception:
            return PageExtract(native=False, needs_vision=True)
        running = self._running_furniture_for(path, pdf)
        parts: list[str] = []
        pages: dict[int, PageResult] = {}
        needs = False
        math_garbled = False
        try:
            for index in range(first - 1, last):
                page_no = index + 1
                try:
                    layout = read_page(pdf, page_no)
                except Exception:
                    # Cannot read this page natively: let vision handle it.
                    return PageExtract(native=False, needs_vision=True)
                blocks = blocks_for(layout, running)
                markdown = render_markdown(blocks)
                if not markdown.strip() and layout.lines:
                    # No confidence in the structure: keep the ordered text so
                    # nothing is silently lost.
                    markdown = "\n".join(
                        ln.text for ln in layout.lines if not is_furniture(ln, running, layout)
                    )
                result = PageResult(
                    page_no=page_no,
                    markdown=markdown,
                    source="native",
                    blocks=blocks,
                    flags=flags_for(layout, blocks),
                )
                pages[page_no] = result
                if needs_vision(result, vision_mode):
                    needs = True
                if bool((result.flags or {}).get("math_garbled")):
                    math_garbled = True
                parts.append(markdown)
        except Exception:
            return PageExtract(native=False, needs_vision=True)
        combined = "\n\n".join(part for part in parts if part.strip()).strip()
        if not combined:
            return PageExtract(native=False, needs_vision=True)
        if needs and len(combined) < MIN_TEXT_LAYER_CHARS:
            # Too little text to be trusted: read the whole page from the image.
            return PageExtract(native=False, needs_vision=True)
        return PageExtract(
            markdown=combined, needs_vision=needs, native=True, pages=pages,
            math_garbled=math_garbled,
        )

    def _vgsp_pass(
        self,
        settings: Settings,
        job: DocumentJob,
        first: int,
        last: int,
        extracted: PageExtract,
    ) -> PageExtract:
        """Delta-vision pass: describe only regions the text layer did not cover.

        The native reading is kept; figures found in the leftover raster become
        blocks with a caption and provenance. Any per-page failure leaves that
        page on the native path, so VGSP can only add detail, never lose text.
        """
        if not extracted.pages:
            return extracted
        changed = False
        for page_no in sorted(extracted.pages):
            page = extracted.pages[page_no]
            try:
                images = self._render_pages(
                    job.path, page_no, page_no, settings.document_dpi
                )
            except Exception:
                continue
            if not images:
                continue
            try:
                crops = vgsp.plan_crops(images[0], page.blocks)
            except Exception:
                crops = []
            if not crops:
                continue
            descriptions: list[dict | None] = []
            for crop in crops:
                crop_image = vgsp.crop_bytes(images[0], crop["bbox"])
                if not crop_image:
                    descriptions.append(None)
                    continue
                descriptions.append(
                    self._vision_crop(settings, job.model, page_no, crop_image)
                )
            if not any(descriptions):
                continue
            extracted.pages[page_no] = vgsp.attach_figures(page, crops, descriptions)
            changed = True
        if not changed:
            return extracted
        combined = "\n\n".join(
            extracted.pages[page_no].markdown
            for page_no in sorted(extracted.pages)
            if extracted.pages[page_no].markdown.strip()
        ).strip()
        return PageExtract(
            markdown=combined or extracted.markdown,
            needs_vision=extracted.needs_vision,
            native=extracted.native,
            pages=extracted.pages,
        )

    def _pages_done(self, document_id: str) -> int:
        """Number of contiguous pages stored from page 1 upward.

        Using MAX(page_no) would silently skip a gap if a write was interrupted
        between pages. Counting the contiguous prefix makes resume re-process
        the first missing page instead of skipping it.
        """
        if not document_id:
            return 0
        with self.db.read() as c:
            rows = c.execute(
                "SELECT page_no FROM document_pages WHERE document_id=? ORDER BY page_no",
                (document_id,),
            ).fetchall()
        done = 0
        for row in rows:
            if int(row["page_no"]) != done + 1:
                break
            done += 1
        return done

    def _status_body(self, job: DocumentJob, final: str | None) -> str:
        """Honest summary body: never claims more than the pages actually stored."""
        done = max(0, int(job.pages_done or 0))
        total = max(0, int(job.pages_total or 0))
        state = job.state or "queued"
        if final:
            overview = final
        elif done == 0:
            overview = "_Analysis in progress. No pages have been stored yet._"
        elif total and done < total:
            overview = (
                f"_Partial analysis: {done} of {total} pages. "
                f"Pages {done + 1}-{total} have not been analysed yet._"
            )
        else:
            overview = f"_{done} pages analysed._"
        return (
            f"# Document: {job.title}\n"
            f"Source: {job.filename} ({total or '?'} pages). "
            f"Analysed page by page with the local vision model.\n\n"
            f"## Status\n{state}; {done} of {total or '?'} pages stored.\n\n"
            f"## Overview\n{overview}\n"
        )

    def _write_partial(self, job: DocumentJob, settings: Settings, *, final: bool) -> None:
        """Persist an honest partial body after cancel/pause/error.

        This never calls the full-document consolidation prompt. It summarises
        only the completed pages and states the page ranges that are missing,
        so a cancelled job cannot present invented content.
        """
        if not job.summary_id:
            return
        pages = self._pages_done(job.summary_id)
        if pages <= 0:
            return
        body = self._compose_partial(job, settings, pages)
        store.update_summary_body(
            self.db, job.summary_id, body,
            title=f"Document: {job.title}", embed_dim=settings.embed_dim,
        )
        try:
            semantic.index_summary(
                self.db, settings, job.summary_id, f"Document: {job.title}", body
            )
        except Exception:
            pass

    def _compose_partial(self, job: DocumentJob, settings: Settings, pages: int) -> str:
        notes: list[tuple[int, int, str]] = []
        with self.db.read() as c:
            rows = c.execute(
                """SELECT level, ordinal, page_from, page_to, summary
                   FROM document_sections WHERE document_id=? AND level=1
                   ORDER BY ordinal""",
                (job.summary_id,),
            ).fetchall()
        notes = [(int(r["page_from"]), int(r["page_to"]), r["summary"]) for r in rows]
        if not notes:
            with self.db.read() as c:
                rows = c.execute(
                    "SELECT page_no, text FROM document_pages WHERE document_id=? "
                    "ORDER BY page_no LIMIT 40",
                    (job.summary_id,),
                ).fetchall()
            notes = [(int(r["page_no"]), int(r["page_no"]), r["text"]) for r in rows]
        text = "\n\n".join(f"### Pages {a}-{b}\n{t}" for a, b, t in notes)[:60_000]
        prompt = PARTIAL_PROMPT.format(
            done=pages, total=max(job.pages_total, pages), notes=text
        )
        out = self._ask_text(settings, job.model, prompt, max_tokens=900)
        header = (
            f"# Document: {job.title}\n"
            f"Source: {job.filename} ({job.pages_total} pages). "
            f"Partial analysis: {pages} of {job.pages_total} pages; state {job.state}.\n\n"
            "## Overview\n"
        )
        if out:
            return header + out + "\n"
        missing = (
            f"\n\n_Missing pages: {pages + 1}-{job.pages_total}._"
            if job.pages_total > pages
            else ""
        )
        return header + text[:20_000] + missing + "\n"

    def _store_pages(
        self,
        job: DocumentJob,
        first: int,
        last: int,
        text: str,
        embed_dim: int,
        layouts: dict[int, str] | None = None,
    ) -> None:
        pieces = _split_page_text(text, first, last)
        layouts = layouts or {}
        tree_id = ""
        if self.trees is not None:
            try:
                tree_id = tree.get_or_create_tree(
                    self.db,
                    kind="document",
                    ref_id=job.summary_id,
                    title=job.title,
                )
                # Re-parsing overwrites these page chunks, so any parent that
                # already consumed them is stale. Invalidate once before the
                # batch; the kick below rebuilds parents from the new leaves.
                if tree.has_chunks(
                    self.db,
                    tree_id,
                    [f"page:{page_no}" for page_no in range(first, last + 1)],
                ):
                    tree.reset_rollup(self.db, tree_id)
            except Exception:
                tree_id = ""
        with self.db.write() as c:
            prev_summary = ""
            row = c.execute(
                "SELECT note FROM document_page_notes WHERE document_id=? AND page_no=?",
                (job.summary_id, first - 1),
            ).fetchone()
            if row:
                prev_summary = str(row["note"] or "")
            for page_no in range(first, last + 1):
                page_text = pieces.get(page_no, "").strip()
                if not page_text:
                    continue
                c.execute(
                    """INSERT INTO document_pages(document_id, page_no, text, tokens, layout, created_at)
                       VALUES(?,?,?,?,?,?)
                       ON CONFLICT(document_id, page_no) DO UPDATE SET
                           text=excluded.text, tokens=excluded.tokens,
                           layout=excluded.layout, created_at=excluded.created_at""",
                    (
                        job.summary_id, page_no, page_text, estimate_tokens(page_text),
                        layouts.get(page_no) or "{}", now_ms(),
                    ),
                )
                # Append-only rolling note: page N carries page N-1's note so a
                # later summary does not need to re-read pages 1..N-1.
                c.execute(
                    """INSERT INTO document_page_notes(document_id, page_no, note, prev_summary,
                           tokens, complete, created_at)
                       VALUES(?,?,?,?,?,?,?)
                       ON CONFLICT(document_id, page_no) DO UPDATE SET
                           note=excluded.note, prev_summary=excluded.prev_summary,
                           tokens=excluded.tokens, complete=excluded.complete,
                           created_at=excluded.created_at""",
                    (
                        job.summary_id, page_no, page_text,
                        prev_summary if prev_summary else None,
                        estimate_tokens(page_text), 1, now_ms(),
                    ),
                )
                prev_summary = page_text
        for page_no in range(first, last + 1):
            page_text = pieces.get(page_no, "").strip()
            if not page_text:
                continue
            try:
                store.put_embedding(
                    self.db,
                    "document_page",
                    f"{job.summary_id}:{page_no}",
                    "hash",
                    embed(page_text[:2000], embed_dim),
                )
            except Exception:
                pass
            if self.trees is not None:
                try:
                    treebuild.append_document_page(
                        self.db,
                        document_id=job.summary_id,
                        page_no=page_no,
                        text=page_text,
                        title=job.title,
                    )
                except Exception:
                    pass
        if self.trees is not None and tree_id:
            try:
                self.trees.kick(tree_id)
            except Exception:
                pass

    def _build_sections(self, job: DocumentJob, settings: Settings) -> None:
        if not job.summary_id or not job.pages_total:
            return
        with self.db.read() as c:
            rows = c.execute(
                "SELECT page_no, text FROM document_pages WHERE document_id=? ORDER BY page_no",
                (job.summary_id,),
            ).fetchall()
        if not rows:
            return
        by_page = {int(r["page_no"]): r["text"] for r in rows}
        sections: list[tuple[int, int, int, str]] = []
        ordinal = 0
        for start in range(1, job.pages_total + 1, SECTION_PAGES):
            end = min(job.pages_total, start + SECTION_PAGES - 1)
            collected = [
                (n, by_page[n]) for n in range(start, end + 1) if by_page.get(n)
            ]
            if not collected:
                continue
            # One line per page, so a section covers every page in its range.
            summary = _section_summary(
                start,
                end,
                [text for _, text in collected],
                pages=[page for page, _ in collected],
            )
            sections.append((1, ordinal, start, end, summary))
            ordinal += 1
        # A second level keeps very long documents navigable without a giant map.
        if len(sections) > SECTION_GROUP:
            group_ordinal = 0
            for index in range(0, len(sections), SECTION_GROUP):
                group = sections[index : index + SECTION_GROUP]
                start = group[0][2]
                end = group[-1][3]
                text = _section_summary(
                    start, end, [g[4] for g in group], limit=0
                )
                sections.append((2, group_ordinal, start, end, text))
                group_ordinal += 1

        with self.db.write() as c:
            c.execute("DELETE FROM document_sections WHERE document_id=?", (job.summary_id,))
            for level, ordinal, start, end, summary in sections:
                c.execute(
                    """INSERT INTO document_sections(document_id, ordinal, level, page_from,
                           page_to, summary, tokens, created_at)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (
                        job.summary_id, ordinal, level, start, end, summary,
                        estimate_tokens(summary), now_ms(),
                    ),
                )
        for level, ordinal, start, end, summary in sections:
            try:
                store.put_embedding(
                    self.db,
                    "document_section",
                    f"{job.summary_id}:{level}:{ordinal}",
                    "hash",
                    embed(summary, settings.embed_dim),
                )
            except Exception:
                pass
        job.batches_done = job.batches_total
        self._save_job(job)

    # ------------------------------------------------------------------ summaries
    def _compose_overview(
        self, job: DocumentJob, settings: Settings, *, partial: bool = False
    ) -> str:
        """Overview built from completed children only, never a fresh rewrite.

        The previous implementation asked the model to consolidate the *whole*
        document in one prompt on every run. That single lossy pass was the
        hallucination source. Now the overview is the tree's active roots: each
        group of three completed children was summarised once, at the moment it
        completed, and nothing is ever re-derived from a summary of a summary of
        the whole document.
        """
        if partial:
            return self._compose_partial(job, settings, self._pages_done(job.summary_id))
        covered: set[int] = set()
        parts: list[str] = []
        if self.trees is not None and job.summary_id:
            try:
                doc_tree = tree.tree_by_ref(
                    self.db, kind="document", ref_id=job.summary_id
                )
                if doc_tree:
                    detail = tree.outline(self.db, str(doc_tree["id"]))
                    roots = [
                        node for node in detail.get("nodes", [])
                        if not node.get("parent") and node.get("summary")
                    ]
                    roots.sort(
                        key=lambda n: (int(n.get("degree") or 0), int(n.get("ordinal") or 0))
                    )
                    for node in roots:
                        parts.append(str(node["summary"]))
                        low, high = node.get("page_from"), node.get("page_to")
                        if low is not None and high is not None:
                            covered.update(range(int(low), int(high) + 1))
            except Exception:
                parts = []
        # Pages not yet rolled into a node are appended verbatim, so every
        # completed page appears exactly once and nothing is invented.
        with self.db.read() as c:
            rows = c.execute(
                """SELECT page_no, note FROM document_page_notes
                   WHERE document_id=? ORDER BY page_no""",
                (job.summary_id,),
            ).fetchall()
        loose = [r for r in rows if int(r["page_no"]) not in covered]
        if loose:
            parts.append(
                "\n\n".join(
                    f"**Page {int(r['page_no'])}.** {r['note']}" for r in loose
                )
            )
        if parts:
            return "\n\n".join(part for part in parts if part.strip())
        return "_No page text was produced._"

    def _ask_text(self, settings: Settings, model: str, prompt: str, *, max_tokens: int) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = api_url(settings.upstream_base_url, "chat/completions")
        try:
            with self._client(settings) as client, MODEL_GATE.hold():
                response = client.post(url, json=payload)
            if response.status_code >= 400:
                return ""
            content = response.json()["choices"][0]["message"].get("content") or ""
            return str(content).strip()[:16_000]
        except Exception:
            return ""

    def _compose_body(self, job: DocumentJob, final: str) -> str:
        with self.db.read() as c:
            rows = c.execute(
                """SELECT level, ordinal, page_from, page_to, summary
                   FROM document_sections WHERE document_id=?
                   ORDER BY level ASC, ordinal ASC""",
                (job.summary_id,),
            ).fetchall()
        top = [r for r in rows if int(r["level"]) == 1]
        parts = [
            f"# Document: {job.title}",
            f"Source: {job.filename} ({job.pages_total} pages). "
            "Analysed page by page with the local vision model. "
            f"{len(top)} section summaries and every page are stored and searchable.",
            "## Overview",
            final or "_No overview was produced._",
            "",
            "## Page map",
        ]
        shown = 0
        for row in top:
            summary = " ".join(str(row["summary"]).split())[:600]
            parts.append(f"- Pages {int(row['page_from'])}-{int(row['page_to'])}: {summary}")
            shown += 1
        body = "\n".join(parts)
        if len(body) > MAX_BODY_CHARS:
            body = body[: MAX_BODY_CHARS - 40] + "\n… page map truncated"
        return body

    def _fail(self, job: DocumentJob, message: str) -> None:
        job.state = "error"
        job.error = message[:1000]
        self._save_job(job)
        self._emit(job)

    def _emit(self, job: DocumentJob) -> None:
        if not self.publish:
            return
        try:
            self.publish("document_job", job.public())
        except Exception:
            pass

    # ------------------------------------------------------------------ helpers
    def _vision_model(self, settings: Settings) -> str:
        preferred = str(settings.chat_model or "").strip()
        entries = [*CATALOG, *load_custom_models(self.paths)]
        candidates: list[dict] = []
        for entry in entries:
            if entry.get("task") != "text_generation" or not entry.get("vision"):
                continue
            if entry.get("custom"):
                if entry.get("role_status") != "assigned":
                    continue
                if self.models is not None and not self.models.installed(entry):
                    continue
            candidates.append(entry)
        if not candidates:
            return ""

        served: set[str] = set()
        if self.models is not None:
            try:
                served = self.models.served_ids()
            except Exception:  # pragma: no cover - never block analysis on status
                served = set()

        preferred_entry = next((e for e in candidates if e["id"] == preferred), None)
        # The saved chat model is authoritative while OVMS can actually serve it.
        if preferred_entry is not None and (not served or preferred in served):
            return preferred
        # Otherwise use a vision model OVMS is serving, so a deleted or unloaded
        # model cannot make every document job fail with a MediaPipe 404.
        for entry in candidates:
            if entry["id"] in served:
                return entry["id"]
        if preferred_entry is not None:
            return preferred
        return candidates[0]["id"]

    def _client(self, settings: Settings) -> httpx.Client:
        return httpx.Client(
            timeout=httpx.Timeout(600.0, connect=5.0, write=60.0),
            trust_env=False,
        )

    def _get_pdf(self, path: str):
        """Open a PDF once per path and reuse it across pages.

        Reopening the file for every page is pure overhead on a large document
        and holds no accuracy benefit. Each analysed upload has a unique path, so
        one cached handle per path is never shared between jobs.
        """
        import pypdfium2 as pdfium

        key = str(path)
        with self._lock:
            pdf = self._pdf_docs.get(key)
            if pdf is None:
                pdf = pdfium.PdfDocument(key)
                self._pdf_docs[key] = pdf
            return pdf

    def _release_pdf(self, path: str) -> None:
        with self._lock:
            pdf = self._pdf_docs.pop(str(path), None)
        if pdf is not None:
            try:
                pdf.close()
            except Exception:
                pass

    def _render_pages(self, path: str, first: int, last: int, dpi: int) -> list[bytes]:
        images: list[bytes] = []
        pdf = self._get_pdf(path)
        for index in range(first - 1, last):
            page = pdf[index]
            bitmap = None
            pil = None
            try:
                bitmap = page.render(scale=max(1.0, dpi / 72.0))
                pil = bitmap.to_pil().convert("RGB")
                buffer = io.BytesIO()
                pil.save(buffer, format="JPEG", quality=84, optimize=True)
                images.append(buffer.getvalue())
            finally:
                if pil is not None:
                    pil.close()
                if bitmap is not None:
                    bitmap.close()
                page.close()
        return images

    def _vision_batch(
        self,
        settings: Settings,
        model: str,
        title: str,
        first: int,
        last: int,
        images: list[bytes],
    ) -> str:
        parts: list[dict] = [
            {"type": "text", "text": BATCH_PROMPT.format(title=title, first=first, last=last)}
        ]
        for image in images:
            encoded = base64.b64encode(image).decode("ascii")
            parts.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
            )
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM},
                {"role": "user", "content": parts},
            ],
            "temperature": 0.2,
            "max_tokens": 1600,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = api_url(settings.upstream_base_url, "chat/completions")
        with self._client(settings) as client, MODEL_GATE.hold():
            response = client.post(url, json=payload)
        if response.status_code >= 400:
            detail = response.text[:400]
            if "ediapipe graph definition" in detail or "graph definition with requested name" in detail:
                raise DocumentError(
                    f"{model} is not loaded in the local model server, so pages "
                    f"{first}-{last} could not be analysed. Load {model} in Models, "
                    "or choose a loaded vision model in Chat."
                )
            raise DocumentError(
                f"the model server rejected pages {first}-{last} "
                f"(HTTP {response.status_code}): {detail}"
            )
        try:
            data = response.json()
            content = data["choices"][0]["message"].get("content") or ""
        except Exception as exc:
            raise DocumentError(f"the model returned an unreadable answer ({type(exc).__name__})") from exc
        text = str(content).strip()
        if not text:
            raise DocumentError(f"the model returned an empty analysis for pages {first}-{last}")
        return text

    def _vision_notes(
        self,
        settings: Settings,
        model: str,
        title: str,
        page_no: int,
        image: bytes,
        native: str,
    ) -> str:
        """Short visual pass over a page whose native text is already good.

        The text layer carries the prose, so the model only has to describe the
        diagrams and repair tables/equations. The output is deliberately capped:
        this must stay cheaper than transcribing the page again.
        """
        encoded = base64.b64encode(image).decode("ascii")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": HYBRID_PROMPT.format(
                                page=page_no, title=title, native=native[:6000]
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                },
            ],
            "temperature": 0.2,
            "max_tokens": 700,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = api_url(settings.upstream_base_url, "chat/completions")
        try:
            with self._client(settings) as client, MODEL_GATE.hold():
                response = client.post(url, json=payload)
            if response.status_code >= 400:
                return ""
            content = response.json()["choices"][0]["message"].get("content") or ""
        except Exception:
            return ""
        return str(content).strip()[:8000]

    def _vision_crop(
        self, settings: Settings, model: str, page_no: int, image: bytes
    ) -> dict | None:
        """Describe one VGSP crop. Returns ``None`` when the model is unavailable.

        A crop is cheap and small, so a failure here must never fail the whole
        page: the native text stays and only the figure description is skipped.
        """
        encoded = base64.b64encode(image).decode("ascii")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": VISION_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": VGSP_CROP_PROMPT.format(page=page_no),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                },
            ],
            "temperature": 0.1,
            "max_tokens": 500,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        url = api_url(settings.upstream_base_url, "chat/completions")
        try:
            with self._client(settings) as client, MODEL_GATE.hold():
                response = client.post(url, json=payload)
            if response.status_code >= 400:
                return None
            content = response.json()["choices"][0]["message"].get("content") or ""
        except Exception:
            return None
        return vgsp.parse_description(str(content)) or None


def _split_page_text(text: str, first: int, last: int) -> dict[int, str]:
    """Split a multi-page vision answer into per-page notes when possible."""
    if first == last:
        return {first: text}
    matches = list(re.finditer(r"(?im)^\s*(?:#{1,6}\s*)?page\s+(\d+)\b.*$", text))
    if not matches:
        return {first: text}
    pieces: dict[int, str] = {}
    for index, match in enumerate(matches):
        page_no = int(match.group(1))
        if page_no < first or page_no > last:
            continue
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            pieces[page_no] = body
    return pieces or {first: text}


def _section_summary(
    start: int,
    end: int,
    texts: list[str],
    *,
    pages: list[int] | None = None,
    limit: int = MAX_SECTION_CHARS,
) -> str:
    """A section note that represents every page in the range.

    The old version joined the first 420 characters of each page and then cut
    the whole result at 2 200 characters, so a later page in the range could
    disappear completely. Each page now gets its own line, and truncation is
    per line rather than a global cut.
    """
    lines: list[str] = []
    for index, text in enumerate(texts):
        cleaned = " ".join((text or "").split())
        if not cleaned:
            continue
        label = f"Page {pages[index]}: " if pages and index < len(pages) else ""
        lines.append(label + cleaned[:1200])
    body = "\n".join(lines)
    if limit and len(body) > limit:
        body = body[:limit].rstrip() + " \u2026"
    return f"Pages {start}-{end}:\n{body}"


def _page_text(path: str, first: int, last: int) -> str | None:
    """Extract text from a PDF's text layer for pages ``first``..``last``.

    Returns the combined text when it is substantial enough to classify, or
    ``None`` when the layer is missing/too sparse and a vision pass is required.
    This is the fast path: a born-digital PDF never needs a vision call.
    """
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path)
        parts: list[str] = []
        try:
            for index in range(first - 1, last):
                page = pdf[index]
                textpage = None
                try:
                    textpage = page.get_textpage()
                    parts.append(textpage.get_text_range())
                except Exception:
                    parts.append("")
                finally:
                    if textpage is not None:
                        try:
                            textpage.close()
                        except Exception:
                            pass
                    try:
                        page.close()
                    except Exception:
                        pass
        finally:
            try:
                pdf.close()
            except Exception:
                pass
        combined = "\n".join(part.strip() for part in parts if part.strip()).strip()
        # Below this threshold the layer is usually just a page number or a
        # watermark, which cannot carry a classification, so use vision instead.
        return combined if len(combined) >= MIN_TEXT_LAYER_CHARS else None
    except Exception:
        return None
