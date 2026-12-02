"""One local model, one generation at a time.

Every path that reaches the OpenAI-compatible model takes this gate: the chat
gateway (asyncio handlers) and the background document/memory workers (plain
threads). A process-wide ``threading.Lock`` is the only primitive that both can
share, so it is used here instead of ``asyncio.Lock``.

Async callers never block the event loop: they try a non-blocking acquire and
yield between attempts. That keeps cancellation safe (an interrupted request can
never leave the gate held by a dead worker).
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Iterator


class ModelGateTimeout(Exception):
    """The gate was still held when the caller's wait expired."""

    def __init__(self, waited: float) -> None:
        super().__init__(f"local model busy for {waited:.0f}s")
        self.waited = waited


class ModelGate:
    def __init__(self) -> None:
        self._lock = threading.Lock()

    def acquire(self, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._lock.acquire()
        return self._lock.acquire(timeout=max(0.0, timeout))

    def release(self) -> None:
        self._lock.release()

    @property
    def locked(self) -> bool:
        return self._lock.locked()

    @contextmanager
    def hold(self, timeout: float | None = None) -> Iterator[None]:
        """Blocking acquisition for worker threads."""
        if not self.acquire(timeout):
            raise ModelGateTimeout(timeout or 0)
        try:
            yield
        finally:
            self.release()


MODEL_GATE = ModelGate()
