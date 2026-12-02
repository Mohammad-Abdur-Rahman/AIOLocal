from __future__ import annotations

import asyncio
from types import SimpleNamespace

from aiolocal.gateway import ModelBusy, acquire_model_slot
from aiolocal.modelgate import MODEL_GATE


def test_async_callers_serialise():
    ctx = SimpleNamespace(settings=SimpleNamespace(model_queue_timeout_seconds=0))

    async def scenario() -> bool:
        lease = await acquire_model_slot(ctx)
        blocked = False
        try:
            await acquire_model_slot(ctx)
        except ModelBusy:
            blocked = True
        finally:
            lease.release()
        again = await acquire_model_slot(ctx)
        again.release()
        return blocked

    assert asyncio.run(scenario()) is True


def test_gateway_answers_503_when_model_is_busy(env):
    ctx = env["app"].state.ctx
    previous = ctx.settings.model_queue_timeout_seconds
    ctx.settings.model_queue_timeout_seconds = 0
    assert MODEL_GATE.acquire(0)
    try:
        response = env["client"].post(
            "/v1/chat/completions",
            headers={"X-AIO-Token": env["token"]},
            json={
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            },
        )
    finally:
        MODEL_GATE.release()
        ctx.settings.model_queue_timeout_seconds = previous

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "model_busy"
    assert "already answering" in body["error"]["message"]
