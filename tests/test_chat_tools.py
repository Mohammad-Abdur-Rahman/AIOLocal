from __future__ import annotations

import json

from aiolocal import chattools, tools
from aiolocal.llm import UpstreamError


def _frame(delta: dict, finish: str | None = None) -> bytes:
    body = {
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode("utf-8")


class FakeStream:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.closed = False

    async def aiter_bytes(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def _sse(*frames: bytes) -> list[bytes]:
    return [*frames, b"data: [DONE]\n\n"]


def _text_stream(text: str) -> list[bytes]:
    return _sse(
        _frame({"role": "assistant"}),
        _frame({"content": text}),
        _frame({}, "stop"),
    )


def _tool_stream(name: str, arguments: str) -> list[bytes]:
    return _sse(
        _frame({"role": "assistant"}),
        _frame(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                ]
            }
        ),
        _frame({}, "tool_calls"),
    )


def test_specs_follow_the_checklist(env):
    ctx = env["app"].state.ctx
    conversation = "a" * 32

    names = [spec["function"]["name"] for spec in chattools.specs(ctx, conversation)]
    assert "memory_search" in names

    tools.set_state(ctx.db, conversation, "memory", "soft_off")
    names = [spec["function"]["name"] for spec in chattools.specs(ctx, conversation)]
    assert "memory_search" not in names


def test_specs_respect_the_global_switch(env):
    ctx = env["app"].state.ctx
    previous = ctx.settings.chat_tools_enabled
    ctx.settings.chat_tools_enabled = False
    try:
        assert chattools.specs(ctx, "a" * 32) == []
    finally:
        ctx.settings.chat_tools_enabled = previous


def test_tools_are_off_without_the_header(env):
    """OpenCode and other clients must never be wrapped in a second tool loop."""
    ctx = env["app"].state.ctx
    calls: list[dict] = []

    async def start_stream(payload):
        calls.append(payload)
        return FakeStream(_text_stream("Hello from fake"))

    ctx.upstream.start_stream = start_stream
    response = env["client"].post(
        "/v1/chat/completions",
        headers={"X-AIO-Token": env["token"], "X-AIO-Conversation": "b" * 32},
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )
    assert response.status_code == 200
    assert "Hello from fake" in response.text
    assert len(calls) == 1
    assert "tools" not in calls[0]


def test_model_tool_call_is_executed_and_streamed_in_one_answer(env):
    ctx = env["app"].state.ctx
    calls: list[dict] = []

    async def start_stream(payload):
        calls.append(payload)
        if len(calls) == 1:
            return FakeStream(
                _tool_stream("memory_search", json.dumps({"query": "what did we decide"}))
            )
        return FakeStream(_text_stream("Found it."))

    ctx.upstream.start_stream = start_stream

    response = env["client"].post(
        "/v1/chat/completions",
        headers={
            "X-AIO-Token": env["token"],
            "X-AIO-Conversation": "c" * 32,
            "X-AIO-Tools": "1",
        },
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "what did we decide about the port?"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert "Found it." in response.text
    assert len(calls) == 2
    assert calls[0]["tools"][0]["function"]["name"] == "memory_search"
    second = calls[1]["messages"]
    assert second[-2]["role"] == "assistant"
    assert second[-2]["tool_calls"][0]["function"]["name"] == "memory_search"
    assert second[-1]["role"] == "tool"
    assert "TOOL RESULT" in second[-1]["content"]


def test_a_server_without_tool_support_falls_back_to_a_plain_answer(env):
    ctx = env["app"].state.ctx
    calls: list[dict] = []

    async def start_stream(payload):
        calls.append(payload)
        if len(calls) == 1:
            raise UpstreamError(400, "tools are not supported")
        return FakeStream(_text_stream("Plain answer."))

    ctx.upstream.start_stream = start_stream

    response = env["client"].post(
        "/v1/chat/completions",
        headers={
            "X-AIO-Token": env["token"],
            "X-AIO-Conversation": "d" * 32,
            "X-AIO-Tools": "1",
        },
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert "Plain answer." in response.text
    assert "tools" in calls[0]
    assert "tools" not in calls[1]


def test_document_reader_resolves_titles(env):
    ctx = env["app"].state.ctx
    docs = [
        {"id": "doc-1", "title": "Pricing", "filename": "pricing-2026.pdf"},
        {"id": "doc-2", "title": "Spec", "filename": "spec.pdf"},
    ]
    doc, problem = chattools._resolve_document(docs, "pricing")
    assert doc is docs[0] and problem == ""
    doc, problem = chattools._resolve_document(docs, "missing")
    assert doc is None and "No attached document matched" in problem
