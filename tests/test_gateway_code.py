from __future__ import annotations

import http.server
import json
import threading
from types import SimpleNamespace

import pytest

from aiolocal.code import CodeWorkspace
from aiolocal.gateway import _delegate_prompt, _wants_code_turn
from aiolocal.memory import store


def hdr(env, **extra):
    headers = {"X-AIO-Token": env["token"]}
    headers.update(extra)
    return headers


def test_delegate_prompt_keeps_system_and_last_user_only():
    messages = [
        {"role": "system", "content": "memory block"},
        {"role": "user", "content": "older turn"},
        {"role": "assistant", "content": "older answer"},
        {"role": "user", "content": "the newest question"},
    ]

    prompt = _delegate_prompt(messages)

    assert prompt == "memory block\n\nthe newest question"
    # Earlier turns live in the OpenCode session, not in the prompt.
    assert "older turn" not in prompt
    assert "older answer" not in prompt


def test_delegate_prompt_reads_text_parts_from_a_multimodal_user_turn():
    messages = [
        {"role": "system", "content": "ctx"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
            ],
        },
    ]

    assert _delegate_prompt(messages) == "ctx\n\ndescribe this"


def _ctx(running: bool):
    workspace = SimpleNamespace(running=lambda: running)
    return SimpleNamespace(code_ws=workspace)


def test_code_turn_is_opt_in_and_needs_a_running_workspace():
    headers = {"x-aio-code": "1"}
    assert _wants_code_turn(_ctx(True), headers, "chat") is True
    assert _wants_code_turn(_ctx(False), headers, "chat") is False
    # An external client running its own tool loop stays on the upstream path.
    assert _wants_code_turn(_ctx(True), headers, "tool_loop") is False
    # No header, no delegation.
    assert _wants_code_turn(_ctx(True), {}, "chat") is False


def test_code_mode_header_opts_in_too():
    assert _wants_code_turn(_ctx(True), {"x-aio-mode": "code"}, "chat") is True


@pytest.fixture()
def fake_opencode(env):
    """A stand-in for `opencode serve` that answers the delegation calls."""
    state = {"prompted": False, "paths": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, payload, status=200):
            body = b"" if payload is None else json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            state["paths"].append(self.path)
            if self.path.endswith("/context"):
                messages = [
                    {"id": "msg_user", "type": "user", "content": [{"type": "text", "text": "hi"}]}
                ]
                if state["prompted"]:
                    messages.append(
                        {
                            "id": "msg_assistant",
                            "type": "assistant",
                            "content": [{"type": "text", "text": "Read the file and it worked."}],
                        }
                    )
                return self._send({"data": messages})
            # Session list: start empty so a new session is created.
            return self._send({"data": []})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if length:
                self.rfile.read(length)
            state["paths"].append(self.path)
            if self.path.endswith("/prompt"):
                state["prompted"] = True
                return self._send({"data": {"id": "msg_user", "type": "user"}})
            if self.path.endswith("/wait"):
                return self._send(None, status=204)
            if self.path == "/api/session":
                return self._send({"data": {"id": "ses_aio"}})
            return self._send(None, status=204)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    workspace = CodeWorkspace(env["paths"], env["store"], base_url=env["base"] + "/v1")
    workspace._process = SimpleNamespace(poll=lambda: None)
    workspace._port = server.server_address[1]
    workspace._password = "secret value"

    yield workspace, state

    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def test_a_code_turn_is_delegated_and_archived(env, fake_opencode):
    workspace, state = fake_opencode
    env["app"].state.ctx.code_ws = workspace
    calls_before = env["upstream"].get("calls", 0)

    response = env["client"].post(
        "/v1/chat/completions",
        headers=hdr(env, **{"X-AIO-Code": "1"}),
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "please read the file"}],
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"][0]["message"]["content"] == "Read the file and it worked."
    # OpenCode owned the turn: the direct model path was never used.
    assert env["upstream"].get("calls", 0) == calls_before
    assert any(path.endswith("/prompt") for path in state["paths"])

    conversation_id = response.headers["x-aio-conversation"]
    history = store.recent_messages(env["app"].state.ctx.db, conversation_id, limit=10)
    assert any(row["content"] == "Read the file and it worked." for row in history)


def test_without_the_header_the_turn_uses_the_direct_model(env, fake_opencode):
    workspace, state = fake_opencode
    env["app"].state.ctx.code_ws = workspace
    calls_before = env["upstream"].get("calls", 0)

    response = env["client"].post(
        "/v1/chat/completions",
        headers=hdr(env),
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "plain chat"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "non-stream reply"
    assert env["upstream"].get("calls", 0) == calls_before + 1
    assert not any(path.endswith("/prompt") for path in state["paths"])
