from __future__ import annotations

import http.server
import json
import threading
from types import SimpleNamespace

import pytest

from aiolocal.code import CodeWorkspace


def hdr(env, **extra):
    headers = {"X-AIO-Token": env["token"]}
    headers.update(extra)
    return headers


@pytest.fixture()
def fake_opencode(env):
    """A stand-in for `opencode serve` that answers the Conversation calls."""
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


def test_code_workspace_prompt_conversation_still_works(env, fake_opencode):
    workspace, state = fake_opencode
    result = workspace.prompt_conversation("conv-separate", "please read the file", [])

    assert result["text"] == "Read the file and it worked."
    assert any(path.endswith("/prompt") for path in state["paths"])


def test_a_tool_capable_client_gets_the_code_prompt(env):
    """The embedded OpenCode agent sends tools, so it must not be told it has none."""
    response = env["client"].post(
        "/v1/chat/completions",
        headers=hdr(env),
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "list the files"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        },
    )

    assert response.status_code == 200, response.text
    system = env["upstream"]["last"]["messages"][0]["content"]
    assert "no REA tool of your own" not in system
    assert "REA tool is available" in system
    assert "Read the existing code" in system


def test_the_old_code_header_no_longer_delegates_chat(env, fake_opencode):
    """Chat is separate from Code: the old header must not route a turn away."""
    workspace, state = fake_opencode
    env["app"].state.ctx.code_ws = workspace
    calls_before = env["upstream"].get("calls", 0)

    response = env["client"].post(
        "/v1/chat/completions",
        headers=hdr(env, **{"X-AIO-Code": "1"}),
        json={
            "model": "fake-model",
            "messages": [{"role": "user", "content": "plain chat"}],
        },
    )

    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "non-stream reply"
    # The direct model path answered; OpenCode was never prompted.
    assert env["upstream"].get("calls", 0) == calls_before + 1
    assert not any(path.endswith("/prompt") for path in state["paths"])
