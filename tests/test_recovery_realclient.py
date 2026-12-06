"""実クライアント経由の再現テスト。

本物の LlamaServerClient を、llama.cpp の実エラー本文で HTTP 500 を返す
スタブ HTTP サーバーに向けて AgentRunner を駆動する。
フェイククライアントでは再現できない「実クライアントの例外伝播」を検証する。
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from backend.agent import AgentRunner
from backend.config import HarnessConfig
from backend.llama_client import LlamaServerClient

# 本番セッション記録に残っていたサーバー 500 の実文
PROD_500_BODY = json.dumps(
    {
        "error": {
            "code": 500,
            "message": (
                "Failed to parse tool call arguments as JSON: "
                "[json.exception.parse_error.101] parse error at line 1, column 11955: "
                "syntax error while parsing value - invalid string: missing closing quote; "
                "last read: '\"import bpy\\nimport random\\nimport math\\nimport os\\n'"
            ),
        }
    }
).encode("utf-8")

SSE_OK = (
    'data: {"choices":[{"delta":{"content":"分割して書き直しました。"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":5,"prompt_tokens":10},"timings":{"predicted_n":5,"predicted_ms":100.0,"prompt_n":10,"prompt_ms":10.0,"predicted_per_second":50.0}}\n\n'
    "data: [DONE]\n\n"
).encode("utf-8")


class StubHandler(BaseHTTPRequestHandler):
    failures_remaining = 0
    chat_posts = 0

    def log_message(self, *args: Any) -> None:  # noqa: D102
        pass

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            body = b"{}"
        elif self.path == "/props":
            body = json.dumps(
                {
                    "total_slots": 1,
                    "model_path": "/models/Qwen4-35B-A3B.gguf",
                    "chat_template": "qwen4",
                    "modalities": {"vision": True},
                }
            ).encode()
        elif self.path == "/memt/persist":
            body = json.dumps(
                {"configured": True, "enabled": True, "state_file": "/tmp/s.gguf"}
            ).encode()
        elif self.path == "/memt/ledger":
            body = b"{}"
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/v1/chat/completions":
            type(self).chat_posts += 1
            if type(self).failures_remaining > 0:
                type(self).failures_remaining -= 1
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(PROD_500_BODY)))
                self.end_headers()
                self.wfile.write(PROD_500_BODY)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(SSE_OK)))
            self.end_headers()
            self.wfile.write(SSE_OK)
            return
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def stub_server():
    StubHandler.failures_remaining = 0
    StubHandler.chat_posts = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


@pytest.mark.asyncio
async def test_real_client_recovers_from_server_500(
    stub_server: str, tmp_path: Path
) -> None:
    StubHandler.failures_remaining = 1
    client = LlamaServerClient(stub_server)
    cfg = HarnessConfig(
        llama_server_url=stub_server,
        workspace_dir=str(tmp_path),
        auto_commit=False,
    )
    runner = AgentRunner(client=client, config=cfg)

    events = [ev async for ev in runner.run_turn(user_text="大きなファイルを書いて")]

    errors = [e for e in events if e["type"] == "error"]
    recovering = [
        e for e in events if e["type"] == "phase" and e.get("phase") == "recovering"
    ]
    print("chat_posts:", StubHandler.chat_posts)
    print("errors:", errors)
    assert not errors, f"実クライアント経由でターンが死んだ: {errors}"
    assert recovering, "回復イベントが発行されていない"
    assert StubHandler.chat_posts == 2
    assert [e for e in events if e["type"] == "turn_complete"]


@pytest.mark.asyncio
async def test_real_client_gives_up_after_retries(
    stub_server: str, tmp_path: Path
) -> None:
    StubHandler.failures_remaining = 99
    client = LlamaServerClient(stub_server)
    cfg = HarnessConfig(
        llama_server_url=stub_server,
        workspace_dir=str(tmp_path),
        auto_commit=False,
    )
    runner = AgentRunner(client=client, config=cfg)

    events = [ev async for ev in runner.run_turn(user_text="大きなファイルを書いて")]

    errors = [e for e in events if e["type"] == "error"]
    recovering = [
        e for e in events if e["type"] == "phase" and e.get("phase") == "recovering"
    ]
    print("chat_posts:", StubHandler.chat_posts)
    print("recovering count:", len(recovering))
    assert errors, "上限到達時はエラーで終わるはず"
    # 本番実文は「巨大ツールコール」クラス (column 11955 + last read) のため
    # 専用予算: 初回 + リトライ5回 (2026-12-06 変更)
    assert StubHandler.chat_posts == 6
    assert len(recovering) == 5
