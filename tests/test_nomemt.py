"""MemT なし対応のテスト。

- サイドカー未設定プロファイルの起動コマンドに MemT 系引数が混ざらないこと
- MemT ありプロファイルの起動コマンドが従来どおりであること（回帰防止）
- MemT 無効サーバー接続時、台帳・永続化 API が生エラーでなく意図的な無効応答を返すこと
- MemT サイドカーの無いプロファイルでは記憶スロットの有効化がブロックされること
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import pytest

# backend.main のモジュールレベル create_app() が本番ホームを触らないよう、
# import 前に分離ホームへ向ける（レジストリは MEMT_HARNESS_HOME を見る）。
_MODULE_HOME = tempfile.mkdtemp(prefix="memt-harness-nomemt-import-")
os.environ.setdefault("MEMT_HARNESS_HOME", _MODULE_HOME)

from backend.config import ConfigManager, ServerLaunchConfig  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.server_manager import build_launch_args  # noqa: E402
from backend.sessions import SessionStore  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


# --- 起動引数 ---------------------------------------------------------------


def test_launch_args_without_sidecar_exclude_all_memt_args() -> None:
    # サイドカー未設定でも state_file には既定値（非空）が残っている状況を再現
    cfg = ServerLaunchConfig(
        binary_path="/usr/local/bin/llama-server",
        model_path="/models/plain.gguf",
        memt_path="",
        state_file="/home/user/.memt-harness/memt_state.gguf",
        ledger_file="/home/user/.memt-harness/ledger.json",
        port=18085,
    )
    args = build_launch_args(cfg)
    assert "--memt" not in args
    assert "--memt-state-file" not in args
    assert "--memt-ledger-file" not in args
    assert "-m" in args and args[args.index("-m") + 1] == "/models/plain.gguf"


def test_launch_args_with_sidecar_keep_memt_args() -> None:
    cfg = ServerLaunchConfig(
        binary_path="/usr/local/bin/llama-server",
        model_path="/models/qwen4.gguf",
        memt_path="/models/memt-sidecar.gguf",
        state_file="/data/state.gguf",
        ledger_file="/data/ledger.json",
        port=18085,
    )
    args = build_launch_args(cfg)
    assert args[args.index("--memt") + 1] == "/models/memt-sidecar.gguf"
    assert args[args.index("--memt-state-file") + 1] == "/data/state.gguf"
    assert args[args.index("--memt-ledger-file") + 1] == "/data/ledger.json"


# --- フェイク llama-server ---------------------------------------------------

_LEDGER_JSON = {"enabled": True, "items": [], "pending_count": 0, "done_count": 0}
_PERSIST_JSON = {"configured": True, "enabled": True, "state_file": "/tmp/fake_state.gguf"}


class _FakeLlamaHandler(BaseHTTPRequestHandler):
    mode = "plain"  # "plain" | "memt"

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, code: int, obj: object) -> None:
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {})
        elif self.path == "/props":
            self._send(200, {})
        elif self.path == "/memt/persist" and self.mode == "memt":
            self._send(200, _PERSIST_JSON)
        elif self.path == "/memt/ledger" and self.mode == "memt":
            self._send(200, _LEDGER_JSON)
        else:
            self._send(404, b"File Not Found")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/memt/ledger" and self.mode == "memt":
            self._send(200, _LEDGER_JSON)
        elif self.path == "/memt/persist" and self.mode == "memt":
            self._send(200, _PERSIST_JSON)
        else:
            self._send(404, b"File Not Found")

    def do_DELETE(self) -> None:  # noqa: N802
        if self.path == "/memt/ledger" and self.mode == "memt":
            self._send(200, _LEDGER_JSON)
        else:
            self._send(404, b"File Not Found")


@pytest.fixture()
def fake_server() -> Iterator[tuple[str, type[_FakeLlamaHandler]]]:
    handler = type("Handler", (_FakeLlamaHandler,), {"mode": "plain"})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}", handler
    finally:
        httpd.shutdown()
        httpd.server_close()


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_url: str) -> TestClient:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MEMT_HARNESS_HOME", str(home))
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)
    config_data = {
        "llama_server_url": server_url,
        "active_profile_id": "plain-llm",
        "workspace_dir": str(workspace),
        "auto_commit": False,
        "model_profiles": [
            {
                "id": "plain-llm",
                "name": "Plain LLM",
                "server_url": server_url,
                "template_family": "auto",
                "launch": {
                    "binary_path": "llama-server",
                    "model_path": "/models/plain.gguf",
                    "memt_path": "",
                    "state_file": "",
                },
            },
            {
                "id": "memt-llm",
                "name": "MemT LLM",
                "server_url": server_url,
                "template_family": "qwen3",
                "launch": {
                    "binary_path": "llama-server",
                    "model_path": "/models/memt.gguf",
                    "memt_path": "/models/memt-sidecar.gguf",
                    "state_file": "",
                },
            },
        ],
    }
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config_data), encoding="utf-8")
    cfg_mgr = ConfigManager(path=cfg_path)
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")
    app = create_app(config_manager=cfg_mgr, session_store=sessions)
    return TestClient(app)


# --- 台帳・永続化 API ---------------------------------------------------------


def test_ledger_apis_return_disabled_response_when_memt_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_server: tuple[str, type[_FakeLlamaHandler]]
) -> None:
    url, handler = fake_server
    handler.mode = "plain"
    client = _make_client(tmp_path, monkeypatch, url)

    got = client.get("/api/ledger")
    assert got.status_code == 200
    body = got.json()
    assert body["enabled"] is False
    assert body["items"] == []
    assert "MemT が無効なため使えません" in body["message"]

    posted = client.post("/api/ledger", json={"action": "add", "text": "x"})
    assert posted.status_code == 400
    assert "MemT が無効なため使えません" in posted.json()["detail"]

    deleted = client.delete("/api/ledger")
    assert deleted.status_code == 400
    assert "MemT が無効なため使えません" in deleted.json()["detail"]

    persisted = client.post("/api/persist", json={"enabled": True})
    assert persisted.status_code == 400
    assert "MemT が無効なため使えません" in persisted.json()["detail"]


def test_ledger_apis_proxy_when_memt_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_server: tuple[str, type[_FakeLlamaHandler]]
) -> None:
    url, handler = fake_server
    handler.mode = "memt"
    client = _make_client(tmp_path, monkeypatch, url)

    got = client.get("/api/ledger")
    assert got.status_code == 200
    assert got.json()["enabled"] is True

    persisted = client.post("/api/persist", json={"enabled": True})
    assert persisted.status_code == 200
    assert persisted.json()["enabled"] is True


# --- 記憶スロット有効化ブロック ------------------------------------------------


def test_memory_activation_blocked_without_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_server: tuple[str, type[_FakeLlamaHandler]]
) -> None:
    url, _handler = fake_server
    client = _make_client(tmp_path, monkeypatch, url)

    created = client.post("/api/memories", json={"name": "素の記憶", "profile_id": "plain-llm"})
    assert created.status_code == 200
    slot = created.json()
    assert slot["memt_available"] is False

    activated = client.post(f"/api/memories/{slot['id']}/activate", json={"restart_server": True})
    assert activated.status_code == 400
    assert "MemT サイドカーが設定されていないため" in activated.json()["detail"]


def test_memory_activation_allowed_with_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_server: tuple[str, type[_FakeLlamaHandler]]
) -> None:
    url, _handler = fake_server
    client = _make_client(tmp_path, monkeypatch, url)

    created = client.post("/api/memories", json={"name": "MemTの記憶", "profile_id": "memt-llm"})
    assert created.status_code == 200
    slot = created.json()
    assert slot["memt_available"] is True

    activated = client.post(f"/api/memories/{slot['id']}/activate", json={"restart_server": False})
    assert activated.status_code == 200
    assert activated.json()["memory"]["id"] == slot["id"]
