"""ハーネス全体の停止エンドポイント（POST /api/shutdown）のテスト。

UI 左上の停止ボタン用。検証ポイント:
- 管理下 llama-server の停止（server_mgr.stop）が呼ばれる
- プロセス終了スケジューラが1回だけ呼ばれる（テストでは差し替えて、
  テストプロセス自体は絶対に落とさない）
- 二重リクエストは2回目を既受理として返し、終了処理は繰り返さない
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# backend.main のモジュールレベル create_app() が本番ホームを触らないよう、
# import 前に分離ホームへ向ける（test_handover_toggle.py と同じ作法）。
_MODULE_HOME = tempfile.mkdtemp(prefix="memt-harness-shutdown-")
os.environ.setdefault("MEMT_HARNESS_HOME", _MODULE_HOME)

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import ConfigManager  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.server_manager import ManagedServerManager  # noqa: E402
from backend.sessions import SessionStore  # noqa: E402


def _make_client(tmp_path: Path, monkeypatch) -> tuple[TestClient, dict[str, int]]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MEMT_HARNESS_HOME", str(home))
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "llama_server_url": "http://127.0.0.1:1",
                "workspace_dir": str(tmp_path),
                "auto_commit": False,
            }
        ),
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(path=cfg_path)
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")

    calls = {"stop": 0, "exit": 0}

    async def fake_stop(self) -> bool:  # noqa: ANN001
        calls["stop"] += 1
        return True

    monkeypatch.setattr(ManagedServerManager, "stop", fake_stop)

    app = create_app(config_manager=cfg_mgr, session_store=sessions)

    def fake_schedule_exit() -> None:
        calls["exit"] += 1

    # 実プロセスを落とさないよう、終了スケジューラを記録用フェイクへ差し替える
    app.state.schedule_exit = fake_schedule_exit
    return TestClient(app), calls


def test_shutdown_stops_server_and_schedules_exit(tmp_path: Path, monkeypatch) -> None:
    client, calls = _make_client(tmp_path, monkeypatch)
    resp = client.post("/api/shutdown")
    assert resp.status_code == 200
    data = resp.json()
    assert data["shutting_down"] is True
    assert data["server_stopped"] is True
    assert data["already_requested"] is False
    assert calls["stop"] == 1
    assert calls["exit"] == 1


def test_shutdown_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    client, calls = _make_client(tmp_path, monkeypatch)
    first = client.post("/api/shutdown")
    assert first.status_code == 200
    second = client.post("/api/shutdown")
    assert second.status_code == 200
    data = second.json()
    assert data["shutting_down"] is True
    assert data["already_requested"] is True
    # 終了処理は最初の1回だけ
    assert calls["stop"] == 1
    assert calls["exit"] == 1
