"""セッション引き継ぎ ON/OFF 設定（handover_enabled）のテスト。

- 既定値は False（引き継ぎは設定で ON にしたときだけ動く）
- 設定の保存→再読込で値が往復する
- ON: 前セッションの保存済み要約が新規セッションへ引き継がれる（従来どおり）
- OFF: 保存済み要約があっても引き継がれない／要約生成も行われない
- リクエスト側 include_handover=false の opt-out は ON 設定でも従来どおり効く
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# backend.main のモジュールレベル create_app() が本番ホームを触らないよう、
# import 前に分離ホームへ向ける（test_search_features.py と同じ作法）。
_MODULE_HOME = tempfile.mkdtemp(prefix="memt-harness-handover-toggle-")
os.environ.setdefault("MEMT_HARNESS_HOME", _MODULE_HOME)

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import ConfigManager, ConfigUpdate, HarnessConfig  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.sessions import SessionStore  # noqa: E402


SUMMARY_TEXT = "①目的: テスト用プロジェクト。②完了したこと: なし。"

FACT_TURNS = [
    {"role": "user", "text": "プロジェクト名は『紅葉テスト』です"},
    {"role": "assistant", "text": "了解しました。"},
]


def test_handover_enabled_defaults_false() -> None:
    assert HarnessConfig().handover_enabled is False


def test_handover_enabled_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    mgr = ConfigManager(path=cfg_path)
    assert mgr.config.handover_enabled is False

    mgr.update(ConfigUpdate(handover_enabled=True))
    assert mgr.config.handover_enabled is True
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["handover_enabled"] is True

    reloaded = ConfigManager(path=cfg_path)
    assert reloaded.config.handover_enabled is True

    reloaded.update(ConfigUpdate(handover_enabled=False))
    assert ConfigManager(path=cfg_path).config.handover_enabled is False


def _make_client(
    tmp_path: Path, monkeypatch, *, handover_enabled: bool
) -> tuple[TestClient, SessionStore]:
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
                "handover_enabled": handover_enabled,
            }
        ),
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(path=cfg_path)
    assert cfg_mgr.config.handover_enabled is handover_enabled
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")
    app = create_app(config_manager=cfg_mgr, session_store=sessions)
    return TestClient(app), sessions


def _seed_previous(sessions: SessionStore, *, with_summary: bool) -> str:
    prev = sessions.create(title="前セッション")
    sessions.save_full(prev.id, turns=FACT_TURNS)
    if with_summary:
        sessions.set_summary(prev.id, SUMMARY_TEXT)
    return prev.id


def test_session_create_handover_on_attaches_saved_summary(
    tmp_path: Path, monkeypatch
) -> None:
    client, sessions = _make_client(tmp_path, monkeypatch, handover_enabled=True)
    prev_id = _seed_previous(sessions, with_summary=True)

    resp = client.post("/api/sessions", json={"title": "新しいチャット"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["handover_summary"] == SUMMARY_TEXT
    assert sessions.get(data["id"]).handover_summary == SUMMARY_TEXT  # type: ignore[union-attr]
    assert data["id"] != prev_id


def test_session_create_handover_off_skips_saved_summary(
    tmp_path: Path, monkeypatch
) -> None:
    client, sessions = _make_client(tmp_path, monkeypatch, handover_enabled=False)
    _seed_previous(sessions, with_summary=True)

    resp = client.post("/api/sessions", json={"title": "新しいチャット"})
    assert resp.status_code == 200
    data = resp.json()
    # 設定 OFF がリクエスト側の既定（引き継ぎあり）より優先される
    assert (data.get("handover_summary") or "") == ""
    assert sessions.get(data["id"]).handover_summary == ""  # type: ignore[union-attr]


def test_session_create_handover_off_does_not_generate(
    tmp_path: Path, monkeypatch
) -> None:
    client, sessions = _make_client(tmp_path, monkeypatch, handover_enabled=False)
    prev_id = _seed_previous(sessions, with_summary=False)

    resp = client.post("/api/sessions", json={"title": "新しいチャット"})
    assert resp.status_code == 200
    data = resp.json()
    assert (data.get("handover_summary") or "") == ""
    # OFF のときは前セッションへの要約生成・保存も行われない
    assert sessions.get(prev_id).summary == ""  # type: ignore[union-attr]


def test_session_create_request_opt_out_still_works(
    tmp_path: Path, monkeypatch
) -> None:
    client, sessions = _make_client(tmp_path, monkeypatch, handover_enabled=True)
    _seed_previous(sessions, with_summary=True)

    resp = client.post(
        "/api/sessions", json={"title": "新しいチャット", "include_handover": False}
    )
    assert resp.status_code == 200
    assert (resp.json().get("handover_summary") or "") == ""
