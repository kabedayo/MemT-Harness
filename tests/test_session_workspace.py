"""チャット（セッション）ごとのワークスペース分離のテスト。

背景: 全セッション共有のワークスペースだと、別作業のファイル（例:
autumn_scene.png）が無関係な会話のプロンプト一覧に載り、モデルが掴んで
話題が混入する事故があった。分離 ON（既定）では新規セッションが専用
フォルダを持ち、プレビュー等の参照範囲もそこへ閉じる。既存セッションは
記録済みの workspace_dir（＝従来の共有フォルダ）を使い続ける。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

# backend.main のモジュールレベル create_app() が本番ホームを触らないよう、
# import 前に分離ホームへ向ける（test_handover_toggle.py と同じ作法）。
_MODULE_HOME = tempfile.mkdtemp(prefix="memt-harness-sessionws-")
os.environ.setdefault("MEMT_HARNESS_HOME", _MODULE_HOME)

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import ConfigManager, ConfigUpdate, HarnessConfig  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.sessions import SessionStore  # noqa: E402


def test_per_session_workspace_defaults_true() -> None:
    assert HarnessConfig().per_session_workspace is True


def test_per_session_workspace_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    mgr = ConfigManager(path=cfg_path)
    assert mgr.config.per_session_workspace is True

    mgr.update(ConfigUpdate(per_session_workspace=False))
    assert mgr.config.per_session_workspace is False
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["per_session_workspace"] is False
    assert ConfigManager(path=cfg_path).config.per_session_workspace is False


def test_allocate_workspace_creates_dedicated_dir(tmp_path: Path) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    ws = store.allocate_workspace("chat-123-abcdef")
    assert ws == str(tmp_path / "workspaces" / "chat-123-abcdef")
    assert Path(ws).is_dir()
    # 冪等（既存でも同じパスを返す）
    assert store.allocate_workspace("chat-123-abcdef") == ws
    with pytest.raises(ValueError):
        store.allocate_workspace("../evil")


def test_set_workspace_dir_persists(tmp_path: Path) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    rec = store.create(title="t")
    assert rec.workspace_dir == ""
    updated = store.set_workspace_dir(rec.id, "/tmp/somewhere")
    assert updated is not None and updated.workspace_dir == "/tmp/somewhere"
    loaded = store.get(rec.id)
    assert loaded is not None and loaded.workspace_dir == "/tmp/somewhere"
    summary = store.list_summaries()[0]
    assert summary.workspace_dir == "/tmp/somewhere"


def _make_client(
    tmp_path: Path, monkeypatch, *, per_session: bool = True
) -> tuple[TestClient, SessionStore, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MEMT_HARNESS_HOME", str(home))
    shared = tmp_path / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "llama_server_url": "http://127.0.0.1:1",
                "workspace_dir": str(shared),
                "auto_commit": False,
                "handover_enabled": False,
                "per_session_workspace": per_session,
            }
        ),
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(path=cfg_path)
    assert cfg_mgr.config.per_session_workspace is per_session
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")
    app = create_app(config_manager=cfg_mgr, session_store=sessions)
    return TestClient(app), sessions, shared


def test_create_session_allocates_dedicated_workspace(
    tmp_path: Path, monkeypatch
) -> None:
    client, sessions, shared = _make_client(tmp_path, monkeypatch)
    resp = client.post("/api/sessions", json={"title": "新しいチャット"})
    assert resp.status_code == 200
    data = resp.json()
    expected = tmp_path / "workspaces" / data["id"]
    assert data["workspace_dir"] == str(expected)
    assert expected.is_dir()
    assert data["workspace_dir"] != str(shared)
    rec = sessions.get(data["id"])
    assert rec is not None and rec.workspace_dir == str(expected)

    # 2つ目は別の専用フォルダになる
    resp2 = client.post("/api/sessions", json={"title": "2つ目"})
    data2 = resp2.json()
    assert data2["workspace_dir"] != data["workspace_dir"]
    assert Path(data2["workspace_dir"]).is_dir()


def test_create_session_shared_when_disabled(tmp_path: Path, monkeypatch) -> None:
    client, sessions, shared = _make_client(tmp_path, monkeypatch, per_session=False)
    resp = client.post("/api/sessions", json={"title": "従来型"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["workspace_dir"] == str(shared)
    assert not (tmp_path / "workspaces").exists()


def test_save_session_keeps_dedicated_workspace(tmp_path: Path, monkeypatch) -> None:
    client, sessions, shared = _make_client(tmp_path, monkeypatch)
    created = client.post("/api/sessions", json={"title": "保持テスト"}).json()
    dedicated = created["workspace_dir"]

    resp = client.put(
        f"/api/sessions/{created['id']}",
        json={
            "title": "保持テスト",
            "turns": [{"id": "u1", "role": "user", "text": "こんにちは"}],
            "plan_steps": [],
        },
    )
    assert resp.status_code == 200
    # 保存で共有ワークスペースへ巻き戻らないこと
    assert resp.json()["workspace_dir"] == dedicated
    rec = sessions.get(created["id"])
    assert rec is not None and rec.workspace_dir == dedicated


def test_preview_scoped_to_session_workspace(tmp_path: Path, monkeypatch) -> None:
    client, sessions, shared = _make_client(tmp_path, monkeypatch)
    (shared / "shared_page.html").write_text("<html>shared</html>", encoding="utf-8")

    created = client.post("/api/sessions", json={"title": "プレビュー"}).json()
    dedicated = Path(created["workspace_dir"])
    (dedicated / "my_page.html").write_text("<html>mine</html>", encoding="utf-8")

    # セッション指定あり: 専用フォルダのファイルだけが見える
    files = client.get(
        "/api/preview/files", params={"session_id": created["id"]}
    ).json()["files"]
    assert files == ["my_page.html"]

    # セッション指定なし: 従来どおり共有フォルダ
    files_shared = client.get("/api/preview/files").json()["files"]
    assert files_shared == ["shared_page.html"]

    # 実ファイル配信もセッションのフォルダから出る／共有側の名前は引けない
    got = client.get("/preview/my_page.html", params={"session_id": created["id"]})
    assert got.status_code == 200
    assert "mine" in got.text
    blocked = client.get(
        "/preview/shared_page.html", params={"session_id": created["id"]}
    )
    assert blocked.status_code == 404


def test_legacy_session_without_workspace_uses_shared(
    tmp_path: Path, monkeypatch
) -> None:
    client, sessions, shared = _make_client(tmp_path, monkeypatch)
    (shared / "legacy.html").write_text("<html>legacy</html>", encoding="utf-8")
    # 分離導入前のセッション（workspace_dir 未記録）を模す
    legacy = sessions.create(title="旧セッション")
    assert legacy.workspace_dir == ""

    files = client.get(
        "/api/preview/files", params={"session_id": legacy.id}
    ).json()["files"]
    assert files == ["legacy.html"]

    # 記録済みの共有パスを持つ旧セッションもそのまま共有を指す
    legacy2 = sessions.create(title="旧2", workspace_dir=str(shared))
    files2 = client.get(
        "/api/preview/files", params={"session_id": legacy2.id}
    ).json()["files"]
    assert files2 == ["legacy.html"]
    assert legacy2.workspace_dir == str(shared)
