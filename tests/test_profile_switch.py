"""プロファイル切替が稼働中サーバーへ反映されることのテスト。

背景: UI のプロファイル切替が restart_server=false を送っていたため、
config の active_profile_id だけが変わり、稼働中 llama-server は旧モデルを
掴んだままになる事故があった。修正後は、稼働中サーバーがある場合は
フラグの有無に関わらず新プロファイルの構成で再起動され、起動設定が
不正な場合は config もサーバーも切り替わらないことを検証する。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

# backend.main のモジュールレベル create_app() が本番ホームを触らないよう、
# import 前に分離ホームへ向ける（test_shutdown.py と同じ作法）。
_MODULE_HOME = tempfile.mkdtemp(prefix="memt-harness-profswitch-")
os.environ.setdefault("MEMT_HARNESS_HOME", _MODULE_HOME)

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import ConfigManager, ServerLaunchConfig  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.server_manager import (  # noqa: E402
    ManagedServerManager,
    build_launch_command_string,
)
from backend.sessions import SessionStore  # noqa: E402


def _profile(pid: str, name: str, model: Path, memt: Path, mmproj: Path, port: int) -> dict:
    return {
        "id": pid,
        "name": name,
        "server_url": f"http://127.0.0.1:{port}",
        "template_family": "qwen4",
        "launch": {
            "binary_path": "llama-server",
            "model_path": str(model),
            "memt_path": str(memt),
            "state_file": "",
            "ledger_file": "",
            "mmproj_path": str(mmproj),
            "port": port,
        },
    }


def _make_client(tmp_path: Path, monkeypatch, *, running: bool) -> tuple[TestClient, dict]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MEMT_HARNESS_HOME", str(home))

    files = {}
    for tag in ("a", "b"):
        for kind in ("model", "memt", "mmproj"):
            p = tmp_path / f"{kind}_{tag}.gguf"
            p.write_bytes(b"dummy")
            files[f"{kind}_{tag}"] = p

    prof_a = _profile("prof-a", "Profile A", files["model_a"], files["memt_a"], files["mmproj_a"], 18101)
    prof_b = _profile("prof-b", "Profile B", files["model_b"], files["memt_b"], files["mmproj_b"], 18102)
    prof_c = _profile(
        "prof-c", "Profile C (missing model)",
        tmp_path / "missing.gguf", files["memt_b"], files["mmproj_b"], 18103,
    )
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "llama_server_url": "http://127.0.0.1:18101",
                "workspace_dir": str(tmp_path),
                "auto_commit": False,
                "active_profile_id": "prof-a",
                "model_profiles": [prof_a, prof_b, prof_c],
                "server_launch": prof_a["launch"],
            }
        ),
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(path=cfg_path)
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")

    state = {"running": running, "starts": []}

    async def fake_start(self, cfg, profile_id=None):  # noqa: ANN001
        state["starts"].append({"cfg": cfg, "profile_id": profile_id})
        # 実物と同じ台帳付けだけ行い、プロセスは起動しない
        self._last_command = build_launch_command_string(cfg)
        self._launched_profile_id = profile_id
        return self.get_info(cfg)

    monkeypatch.setattr(ManagedServerManager, "start", fake_start)
    monkeypatch.setattr(ManagedServerManager, "is_running", lambda self: state["running"])

    app = create_app(config_manager=cfg_mgr, session_store=sessions)
    return TestClient(app), state


def _prime_running_with_profile_a(client: TestClient, state: dict) -> None:
    """稼働中サーバーがプロファイル A で立っている状態を再現する。"""
    resp = client.post("/api/server/start")
    assert resp.status_code == 200
    assert state["starts"][-1]["profile_id"] == "prof-a"
    state["starts"].clear()


def test_switch_restarts_running_server_even_without_restart_flag(tmp_path: Path, monkeypatch) -> None:
    client, state = _make_client(tmp_path, monkeypatch, running=True)
    _prime_running_with_profile_a(client, state)

    # 旧 UI と同じ restart_server=false でも、稼働中なら必ず切り替わる
    resp = client.post("/api/profiles/prof-b/select", json={"restart_server": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["config"]["active_profile_id"] == "prof-b"
    assert data["server_restarted"] is True
    assert len(state["starts"]) == 1
    started = state["starts"][0]
    assert started["profile_id"] == "prof-b"
    assert started["cfg"].model_path.endswith("model_b.gguf")
    assert started["cfg"].memt_path.endswith("memt_b.gguf")
    assert data["managed_server"]["launched_profile_id"] == "prof-b"


def test_reselect_same_profile_does_not_restart(tmp_path: Path, monkeypatch) -> None:
    client, state = _make_client(tmp_path, monkeypatch, running=True)
    _prime_running_with_profile_a(client, state)
    resp = client.post("/api/profiles/prof-b/select", json={"restart_server": False})
    assert resp.status_code == 200
    assert len(state["starts"]) == 1

    resp = client.post("/api/profiles/prof-b/select", json={"restart_server": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["server_restarted"] is False
    assert len(state["starts"]) == 1  # 無駄な再起動をしない


def test_switch_to_missing_model_is_blocked_without_side_effects(tmp_path: Path, monkeypatch) -> None:
    client, state = _make_client(tmp_path, monkeypatch, running=True)
    _prime_running_with_profile_a(client, state)

    resp = client.post("/api/profiles/prof-c/select", json={"restart_server": False})
    assert resp.status_code == 400
    # config は切り替わらず、サーバー再起動も起きない（表示と実ロードが一致したまま）
    status = client.get("/api/profiles")
    assert status.json()["active_profile_id"] == "prof-a"
    assert state["starts"] == []


def test_switch_when_stopped_does_not_start_server(tmp_path: Path, monkeypatch) -> None:
    client, state = _make_client(tmp_path, monkeypatch, running=False)
    resp = client.post("/api/profiles/prof-b/select", json={"restart_server": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["config"]["active_profile_id"] == "prof-b"
    assert data["server_restarted"] is False
    assert state["starts"] == []


def test_select_unknown_profile_returns_404(tmp_path: Path, monkeypatch) -> None:
    client, state = _make_client(tmp_path, monkeypatch, running=True)
    resp = client.post("/api/profiles/nope/select", json={"restart_server": False})
    assert resp.status_code == 404
    assert state["starts"] == []


def test_manager_tracks_launched_profile_and_restart_need(tmp_path: Path) -> None:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    cfg_a = ServerLaunchConfig(binary_path="llama-server", model_path=str(model), port=18101)
    cfg_b = ServerLaunchConfig(binary_path="llama-server", model_path=str(model), port=18102)

    mgr = ManagedServerManager()
    assert mgr.launched_profile_id is None
    assert mgr.needs_restart_for(cfg_a) is False  # 停止中は再起動不要

    # 稼働中（フェイクプロセス）を装い、A で起動済みの台帳を再現
    mgr._proc = SimpleNamespace(returncode=None, pid=4242)  # type: ignore[assignment]
    mgr._last_command = build_launch_command_string(cfg_a)
    mgr._launched_profile_id = "prof-a"
    assert mgr.launched_profile_id == "prof-a"
    assert mgr.needs_restart_for(cfg_a) is False
    assert mgr.needs_restart_for(cfg_b) is True
    info = mgr.get_info(cfg_b)
    assert info["launched_profile_id"] == "prof-a"
    assert info["launched_command"] == build_launch_command_string(cfg_a)


def test_validate_config_rejects_missing_files(tmp_path: Path) -> None:
    cfg = ServerLaunchConfig(
        binary_path="llama-server", model_path=str(tmp_path / "nope.gguf")
    )
    try:
        ManagedServerManager.validate_config(cfg)
    except ValueError as exc:
        assert "モデルファイルが見つかりません" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("validate_config should have raised")
