"""プロファイル単位の enable_thinking 上書きのテスト。

背景: Uncensored 系モデルは thinking OFF だと SFT 由来の定型拒否に倒れる
（実測で切り分け済み）。プロファイルに enable_thinking の上書きを持たせ、
アクティブプロファイルの値が全体設定より優先されることを保証する。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner, resolve_enable_thinking
from backend.config import ConfigManager, HarnessConfig, ModelProfile, ProfileUpsert
from backend.llama_client import ServerStatus, StreamEvent


def _cfg_with_profile(override: bool | None, global_thinking: bool) -> HarnessConfig:
    return HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir="/tmp",
        enable_thinking=global_thinking,
        active_profile_id="p1",
        model_profiles=[
            ModelProfile(id="p1", name="P1", enable_thinking=override),
            ModelProfile(id="p2", name="P2"),
        ],
    )


def test_resolve_prefers_profile_override_true() -> None:
    assert resolve_enable_thinking(_cfg_with_profile(True, False)) is True


def test_resolve_prefers_profile_override_false() -> None:
    assert resolve_enable_thinking(_cfg_with_profile(False, True)) is False


def test_resolve_falls_back_to_global_when_override_none() -> None:
    assert resolve_enable_thinking(_cfg_with_profile(None, True)) is True
    assert resolve_enable_thinking(_cfg_with_profile(None, False)) is False


def test_upsert_roundtrips_enable_thinking(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    mgr = ConfigManager(path)
    mgr.upsert_profile(
        ProfileUpsert(
            id="unc-like",
            name="Unc-like",
            server_url="http://127.0.0.1:18085",
            template_family="qwen4",
            enable_thinking=True,
        )
    )
    reloaded = ConfigManager(path)
    prof = [p for p in reloaded.config.model_profiles if p.id == "unc-like"]
    assert len(prof) == 1
    assert prof[0].enable_thinking is True
    # 既存プロファイルには影響しない
    others = [p for p in reloaded.config.model_profiles if p.id != "unc-like"]
    assert all(p.enable_thinking is None for p in others)


def test_legacy_config_without_field_loads_none(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    legacy = {
        "active_profile_id": "p1",
        "model_profiles": [
            {"id": "p1", "name": "P1", "server_url": "http://127.0.0.1:18085",
             "template_family": "qwen4", "launch": {}}
        ],
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    mgr = ConfigManager(path)
    assert mgr.config.model_profiles[0].enable_thinking is None


class _RecordingClient:
    def __init__(self) -> None:
        self.thinking_seen: list[bool] = []

    async def get_status(self) -> ServerStatus:
        return ServerStatus(
            connected=True,
            server_url="http://mock",
            model_name="mock",
            total_slots=1,
            is_qwen4_template=True,
            vision_enabled=True,
            memt_enabled=True,
            persist_configured=True,
            persist_enabled=True,
            state_file="/tmp/mock_state.gguf",
            ledger={"enabled": True, "pending_count": 0, "done_count": 0, "items": []},
        )

    async def stream_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        slot_id: int,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        parallel_tool_calls: bool = True,
        cache_prompt: bool = True,
        cancel_event: Any = None,
    ) -> AsyncIterator[StreamEvent]:
        self.thinking_seen.append(enable_thinking)
        yield StreamEvent(kind="content", text="はい、承知しました。")
        yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        return {"ok": True}


async def _run_one_turn(cfg: HarnessConfig) -> list[bool]:
    client = _RecordingClient()
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    _ = [ev async for ev in runner.run_turn(user_text="こんにちは")]
    return client.thinking_seen


@pytest.mark.asyncio
async def test_agent_uses_profile_override_over_global(tmp_path: Path) -> None:
    cfg = _cfg_with_profile(True, False)
    cfg.workspace_dir = str(tmp_path)
    cfg.auto_commit = False
    seen = await _run_one_turn(cfg)
    assert seen and all(v is True for v in seen)


@pytest.mark.asyncio
async def test_agent_uses_global_when_no_override(tmp_path: Path) -> None:
    cfg = _cfg_with_profile(None, False)
    cfg.workspace_dir = str(tmp_path)
    cfg.auto_commit = False
    seen = await _run_one_turn(cfg)
    assert seen and all(v is False for v in seen)

    cfg2 = _cfg_with_profile(None, True)
    cfg2.workspace_dir = str(tmp_path)
    cfg2.auto_commit = False
    seen2 = await _run_one_turn(cfg2)
    assert seen2 and all(v is True for v in seen2)
