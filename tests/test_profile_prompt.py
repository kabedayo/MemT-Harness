"""プロファイル単位のシステムプロンプト上書きのテスト。

背景: Uncensored 系モデルは、検索結果を受け取った後段でも「読めない」と
能力誤認の拒否・放棄に倒れることがある（実測）。プロファイルに
system_prompt の上書きを持たせ、固定の指示文ブロックだけを差し替えられる
こと、動的セクション（台帳など）は従来どおり付くことを保証する。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner, build_system_prompt
from backend.config import ConfigManager, HarnessConfig, ModelProfile, ProfileUpsert
from backend.llama_client import ServerStatus, StreamEvent

OVERRIDE = "カスタム指示です。作業ディレクトリは {workspace_dir} です。"
LEDGER = {
    "enabled": True,
    "items": [{"id": 1, "text": "台帳タスクX", "status": "pending"}],
}


def test_override_replaces_fixed_block_and_keeps_dynamic_sections(tmp_path: Path) -> None:
    out = build_system_prompt(
        workspace_dir=str(tmp_path),
        ledger=LEDGER,
        include_ledger=True,
        include_workspace_tree=False,
        planning_mode=True,
        parallel_tool_calls=True,
        base_override=OVERRIDE,
    )
    assert out.startswith("カスタム指示です。")
    assert f"作業ディレクトリは {tmp_path} です。" in out  # {workspace_dir} 置換
    # 既定の固定ブロックは入らない
    assert "作業・コーディング支援エージェントです" not in out
    # planning の自動追記も入らない（上書き側が文面を管理する）
    assert "update_plan で短い手順リスト" not in out
    # 動的セクション（台帳）は従来どおり付く
    assert "台帳タスクX" in out


def test_no_override_keeps_default_prompt(tmp_path: Path) -> None:
    out = build_system_prompt(
        workspace_dir=str(tmp_path),
        ledger=LEDGER,
        include_ledger=True,
        include_workspace_tree=False,
        planning_mode=True,
        parallel_tool_calls=True,
        base_override=None,
    )
    assert "作業・コーディング支援エージェントです" in out
    assert "update_plan で短い手順リスト" in out
    assert "台帳タスクX" in out


def test_blank_override_is_ignored(tmp_path: Path) -> None:
    out = build_system_prompt(
        workspace_dir=str(tmp_path),
        include_workspace_tree=False,
        base_override="   ",
    )
    assert "作業・コーディング支援エージェントです" in out


def test_upsert_roundtrips_system_prompt(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    mgr = ConfigManager(path)
    mgr.upsert_profile(
        ProfileUpsert(
            id="unc-like",
            name="Unc-like",
            server_url="http://127.0.0.1:18085",
            template_family="qwen4",
            enable_thinking=True,
            system_prompt="カスタム指示",
        )
    )
    reloaded = ConfigManager(path)
    prof = [p for p in reloaded.config.model_profiles if p.id == "unc-like"]
    assert len(prof) == 1
    assert prof[0].system_prompt == "カスタム指示"
    assert prof[0].enable_thinking is True
    others = [p for p in reloaded.config.model_profiles if p.id != "unc-like"]
    assert all(p.system_prompt is None for p in others)


class _RecordingClient:
    def __init__(self) -> None:
        self.first_messages: list[list[dict[str, Any]]] = []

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
        self.first_messages.append(list(messages))
        yield StreamEvent(kind="content", text="はい。")
        yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        return {"ok": True}


@pytest.mark.asyncio
async def test_agent_uses_profile_system_prompt(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
        active_profile_id="p1",
        model_profiles=[
            ModelProfile(id="p1", name="P1", system_prompt=OVERRIDE),
            ModelProfile(id="p2", name="P2"),
        ],
    )
    client = _RecordingClient()
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    _ = [ev async for ev in runner.run_turn(user_text="こんにちは")]
    assert client.first_messages
    system_content = client.first_messages[0][0]["content"]
    assert system_content.startswith("カスタム指示です。")
    assert "作業・コーディング支援エージェントです" not in system_content
