"""話題ゲート付き想起（memt_read_gate）のテスト。

- 設定の既定値 ON と保存→再読込の往復
- 判定ロジック: 想起トリガー／個人カテゴリは重なり無しでも ON
- 個人カテゴリの質問→ON、その直後の短い訂正ターンでも ON 維持（ヒステリシス）
- 明確に無関係な作業話題では OFF（直前 ON でも新規話題なら OFF に落ちる）
- 話題索引（index.jsonl）の追記・読み戻しと、既存セッションからの後付け生成
- AgentRunner: memt_read がクライアントへ渡る／反転ターンは cache_prompt 無効／
  ゲート未使用時は旧シグネチャのクライアントでも壊れない
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner
from backend.config import ConfigManager, ConfigUpdate, HarnessConfig
from backend.llama_client import ServerStatus, StreamEvent
from backend.read_gate import (
    append_index,
    backfill_index,
    decide_gate,
    load_index,
)

AUTUMN_ENTRIES = [
    {
        "ts": 1.0,
        "user": "秋の並木道のシーンを作成して",
        "assistant": "秋の並木道のシーンを作成しました。石垣と木柵を配置しています。",
    },
    {
        "ts": 2.0,
        "user": "私の名前はかべです。好きなものはオレンジです",
        "assistant": "了解しました。名前と好きなものを覚えました。",
    },
]


# --- 設定 -------------------------------------------------------------------

def test_memt_read_gate_defaults_true() -> None:
    assert HarnessConfig().memt_read_gate is True


def test_memt_read_gate_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    mgr = ConfigManager(path=cfg_path)
    assert mgr.config.memt_read_gate is True

    mgr.update(ConfigUpdate(memt_read_gate=False))
    assert mgr.config.memt_read_gate is False
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["memt_read_gate"] is False
    assert ConfigManager(path=cfg_path).config.memt_read_gate is False


# --- 判定ロジック -------------------------------------------------------------

def test_recall_trigger_turns_on_without_index() -> None:
    d = decide_gate("前回の続きをお願い", [], None)
    assert d.read is True
    assert d.reason == "recall_trigger"


def test_personal_question_turns_on() -> None:
    d = decide_gate("私の好きなものを教えてください", [], None)
    assert d.read is True
    assert d.reason == "personal"


def test_personal_name_question_turns_on() -> None:
    d = decide_gate("私の名前と好きなものはなんでしょうか？", AUTUMN_ENTRIES, None)
    assert d.read is True
    assert d.reason in ("recall_trigger", "personal")


def test_topic_match_turns_on() -> None:
    d = decide_gate("秋の並木道の続きをやって", AUTUMN_ENTRIES, None)
    assert d.read is True
    assert d.reason == "topic_match"


def test_unrelated_weather_question_stays_off() -> None:
    d = decide_gate("今日の天気を教えてください", AUTUMN_ENTRIES, None)
    assert d.read is False
    assert d.reason == "off"


def test_unrelated_work_topic_stays_off() -> None:
    d = decide_gate(
        "PythonでCSVファイルを読み込んで売上を集計するスクリプトを書いてください",
        AUTUMN_ENTRIES,
        None,
    )
    assert d.read is False


def test_short_correction_keeps_on_after_personal() -> None:
    first = decide_gate("私の好きなものは何？", AUTUMN_ENTRIES, None)
    assert first.read is True
    second = decide_gate("違うよ", AUTUMN_ENTRIES, first.read)
    assert second.read is True
    assert second.reason == "continuation"


def test_backchannel_alone_does_not_turn_on() -> None:
    d = decide_gate("違うよ", AUTUMN_ENTRIES, None)
    assert d.read is False
    d2 = decide_gate("それで？", AUTUMN_ENTRIES, False)
    assert d2.read is False


def test_clearly_new_topic_drops_hysteresis() -> None:
    d = decide_gate(
        "PythonでCSVファイルを読み込んで売上を集計するスクリプトを書いてください",
        AUTUMN_ENTRIES,
        True,
    )
    assert d.read is False
    assert d.reason == "off"


def test_short_followup_keeps_on() -> None:
    d = decide_gate("それで？", AUTUMN_ENTRIES, True)
    assert d.read is True
    assert d.reason == "continuation"


# --- 索引ファイル -------------------------------------------------------------

def test_index_append_and_load_roundtrip(tmp_path: Path) -> None:
    slot_dir = tmp_path / "slot-a"
    assert load_index(slot_dir) == []
    append_index(slot_dir, user_summary="秋の並木道を作った", assistant_summary="作成しました", ts=1.0)
    append_index(slot_dir, user_summary="名前を教えた", assistant_summary="覚えました", ts=2.0)
    entries = load_index(slot_dir)
    assert len(entries) == 2
    assert entries[0]["user"] == "秋の並木道を作った"
    assert entries[1]["assistant"] == "覚えました"


def test_index_load_tolerates_broken_lines(tmp_path: Path) -> None:
    slot_dir = tmp_path / "slot-b"
    slot_dir.mkdir(parents=True)
    (slot_dir / "index.jsonl").write_text(
        '{"ts": 1.0, "user": "a", "assistant": "b"}\nnot-json\n\n{"ts": 2.0, "user": "c", "assistant": "d"}\n',
        encoding="utf-8",
    )
    entries = load_index(slot_dir)
    assert [e["user"] for e in entries] == ["a", "c"]


def test_backfill_from_recent_turns(tmp_path: Path) -> None:
    slot_dir = tmp_path / "slot-c"
    rec = SimpleNamespace(
        created_at=10.0,
        recent_turns=[{"user": "秋の並木道を作って", "assistant": "作りました"}],
        turns=[],
        memory_slot_id="slot-c",
    )
    n = backfill_index(slot_dir, [rec])
    assert n == 1
    entries = load_index(slot_dir)
    assert entries[0]["user"] == "秋の並木道を作って"
    # 既存の索引がある場合は上書きしない
    assert backfill_index(slot_dir, [rec]) == 0


def test_backfill_from_full_turns(tmp_path: Path) -> None:
    slot_dir = tmp_path / "slot-d"
    rec = SimpleNamespace(
        created_at=10.0,
        recent_turns=[],
        turns=[
            {"role": "user", "text": "私の名前はかべです"},
            {"role": "assistant", "text": "了解しました"},
            {"role": "user", "text": "好きなものはオレンジです"},
            {"role": "assistant", "text": "覚えました"},
        ],
        memory_slot_id="slot-d",
    )
    n = backfill_index(slot_dir, [rec])
    assert n == 2
    entries = load_index(slot_dir)
    assert entries[1]["user"] == "好きなものはオレンジです"


# --- AgentRunner 連携 -----------------------------------------------------------

class GateFakeClient:
    """memt_read を受け取れるフェイク。tool なしの1ステップで終わるターン。"""

    def __init__(self) -> None:
        self.chat_calls: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []

    async def get_status(self) -> ServerStatus:
        return ServerStatus(
            connected=True,
            server_url="http://mock",
            model_name="Qwen4-35B-MemT",
            total_slots=1,
            is_qwen4_template=True,
            vision_enabled=True,
            memt_enabled=True,
            persist_configured=True,
            persist_enabled=True,
            state_file="/tmp/mock_state.gguf",
            ledger={},
        )

    async def get_ledger(self) -> dict[str, Any]:
        return {}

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
        memt_read: bool | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.chat_calls.append(
            {"cache_prompt": cache_prompt, "memt_read": memt_read, "messages": list(messages)}
        )
        yield StreamEvent(kind="content", text="了解しました。")
        yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append({"prompt": prompt, "slot_id": slot_id})
        return {}


def _cfg(tmp_path: Path) -> HarnessConfig:
    return HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=True,
    )


@pytest.mark.asyncio
async def test_agent_passes_memt_read_off(tmp_path: Path) -> None:
    client = GateFakeClient()
    runner = AgentRunner(client=client, config=_cfg(tmp_path))  # type: ignore[arg-type]
    events = [
        ev
        async for ev in runner.run_turn(
            user_text="今日の天気は？",
            memt_read=False,
            gate_reason="off",
        )
    ]
    assert client.chat_calls, "生成が呼ばれていない"
    assert all(c["memt_read"] is False for c in client.chat_calls)
    complete = [e for e in events if e["type"] == "turn_complete"]
    assert complete and complete[0]["memt_gate"] == {
        "read": False,
        "reason": "off",
        "flipped": False,
    }


@pytest.mark.asyncio
async def test_agent_flip_disables_cache_prompt(tmp_path: Path) -> None:
    client = GateFakeClient()
    runner = AgentRunner(client=client, config=_cfg(tmp_path))  # type: ignore[arg-type]
    events = [
        ev
        async for ev in runner.run_turn(
            user_text="違うよ",
            memt_read=True,
            gate_reason="continuation",
            gate_flipped=True,
        )
    ]
    assert client.chat_calls
    assert all(c["cache_prompt"] is False for c in client.chat_calls)
    complete = [e for e in events if e["type"] == "turn_complete"]
    assert complete and complete[0]["memt_gate"]["flipped"] is True


@pytest.mark.asyncio
async def test_agent_without_gate_keeps_legacy_client_compatible(tmp_path: Path) -> None:
    """ゲート未使用時、memt_read を知らない旧シグネチャのクライアントでも壊れない。"""

    class LegacyFakeClient(GateFakeClient):
        async def stream_chat_completion(  # type: ignore[override]
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None,
            slot_id: int,
            temperature: float = 0.0,
            max_tokens: int = 2048,
            enable_thinking: bool = False,
            parallel_tool_calls: bool = True,
            cache_prompt: bool = True,
            cancel_event: asyncio.Event | None = None,
        ) -> AsyncIterator[StreamEvent]:
            self.chat_calls.append({"cache_prompt": cache_prompt, "messages": list(messages)})
            yield StreamEvent(kind="content", text="了解しました。")
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    client = LegacyFakeClient()
    runner = AgentRunner(client=client, config=_cfg(tmp_path))  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="こんにちは")]
    complete = [e for e in events if e["type"] == "turn_complete"]
    assert complete
    assert complete[0]["memt_gate"]["read"] is True
    assert complete[0]["memt_gate"]["reason"] == "disabled"
