from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner
from backend.config import HarnessConfig
from backend.handover import build_transcript, generate_session_summary, prepare_handover
from backend.llama_client import ServerStatus, StreamEvent
from backend.sessions import SessionStore


SUMMARY_TEXT = (
    "①目的: 秋の参道シーンを Blender で作る『紅葉テスト』プロジェクト。\n"
    "②完了したこと: autumn_big.py の骨格を作成した。\n"
    "③決定事項: プロジェクト名は『紅葉テスト』、使うファイルは autumn_big.py。\n"
    "④残っている作業: 柵の追加。\n"
    "⑤重要なファイルパス・数値: autumn_big.py。"
)

FACT_TURNS = [
    {
        "role": "user",
        "text": "プロジェクト名は『紅葉テスト』、使うファイルは autumn_big.py、残作業は柵の追加です",
    },
    {"role": "assistant", "text": "了解しました。その内容で進めます。"},
]


class FakeSummaryClient:
    """tools=None の呼び出し（要約生成）では要約文を返し、それ以外は通常応答を返すフェイク。"""

    def __init__(self) -> None:
        self.chat_calls: list[dict[str, Any]] = []
        self.summary_calls: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.ledger: dict[str, Any] = {"enabled": True, "items": []}

    async def get_status(self) -> ServerStatus:
        return ServerStatus(
            connected=True,
            server_url="http://mock",
            model_name="Mock",
            vision_enabled=True,
            memt_enabled=True,
            ledger=self.ledger,
        )

    async def get_ledger(self) -> dict[str, Any]:
        return self.ledger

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
        if tools is None:
            self.summary_calls.append({"messages": list(messages), "slot_id": slot_id})
            yield StreamEvent(kind="content", text=SUMMARY_TEXT)
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")
            return
        self.chat_calls.append({"messages": list(messages), "slot_id": slot_id})
        yield StreamEvent(kind="content", text="了解しました。")
        yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append({"prompt": prompt, "slot_id": slot_id})
        return {"ok": True}


def test_build_transcript_formats_roles_and_skips_others() -> None:
    turns = [
        {"role": "user", "text": "よろしく"},
        {"role": "tool", "text": "ツール結果は含めない"},
        {"role": "assistant", "text": "了解"},
        {"role": "user", "text": "   "},
    ]
    transcript = build_transcript(turns)
    assert transcript == "ユーザー: よろしく\nアシスタント: 了解"


@pytest.mark.asyncio
async def test_generate_session_summary_without_commit() -> None:
    client = FakeSummaryClient()
    summary = await generate_session_summary(client, FACT_TURNS)  # type: ignore[arg-type]

    assert summary == SUMMARY_TEXT
    assert len(client.summary_calls) == 1
    sent = client.summary_calls[0]["messages"]
    # 5 点の指示と履歴の事実がプロンプトに含まれている
    assert "①目的" in sent[1]["content"]
    assert "⑤重要なファイルパス・数値" in sent[1]["content"]
    assert "紅葉テスト" in sent[1]["content"]
    # 要約生成では commit しない
    assert client.commits == []
    assert client.chat_calls == []

    # 空の履歴ではモデルを呼ばない
    assert await generate_session_summary(client, []) == ""  # type: ignore[arg-type]
    assert len(client.summary_calls) == 1


@pytest.mark.asyncio
async def test_prepare_handover_generates_saves_and_attaches(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    a = store.create(title="A")
    store.save_full(a.id, turns=FACT_TURNS)
    b = store.create(title="B")

    client = FakeSummaryClient()
    result = await prepare_handover(store, client, new_session_id=b.id)  # type: ignore[arg-type]

    assert result == SUMMARY_TEXT
    # 要約は前セッションに紐づけて保存され、新セッションへ引き継がれる
    assert store.get(a.id).summary == SUMMARY_TEXT  # type: ignore[union-attr]
    assert store.get(b.id).handover_summary == SUMMARY_TEXT  # type: ignore[union-attr]
    assert len(client.summary_calls) == 1

    summaries = {s.id: s for s in store.list_summaries()}
    assert summaries[a.id].has_summary is True
    assert summaries[b.id].has_handover is True

    # 次の後継セッションでは保存済み要約を再利用し、再生成しない
    c = store.create(title="C")
    result_c = await prepare_handover(store, client, new_session_id=c.id)  # type: ignore[arg-type]
    assert result_c == SUMMARY_TEXT
    assert len(client.summary_calls) == 1
    assert store.get(c.id).handover_summary == SUMMARY_TEXT  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_prepare_handover_opt_out_and_no_previous(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    client = FakeSummaryClient()

    # 前セッションが無い場合は何もしない
    first = store.create(title="first")
    assert await prepare_handover(store, client, new_session_id=first.id) == ""  # type: ignore[arg-type]
    assert client.summary_calls == []

    # 引き継ぎ不要が選ばれた場合は生成も差し込みもしない
    store.save_full(first.id, turns=FACT_TURNS)
    second = store.create(title="second")
    assert (
        await prepare_handover(store, client, new_session_id=second.id, include_handover=False)  # type: ignore[arg-type]
        == ""
    )
    assert client.summary_calls == []
    assert store.get(second.id).handover_summary == ""  # type: ignore[union-attr]
    assert store.get(first.id).summary == ""  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_run_turn_injects_handover_into_system_prompt(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
    )

    client = FakeSummaryClient()
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    _ = [
        ev
        async for ev in runner.run_turn(
            user_text="前の続き、残ってる作業は何？",
            handover_summary=SUMMARY_TEXT,
        )
    ]
    system_content = client.chat_calls[0]["messages"][0]["content"]
    assert "【前セッションの引き継ぎ】" in system_content
    assert "柵の追加" in system_content
    assert "autumn_big.py" in system_content

    # 引き継ぎが無い場合は差し込まれない
    client2 = FakeSummaryClient()
    runner2 = AgentRunner(client=client2, config=cfg)  # type: ignore[arg-type]
    _ = [ev async for ev in runner2.run_turn(user_text="こんにちは")]
    assert "【前セッションの引き継ぎ】" not in client2.chat_calls[0]["messages"][0]["content"]
