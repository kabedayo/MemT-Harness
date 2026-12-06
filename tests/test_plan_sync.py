"""プラン自動同期（PlanSyncTracker＋エージェントループ）のテスト。

モデルが update_plan を自発的に呼ばなくても、ハーネス側が
(1) 陳腐化ナッジと (2) 終了前の強制同期でプランを現実に合わせることを検証する。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest

from backend.agent import (
    PLAN_SYNC_MAX_NUDGES,
    PLAN_SYNC_STALE_STEPS,
    AgentRunner,
    PlanSyncTracker,
    _build_plan_forced_sync_feedback,
    _build_plan_nudge_feedback,
)
from backend.config import HarnessConfig
from backend.llama_client import ServerStatus, StreamEvent


def _steps(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"title": t, "status": s} for t, s in pairs]


# --- PlanSyncTracker 単体 -------------------------------------------------------


def test_tracker_no_plan_never_nudges_or_forces() -> None:
    tr = PlanSyncTracker()
    for _ in range(20):
        tr.record_tool_execution()
    assert not tr.should_nudge()
    assert not tr.needs_forced_sync()


def test_tracker_all_done_plan_never_nudges_or_forces() -> None:
    tr = PlanSyncTracker()
    tr.record_plan(_steps(("A", "done"), ("B", "failed")))
    for _ in range(20):
        tr.record_tool_execution()
    assert not tr.has_open_plan
    assert not tr.should_nudge()
    assert not tr.needs_forced_sync()


def test_tracker_nudge_after_threshold_and_reset_on_update() -> None:
    tr = PlanSyncTracker()
    tr.record_plan(_steps(("A", "in_progress"), ("B", "pending")))
    for _ in range(PLAN_SYNC_STALE_STEPS - 1):
        tr.record_tool_execution()
    assert not tr.should_nudge()
    tr.record_tool_execution()
    assert tr.should_nudge()
    tr.note_nudge()
    assert not tr.should_nudge()  # ナッジでカウンタはリセットされる
    # update_plan 成功でもリセットされる
    for _ in range(PLAN_SYNC_STALE_STEPS):
        tr.record_tool_execution()
    assert tr.should_nudge()
    tr.record_plan(_steps(("A", "done"), ("B", "in_progress")))
    assert tr.steps_since_update == 0
    assert not tr.should_nudge()


def test_tracker_nudge_cap_per_turn() -> None:
    tr = PlanSyncTracker()
    tr.record_plan(_steps(("A", "in_progress")))
    for _ in range(PLAN_SYNC_MAX_NUDGES):
        for _ in range(PLAN_SYNC_STALE_STEPS):
            tr.record_tool_execution()
        assert tr.should_nudge()
        tr.note_nudge()
    for _ in range(PLAN_SYNC_STALE_STEPS):
        tr.record_tool_execution()
    assert not tr.should_nudge()  # 上限到達後はもう促さない


def test_tracker_forced_sync_only_once() -> None:
    tr = PlanSyncTracker()
    tr.record_plan(_steps(("A", "in_progress")))
    assert tr.needs_forced_sync()
    tr.mark_forced_sync_used()
    assert not tr.needs_forced_sync()
    # プランが全て終端になれば強制同期は不要
    tr2 = PlanSyncTracker()
    tr2.record_plan(_steps(("A", "done")))
    assert not tr2.needs_forced_sync()


def test_feedback_texts_mention_open_items() -> None:
    tr = PlanSyncTracker()
    tr.record_plan(_steps(("build.py作成", "in_progress"), ("レンダー", "pending")))
    nudge = _build_plan_nudge_feedback(tr)
    forced = _build_plan_forced_sync_feedback(tr)
    assert "update_plan" in nudge and "build.py作成" in nudge
    assert "update_plan" in forced and "レンダー" in forced


# --- エージェントループ経由 ------------------------------------------------------

ToolScript = Callable[[int, list[dict[str, Any]]], tuple[str, list[dict[str, Any]]]]


class ScriptedClient:
    """呼び出し回数ごとに台本どおり応答するフェイククライアント。"""

    def __init__(self, script: ToolScript) -> None:
        self.script = script
        self.chat_calls: list[list[dict[str, Any]]] = []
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
        self, *, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        self.chat_calls.append(list(messages))
        text, tool_calls = self.script(len(self.chat_calls), list(messages))
        if text:
            yield StreamEvent(kind="content", text=text)
        yield StreamEvent(
            kind="done",
            tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
        )

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append({"prompt": prompt, "slot_id": slot_id})
        return {"ok": True}


def _tc(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def _plan_tc(steps: list[dict[str, str]], call_id: str) -> dict[str, Any]:
    return _tc("update_plan", {"steps": steps}, call_id)


def _count_marker(calls: list[list[dict[str, Any]]], marker: str) -> int:
    """最終呼び出し時点の会話にマーカー文字列が何回現れるか（=注入回数）。"""
    if not calls:
        return 0
    return sum(
        1
        for m in calls[-1]
        if isinstance(m.get("content"), str) and marker in m["content"]
    )


@pytest.mark.asyncio
async def test_loop_nudges_once_after_five_tool_steps_and_resets(tmp_path: Path) -> None:
    (tmp_path / "memo.txt").write_text("hello", encoding="utf-8")
    open_plan = _steps(("読む", "in_progress"), ("まとめる", "pending"))
    synced_plan = _steps(("読む", "done"), ("まとめる", "in_progress"))
    done_plan = _steps(("読む", "done"), ("まとめる", "done"))

    def script(n: int, _messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        if n == 1:
            return "", [_plan_tc(open_plan, "c1")]
        if 2 <= n <= 6:  # ツール実行 5 ステップ（update_plan なし）
            return "", [_tc("read_file", {"path": "memo.txt"}, f"c{n}")]
        if n == 7:  # ナッジを受けてプランを同期する
            return "", [_plan_tc(synced_plan, "c7")]
        if n == 8:  # 終了を試みる（まだ未完了あり→強制同期が入る）
            return "途中報告です。", []
        if n == 9:
            return "", [_plan_tc(done_plan, "c9")]
        return "完了しました。", []

    client = ScriptedClient(script)
    cfg = HarnessConfig(llama_server_url="http://mock", workspace_dir=str(tmp_path))
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="memo を読んでまとめて")]

    # ナッジは 5 ステップ経過後の生成（7 回目）の会話にちょうど 1 回だけ入る
    assert _count_marker(client.chat_calls, "プラン同期】実行プランが古いままです") == 1
    nudge_call = client.chat_calls[6]
    assert any(
        isinstance(m.get("content"), str) and "実行プランが古いままです" in m["content"]
        for m in nudge_call
    )
    # 同期後はカウンタがリセットされ、追加のナッジは入らない（上記の ==1 が担保）
    # 終了前の強制同期も 1 回だけ
    assert _count_marker(client.chat_calls, "プラン同期（必須）") == 1
    plan_sync_events = [e for e in events if e.get("type") == "plan_sync"]
    assert [e["reason"] for e in plan_sync_events] == ["stale", "forced_before_finish"]
    complete = [e for e in events if e.get("type") == "turn_complete"]
    assert complete and "完了しました" in complete[0]["final_reply"]


@pytest.mark.asyncio
async def test_loop_forces_one_sync_before_finish_then_accepts(tmp_path: Path) -> None:
    open_plan = _steps(("作業", "in_progress"))

    def script(n: int, _messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        if n == 1:
            return "", [_plan_tc(open_plan, "c1")]
        if n == 2:
            return "終わりました。", []  # 未完了プランで終了を試みる
        if n == 3:
            # 強制同期の追加ステップでも update_plan を呼ばない
            return "やっぱり終わりました。", []
        return "想定外の呼び出し", []

    client = ScriptedClient(script)
    cfg = HarnessConfig(llama_server_url="http://mock", workspace_dir=str(tmp_path))
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="作業して")]

    # 強制同期は 1 回だけ差し込まれ、2 回目の終了はそのまま受け入れられる
    assert len(client.chat_calls) == 3
    assert _count_marker(client.chat_calls, "プラン同期（必須）") == 1
    complete = [e for e in events if e.get("type") == "turn_complete"]
    assert complete and complete[0]["final_reply"] == "やっぱり終わりました。"


@pytest.mark.asyncio
async def test_loop_no_plan_or_all_done_plan_is_never_forced(tmp_path: Path) -> None:
    done_plan = _steps(("作業", "done"))

    def script(n: int, _messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        if n == 1:
            return "", [_plan_tc(done_plan, "c1")]
        return "完了です。", []

    client = ScriptedClient(script)
    cfg = HarnessConfig(llama_server_url="http://mock", workspace_dir=str(tmp_path))
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="作業して")]

    assert len(client.chat_calls) == 2  # 追加ステップは発生しない
    assert not [e for e in events if e.get("type") == "plan_sync"]
    complete = [e for e in events if e.get("type") == "turn_complete"]
    assert complete and complete[0]["final_reply"] == "完了です。"
