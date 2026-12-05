"""本文の同一フレーズ反復ループ検知と自動回復のテスト。

背景: 2026-12-06 の本番事象。Uncensored プロファイルで記事 URL を
web_fetch した後の回答ステップがエージェント用（temperature=0.0、
反復抑制なし）に分類され、本文が「…ではなく、記事の中で一番魅力的
だった「Claudeさんと同じく」…」の無限反復になった。既存の自動回復は
ツールコール JSON 破損専用で、通常文の反復は検知対象外だった。

対策:
- _detect_repetition_loop で生成中の本文末尾の周期性を監視する
- 検知したらそのステップを打ち切り、温度を上げ＋repeat_penalty を
  強めて再生成する（最大 MAX_LOOP_RETRIES 回）
- 上限到達時はループ開始＋1周期分までの本文で確定する
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import (
    MAX_LOOP_RETRIES,
    AgentRunner,
    _detect_repetition_loop,
)
from backend.config import HarnessConfig
from backend.llama_client import ServerStatus, StreamEvent

PHRASE = "ではなく、記事の中で一番魅力的だった「Claudeさんと同じく」"
NORMAL = "記事を読みました。48手の中では、背面騎乗位が一番魅力的だと思いました。理由はイラストの構図が分かりやすかったからです。"


def _loop_chunks(repeats: int = 12, prefix: str = "私が一番好きなのは") -> list[str]:
    chunks = [prefix]
    chunks.extend([PHRASE] * repeats)
    return chunks


# --- 検知器の単体テスト -------------------------------------------------------


def test_detector_catches_incident_pattern() -> None:
    text = "私が一番好きなのは" + PHRASE * 12
    detected = _detect_repetition_loop(text)
    assert detected is not None
    keep_until, period = detected
    assert period > 0
    kept = text[:keep_until]
    # 保持されるのはフレーズの最初の 1 回分＋前置き程度まで
    assert kept.count("Claudeさんと同じく") <= 2
    assert len(kept) < len(text) // 2


def test_detector_ignores_normal_text() -> None:
    text = (
        "今日は天気が良かったので、駅前の店で昼食を食べました。"
        "そのあと本屋に寄って、気になっていた小説を一冊買いました。"
        "帰宅してからは買った本を読みながら、ゆっくりお茶を飲みました。"
        "夜は明日の予定を確認して、早めに休むことにしました。"
        "明日は朝から会議があるので、資料の最終確認も済ませてあります。"
        "そのために、目覚ましをいつもより少し早めにセットしておきました。"
    )
    assert len(text) >= 160
    assert _detect_repetition_loop(text) is None


def test_detector_ignores_short_text() -> None:
    # 閾値未満の短い反復は検知しない（誤検知で通常応答を壊さない）
    assert _detect_repetition_loop(PHRASE * 3) is None


def test_detector_tail_based() -> None:
    # 末尾の 5 回反復は検知する（末尾基準の検知であることの確認）
    text = ("今日は良い天気ですね、散歩に出かけましょう。" * 3) + (
        "明日も晴れるといいですね、洗濯物を干しましょう。" * 5
    )
    assert _detect_repetition_loop(text) is not None


# --- ランナーの回復テスト -----------------------------------------------------


class _ScriptedClient:
    """呼び出しごとに決められた content チャンク列を返すモック。"""

    def __init__(self, scripts: list[list[str]]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._scripts = scripts
        self._step = 0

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
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(
            {
                "temperature": temperature,
                "repeat_penalty": repeat_penalty,
                "top_p": top_p,
            }
        )
        idx = min(self._step, len(self._scripts) - 1)
        self._step += 1
        for chunk in self._scripts[idx]:
            yield StreamEvent(kind="content", text=chunk)
        yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        return {"ok": True}


def _cfg(tmp_path: Path) -> HarnessConfig:
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        temperature=0.0,
        temperature_chat=0.8,
    )
    cfg.auto_commit = False
    return cfg


def _final_reply(events: list[dict[str, Any]]) -> str:
    completes = [e for e in events if e.get("type") == "turn_complete"]
    assert completes, "turn_complete が出ていない"
    return str(completes[-1].get("final_reply") or "")


@pytest.mark.asyncio
async def test_loop_then_normal_recovers(tmp_path: Path) -> None:
    client = _ScriptedClient([_loop_chunks(), [NORMAL]])
    runner = AgentRunner(client=client, config=_cfg(tmp_path))  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="記事を読んで感想を言って")]
    # ループした生成 + 回復再生成の 2 回
    assert len(client.calls) == 2
    # 回復側は温度が上がり、反復抑制が強められている
    assert client.calls[1]["temperature"] >= 0.7
    assert (client.calls[1]["repeat_penalty"] or 1.0) >= 1.2
    # 表示リセットと回復フェーズが通知されている
    assert any(e.get("type") == "step_reset" for e in events)
    assert any(e.get("phase") == "recovering" for e in events)
    # 最終応答は正常な本文
    assert _final_reply(events) == NORMAL


@pytest.mark.asyncio
async def test_loop_exhaustion_truncates(tmp_path: Path) -> None:
    client = _ScriptedClient([_loop_chunks()])
    runner = AgentRunner(client=client, config=_cfg(tmp_path))  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="記事を読んで感想を言って")]
    # 初回 + MAX_LOOP_RETRIES 回の再生成で打ち止め
    assert len(client.calls) == 1 + MAX_LOOP_RETRIES
    reply = _final_reply(events)
    # ループは除去され、フレーズは最初の 1 回分程度しか残らない
    assert reply.count("Claudeさんと同じく") <= 2
    assert len(reply) < 200


@pytest.mark.asyncio
async def test_normal_text_no_recovery(tmp_path: Path) -> None:
    client = _ScriptedClient([[NORMAL]])
    runner = AgentRunner(client=client, config=_cfg(tmp_path))  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="感想を言って")]
    assert len(client.calls) == 1
    assert not any(e.get("type") == "step_reset" for e in events)
    assert _final_reply(events) == NORMAL
