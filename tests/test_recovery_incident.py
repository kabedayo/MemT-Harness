"""再現テスト: 2026-12-05 10:59 の本番事象（chat-1796408052-107a11, turn 11）。

ステップ構成を実事象に合わせる:
  step 1: view_image + read_file（成功）
  step 2: update_plan + run_shell（成功）
  step 3: write_file の引数 JSON が壊れている（ハーネス側パース失敗 → エラーツール結果）
  step 4: llama-server が HTTP 500（ツールコール引数パース失敗）を返す
  step 5: 正常応答
この並びでターンが死なず回復するかを検証する。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner
from backend.config import HarnessConfig
from backend.llama_client import ServerStatus, StreamEvent

# 本番セッション記録に残っていたサーバー 500 の実文（column 11955）
PROD_SERVER_500 = (
    '/v1/chat/completions HTTP 500: {"error":{"code":500,'
    '"message":"Failed to parse tool call arguments as JSON: '
    "[json.exception.parse_error.101] parse error at line 1, column 11955: "
    "syntax error while parsing value - invalid string: missing closing quote; "
    "last read: '\\\"import bpy\\\\nimport random\\\\nimport math\\\\nimport os\\\\n'"
    '"}}'
)

# step 3 でモデルが生成した壊れた write_file 引数（Unterminated string）
BROKEN_WRITE_ARGS = (
    '{"path":"autumn_scene.py","content":"import bpy\\nimport random\\n'
    'import math\\nimport os\\n\\nrandom.seed(42)\\nOUTPUT_DIR = '
    '\\"/home/user/project/output\\"\\n'
    "os.makedirs(OUTPUT_DIR, exist_ok=True)\\n"
    + ("x" * 11000)  # 実際は約11k字のスクリプト本文。途中で文字列が閉じない
)


def _tc(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class IncidentClient:
    def __init__(self, *, server_failures_at_step4: int = 1) -> None:
        self.chat_calls: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.temperatures: list[float] = []
        self.gen_params: list[tuple[int, bool]] = []
        self._step = 0
        self._server_failures = server_failures_at_step4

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
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.chat_calls.append({"messages": list(messages), "slot_id": slot_id})
        self.temperatures.append(temperature)
        self.gen_params.append((max_tokens, enable_thinking))
        self._step += 1
        step = self._step
        # step 4 以降の呼び出し（=再試行含む）は失敗カウンタが残る限り 500 を返す
        if step >= 4 and self._server_failures > 0:
            self._server_failures -= 1
            raise RuntimeError(PROD_SERVER_500)
        if step == 1:
            yield StreamEvent(
                kind="done",
                tool_calls=[
                    _tc("c1", "read_file", '{"path": "autumn_scene.py"}'),
                ],
                finish_reason="tool_calls",
            )
        elif step == 2:
            yield StreamEvent(
                kind="done",
                tool_calls=[
                    _tc("c2", "run_shell", '{"command": "ls"}'),
                ],
                finish_reason="tool_calls",
            )
        elif step == 3:
            yield StreamEvent(
                kind="done",
                tool_calls=[_tc("c3", "write_file", BROKEN_WRITE_ARGS)],
                finish_reason="tool_calls",
            )
        else:
            yield StreamEvent(kind="content", text="分割して書き直しました。")
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append({"prompt": prompt, "slot_id": slot_id})
        return {"ok": True}


@pytest.mark.asyncio
async def test_incident_sequence_recovers(tmp_path: Path) -> None:
    (tmp_path / "autumn_scene.py").write_text("# old\n", encoding="utf-8")
    client = IncidentClient(server_failures_at_step4=1)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [ev async for ev in runner.run_turn(user_text="スクリプトを再開して")]

    errors = [e for e in events if e["type"] == "error"]
    recovering = [
        e for e in events if e["type"] == "phase" and e.get("phase") == "recovering"
    ]
    print("chat_calls:", len(client.chat_calls))
    print("errors:", errors)
    print("recovering events:", recovering)
    assert not errors, f"ターンが死んだ: {errors}"
    assert recovering, "回復イベントが発行されていない"
    assert [e for e in events if e["type"] == "turn_complete"]


@pytest.mark.asyncio
async def test_incident_sequence_persistent_server_failure(tmp_path: Path) -> None:
    (tmp_path / "autumn_scene.py").write_text("# old\n", encoding="utf-8")
    client = IncidentClient(server_failures_at_step4=99)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [ev async for ev in runner.run_turn(user_text="スクリプトを再開して")]

    errors = [e for e in events if e["type"] == "error"]
    recovering = [
        e for e in events if e["type"] == "phase" and e.get("phase") == "recovering"
    ]
    print("chat_calls:", len(client.chat_calls))
    print("recovering count:", len(recovering))
    assert errors, "上限到達時はエラーで終わるはず"
    # step4 の試行は 初回 + リトライ5回 = 6回のはず
    # (2026-12-06 変更: 本事象は column 11955 + last read 抜粋から
    # 「巨大ツールコール」クラスに判定され、専用予算 5 回が適用される)
    assert len(client.chat_calls) == 3 + 6
    # 諦める場合も、回復を試みた回数が最終エラーに残る
    assert "自動回復" in errors[0]["message"]
    assert "5 回試行" in errors[0]["message"]


def _feedbacks(client: IncidentClient) -> list[str]:
    """各 chat 呼び出しに含まれる自動回復フィードバック文を順に取り出す。"""
    out: list[str] = []
    for call in client.chat_calls:
        for m in call["messages"]:
            c = str(m.get("content", ""))
            if m.get("role") == "user" and "自動回復" in c:
                out.append(c)
    return out


@pytest.mark.asyncio
async def test_recovery_raises_temperature_and_escalates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """同一箇所で壊し続けるケース: temperature が上がり、指示が段階的に強まり、
    同一箇所の再破損が明示され、回復イベントがログに残る。"""
    import logging

    (tmp_path / "autumn_scene.py").write_text("# old\n", encoding="utf-8")
    client = IncidentClient(server_failures_at_step4=2)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
        temperature=0.0,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING, logger="backend.agent"):
        events = [ev async for ev in runner.run_turn(user_text="スクリプトを再開して")]

    assert not [e for e in events if e["type"] == "error"]
    # step4: 初回(0.3) → リトライ1(>0) → リトライ2(さらに高い)。
    # config で temperature=0.0 を指定しても、エージェント用には下限 0.3 が
    # 適用される（2026-12-06 仕様: エージェント用を 0.0 に落とさない）。
    temps = client.temperatures
    assert temps[3] == 0.3
    assert temps[4] > temps[3]
    assert temps[5] > temps[4]

    fbs = _feedbacks(client)
    # 呼び出し5回目の messages に 1回目フィードバック、6回目に 1・2 回目が入る
    assert len(fbs) >= 3
    # 本事象は「巨大ツールコール」クラス: サーバー側フィードバックは汎用の
    # エスカレーション文ではなく、write_file_chunk による分割指示になる
    first_server_fb = fbs[0]
    assert "write_file_chunk" in first_server_fb
    assert "3000" in first_server_fb
    # 2回目のサーバー側フィードバックも分割指示＋同一箇所の明示
    second_server_fb = fbs[-1]
    assert "write_file_chunk" in second_server_fb
    assert "同一箇所" in second_server_fb
    assert "11955" in second_server_fb

    # 回復イベントが WARNING ログに残る
    rec_logs = [
        r for r in caplog.records if "tool-call parse recovery" in r.getMessage()
    ]
    assert rec_logs, [r.getMessage() for r in caplog.records]
    assert any("same_column=True" in r.getMessage() for r in rec_logs)

    # turn_complete に回復の集計が載る
    completes = [e for e in events if e["type"] == "turn_complete"]
    assert completes
    rec = completes[0].get("recovery") or {}
    # サーバー側2件の破損を観測し、ターン自体は完走した。step 3 の
    # ハーネス側破損は JSON 修復で救済され実行に回るため、破損として数えない
    # （2026-12-06 の寛容修復の仕様変更に伴う期待値更新）。
    assert rec.get("parse_failures") == 2
    assert rec.get("server_parse_failures") == 2
    assert rec.get("recovered") is True


@pytest.mark.asyncio
async def test_recovery_boosts_budget_and_disables_thinking(tmp_path: Path) -> None:
    """打ち切り形跡のある破損のあとは、次生成で thinking を切り max_tokens を
    倍増する（reasoning が予算を食ってツールコール本体が切れる再発防止）。"""
    (tmp_path / "autumn_scene.py").write_text("# old\n", encoding="utf-8")
    client = IncidentClient(server_failures_at_step4=1)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
        temperature=0.0,
        max_tokens=4096,
        enable_thinking=True,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [ev async for ev in runner.run_turn(user_text="スクリプトを再開して")]

    assert not [e for e in events if e["type"] == "error"]
    params = client.gen_params
    # step 1 は通常予算（4096 / thinking あり）
    assert params[0] == (4096, True)
    # step 3 のハーネス側破損は JSON 修復で救済されるため、この時点では
    # まだブーストされない（2026-12-06 の寛容修復の仕様変更に伴う更新）
    assert params[3] == (4096, True)
    # サーバー側 500（打ち切り形跡あり）のリトライからブーストされる
    assert params[4] == (8192, False)
    completes = [e for e in events if e["type"] == "turn_complete"]
    assert completes and (completes[0].get("recovery") or {}).get(
        "boosted_generations", 0
    ) >= 1


@pytest.mark.asyncio
async def test_boost_escalates_with_retries(tmp_path: Path) -> None:
    (tmp_path / "autumn_scene.py").write_text("# old\n", encoding="utf-8")
    client = IncidentClient(server_failures_at_step4=99)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
        max_tokens=4096,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    _ = [ev async for ev in runner.run_turn(user_text="スクリプトを再開して")]

    params = client.gen_params
    # step4 の試行列: step 3 の破損は修復で救済されるため初回は通常予算、
    # サーバー側リトライで boost 1, 2, 3 と上がる（同上の仕様変更で1つ後ろへ）
    assert params[3][0] == 4096
    assert params[4][0] == 8192
    assert params[5][0] == 16384
    assert params[6][0] == 32768


@pytest.mark.asyncio
async def test_retry_temperature_never_lowers_config(tmp_path: Path) -> None:
    from backend.agent import _retry_temperature

    assert _retry_temperature(0.0, 1) == pytest.approx(0.5)
    assert _retry_temperature(0.0, 2) == pytest.approx(0.7)
    assert _retry_temperature(0.0, 3) == pytest.approx(0.9)
    assert _retry_temperature(1.2, 1) == pytest.approx(1.2)
