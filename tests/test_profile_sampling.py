"""プロファイル単位のサンプリング上書き（会話用／エージェント用）のテスト。

背景: 本番は全体 temperature=0.0 かつ反復ペナルティ未送信で、Uncensored
プロファイルの長文創作が同一文の無限ループに落ちた（2026-12-05 実事象）。
対策として、プロファイルごとに2系統のサンプリング上書きを持たせる:
- sampling_chat: そのターンでツールをまだ実行していないステップ用
  （雑談・創作。温度と反復抑制でループを崩す）
- sampling_agent: ツール実行後のステップ・検収・回復再生成用（安定側）
切替はステップ開始時点の状態（ツール実行済みか／検収中か）だけで判定する。
2026-12-06 追加: エージェント用は土台に repeat_penalty=1.1 を敷く
（web_fetch 後の回答ステップが temperature=0.0 の greedy 反復ループに
陥った実事象への対策）。さらに同日、エージェント用 temperature の
0.0 は廃止され、下限 0.3 が resolve_sampling で保証されるように
なった（ループ回避をツールコールの安定より優先するユーザー指示）。
上書きが無いプロファイルではモード別の全体既定だけで生成する
（会話用 temperature は全体既定 temperature_chat = 0.8、エージェント用は
全体 temperature に下限 0.3。2026-12-05 ユーザー指示で会話用に既定の
温度を付けるよう変更）。
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner, resolve_sampling
from backend.config import (
    ConfigManager,
    HarnessConfig,
    ModelProfile,
    ProfileUpsert,
    SamplingOverride,
)
from backend.llama_client import LlamaServerClient, ServerStatus, StreamEvent


def _cfg(
    global_temp: float = 0.0,
    chat: SamplingOverride | None = None,
    agent: SamplingOverride | None = None,
    chat_temp: float = 0.8,
) -> HarnessConfig:
    return HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir="/tmp",
        temperature=global_temp,
        temperature_chat=chat_temp,
        active_profile_id="p1",
        model_profiles=[
            ModelProfile(id="p1", name="P1", sampling_chat=chat, sampling_agent=agent),
            ModelProfile(id="p2", name="P2"),
        ],
    )


def test_resolve_no_override_uses_mode_defaults() -> None:
    cfg = _cfg(global_temp=0.2)
    chat = resolve_sampling(cfg, agent_mode=False)
    # 会話用は全体既定 temperature_chat（既定 0.8）。全体 temperature は使わない
    assert chat["temperature"] == 0.8
    agent = resolve_sampling(cfg, agent_mode=True)
    # エージェント用は全体 temperature に下限 0.3 が適用される（0.2 → 0.3）
    assert agent["temperature"] == 0.3
    for params in (chat, agent):
        assert params["top_p"] is None
        assert params["top_k"] is None
        assert params["presence_penalty"] is None
        assert params["frequency_penalty"] is None
    # 会話用は反復抑制なし（温度で崩す）。エージェント用は土台に
    # repeat_penalty=1.1 が敷かれる（greedy 反復ループ対策）
    assert chat["repeat_penalty"] is None
    assert agent["repeat_penalty"] == 1.1


def test_resolve_chat_default_temperature_is_configurable() -> None:
    cfg = _cfg(global_temp=0.0, chat_temp=0.5)
    assert resolve_sampling(cfg, agent_mode=False)["temperature"] == 0.5
    # エージェント用は全体 temperature=0.0 でも下限 0.3 が適用される
    assert resolve_sampling(cfg, agent_mode=True)["temperature"] == 0.3


def test_resolve_chat_override_beats_chat_default() -> None:
    cfg = _cfg(chat_temp=0.8, chat=SamplingOverride(temperature=0.85))
    assert resolve_sampling(cfg, agent_mode=False)["temperature"] == 0.85


def test_resolve_chat_and_agent_are_independent() -> None:
    cfg = _cfg(
        global_temp=0.0,
        chat=SamplingOverride(temperature=0.85, repeat_penalty=1.13),
        agent=SamplingOverride(temperature=0.0),
    )
    chat = resolve_sampling(cfg, agent_mode=False)
    assert chat["temperature"] == 0.85
    assert chat["repeat_penalty"] == 1.13
    agent = resolve_sampling(cfg, agent_mode=True)
    # プロファイル上書きで 0.0 を指定しても下限 0.3 が適用される（仕様）
    assert agent["temperature"] == 0.3
    # エージェント側に repeat_penalty の上書きが無いので土台の 1.1 が残る
    assert agent["repeat_penalty"] == 1.1


def test_resolve_agent_repeat_penalty_override_wins() -> None:
    cfg = _cfg(agent=SamplingOverride(repeat_penalty=1.25))
    assert resolve_sampling(cfg, agent_mode=True)["repeat_penalty"] == 1.25


def test_resolve_partial_override_keeps_other_keys_unset() -> None:
    cfg = _cfg(global_temp=0.3, chat_temp=0.3, chat=SamplingOverride(repeat_penalty=1.2))
    chat = resolve_sampling(cfg, agent_mode=False)
    # temperature は会話用の全体既定（temperature_chat）から来る
    assert chat["temperature"] == 0.3
    assert chat["repeat_penalty"] == 1.2
    agent = resolve_sampling(cfg, agent_mode=True)
    assert agent["temperature"] == 0.3
    # 会話側の上書きは漏れず、エージェント用の土台 1.1 が効く
    assert agent["repeat_penalty"] == 1.1


def test_upsert_roundtrips_sampling(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    mgr = ConfigManager(path)
    mgr.upsert_profile(
        ProfileUpsert(
            id="unc-like",
            name="Unc-like",
            server_url="http://127.0.0.1:18085",
            template_family="qwen4",
            sampling_chat=SamplingOverride(temperature=0.85, repeat_penalty=1.13, top_p=0.95),
            sampling_agent=SamplingOverride(temperature=0.0),
        )
    )
    reloaded = ConfigManager(path)
    prof = [p for p in reloaded.config.model_profiles if p.id == "unc-like"]
    assert len(prof) == 1
    assert prof[0].sampling_chat is not None
    assert prof[0].sampling_chat.temperature == 0.85
    assert prof[0].sampling_chat.repeat_penalty == 1.13
    assert prof[0].sampling_chat.top_p == 0.95
    assert prof[0].sampling_agent is not None
    assert prof[0].sampling_agent.temperature == 0.0
    others = [p for p in reloaded.config.model_profiles if p.id != "unc-like"]
    assert all(p.sampling_chat is None and p.sampling_agent is None for p in others)


def test_legacy_config_without_sampling_loads_none(tmp_path: Path) -> None:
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
    assert mgr.config.model_profiles[0].sampling_chat is None
    assert mgr.config.model_profiles[0].sampling_agent is None


class _SamplingRecordingClient:
    """サンプリング引数を記録するモック。tool_first=True なら初回に write_file を返す。"""

    def __init__(self, *, tool_first: bool) -> None:
        self.calls: list[dict[str, Any]] = []
        self._tool_first = tool_first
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
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(
            {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repeat_penalty": repeat_penalty,
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty,
            }
        )
        self._step += 1
        if self._tool_first and self._step == 1:
            yield StreamEvent(
                kind="done",
                tool_calls=[
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "demo.txt", "content": "hello\\n"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        else:
            yield StreamEvent(kind="content", text="demo.txt を作成しました。")
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        return {"ok": True}


def _sampling_cfg(tmp_path: Path) -> HarnessConfig:
    cfg = _cfg(
        global_temp=0.0,
        chat=SamplingOverride(temperature=0.85, repeat_penalty=1.13, top_p=0.95),
        agent=SamplingOverride(temperature=0.0),
    )
    cfg.workspace_dir = str(tmp_path)
    cfg.auto_commit = False
    return cfg


@pytest.mark.asyncio
async def test_chat_turn_uses_chat_sampling(tmp_path: Path) -> None:
    client = _SamplingRecordingClient(tool_first=False)
    runner = AgentRunner(client=client, config=_sampling_cfg(tmp_path))  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="短い小説を書いて")]
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["temperature"] == 0.85
    assert call["repeat_penalty"] == 1.13
    assert call["top_p"] == 0.95
    modes = [e.get("sampling_mode") for e in events if e.get("type") == "phase" and e.get("phase") == "thinking"]
    assert modes == ["chat"]


@pytest.mark.asyncio
async def test_default_profile_uses_mode_default_temperatures(tmp_path: Path) -> None:
    # プロファイル上書きが無い場合の既定: 会話ステップは temperature_chat
    # （0.8）、ツール実行後のステップは全体 temperature に下限 0.3。
    cfg = _cfg(global_temp=0.0)
    cfg.workspace_dir = str(tmp_path)
    cfg.auto_commit = False
    client = _SamplingRecordingClient(tool_first=True)
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="demo.txt を作って")]
    assert len(client.calls) == 3
    assert client.calls[0]["temperature"] == 0.8
    for call in client.calls[1:]:
        assert call["temperature"] == 0.3
    modes = [e.get("sampling_mode") for e in events if e.get("type") == "phase" and e.get("phase") == "thinking"]
    assert modes == ["chat", "agent", "agent"]


@pytest.mark.asyncio
async def test_tool_turn_switches_to_agent_sampling(tmp_path: Path) -> None:
    client = _SamplingRecordingClient(tool_first=True)
    runner = AgentRunner(client=client, config=_sampling_cfg(tmp_path))  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="demo.txt を作って")]
    # ツール実行ステップ + ドラフト応答 + 検収ステップ = 3 回
    assert len(client.calls) == 3
    first, rest = client.calls[0], client.calls[1:]
    assert first["temperature"] == 0.85
    assert first["repeat_penalty"] == 1.13
    for call in rest:
        # 上書きは 0.0 指定でも下限 0.3 が適用される
        assert call["temperature"] == 0.3
        # エージェント用の土台 repeat_penalty（1.1）が送られる
        assert call["repeat_penalty"] == 1.1
        assert call["top_p"] is None
    modes = [e.get("sampling_mode") for e in events if e.get("type") == "phase" and e.get("phase") == "thinking"]
    assert modes == ["chat", "agent", "agent"]


_SSE_OK = (
    'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
    'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":1,"prompt_tokens":1},"timings":{"predicted_n":1,"predicted_ms":10.0,"prompt_n":1,"prompt_ms":1.0,"predicted_per_second":50.0}}\n\n'
    "data: [DONE]\n\n"
).encode("utf-8")


class _CaptureHandler(BaseHTTPRequestHandler):
    bodies: list[dict[str, Any]] = []

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if self.path == "/v1/chat/completions":
            type(self).bodies.append(json.loads(raw.decode("utf-8")))
            body = _SSE_OK
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.mark.asyncio
async def test_client_sends_sampling_only_when_set() -> None:
    _CaptureHandler.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LlamaServerClient(f"http://127.0.0.1:{port}")
        msgs = [{"role": "user", "content": "hi"}]
        _ = [ev async for ev in client.stream_chat_completion(messages=msgs, tools=None, slot_id=0, temperature=0.0)]
        _ = [
            ev
            async for ev in client.stream_chat_completion(
                messages=msgs,
                tools=None,
                slot_id=0,
                temperature=0.85,
                repeat_penalty=1.13,
                top_p=0.95,
            )
        ]
    finally:
        server.shutdown()
    assert len(_CaptureHandler.bodies) == 2
    plain, sampled = _CaptureHandler.bodies
    assert plain["temperature"] == 0.0
    assert "repeat_penalty" not in plain
    assert "top_p" not in plain
    assert sampled["temperature"] == 0.85
    assert sampled["repeat_penalty"] == 1.13
    assert sampled["top_p"] == 0.95
