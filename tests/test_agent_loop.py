from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner
from backend.config import HarnessConfig
from backend.llama_client import ServerStatus, StreamEvent


class FakeLlamaClient:
    def __init__(self, *, vision_enabled: bool = True) -> None:
        self.vision_enabled = vision_enabled
        self.chat_calls: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.ledger: dict[str, Any] = {
            "enabled": True,
            "pending_count": 1,
            "done_count": 0,
            "items": [{"id": 1, "text": "README更新", "status": "pending"}],
        }
        self._step = 0

    async def get_status(self) -> ServerStatus:
        return ServerStatus(
            connected=True,
            server_url="http://mock",
            model_name="Qwen4-35B-MemT",
            total_slots=1,
            is_qwen4_template=True,
            vision_enabled=self.vision_enabled,
            memt_enabled=True,
            persist_configured=True,
            persist_enabled=True,
            state_file="/tmp/mock_state.gguf",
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
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.chat_calls.append({"messages": list(messages), "slot_id": slot_id, "cache_prompt": cache_prompt})
        self._step += 1
        if self._step == 1:
            yield StreamEvent(
                kind="done",
                tool_calls=[
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "demo.txt", "content": "hello memt\\n"}',
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        else:
            yield StreamEvent(kind="content", text="demo.txt を作成しました。")
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append({"prompt": prompt, "slot_id": slot_id})
        return {"ok": True}


@pytest.mark.asyncio
async def test_agent_loop_executes_tool_and_commits_summary_only(tmp_path: Path) -> None:
    client = FakeLlamaClient()
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=True,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [ev async for ev in runner.run_turn(user_text="demo.txt を作って")]

    assert (tmp_path / "demo.txt").read_text(encoding="utf-8") == "hello memt\n"
    # 生成2回（ツール実行→ドラフト応答）＋検収ループの検収生成1回 = 3回。
    # FakeLlamaClient は検収ラウンドでも同じテキストを返し、修正なしで検収が完了する。
    assert len(client.chat_calls) == 3
    assert client.chat_calls[0]["cache_prompt"] is False
    assert client.chat_calls[1]["cache_prompt"] is True
    # Ledger injected into system prompt
    assert "README更新" in client.chat_calls[0]["messages"][0]["content"]

    # Exactly 1 commit at turn end
    assert len(client.commits) == 1
    committed_prompt = client.commits[0]["prompt"]
    assert "demo.txt を作って" in committed_prompt
    assert "作成/書込:demo.txt(+1/-0)" in committed_prompt
    assert "hello memt" not in committed_prompt  # Raw file content NOT mixed into MemT state!

    event_types = [e["type"] for e in events]
    assert "tool_start" in event_types
    assert "tool_result" in event_types
    assert "commit_status" in event_types
    assert "turn_complete" in event_types


@pytest.mark.asyncio
async def test_image_rejected_cleanly_without_vision(tmp_path: Path) -> None:
    client = FakeLlamaClient(vision_enabled=False)
    cfg = HarnessConfig(llama_server_url="http://mock", workspace_dir=str(tmp_path))
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [
        ev
        async for ev in runner.run_turn(
            user_text="この画像を見て",
            images=["data:image/png;base64,iVBORw0KGgo="],
        )
    ]
    assert events[0]["type"] == "error"
    assert "--mmproj" in events[0]["message"]
    assert len(client.commits) == 0


@pytest.mark.asyncio
async def test_workspace_tree_and_raw_conversation_history(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<h1>Game</h1>", encoding="utf-8")
    (tmp_path / "game.js").write_text("console.log('ok')", encoding="utf-8")

    client = FakeLlamaClient()
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        include_workspace_tree=True,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    history = [
        {"user": "避けゲーを作って", "assistant": "index.html と game.js を作成しました。"},
    ]
    events = [
        ev
        async for ev in runner.run_turn(
            user_text="自機を速くして", conversation_history=history
        )
    ]

    sent_msgs = client.chat_calls[0]["messages"]
    assert "index.html" in sent_msgs[0]["content"]
    assert "game.js" in sent_msgs[0]["content"]
    assert sent_msgs[1] == {"role": "user", "content": "避けゲーを作って"}
    assert sent_msgs[2] == {"role": "assistant", "content": "index.html と game.js を作成しました。"}
    assert sent_msgs[3] == {"role": "user", "content": "自機を速くして"}
    complete = [ev for ev in events if ev["type"] == "turn_complete"][0]
    assert complete["history"]["turns_total"] == 1
    assert complete["history"]["compressed"] is False

    # recent_turns_window は廃止済み: 0 でも生履歴は省略されない
    client2 = FakeLlamaClient()
    cfg_zero = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        recent_turns_window=0,
    )
    runner2 = AgentRunner(client=client2, config=cfg_zero)  # type: ignore[arg-type]
    _ = [
        ev
        async for ev in runner2.run_turn(
            user_text="自機を速くして", conversation_history=history
        )
    ]
    sent2 = client2.chat_calls[0]["messages"]
    assert {"role": "user", "content": "避けゲーを作って"} in sent2
    assert {"role": "assistant", "content": "index.html と game.js を作成しました。"} in sent2

    # 要約 (recent_history) だけでは文脈は作られない（生履歴が正）
    client3 = FakeLlamaClient()
    runner3 = AgentRunner(client=client3, config=cfg)  # type: ignore[arg-type]
    _ = [ev async for ev in runner3.run_turn(user_text="自機を速くして", recent_history=history)]
    assert len(client3.chat_calls[0]["messages"]) == 2


# --- ツールコール JSON 破損からの自動回復 -------------------------------------

PARSE_ERROR_MESSAGE = (
    '/v1/chat/completions HTTP 500: {"error":{"code":500,'
    '"message":"Failed to parse tool call arguments as JSON: '
    "[json.exception.parse_error.101] parse error at line 1, column 13361: "
    'syntax error while parsing value - invalid string: missing closing quote"}}'
)


class FlakyParseClient(FakeLlamaClient):
    """最初の N 回のチャット呼び出しで llama-server のツールコール JSON パース失敗を再現する。"""

    def __init__(self, *, failures: int) -> None:
        super().__init__()
        self.failures = failures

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
        self.chat_calls.append(
            {"messages": list(messages), "slot_id": slot_id, "cache_prompt": cache_prompt}
        )
        if len(self.chat_calls) <= self.failures:
            raise RuntimeError(PARSE_ERROR_MESSAGE)
        yield StreamEvent(kind="content", text="分割して書き直しました。")
        yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")


@pytest.mark.asyncio
async def test_tool_call_parse_error_recovers_with_feedback(tmp_path: Path) -> None:
    client = FlakyParseClient(failures=1)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=True,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [ev async for ev in runner.run_turn(user_text="大きなファイルを書いて")]

    # ターンは死なず、再試行の 2 回目で成功する
    assert len(client.chat_calls) == 2
    assert not [e for e in events if e["type"] == "error"]
    assert [e for e in events if e["type"] == "turn_complete"]
    assert any(
        e.get("phase") == "recovering" for e in events if e["type"] == "phase"
    )

    # 再試行リクエストには分割書き込みを促すフィードバックが含まれている
    retry_messages = client.chat_calls[1]["messages"]
    feedback = [
        m
        for m in retry_messages
        if m.get("role") == "user" and "自動回復" in str(m.get("content", ""))
    ]
    assert feedback, retry_messages
    assert "append" in str(feedback[0]["content"])
    assert "13361" in str(feedback[0]["content"])

    # 失敗した生成は commit されず、成功したターンのみ 1 回 commit される
    assert len(client.commits) == 1


@pytest.mark.asyncio
async def test_tool_call_parse_error_gives_up_after_max_retries(tmp_path: Path) -> None:
    client = FlakyParseClient(failures=99)
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=True,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]

    events = [ev async for ev in runner.run_turn(user_text="大きなファイルを書いて")]

    # 初回 + リトライ上限 3 回 = 4 回で打ち切り、従来どおりエラーを返す
    assert len(client.chat_calls) == 4
    errors = [e for e in events if e["type"] == "error"]
    assert errors and "Failed to parse tool call arguments" in errors[0]["message"]
    assert not [e for e in events if e["type"] == "turn_complete"]
    assert len(client.commits) == 0


def test_parse_error_detection_and_feedback() -> None:
    from backend.agent import _build_parse_failure_feedback, _is_tool_call_parse_error

    exc = RuntimeError(PARSE_ERROR_MESSAGE)
    assert _is_tool_call_parse_error(exc)
    assert not _is_tool_call_parse_error(RuntimeError("connection refused"))
    assert not _is_tool_call_parse_error(RuntimeError("/health HTTP 503"))

    feedback = _build_parse_failure_feedback(exc, attempt=2)
    assert "2/3" in feedback
    assert "append=true" in feedback
    assert "13361" in feedback

