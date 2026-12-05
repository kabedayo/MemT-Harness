from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import AgentRunner
from backend.committer import build_single_turn_commit_prompt
from backend.config import ConfigManager, ConfigUpdate, HarnessConfig, ProfileUpsert, ServerLaunchConfig
from backend.llama_client import ServerStatus, StreamEvent
from backend.openai_proxy import OpenAIMemTProxy, extract_latest_turn_context


def test_multi_model_profiles_and_template_families(tmp_path: Path) -> None:
    mgr = ConfigManager(path=tmp_path / "cfg.json")
    ids = [p.id for p in mgr.config.model_profiles]
    assert "qwen4-35b-memt" in ids
    assert "gemma-27b-v2-memt" in ids
    assert "qwen35-9b-memt" in ids

    # Switch to Gemma 27B v2 profile
    updated = mgr.update(ConfigUpdate(active_profile_id="gemma-27b-v2-memt"))
    assert updated.active_profile_id == "gemma-27b-v2-memt"
    assert updated.llama_server_url == "http://127.0.0.1:18086"
    assert updated.get_active_profile() is not None
    assert updated.get_active_profile().template_family == "gemma"  # type: ignore[union-attr]

    # Commit prompt format for Gemma 27B v2 & Qwen3.5-9B
    gemma_prompt = build_single_turn_commit_prompt("好きな色は青", "覚えました。", template_family="gemma")
    assert gemma_prompt == "<start_of_turn>user\n好きな色は青<end_of_turn>\n<start_of_turn>model\n覚えました。<end_of_turn>"

    qwen3_prompt = build_single_turn_commit_prompt("好きな色は青", "覚えました。", template_family="qwen3")
    assert "<|im_start|>user\n好きな色は青<|im_end|>" in qwen3_prompt
    assert "<think>\n\n</think>\n\n覚えました。<|im_end|>" in qwen3_prompt

    # Upsert custom profile & delete
    mgr.upsert_profile(
        ProfileUpsert(
            id="custom-memt",
            name="Custom 14B MemT",
            server_url="http://127.0.0.1:19999",
            template_family="qwen3",
            launch=ServerLaunchConfig(ctx_size=16384, port=19999),
        ),
        activate=True,
    )
    assert mgr.config.active_profile_id == "custom-memt"
    mgr.delete_profile("custom-memt")
    assert mgr.config.active_profile_id != "custom-memt"


class ParallelPlanFakeClient:
    def __init__(self) -> None:
        self.step = 0
        self.commits: list[str] = []

    async def get_status(self) -> ServerStatus:
        return ServerStatus(
            connected=True,
            server_url="http://mock",
            model_name="Gemma-27B-v2",
            template_family="gemma",
            is_qwen4_template=False,
            memt_enabled=True,
            ledger={"enabled": False, "items": []},
        )

    async def get_ledger(self) -> dict[str, Any]:
        return {"enabled": False, "items": []}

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
        self.step += 1
        if self.step == 1:
            yield StreamEvent(
                kind="done",
                tool_calls=[
                    {
                        "id": "tc_plan",
                        "type": "function",
                        "function": {
                            "name": "update_plan",
                            "arguments": '{"steps": [{"title": "HTML作成", "status": "in_progress"}, {"title": "JS作成", "status": "pending"}]}',
                        },
                    },
                    {
                        "id": "tc_html",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "index.html", "content": "<canvas id=g></canvas>"}',
                        },
                    },
                    {
                        "id": "tc_js",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "game.js", "content": "console.log(1);"}',
                        },
                    },
                ],
                finish_reason="tool_calls",
            )
        else:
            yield StreamEvent(kind="content", text="HTMLとJSを並列作成しました。")
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append(prompt)
        return {"ok": True}


@pytest.mark.asyncio
async def test_parallel_tools_and_planning_mode(tmp_path: Path) -> None:
    client = ParallelPlanFakeClient()
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        active_profile_id="gemma-27b-v2-memt",
        workspace_dir=str(tmp_path),
        parallel_tool_calls=True,
        planning_mode=True,
    )
    runner = AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]
    events = [ev async for ev in runner.run_turn(user_text="ミニゲームを作って")]

    assert (tmp_path / "index.html").exists()
    assert (tmp_path / "game.js").exists()

    plan_events = [e for e in events if e["type"] == "plan_update"]
    assert len(plan_events) == 1
    assert plan_events[0]["steps"][0]["title"] == "HTML作成"

    tool_starts = [e for e in events if e["type"] == "tool_start"]
    assert len(tool_starts) == 3
    assert all(e["parallel"] is True for e in tool_starts)

    # Gemma template used for commit and update_plan excluded from tool digest
    assert len(client.commits) == 1
    assert client.commits[0].startswith("<start_of_turn>user\n")
    assert "update_plan" not in client.commits[0]
    assert "index.html" in client.commits[0]
    assert "game.js" in client.commits[0]


def test_openai_proxy_extracts_latest_user_and_skips_raw_tool_logs() -> None:
    messages = [
        {"role": "system", "content": "Huge OpenCode system prompt..."},
        {"role": "user", "content": "古い質問"},
        {"role": "assistant", "content": "古い回答"},
        {"role": "user", "content": [{"type": "text", "text": "app.py を修正して"}]},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "2", "type": "function", "function": {"name": "edit_file", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "GIANT_RAW_FILE_CONTENT\n" * 200},
    ]
    user_text, img_cnt, tool_digests = extract_latest_turn_context(messages)
    assert user_text == "app.py を修正して"
    assert img_cnt == 0
    assert [t.name for t in tool_digests] == ["read_file", "edit_file"]


@pytest.mark.asyncio
async def test_openai_proxy_skips_tool_turn_and_lists_models() -> None:
    proxy = OpenAIMemTProxy()
    cfg = HarnessConfig()
    models_resp = proxy.list_models_response(cfg)
    model_ids = [m["id"] for m in models_resp["data"]]
    assert "memt-active" in model_ids
    assert "qwen4-35b-memt" in model_ids
    assert "gemma-27b-v2-memt" in model_ids
    assert "qwen35-9b-memt" in model_ids

    # Mid-tool-loop turn must NOT trigger commit
    await proxy._maybe_commit(
        cfg=cfg,
        profile=cfg.get_active_profile(),
        server_url="http://127.0.0.1:18085",
        slot_id=0,
        allow_commit=True,
        user_text="test",
        image_count=0,
        assistant_text="",
        tool_digests=[],
        saw_tool_calls=True,
        finish_reason="tool_calls",
    )
    assert proxy.stats.skipped_tool_turns == 1
    assert proxy.stats.auto_commits == 0
