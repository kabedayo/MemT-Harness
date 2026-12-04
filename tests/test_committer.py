from __future__ import annotations

import pytest

from backend.committer import (
    build_assistant_commit_template,
    build_single_turn_commit_prompt,
    prepare_commit_payload,
    strip_code_blocks,
)
from backend.tools import ToolResult


def test_strip_code_blocks_prevents_dilution() -> None:
    reply = (
        "app.py を修正しました。\n\n"
        "```python\n" + "\n".join(f"x_{i} = {i}" for i in range(100)) + "\n```\n\n"
        "テストもすべて通過しました。"
    )
    cleaned = strip_code_blocks(reply)
    assert "x_50 = 50" not in cleaned
    assert "[コード省略]" in cleaned
    assert "テストもすべて通過しました。" in cleaned


def test_tool_turn_commit_excludes_raw_logs() -> None:
    huge_log = "RAW_TOOL_LOG_LINE\n" * 500
    tools = [
        ToolResult(
            name="read_file",
            ok=True,
            path="app.py",
            summary="app.py",
            model_output=huge_log,
        ),
        ToolResult(
            name="edit_file",
            ok=True,
            path="app.py",
            summary="編集: app.py",
            model_output="OK",
            added_lines=3,
            removed_lines=1,
            diff="+secret diff line\n" * 50,
        ),
        ToolResult(
            name="run_shell",
            ok=True,
            command="pytest -q",
            exit_code=0,
            summary="exit 0",
            model_output=huge_log,
        ),
    ]
    summary = build_assistant_commit_template(
        "app.py のバグを修正し、pytest が通過することを確認しました。",
        tools,
        max_chars=480,
    )
    assert "RAW_TOOL_LOG_LINE" not in summary
    assert "secret diff line" not in summary
    assert "編集:app.py(+3/-1)" in summary
    assert "pytest -q" in summary


@pytest.mark.asyncio
async def test_qwen4_commit_prompt_format() -> None:
    payload = await prepare_commit_payload(
        user_text="今日やる3つを覚えておいて：「A」「B」「C」",
        image_count=0,
        final_reply="承知しました。3件覚えました。",
        tool_results=[],
        is_qwen4_template=True,
        commit_mode="template",
        max_chars=480,
    )
    assert payload.raw_prompt.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    assert "<|im_start|>user\n今日やる3つを覚えておいて：「A」「B」「C」<|im_end|>\n" in payload.raw_prompt
    assert payload.raw_prompt.endswith("<|im_start|>assistant\n<think></think>承知しました。3件覚えました。<|im_end|>")

    alt = build_single_turn_commit_prompt("u", "a", is_qwen4_template=False)
    assert "<|im_start|>user\nu<|im_end|>" in alt
    assert "<think>\n\n</think>\n\na<|im_end|>" in alt
