"""分割書き込み (write_file_chunk) と巨大ツールコール回復のテスト。

背景: 2026-12-06 本番事象。Qwen4 が Blender スクリプト全体を 1 回の
write_file に詰め、ツールコール JSON が生成側で壊れて自動回復 3 回でも
回復できなかった。対策は (1) システムプロンプトへの常時ルール注入、
(2) write_file_chunk ツール (start/append/finish、.part 経由)、
(3) 巨大破損専用の回復フィードバック (分割指示 + 別枠リトライ 5 回)。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.agent import (
    CHUNKED_WRITE_RULE,
    MAX_OVERSIZED_TOOL_CALL_PARSE_RETRIES,
    MAX_TOOL_CALL_PARSE_RETRIES,
    _build_parse_failure_feedback,
    _is_oversized_parse_failure,
    build_system_prompt,
)
from backend.tools import MAX_CHUNK_CHARS, MAX_CHUNK_HARD_CHARS, _split_chunk_content, execute_tool


@pytest.mark.asyncio
async def test_chunk_start_append_finish_assembles_exact_content(tmp_path: Path) -> None:
    part1 = "import bpy\nimport math\n"
    part2 = "# 居酒屋通り\nprint('izakaya')\n"
    part3 = "print('done')\n"
    r1 = await execute_tool(
        "write_file_chunk",
        {"path": "scene.py", "content": part1, "mode": "start"},
        str(tmp_path),
    )
    assert r1.ok
    # start 時点では本体はまだ確定していない (.part に積まれている)
    assert not (tmp_path / "scene.py").exists()
    assert (tmp_path / "scene.py.part").exists()

    r2 = await execute_tool(
        "write_file_chunk",
        {"path": "scene.py", "content": part2, "mode": "append"},
        str(tmp_path),
    )
    assert r2.ok
    assert not (tmp_path / "scene.py").exists()

    r3 = await execute_tool(
        "write_file_chunk",
        {"path": "scene.py", "content": part3, "mode": "finish"},
        str(tmp_path),
    )
    assert r3.ok
    assert r3.meta.get("finished") is True
    assert (tmp_path / "scene.py").read_text(encoding="utf-8") == part1 + part2 + part3
    assert not (tmp_path / "scene.py.part").exists()


@pytest.mark.asyncio
async def test_chunk_finish_without_trailing_content(tmp_path: Path) -> None:
    await execute_tool(
        "write_file_chunk",
        {"path": "a.txt", "content": "hello\n", "mode": "start"},
        str(tmp_path),
    )
    r = await execute_tool(
        "write_file_chunk",
        {"path": "a.txt", "content": "", "mode": "finish"},
        str(tmp_path),
    )
    assert r.ok
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello\n"


@pytest.mark.asyncio
async def test_slightly_oversized_chunk_auto_split_start_and_finish(tmp_path: Path) -> None:
    # 旧仕様では拒否されていた 3001 字 (単一行) も、自動分割で受理される
    big = "x" * (MAX_CHUNK_CHARS + 1)
    r = await execute_tool(
        "write_file_chunk",
        {"path": "big.py", "content": big, "mode": "start"},
        str(tmp_path),
    )
    assert r.ok
    assert r.meta.get("auto_split_pieces", 0) >= 2
    assert "自動で" in r.summary and "分割" in r.summary
    r2 = await execute_tool(
        "write_file_chunk",
        {"path": "big.py", "content": "", "mode": "finish"},
        str(tmp_path),
    )
    assert r2.ok
    # 行途中分割でも再組み立てはバイト同一
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == big
    assert not (tmp_path / "big.py.part").exists()

    # 行数超過 (81 行) も自動分割で受理される
    many_lines = "\n".join(f"line{i}" for i in range(81)) + "\n"
    r3 = await execute_tool(
        "write_file_chunk",
        {"path": "big2.py", "content": many_lines, "mode": "start"},
        str(tmp_path),
    )
    assert r3.ok
    r4 = await execute_tool(
        "write_file_chunk",
        {"path": "big2.py", "content": "", "mode": "finish"},
        str(tmp_path),
    )
    assert r4.ok
    assert (tmp_path / "big2.py").read_text(encoding="utf-8") == many_lines


@pytest.mark.asyncio
async def test_screenshot_case_3069_chars_73_lines_succeeds(tmp_path: Path) -> None:
    # 2026-12-06 本番スクショの実ケース: 3069 字 / 73 行が 3000 字上限で拒否された
    content = ("a" * 40 + "\n") * 72 + "b" * 117
    assert len(content) == 3069
    assert len(content.splitlines()) == 73
    r = await execute_tool(
        "write_file_chunk",
        {"path": "shot.py", "content": content, "mode": "start"},
        str(tmp_path),
    )
    assert r.ok
    r2 = await execute_tool(
        "write_file_chunk",
        {"path": "shot.py", "content": "", "mode": "finish"},
        str(tmp_path),
    )
    assert r2.ok
    # 末尾に改行が無い内容でもバイト同一
    assert (tmp_path / "shot.py").read_text(encoding="utf-8") == content


@pytest.mark.asyncio
async def test_auto_split_append_assembles_byte_identical(tmp_path: Path) -> None:
    head = "import bpy\n"
    body = ("x = 1  # " + "y" * 50 + "\n") * 90  # 3000 字超・80 行超
    tail = "print('end')"  # 末尾改行なし
    content = head + body + tail
    r1 = await execute_tool(
        "write_file_chunk",
        {"path": "app.py", "content": head, "mode": "start"},
        str(tmp_path),
    )
    assert r1.ok
    r2 = await execute_tool(
        "write_file_chunk",
        {"path": "app.py", "content": body + tail, "mode": "append"},
        str(tmp_path),
    )
    assert r2.ok
    assert r2.meta.get("auto_split_pieces", 0) >= 2
    r3 = await execute_tool(
        "write_file_chunk",
        {"path": "app.py", "content": "", "mode": "finish"},
        str(tmp_path),
    )
    assert r3.ok
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == content


@pytest.mark.asyncio
async def test_hard_oversized_chunk_still_rejected_with_guidance(tmp_path: Path) -> None:
    big = "x" * (MAX_CHUNK_HARD_CHARS + 1)
    r = await execute_tool(
        "write_file_chunk",
        {"path": "huge.py", "content": big, "mode": "start"},
        str(tmp_path),
    )
    assert not r.ok
    assert "write_file_chunk" in r.model_output or "分割" in r.model_output
    assert "12000" in r.model_output
    # 拒否されたチャンクは書き込まれていない
    assert not (tmp_path / "huge.py").exists()
    assert not (tmp_path / "huge.py.part").exists()


def test_split_chunk_content_byte_identical_and_within_caps() -> None:
    cases = [
        "short\n",
        "x" * 7000,  # 1 行だけで上限超
        ("line\n" * 200),
        ("a" * 40 + "\n") * 72 + "b" * 117,  # 末尾改行なし
        "",
    ]
    for content in cases:
        pieces = _split_chunk_content(content)
        assert "".join(pieces) == content
        for piece in pieces:
            assert len(piece) <= MAX_CHUNK_CHARS
            assert len(piece.splitlines()) <= 80


@pytest.mark.asyncio
async def test_append_without_start_is_error(tmp_path: Path) -> None:
    r = await execute_tool(
        "write_file_chunk",
        {"path": "nope.txt", "content": "x\n", "mode": "append"},
        str(tmp_path),
    )
    assert not r.ok
    assert "start" in r.model_output


@pytest.mark.asyncio
async def test_write_file_oversized_redirects_to_chunk(tmp_path: Path) -> None:
    big = "y" * 6001
    r = await execute_tool(
        "write_file",
        {"path": "huge.py", "content": big},
        str(tmp_path),
    )
    assert not r.ok
    assert "write_file_chunk" in r.model_output
    assert not (tmp_path / "huge.py").exists()


def test_system_prompt_contains_chunk_rule(tmp_path: Path) -> None:
    out = build_system_prompt(
        workspace_dir=str(tmp_path),
        include_workspace_tree=False,
    )
    assert "write_file_chunk" in out
    assert "3000" in out
    assert "80" in out
    assert CHUNKED_WRITE_RULE in out


def test_system_prompt_chunk_rule_survives_profile_override(tmp_path: Path) -> None:
    out = build_system_prompt(
        workspace_dir=str(tmp_path),
        include_workspace_tree=False,
        base_override="カスタム指示です。",
    )
    assert out.startswith("カスタム指示です。")
    assert "write_file_chunk" in out
    assert CHUNKED_WRITE_RULE in out


# 本番事象型のサーバー 500 (column 10430、write_file の last read 抜粋付き)
OVERSIZED_ERROR = (
    '/v1/chat/completions HTTP 500: {"error":{"code":500,'
    '"message":"Failed to parse tool call arguments as JSON: '
    "[json.exception.parse_error.101] parse error at line 1, column 10430: "
    "syntax error while parsing value - invalid string: missing closing quote; "
    "last read: '\\\"import bpy\\\\nimport math\\\\n'\"}}"
)

GENERIC_ERROR = (
    '/v1/chat/completions HTTP 500: {"error":{"code":500,'
    '"message":"Failed to parse tool call arguments as JSON: '
    "[json.exception.parse_error.101] parse error at line 1, column 13361: "
    'syntax error while parsing value - invalid string: missing closing quote"}}'
)


def test_oversized_detection_distinguishes_generic() -> None:
    assert _is_oversized_parse_failure(OVERSIZED_ERROR)
    assert not _is_oversized_parse_failure(GENERIC_ERROR)
    assert MAX_OVERSIZED_TOOL_CALL_PARSE_RETRIES > MAX_TOOL_CALL_PARSE_RETRIES


def test_oversized_feedback_contains_split_instruction() -> None:
    exc = RuntimeError(OVERSIZED_ERROR)
    feedback = _build_parse_failure_feedback(exc, attempt=1)
    assert "write_file_chunk" in feedback
    assert "再送してはいけません" in feedback or "再送" in feedback
    assert "80" in feedback
    assert "チャンク 1" in feedback
    assert f"1/{MAX_OVERSIZED_TOOL_CALL_PARSE_RETRIES}" in feedback

    generic = _build_parse_failure_feedback(RuntimeError(GENERIC_ERROR), attempt=1)
    assert generic != feedback
    assert "write_file_chunk" not in generic
    assert f"1/{MAX_TOOL_CALL_PARSE_RETRIES}" in generic
