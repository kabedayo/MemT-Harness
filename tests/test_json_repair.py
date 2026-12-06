"""Unit tests: tolerant tool-call JSON repair (2026-12-06 production incident).

Production shape (turn=8509b1ea11, step 35, edit_file): the model's new_text
contained a RAW newline inside the JSON string -> "Expecting ',' delimiter:
line 1 column 273". Recovery regenerated the identical broken call 3 times
(same column 285). The harness must now salvage this shape deterministically
before declaring a parse failure.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.agent import (
    AgentRunner,
    _build_parse_failure_feedback,
    _parse_error_tool_result,
    _parse_tool_arguments,
    _repair_tool_arguments,
    build_system_prompt,
)
from backend.config import HarnessConfig

# Exact incident shape: raw (unescaped) newline inside the new_text string.
RAW_NEWLINE_EDIT = (
    '{"path": "build.py", "old_text": "old", "new_text": '
    '"t1 = add_text(\\"txt_izakaya\\", \\"居酒屋\\", 0.42, (-2.30, -2.0, 4.0),\n'
    '              (math.radians(90), 0, math.radians(90)))"}'
)

# Same call truncated mid-string (no closing quote / brace).
TRUNCATED_EDIT = (
    '{"path": "build.py", "old_text": "old", "new_text": '
    '"t1 = add_text(\\"txt_izakaya\\", \\"居酒屋\\", 0.42, (-2.30, -2.0, 4.0),\n'
    '              (math.radians(90), 0, m'
)


def test_repair_raw_newline_inside_string() -> None:
    repaired = _repair_tool_arguments(RAW_NEWLINE_EDIT)
    assert repaired is not None
    assert repaired["path"] == "build.py"
    assert "居酒屋" in repaired["new_text"]
    assert "\n" in repaired["new_text"]


def test_parse_tool_arguments_repairs_raw_newline() -> None:
    args, err = _parse_tool_arguments(RAW_NEWLINE_EDIT, tool_name="edit_file")
    assert err is None
    assert args["old_text"] == "old"
    assert args["new_text"].startswith("t1 = add_text(")


def test_repair_truncated_mid_string() -> None:
    repaired = _repair_tool_arguments(TRUNCATED_EDIT)
    assert repaired is not None
    assert repaired["path"] == "build.py"
    assert repaired["new_text"].endswith("m")
    args, err = _parse_tool_arguments(TRUNCATED_EDIT, tool_name="edit_file")
    assert err is None
    assert args["new_text"].startswith("t1 = add_text(")


def test_repair_truncated_brackets() -> None:
    repaired = _repair_tool_arguments('{"steps": [{"title": "a", "status": "done"')
    assert repaired == {"steps": [{"title": "a", "status": "done"}]}


def test_unrepairable_garbage_still_fails() -> None:
    assert _repair_tool_arguments('{"path": tru, "content": }') is None
    args, err = _parse_tool_arguments('{"path": tru, "content": }', tool_name="write_file")
    assert err is not None
    assert args == {}


def test_repaired_missing_required_keys_not_executed() -> None:
    # Closes to a dict, but write_file requires "content" -> must not execute.
    args, err = _parse_tool_arguments('{"path": "x.py", "con', tool_name="write_file")
    assert err is not None
    assert args == {}


def _fake_exc() -> RuntimeError:
    return RuntimeError(
        "Failed to parse tool call arguments as JSON: edit_file "
        "Expecting ',' delimiter: line 1 column 273 (char 272)"
    )


def test_feedback_names_defect_for_edit_file() -> None:
    fb = _build_parse_failure_feedback(_fake_exc(), attempt=1)
    assert "実際のエラー" in fb
    assert "Expecting" in fb
    assert "new_text/old_text に生の改行を含む複数行編集が壊れている可能性が高い" in fb
    assert "同じ引数を再送するな" in fb
    assert "方法の強制切替" not in fb


def test_feedback_forces_tool_switch_on_same_column_repeat() -> None:
    fb = _build_parse_failure_feedback(_fake_exc(), attempt=2, same_failure_column=285)
    assert "方法の強制切替" in fb
    assert "edit_file を一切使うな" in fb
    assert "write_file_chunk" in fb


def test_harness_tool_result_guidance_for_edit_file() -> None:
    r1 = _parse_error_tool_result("edit_file", "parse err", "{}", level=1)
    assert "破損対策" in r1.model_output
    assert "方法の強制切替" not in r1.model_output
    r2 = _parse_error_tool_result("edit_file", "parse err", "{}", level=2)
    assert "方法の強制切替" in r2.model_output


def test_system_prompt_has_edit_file_guidance(tmp_path: Path) -> None:
    prompt = build_system_prompt(
        workspace_dir=str(tmp_path), include_workspace_tree=False
    )
    assert "edit_file の new_text は短く保ち" in prompt
    assert "write_file_chunk での書き直し" in prompt


@pytest.mark.asyncio
async def test_repaired_edit_file_actually_executes(tmp_path: Path) -> None:
    (tmp_path / "build.py").write_text("old\n", encoding="utf-8")
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=False,
    )
    runner = AgentRunner(client=None, config=cfg)  # type: ignore[arg-type]
    tool_calls = [
        {
            "id": "c1",
            "type": "function",
            "function": {"name": "edit_file", "arguments": RAW_NEWLINE_EDIT},
        }
    ]
    results = await runner._run_tool_batch(
        step=1, tool_calls=tool_calls, cancel_event=None, turn_id="test-repair"
    )
    assert len(results) == 1
    tr = results[0][2]
    assert tr.ok, tr.summary
    assert "居酒屋" in (tmp_path / "build.py").read_text(encoding="utf-8")
