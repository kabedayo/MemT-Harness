from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.tools import execute_tool


@pytest.mark.asyncio
async def test_write_read_edit_cycle(tmp_path: Path) -> None:
    # write_file
    w = await execute_tool(
        "write_file",
        {"path": "src/hello.py", "content": "def greet(name: str) -> str:\n    return f'Hi {name}'\n"},
        str(tmp_path),
    )
    assert w.ok
    assert w.added_lines == 2
    assert w.diff and "+def greet" in w.diff

    # read_file
    r = await execute_tool("read_file", {"path": "src/hello.py"}, str(tmp_path))
    assert r.ok
    assert "1: def greet" in r.model_output

    # edit_file
    e = await execute_tool(
        "edit_file",
        {"path": "src/hello.py", "old_text": "Hi {name}", "new_text": "Hello {name}!"},
        str(tmp_path),
    )
    assert e.ok
    assert e.added_lines == 1
    assert e.removed_lines == 1
    assert "-    return f'Hi {name}'" in (e.diff or "")
    assert "+    return f'Hello {name}!'" in (e.diff or "")
    assert (tmp_path / "src/hello.py").read_text(encoding="utf-8").endswith("Hello {name}!'\n")


@pytest.mark.asyncio
async def test_write_file_append_mode(tmp_path: Path) -> None:
    w1 = await execute_tool(
        "write_file",
        {"path": "big.py", "content": "line1\nline2\n"},
        str(tmp_path),
    )
    assert w1.ok

    # append=true 追記する
    w2 = await execute_tool(
        "write_file",
        {"path": "big.py", "content": "line3\n", "append": True},
        str(tmp_path),
    )
    assert w2.ok
    assert w2.meta.get("append") is True
    assert "追記" in w2.summary
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "line1\nline2\nline3\n"

    # append=true でファイルが無ければ新規作成される
    w3 = await execute_tool(
        "write_file",
        {"path": "fresh.txt", "content": "x\n", "append": True},
        str(tmp_path),
    )
    assert w3.ok
    assert (tmp_path / "fresh.txt").read_text(encoding="utf-8") == "x\n"

    # append 省略時は従来どおり全文上書き
    w4 = await execute_tool(
        "write_file",
        {"path": "big.py", "content": "only\n"},
        str(tmp_path),
    )
    assert w4.ok
    assert w4.meta.get("append") is False
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "only\n"


@pytest.mark.asyncio
async def test_workspace_restriction(tmp_path: Path) -> None:
    res = await execute_tool(
        "write_file",
        {"path": "../escaped.txt", "content": "nope"},
        str(tmp_path),
        restrict_workspace=True,
    )
    assert not res.ok
    assert "ワークスペース外" in res.model_output


@pytest.mark.asyncio
async def test_run_shell_success_and_cancel(tmp_path: Path) -> None:
    ok_res = await execute_tool(
        "run_shell",
        {"command": "echo 'memt-ok'"},
        str(tmp_path),
    )
    assert ok_res.ok
    assert ok_res.exit_code == 0
    assert "memt-ok" in ok_res.model_output

    cancel = asyncio.Event()

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.15)
        cancel.set()

    asyncio.create_task(trigger_cancel())
    c_res = await execute_tool(
        "run_shell",
        {"command": "sleep 10"},
        str(tmp_path),
        cancel_event=cancel,
    )
    assert not c_res.ok
    assert "中断" in c_res.summary


# 1x1 transparent PNG
TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


@pytest.mark.asyncio
async def test_view_image_returns_data_uri(tmp_path: Path) -> None:
    import base64

    (tmp_path / "shot.png").write_bytes(base64.b64decode(TINY_PNG_B64))
    res = await execute_tool("view_image", {"path": "shot.png"}, str(tmp_path))
    assert res.ok
    assert res.image_data_uri is not None
    assert res.image_data_uri.startswith("data:image/png;base64,")
    # base64 本体がモデル向けテキストや UI 出力・要約に漏れていないこと（commit 汚染防止）
    assert res.image_data_uri not in res.model_output
    assert "base64" not in res.model_output
    ui = res.to_ui_dict()
    assert res.image_data_uri not in str(ui)


@pytest.mark.asyncio
async def test_view_image_rejects_non_image(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    res = await execute_tool("view_image", {"path": "note.txt"}, str(tmp_path))
    assert not res.ok
    assert "png" in res.model_output
    assert res.image_data_uri is None
