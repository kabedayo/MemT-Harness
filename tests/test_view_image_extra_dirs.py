"""view_image の追加読み取り許可フォルダ（config.view_image_extra_read_dirs）の検証。

要件:
- 既定で /tmp が読める（設定の既定値 ["/tmp"]）
- 設定にフォルダを追加すると view_image で読める、外すと拒否に戻る
- 判定は realpath 解決後の実パス（シンボリックリンク経由の脱出は拒否）
- write_file / edit_file / read_file は追加許可の影響を受けない（ワークスペース内のみ）
"""

from __future__ import annotations

import base64
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from backend.config import ConfigManager, ConfigUpdate, HarnessConfig
from backend.tools import execute_tool

# 1x1 transparent PNG
TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(TINY_PNG_B64))
    return path


@pytest.fixture()
def home_dir() -> Iterator[Path]:
    # ワークスペースや追加許可フォルダを /tmp の外に作るための一時ディレクトリ。
    # /tmp 配下だと「ワークスペース内」と「追加許可 /tmp」の切り分けができない。
    d = Path(tempfile.mkdtemp(prefix="mh-test-home-", dir=Path.home()))
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def tmp_dir() -> Iterator[Path]:
    d = Path(tempfile.mkdtemp(prefix="mh-test-tmp-"))  # 既定で /tmp 配下
    yield d
    shutil.rmtree(d, ignore_errors=True)


def test_config_default_includes_tmp() -> None:
    assert HarnessConfig().view_image_extra_read_dirs == ["/tmp"]


def test_config_update_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    mgr = ConfigManager(cfg_path)
    updated = mgr.update(ConfigUpdate(view_image_extra_read_dirs=["/tmp", "/data/pics"]))
    assert updated.view_image_extra_read_dirs == ["/tmp", "/data/pics"]
    reloaded = ConfigManager(cfg_path)
    assert reloaded.config.view_image_extra_read_dirs == ["/tmp", "/data/pics"]
    cleared = mgr.update(ConfigUpdate(view_image_extra_read_dirs=[]))
    assert cleared.view_image_extra_read_dirs == []


@pytest.mark.asyncio
async def test_view_image_tmp_allowed_by_default(home_dir: Path, tmp_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    png = _write_png(tmp_dir / "shot.png")
    extra = HarnessConfig().view_image_extra_read_dirs
    res = await execute_tool(
        "view_image", {"path": str(png)}, str(ws), view_image_extra_read_dirs=extra
    )
    assert res.ok
    assert res.image_data_uri is not None
    assert res.image_data_uri.startswith("data:image/png;base64,")
    # base64 がコミット要約・モデル向けテキストに漏れていないこと（既存仕様の維持）
    assert res.image_data_uri not in res.model_output
    assert "base64" not in res.model_output


@pytest.mark.asyncio
async def test_view_image_tmp_rejected_when_removed(home_dir: Path, tmp_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    png = _write_png(tmp_dir / "shot.png")
    res = await execute_tool(
        "view_image", {"path": str(png)}, str(ws), view_image_extra_read_dirs=[]
    )
    assert not res.ok
    assert "アクセス可能範囲" in res.model_output
    assert str(ws) in res.model_output


@pytest.mark.asyncio
async def test_view_image_extra_dir_added_and_removed(home_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    extra_dir = home_dir / "pics"
    png = _write_png(extra_dir / "a.png")
    ok_res = await execute_tool(
        "view_image", {"path": str(png)}, str(ws), view_image_extra_read_dirs=[str(extra_dir)]
    )
    assert ok_res.ok
    ng_res = await execute_tool(
        "view_image", {"path": str(png)}, str(ws), view_image_extra_read_dirs=["/tmp"]
    )
    assert not ng_res.ok
    assert "アクセス可能範囲" in ng_res.model_output


@pytest.mark.asyncio
async def test_view_image_outside_scope_rejected(home_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    png = _write_png(home_dir / "secret" / "s.png")
    res = await execute_tool(
        "view_image",
        {"path": str(png)},
        str(ws),
        view_image_extra_read_dirs=["/tmp"],
    )
    assert not res.ok
    assert res.image_data_uri is None


@pytest.mark.asyncio
async def test_view_image_symlink_escape_rejected(home_dir: Path, tmp_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    real = _write_png(home_dir / "real" / "r.png")
    link = tmp_dir / "link.png"
    link.symlink_to(real)
    res = await execute_tool(
        "view_image",
        {"path": str(link)},
        str(ws),
        view_image_extra_read_dirs=["/tmp"],
    )
    # /tmp 内のシンボリックリンクでも、実パスが許可範囲外なら拒否される
    assert not res.ok


@pytest.mark.asyncio
async def test_view_image_symlink_into_tmp_allowed(home_dir: Path, tmp_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    real = _write_png(tmp_dir / "r.png")
    link = ws / "link.png"
    link.symlink_to(real)
    res = await execute_tool(
        "view_image",
        {"path": str(link)},
        str(ws),
        view_image_extra_read_dirs=["/tmp"],
    )
    # 実パスが /tmp 内に解決されるので許可される
    assert res.ok


@pytest.mark.asyncio
async def test_other_tools_not_relaxed(home_dir: Path, tmp_dir: Path) -> None:
    ws = home_dir / "ws"
    ws.mkdir()
    extra = ["/tmp"]
    txt = tmp_dir / "note.txt"
    txt.write_text("hello", encoding="utf-8")

    read_res = await execute_tool(
        "read_file", {"path": str(txt)}, str(ws), view_image_extra_read_dirs=extra
    )
    assert not read_res.ok
    assert "ワークスペース外" in read_res.model_output

    target = tmp_dir / "written.txt"
    write_res = await execute_tool(
        "write_file",
        {"path": str(target), "content": "x"},
        str(ws),
        view_image_extra_read_dirs=extra,
    )
    assert not write_res.ok
    assert not target.exists()

    edit_res = await execute_tool(
        "edit_file",
        {"path": str(txt), "old_text": "hello", "new_text": "bye"},
        str(ws),
        view_image_extra_read_dirs=extra,
    )
    assert not edit_res.ok
    assert txt.read_text(encoding="utf-8") == "hello"
