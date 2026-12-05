from __future__ import annotations

import asyncio
import base64
import difflib
import os
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


MAX_READ_LINES = 400
MAX_MODEL_OUTPUT_CHARS = 16_000
MAX_UI_OUTPUT_CHARS = 120_000
DEFAULT_SHELL_TIMEOUT = 60
MAX_SHELL_TIMEOUT = 300

IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 1024


OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "ワークスペース内のファイルを読み込みます。行範囲を指定できます。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "読み込むファイルパス（ワークスペースからの相対パスまたは絶対パス）",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "開始行（1始まり、省略時は1）",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "終了行（1始まり・含む、省略時は末尾または上限まで）",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "画像ファイル（png/jpg/jpeg/webp）を実際に表示して内容を確認します。レンダリング結果・生成画像・スクリーンショットなど、画像の中身を報告する前に必ず使ってください。テキストとしては読めないので read_file では代用できません。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "表示する画像ファイルのパス（ワークスペースからの相対パスまたは絶対パス）",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "ファイルを新規作成または全文上書きします。親ディレクトリは自動作成されます。大きなファイル（目安5,000字超）は1回で書かず、先頭部分を通常の write_file で作成し、残りを append=true で数回に分けて追記してください（1回のツールコールが長すぎると JSON が壊れて失敗します）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "書き込むファイルパス",
                    },
                    "content": {
                        "type": "string",
                        "description": "書き込む内容（append=true のときは追記分のみ）",
                    },
                    "append": {
                        "type": "boolean",
                        "description": "true のときファイル末尾へ追記します（ファイルが無ければ新規作成）。大きなファイルを分割して書くときに使います。省略時は false（全文上書き）",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "既存ファイル内の一致する文字列を置換して部分編集します。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "編集するファイルパス",
                    },
                    "old_text": {
                        "type": "string",
                        "description": "置換対象の既存テキスト（ファイル内で一意に一致する必要があります）",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "置換後の新しいテキスト",
                    },
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "ワークスペースをカレントディレクトリとしてシェルコマンドを実行します。",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "実行する bash コマンド",
                    },
                    "timeout_sec": {
                        "type": "integer",
                        "description": "タイムアウト秒数（デフォルト60、最大300）",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


PLANNING_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "update_plan",
        "description": "複数ステップにわたる作業（ゲーム制作・複数ファイル編集・調査＋実装など）の進行計画を作成・更新します。",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "順序付きの作業ステップ一覧（3〜8件程度）",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {
                                "type": "string",
                                "description": "短いステップ名（例: ゲーム画面HTMLを作成）",
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "done", "failed"],
                            },
                        },
                        "required": ["title", "status"],
                    },
                }
            },
            "required": ["steps"],
        },
    },
}


def get_openai_tools(planning_mode: bool = True) -> list[dict[str, Any]]:
    return [*OPENAI_TOOLS, PLANNING_TOOL] if planning_mode else list(OPENAI_TOOLS)


@dataclass
class ToolResult:
    name: str
    ok: bool
    summary: str
    model_output: str
    duration_ms: int = 0
    path: str | None = None
    command: str | None = None
    diff: str | None = None
    added_lines: int = 0
    removed_lines: int = 0
    exit_code: int | None = None
    stdout: str | None = None
    truncated: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    # view_image 専用: 次の推論でモデルへ画像として提示するための data URI。
    # to_ui_dict / model_output / commit 要約には絶対に含めない（base64 汚染防止）。
    image_data_uri: str | None = None

    def to_ui_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "summary": self.summary,
            "duration_ms": self.duration_ms,
            "path": self.path,
            "command": self.command,
            "diff": self.diff,
            "added_lines": self.added_lines,
            "removed_lines": self.removed_lines,
            "exit_code": self.exit_code,
            "output": self.stdout if self.stdout is not None else self.model_output,
            "truncated": self.truncated,
            "meta": self.meta,
        }


class ToolError(Exception):
    pass


def _resolve_path(
    workspace_dir: str,
    raw_path: str,
    restrict_workspace: bool,
    extra_read_dirs: list[str] | None = None,
) -> tuple[Path, str]:
    ws = Path(workspace_dir).expanduser().resolve()
    p = Path(raw_path).expanduser()
    resolved = (ws / p).resolve() if not p.is_absolute() else p.resolve()
    if restrict_workspace:
        # 判定は realpath 解決後の実パスで行う（シンボリックリンク経由で許可範囲外へ
        # 逃げる経路を塞ぐ）。extra_read_dirs は view_image 専用の追加読み取り許可
        # フォルダで、呼び出し側が設定（config.view_image_extra_read_dirs）を渡した
        # ときだけ有効になる。書き込み系・read_file は渡さないので従来どおり。
        allowed_roots = [ws]
        for d in extra_read_dirs or []:
            d = str(d).strip()
            if d:
                allowed_roots.append(Path(d).expanduser().resolve())
        allowed = False
        for root in allowed_roots:
            try:
                resolved.relative_to(root)
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            if extra_read_dirs is not None:
                extras = ", ".join(str(r) for r in allowed_roots[1:]) or "なし"
                raise ToolError(
                    f"アクセス可能範囲外です: {resolved}"
                    f"（読み取り可能なのはワークスペース内と追加許可フォルダのみです。"
                    f" workspace: {ws} / 追加許可フォルダ: {extras}）"
                )
            raise ToolError(
                f"ワークスペース外へのアクセスは禁止されています: {resolved} (workspace: {ws})"
            )
    try:
        display_path = str(resolved.relative_to(ws))
    except ValueError:
        display_path = str(resolved)
    return resolved, display_path


def _make_unified_diff(old_text: str, new_text: str, display_path: str) -> tuple[str, int, int]:
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            n=3,
        )
    )
    added = 0
    removed = 0
    for line in diff_lines:
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return "".join(diff_lines), added, removed


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    head = text[: int(limit * 0.7)]
    tail = text[-int(limit * 0.25) :]
    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n... ({omitted} chars omitted) ...\n{tail}", True


def _tool_read_file(
    args: dict[str, Any], workspace_dir: str, restrict_workspace: bool
) -> ToolResult:
    raw_path = str(args.get("path", "")).strip()
    if not raw_path:
        raise ToolError("path が指定されていません")
    resolved, display_path = _resolve_path(workspace_dir, raw_path, restrict_workspace)
    if not resolved.exists():
        raise ToolError(f"ファイルが見つかりません: {display_path}")
    if resolved.is_dir():
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in resolved.iterdir())
        listing = "\n".join(entries[:200])
        return ToolResult(
            name="read_file",
            ok=True,
            path=display_path,
            summary=f"ディレクトリ一覧 {display_path} ({len(entries)} 件)",
            model_output=f"[Directory: {display_path}]\n{listing}",
            meta={"is_dir": True, "count": len(entries)},
        )

    raw_bytes = resolved.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        raise ToolError(f"バイナリファイルは読み込めません: {display_path} ({len(raw_bytes)} bytes)")

    text = raw_bytes.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)

    start_line = max(1, int(args.get("start_line") or 1))
    req_end = args.get("end_line")
    end_line = int(req_end) if req_end is not None else min(total_lines, start_line + MAX_READ_LINES - 1)
    end_line = min(total_lines, max(start_line - 1, end_line))

    if end_line - start_line + 1 > MAX_READ_LINES:
        end_line = start_line + MAX_READ_LINES - 1
        truncated_lines = True
    else:
        truncated_lines = end_line < total_lines and req_end is None

    selected = all_lines[start_line - 1 : end_line]
    numbered = "\n".join(f"{i}: {line}" for i, line in enumerate(selected, start=start_line))
    model_out, truncated_chars = _truncate_text(numbered, MAX_MODEL_OUTPUT_CHARS)
    truncated = truncated_lines or truncated_chars

    header = f"[{display_path} L{start_line}-{end_line} / total {total_lines} lines]"
    if truncated:
        header += " (一部省略: start_line/end_line で続きを指定可能)"

    return ToolResult(
        name="read_file",
        ok=True,
        path=display_path,
        summary=f"{display_path} (L{start_line}-{end_line} / {total_lines}行)",
        model_output=f"{header}\n{model_out}",
        stdout=f"{header}\n{numbered[:MAX_UI_OUTPUT_CHARS]}",
        truncated=truncated,
        meta={"start_line": start_line, "end_line": end_line, "total_lines": total_lines},
    )


def _tool_write_file(
    args: dict[str, Any], workspace_dir: str, restrict_workspace: bool
) -> ToolResult:
    raw_path = str(args.get("path", "")).strip()
    if not raw_path:
        raise ToolError("path が指定されていません")
    if "content" not in args:
        raise ToolError("content が指定されていません")
    new_content = str(args["content"])
    append = bool(args.get("append"))

    resolved, display_path = _resolve_path(workspace_dir, raw_path, restrict_workspace)
    existed = resolved.exists()
    old_content = resolved.read_text(encoding="utf-8", errors="replace") if existed and resolved.is_file() else ""

    final_content = old_content + new_content if append else new_content

    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(final_content, encoding="utf-8")

    diff_text, added, removed = _make_unified_diff(old_content, final_content, display_path)
    if append:
        action = "追記" if existed else "新規作成"
    else:
        action = "上書き保存" if existed else "新規作成"
    summary = f"{action}: {display_path} (+{added}/-{removed})"
    return ToolResult(
        name="write_file",
        ok=True,
        path=display_path,
        summary=summary,
        model_output=f"OK: {summary}",
        diff=diff_text,
        added_lines=added,
        removed_lines=removed,
        meta={"created": not existed, "append": append},
    )


def _tool_edit_file(
    args: dict[str, Any], workspace_dir: str, restrict_workspace: bool
) -> ToolResult:
    raw_path = str(args.get("path", "")).strip()
    if not raw_path:
        raise ToolError("path が指定されていません")
    old_text = args.get("old_text")
    new_text = args.get("new_text")
    if old_text is None or new_text is None:
        raise ToolError("old_text と new_text が必要です")
    old_text = str(old_text)
    new_text = str(new_text)
    if old_text == "":
        raise ToolError("old_text を空にはできません（新規作成や全文置換は write_file を使用してください）")

    resolved, display_path = _resolve_path(workspace_dir, raw_path, restrict_workspace)
    if not resolved.exists() or not resolved.is_file():
        raise ToolError(f"編集対象のファイルが見つかりません: {display_path}")

    current = resolved.read_text(encoding="utf-8", errors="replace")
    occurrences = current.count(old_text)
    if occurrences == 0:
        raise ToolError(f"old_text が {display_path} 内に見つかりませんでした。正確な文字列を指定してください。")
    if occurrences > 1:
        raise ToolError(
            f"old_text が {display_path} 内で {occurrences} 箇所一致しました。一意になるよう前後の文脈を含めてください。"
        )

    updated = current.replace(old_text, new_text, 1)
    resolved.write_text(updated, encoding="utf-8")

    diff_text, added, removed = _make_unified_diff(current, updated, display_path)
    summary = f"編集: {display_path} (+{added}/-{removed})"
    diff_preview, _ = _truncate_text(diff_text, 4000)
    return ToolResult(
        name="edit_file",
        ok=True,
        path=display_path,
        summary=summary,
        model_output=f"OK: {summary}\n{diff_preview}",
        diff=diff_text,
        added_lines=added,
        removed_lines=removed,
    )


def _encode_image_for_model(raw_bytes: bytes, suffix: str) -> tuple[str, int | None, int | None]:
    """画像バイト列を data URI 化する。PIL があれば長辺 MAX_IMAGE_DIMENSION 以下へ縮小する。"""
    mime = IMAGE_MIME_TYPES[suffix]
    data = raw_bytes
    width: int | None = None
    height: int | None = None
    try:
        from PIL import Image
    except ImportError:
        Image = None  # type: ignore[assignment]
    if Image is not None:
        import io

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                width, height = img.size
                if max(img.size) > MAX_IMAGE_DIMENSION:
                    img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
                    fmt = img.format or {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}[mime]
                    save_img = img
                    if fmt == "JPEG" and img.mode not in ("RGB", "L"):
                        save_img = img.convert("RGB")
                    buf = io.BytesIO()
                    save_img.save(buf, format=fmt)
                    data = buf.getvalue()
                    width, height = save_img.size
        except Exception as exc:
            raise ToolError(f"画像を読み込めませんでした: {exc}") from exc
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}", width, height


def _tool_view_image(
    args: dict[str, Any],
    workspace_dir: str,
    restrict_workspace: bool,
    extra_read_dirs: list[str] | None = None,
) -> ToolResult:
    raw_path = str(args.get("path", "")).strip()
    if not raw_path:
        raise ToolError("path が指定されていません")
    resolved, display_path = _resolve_path(workspace_dir, raw_path, restrict_workspace, extra_read_dirs)
    if not resolved.exists() or not resolved.is_file():
        raise ToolError(f"画像ファイルが見つかりません: {display_path}")
    suffix = resolved.suffix.lower()
    if suffix not in IMAGE_MIME_TYPES:
        raise ToolError(
            f"view_image が表示できるのは png / jpg / jpeg / webp のみです: {display_path}"
        )
    raw_bytes = resolved.read_bytes()
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ToolError(
            f"画像が大きすぎます ({len(raw_bytes)} bytes; 上限 {MAX_IMAGE_BYTES} bytes): {display_path}"
        )
    data_uri, width, height = _encode_image_for_model(raw_bytes, suffix)
    size_note = f"{width}x{height}px, " if width and height else ""
    return ToolResult(
        name="view_image",
        ok=True,
        path=display_path,
        summary=f"画像を表示: {display_path} ({size_note}{len(raw_bytes)} bytes)",
        model_output=(
            f"OK: 画像 {display_path} を表示しました。画像はこのツール結果の直後に提示されます。"
            "提示された画像の実際の内容を確認してから報告してください。"
            "画像に見えていない要素を「ある」「できている」と報告しないでください。"
        ),
        image_data_uri=data_uri,
        meta={"width": width, "height": height, "bytes": len(raw_bytes)},
    )


async def _tool_run_shell(
    args: dict[str, Any],
    workspace_dir: str,
    cancel_event: asyncio.Event | None = None,
) -> ToolResult:
    command = str(args.get("command", "")).strip()
    if not command:
        raise ToolError("command が指定されていません")

    raw_timeout = args.get("timeout_sec")
    timeout = DEFAULT_SHELL_TIMEOUT if raw_timeout is None else max(1, min(MAX_SHELL_TIMEOUT, int(raw_timeout)))

    ws = Path(workspace_dir).expanduser().resolve()
    if not ws.exists() or not ws.is_dir():
        raise ToolError(f"ワークスペースディレクトリが存在しません: {ws}")

    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(ws),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        executable="/bin/bash",
        start_new_session=True,
    )

    async def _kill_proc() -> None:
        if proc.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            await proc.wait()
        except Exception:
            pass

    comm_task = asyncio.create_task(proc.communicate())
    cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None

    timed_out = False
    cancelled = False
    try:
        wait_set = {comm_task} | ({cancel_task} if cancel_task else set())
        done, pending = await asyncio.wait(wait_set, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            timed_out = True
            await _kill_proc()
            comm_task.cancel()
        elif cancel_task is not None and cancel_task in done and comm_task not in done:
            cancelled = True
            await _kill_proc()
            comm_task.cancel()
        else:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
    except asyncio.CancelledError:
        await _kill_proc()
        raise

    if timed_out:
        return ToolResult(
            name="run_shell",
            ok=False,
            command=command,
            exit_code=-1,
            summary=f"タイムアウト ({timeout}s): {command}",
            model_output=f"ERROR: コマンドが {timeout} 秒でタイムアウトしました。",
            stdout=f"(タイムアウト: {timeout}s)",
        )
    if cancelled:
        return ToolResult(
            name="run_shell",
            ok=False,
            command=command,
            exit_code=-1,
            summary=f"中断されました: {command}",
            model_output="ERROR: ユーザーにより中断されました。",
            stdout="(ユーザーにより中断)",
        )

    raw_out, _ = await comm_task
    full_output = raw_out.decode("utf-8", errors="replace") if raw_out else ""
    exit_code = proc.returncode if proc.returncode is not None else -1

    model_body, truncated_model = _truncate_text(full_output, MAX_MODEL_OUTPUT_CHARS)
    ui_body, truncated_ui = _truncate_text(full_output, MAX_UI_OUTPUT_CHARS)
    ok = exit_code == 0
    summary = f"exit {exit_code}: {command[:80]}"

    return ToolResult(
        name="run_shell",
        ok=ok,
        command=command,
        exit_code=exit_code,
        summary=summary,
        model_output=f"[exit_code={exit_code}]\n{model_body or '(no output)'}",
        stdout=ui_body,
        truncated=truncated_model or truncated_ui,
    )


def _tool_update_plan(args: dict[str, Any]) -> ToolResult:
    raw_steps = args.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ToolError("steps には1件以上の配列を指定してください")
    valid_statuses = {"pending", "in_progress", "done", "failed"}
    normalized: list[dict[str, str]] = []
    for item in raw_steps[:12]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        status = str(item.get("status") or "pending").strip()
        if not title:
            continue
        if status not in valid_statuses:
            status = "pending"
        normalized.append({"title": title, "status": status})
    if not normalized:
        raise ToolError("有効なステップが含まれていません")
    done_cnt = sum(1 for s in normalized if s["status"] == "done")
    in_prog = [s["title"] for s in normalized if s["status"] == "in_progress"]
    summary = f"プラン更新 ({done_cnt}/{len(normalized)} 完了)" + (
        f" · 進行中: {in_prog[0]}" if in_prog else ""
    )
    return ToolResult(
        name="update_plan",
        ok=True,
        summary=summary,
        model_output=f"OK: {summary}",
        meta={"steps": normalized},
    )


async def execute_tool(
    name: str,
    args: dict[str, Any],
    workspace_dir: str,
    restrict_workspace: bool = True,
    cancel_event: asyncio.Event | None = None,
    view_image_extra_read_dirs: list[str] | None = None,
) -> ToolResult:
    t0 = time.perf_counter()
    try:
        if name == "read_file":
            res = await asyncio.to_thread(_tool_read_file, args, workspace_dir, restrict_workspace)
        elif name == "view_image":
            res = await asyncio.to_thread(
                _tool_view_image, args, workspace_dir, restrict_workspace, view_image_extra_read_dirs
            )
        elif name == "write_file":
            res = await asyncio.to_thread(_tool_write_file, args, workspace_dir, restrict_workspace)
        elif name == "edit_file":
            res = await asyncio.to_thread(_tool_edit_file, args, workspace_dir, restrict_workspace)
        elif name == "run_shell":
            res = await _tool_run_shell(args, workspace_dir, cancel_event=cancel_event)
        elif name == "update_plan":
            res = _tool_update_plan(args)
        else:
            raise ToolError(f"未知のツール名です: {name}")
    except ToolError as exc:
        res = ToolResult(
            name=name,
            ok=False,
            path=str(args.get("path")) if args.get("path") else None,
            command=str(args.get("command")) if args.get("command") else None,
            summary=f"エラー: {exc}",
            model_output=f"ERROR: {exc}",
        )
    except Exception as exc:
        res = ToolResult(
            name=name,
            ok=False,
            path=str(args.get("path")) if args.get("path") else None,
            command=str(args.get("command")) if args.get("command") else None,
            summary=f"例外: {exc}",
            model_output=f"ERROR: {type(exc).__name__}: {exc}",
        )

    res.duration_ms = int((time.perf_counter() - t0) * 1000)
    return res
