from __future__ import annotations

import asyncio
import base64
import difflib
import html as html_lib
import ipaddress
import os
import re
import signal
import socket
import time
import urllib.parse
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx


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

# --- 分割書き込み（チャンク）ツールの上限 -----------------------------------
# 巨大なツールコールは生成側で JSON が壊れ、ツール実行前に失敗する
# （2026-12-06 本番事象）。1 チャンクは 3,000 字 / 80 行を上限とし、
# サーバー側でも強制する。write_file は後方互換のため 6,000 字までは
# 従来どおり受理するが、それを超える内容は破棄せず明確なエラーで返し、
# write_file_chunk への分割を指示する（黙って切り捨てたり部分書き込み
# したりはしない＝安全側）。
MAX_CHUNK_CHARS = 3000
MAX_CHUNK_LINES = 80
# モデルは字数・行数を正確に数えられず、目安を僅かに超えたチャンクを
# 送りがちで、その都度エラーで 1 ステップを浪費していた (2026-12-06
# 本番事象: 3219 字 / 89 行、3069 字 / 73 行で連続拒否)。そのため上限を
# 僅かに超えたチャンクは拒否せず、ハーネス側で上限サイズに自動分割
# して書き込む。自動分割を受け付ける絶対上限が MAX_CHUNK_HARD_CHARS で、
# これを超えるものだけ従来どおり拒否して分割を指示する。
MAX_CHUNK_HARD_CHARS = 12000
WRITE_FILE_MAX_CHARS = 6000
CHUNK_SPLIT_GUIDANCE = (
    'ファイルを分割して書いてください: write_file_chunk を mode="start" で開始し、'
    '1 回につき 3000 字以内 / 80 行以内を目安に mode="append" で追記し、'
    '最後に mode="finish" で確定してください (12000 字まではハーネスが自動で分割しますが、'
    '小さいチャンクの方が確実です)。各チャンクは 1 レスポンスに 1 ツールコールだけ送ってください。'
)


def _split_chunk_content(content: str) -> list[str]:
    """content を 1 片あたり MAX_CHUNK_CHARS 字 / MAX_CHUNK_LINES 行以内に分割する。

    行境界を優先して切り、1 行だけで上限を超える場合は行の途中で切る。
    どの切り方でも "".join(結果) == content (バイト同一) が成り立つ。
    """
    if len(content) <= MAX_CHUNK_CHARS and len(content.splitlines()) <= MAX_CHUNK_LINES:
        return [content]
    # まず行単位 (改行保持) に分け、長すぎる行は字数でさらに割って単位列にする
    units: list[str] = []
    for line in content.splitlines(True):
        while len(line) > MAX_CHUNK_CHARS:
            units.append(line[:MAX_CHUNK_CHARS])
            line = line[MAX_CHUNK_CHARS:]
        if line:
            units.append(line)
    pieces: list[str] = []
    cur = ""
    cur_lines = 0
    for unit in units:
        unit_lines = len(unit.splitlines()) or 1
        if cur and (len(cur) + len(unit) > MAX_CHUNK_CHARS or cur_lines + unit_lines > MAX_CHUNK_LINES):
            pieces.append(cur)
            cur = ""
            cur_lines = 0
        cur += unit
        cur_lines += unit_lines
    if cur or not pieces:
        pieces.append(cur)
    return pieces

# --- Web 検索 / 取得ツールの上限値 ---
# 検索は API キー不要の HTML 版エンドポイントを使う（キー・登録なしで使えるため）。
# 主軸は Yahoo! JAPAN: 通常の HTTP GET で結果ページがそのまま返り（ボット壁
# なし）、成人向けクエリでもフィルタで結果が置き換えられない（実測）。
# 日本語クエリの結果も Bing と同等以上だったため主経路にした。Bing は
# マークアップが安定していて英語クエリに強いので予備に残し、Yahoo の
# ページ構造が変わって抽出できなくなった場合は自動で Bing に落ちる。
# DuckDuckGo HTML 版は実測でボット判定（HTTP 202）を返し実用にならなかった
# ため、最終フォールバックとして残している。
# Google はキーなし HTML では JavaScript 有効化ページしか返らず（通常クエリ
# でも同じ壁で結果が取れない）、実測の結果採用していない。Brave / Yandex /
# Mojeek / Startpage も入口のボット壁（CAPTCHA / JS チャレンジ）で全滅した。
# どのエンジンもフィルタ等で無関係な結果だけを返すことがあるため、
# 関連性チェック（_results_relevant）で弾いて次のエンジンへ落とす。
WEB_SEARCH_ENDPOINT = "https://html.duckduckgo.com/html/"
BING_SEARCH_ENDPOINT = "https://www.bing.com/search"
YAHOO_SEARCH_ENDPOINT = "https://search.yahoo.co.jp/search"
WEB_SEARCH_MAX_RESULTS = 5
WEB_SEARCH_TIMEOUT_SEC = 15.0
WEB_FETCH_TIMEOUT_SEC = 20.0
WEB_FETCH_MAX_BYTES = 2 * 1024 * 1024
WEB_FETCH_DEFAULT_CHARS = 8000
WEB_HTTP_MAX_REDIRECTS = 5
WEB_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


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
            "description": "ファイルを新規作成または全文上書きします。親ディレクトリは自動作成されます。小さいファイル専用です。6,000字を超える内容はエラーになります。大きなファイルは write_file_chunk（mode=start/append/finish、1チャンク 3,000字以内/80行以内）で分割して書いてください（1回のツールコールが長すぎると JSON が壊れて失敗します）。",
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
            "name": "write_file_chunk",
            "description": "大きなファイルを分割して書くためのツールです。mode=start で一時ファイルへ書き始め、mode=append で続きを追記し、mode=finish で（任意の最終チャンクを追記してから）本ファイルへ確定します。1回の content は 3,000 字以内 / 80 行以内が目安です（多少超えても 12,000 字まではハーネスが自動で分割して書き込みます。それ以上はエラーになります）。チャンクを送るターンは 1 レスポンスにこのツール 1 コールだけにしてください。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "書き込むファイルパス（全チャンクで同じパスを指定）",
                    },
                    "content": {
                        "type": "string",
                        "description": "このチャンクの内容（目安 3,000字以内/80行以内、12,000字まで自動分割。finish では空文字列も可）",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["start", "append", "finish"],
                        "description": "start=新規に書き始め / append=続きを追記 / finish=確定して本ファイルへ移動",
                    },
                },
                "required": ["path", "content", "mode"],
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
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Web を検索し、上位結果のタイトル・URL・スニペットを返します。最新の情報・外部の事実確認が必要なときに使います。スニペットだけで断定せず、重要な内容は web_fetch で本文を確認してください。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "検索クエリ",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "指定した URL の Web ページ本文テキストを取得します。web_search の結果ページや、内容を確認したいページを読むときに使います。プライベート/ループバック等の内部アドレスにはアクセスできません。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "取得するページの URL（http/https）",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "返す本文の最大文字数（省略時は8000、上限16000）",
                    },
                },
                "required": ["url"],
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
    if len(new_content) > WRITE_FILE_MAX_CHARS:
        # 安全側の選択: 巨大な write_file は受理せず、分割書き込みへ誘導する。
        # 部分書き込みや切り捨てはファイル破損の元になるため行わない。
        raise ToolError(
            f"write_file の content が大きすぎます ({len(new_content)} 字 > 上限 {WRITE_FILE_MAX_CHARS} 字)。"
            + CHUNK_SPLIT_GUIDANCE
        )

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


def _tool_write_file_chunk(
    args: dict[str, Any], workspace_dir: str, restrict_workspace: bool
) -> ToolResult:
    """分割書き込み: <target>.part へチャンクを積み、finish で本ファイルへ移動する。

    start/append の間は対象ファイル本体には触らないため、途中で失敗しても
    既存ファイルは壊れない。1 チャンクの目安 (MAX_CHUNK_CHARS /
    MAX_CHUNK_LINES) を超えた場合はハーネス側で自動分割して書き込み、
    絶対上限 (MAX_CHUNK_HARD_CHARS) を超えた場合だけ分割指示の
    ToolError としてモデルへ返す。
    """
    raw_path = str(args.get("path", "")).strip()
    if not raw_path:
        raise ToolError("path が指定されていません")
    if "content" not in args:
        raise ToolError("content が指定されていません")
    content = str(args["content"])
    mode = str(args.get("mode", "")).strip().lower()
    if mode not in ("start", "append", "finish"):
        raise ToolError(
            f"mode は start / append / finish のいずれかを指定してください (got: {mode!r})。"
            + CHUNK_SPLIT_GUIDANCE
        )
    if len(content) > MAX_CHUNK_HARD_CHARS:
        raise ToolError(
            f"1 チャンクが大きすぎます ({len(content)} 字 / {len(content.splitlines())} 行 > "
            f"上限 {MAX_CHUNK_HARD_CHARS} 字)。このチャンクは書き込まれていません。"
            + CHUNK_SPLIT_GUIDANCE
        )
    pieces = _split_chunk_content(content)
    auto_note = ""
    if len(pieces) > 1:
        auto_note = f"(上限超過のためハーネスが自動で {len(pieces)} 片に分割して書き込みました)"

    resolved, display_path = _resolve_path(workspace_dir, raw_path, restrict_workspace)
    part_path = resolved.with_name(resolved.name + ".part")

    if mode == "start":
        part_path.parent.mkdir(parents=True, exist_ok=True)
        with part_path.open("w", encoding="utf-8") as fh:
            for piece in pieces:
                fh.write(piece)
        total = len(content)
        summary = f"分割書き込み開始: {display_path} (チャンク受付 {total} 字、未確定){auto_note}"
        return ToolResult(
            name="write_file_chunk",
            ok=True,
            path=display_path,
            summary=summary,
            model_output=f"OK: {summary}。続けて mode=\"append\" で次のチャンクを送り、最後に mode=\"finish\" で確定してください。",
            meta={"chunk_mode": "start", "chunk_chars": total, "finished": False, "auto_split_pieces": len(pieces) if len(pieces) > 1 else 0},
        )

    if mode == "append":
        if not part_path.exists():
            raise ToolError(
                f"分割書き込みが開始されていません: {display_path}。"
                'まず mode="start" で最初のチャンクを送ってください。'
            )
        with part_path.open("a", encoding="utf-8") as fh:
            for piece in pieces:
                fh.write(piece)
        total = len(part_path.read_text(encoding="utf-8", errors="replace"))
        summary = f"分割書き込み追記: {display_path} (累計 {total} 字、未確定){auto_note}"
        return ToolResult(
            name="write_file_chunk",
            ok=True,
            path=display_path,
            summary=summary,
            model_output=f"OK: {summary}。続きがあれば mode=\"append\"、無ければ mode=\"finish\" で確定してください。",
            meta={"chunk_mode": "append", "chunk_chars": total, "finished": False, "auto_split_pieces": len(pieces) if len(pieces) > 1 else 0},
        )

    # mode == "finish"
    if part_path.exists():
        if content:
            with part_path.open("a", encoding="utf-8") as fh:
                for piece in pieces:
                    fh.write(piece)
        final_content = part_path.read_text(encoding="utf-8", errors="replace")
    elif content:
        final_content = content
    else:
        raise ToolError(
            f"確定する内容がありません: {display_path}。"
            'mode="start" から書き始めてください。'
        )
    existed = resolved.exists() and resolved.is_file()
    old_content = resolved.read_text(encoding="utf-8", errors="replace") if existed else ""
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(final_content, encoding="utf-8")
    if part_path.exists():
        part_path.unlink()
    diff_text, added, removed = _make_unified_diff(old_content, final_content, display_path)
    action = "上書き保存" if existed else "新規作成"
    summary = f"分割書き込み確定 ({action}): {display_path} (+{added}/-{removed}, {len(final_content)} 字){auto_note}"
    return ToolResult(
        name="write_file_chunk",
        ok=True,
        path=display_path,
        summary=summary,
        model_output=f"OK: {summary}",
        diff=diff_text,
        added_lines=added,
        removed_lines=removed,
        meta={"chunk_mode": "finish", "chunk_chars": len(final_content), "finished": True, "created": not existed, "auto_split_pieces": len(pieces) if len(pieces) > 1 else 0},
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


# --- Web 検索 / 取得ツール ---------------------------------------------------
# SSRF 対策: 取得先 URL はスキーム確認に加え、ホスト名を解決した先の IP が
# プライベート/ループバック/リンクローカル等でないことを毎回（リダイレクトの
# 各ホップでも）確認する。内部アドレス宛ては接続前に拒否する。


def _validate_public_url(raw_url: str) -> str:
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme not in ("http", "https"):
        raise ToolError(f"http/https の URL のみ許可されています: {raw_url}")
    if parsed.username or parsed.password:
        raise ToolError("認証情報を含む URL は許可されていません")
    host = parsed.hostname
    if not host:
        raise ToolError(f"URL のホストが不正です: {raw_url}")
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolError(f"ホスト名を解決できませんでした: {host}") from exc
    if not infos:
        raise ToolError(f"ホスト名を解決できませんでした: {host}")
    for info in infos:
        ip_str = str(info[4][0])
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ToolError(
                f"内部アドレスへのアクセスは禁止されています: {host} ({ip_str})"
            )
    return raw_url


async def _http_fetch(
    url: str, *, timeout_sec: float, max_bytes: int
) -> tuple[str, int, str, bytes]:
    """検証付き HTTP GET。(最終URL, ステータス, Content-Type, 本文バイト列) を返す。

    リダイレクトは自動追従せず、各ホップで _validate_public_url を通す。
    テストでは、この関数を差し替えてモック HTTP として使う。
    """
    current = url
    async with httpx.AsyncClient(
        timeout=timeout_sec,
        headers={
            "User-Agent": WEB_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ja,en;q=0.8",
        },
        follow_redirects=False,
    ) as client:
        for _ in range(WEB_HTTP_MAX_REDIRECTS + 1):
            await asyncio.to_thread(_validate_public_url, current)
            async with client.stream("GET", current) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        return current, resp.status_code, resp.headers.get("content-type", ""), b""
                    current = urllib.parse.urljoin(current, location)
                    continue
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > max_bytes:
                        break
                return (
                    current,
                    resp.status_code,
                    resp.headers.get("content-type", ""),
                    bytes(body),
                )
    raise ToolError("リダイレクト回数の上限を超えました")


def _decode_body(body: bytes, content_type: str) -> str:
    charset = "utf-8"
    m = re.search(r"charset=([\w\-]+)", content_type or "", re.IGNORECASE)
    if m:
        charset = m.group(1)
    try:
        return body.decode(charset, errors="replace")
    except (LookupError, UnicodeDecodeError):
        return body.decode("utf-8", errors="replace")


class _DdgResultsParser(HTMLParser):
    """DuckDuckGo HTML 版の結果一覧（result__a / result__snippet）を取り出す。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self.snippets: list[str] = []
        self._mode: str | None = None
        self._href = ""
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attr = dict(attrs)
        classes = (attr.get("class") or "").split()
        if "result__a" in classes:
            self._mode = "title"
            self._href = attr.get("href") or ""
            self._buf = []
        elif "result__snippet" in classes:
            self._mode = "snippet"
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._mode:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._mode:
            return
        text = " ".join("".join(self._buf).split())
        if self._mode == "title":
            self.results.append({"title": text, "href": self._href})
        else:
            self.snippets.append(text)
        self._mode = None
        self._buf = []


def _unwrap_ddg_redirect(href: str) -> str:
    if not href:
        return ""
    url = href
    if url.startswith("//"):
        url = "https:" + url
    parsed = urllib.parse.urlparse(url)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        if target:
            return target
    return url


def _parse_ddg_results(html_text: str, limit: int) -> list[dict[str, str]]:
    parser = _DdgResultsParser()
    try:
        parser.feed(html_text)
    except Exception:
        pass
    out: list[dict[str, str]] = []
    for i, r in enumerate(parser.results):
        url = _unwrap_ddg_redirect(r["href"])
        if not url:
            continue
        snippet = parser.snippets[i] if i < len(parser.snippets) else ""
        out.append(
            {
                "title": html_lib.unescape(r["title"]) or url,
                "url": url,
                "snippet": html_lib.unescape(snippet)[:300],
            }
        )
        if len(out) >= limit:
            break
    return out


class _BingResultsParser(HTMLParser):
    """Bing HTML 版の結果一覧（li.b_algo 内の h2>a と caption の p）を取り出す。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._current: dict[str, Any] | None = None
        self._li_depth = 0
        self._in_h2 = False
        self._mode: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        classes = (attr.get("class") or "").split()
        if tag == "li":
            if self._current is None and "b_algo" in classes:
                self._current = {"title": "", "href": "", "snippets": []}
                self._li_depth = 1
                return
            if self._current is not None:
                self._li_depth += 1
            return
        if self._current is None:
            return
        if tag == "h2":
            self._in_h2 = True
        elif tag == "a" and self._in_h2 and not self._current["href"]:
            self._current["href"] = attr.get("href") or ""
            self._mode = "title"
            self._buf = []
        elif tag == "p":
            self._mode = "snippet"
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._mode:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._current is None:
            return
        if tag == "a" and self._mode == "title":
            self._current["title"] = " ".join("".join(self._buf).split())
            self._mode = None
            self._buf = []
        elif tag == "p" and self._mode == "snippet":
            text = " ".join("".join(self._buf).split())
            if text:
                self._current["snippets"].append(text)
            self._mode = None
            self._buf = []
        elif tag == "h2":
            self._in_h2 = False
        elif tag == "li":
            self._li_depth -= 1
            if self._li_depth <= 0:
                self.results.append(self._current)
                self._current = None
                self._in_h2 = False
                self._mode = None
                self._buf = []


def _unwrap_bing_redirect(href: str) -> str:
    """Bing の /ck/a リダイレクト（u=a1<Base64URL>）を実 URL へ展開する。"""
    if not href:
        return ""
    parsed = urllib.parse.urlparse(href)
    if "bing.com" in (parsed.netloc or "") and "/ck/a" in parsed.path:
        u = urllib.parse.parse_qs(parsed.query).get("u", [""])[0]
        if u.startswith("a1") and len(u) > 2:
            payload = u[2:]
            payload += "=" * (-len(payload) % 4)
            try:
                decoded = base64.urlsafe_b64decode(payload.encode("ascii")).decode(
                    "utf-8", errors="replace"
                )
                if decoded.startswith(("http://", "https://")):
                    return decoded
            except Exception:
                pass
    return href


def _parse_bing_results(html_text: str, limit: int) -> list[dict[str, str]]:
    parser = _BingResultsParser()
    try:
        parser.feed(html_text)
    except Exception:
        pass
    out: list[dict[str, str]] = []
    for r in parser.results:
        url = _unwrap_bing_redirect(str(r.get("href") or ""))
        if not url:
            continue
        snippets = [str(s) for s in r.get("snippets") or []]
        snippet = snippets[0] if snippets else ""
        out.append(
            {
                "title": html_lib.unescape(str(r.get("title") or "")) or url,
                "url": url,
                "snippet": html_lib.unescape(snippet)[:300],
            }
        )
        if len(out) >= limit:
            break
    return out


class _YahooResultsParser(HTMLParser):
    """Yahoo! JAPAN 検索の結果カード（div.sw-Card.Algo）を��り出す。

    オーガニック結果は class に Algo を含むカードだけ（AnswerAuction や
    AnswerVideoUniversal 等の自社サービス誘導カードは class で区別できる）。
    タイトルは a.sw-Card__titleInner 内の h3、リンク先はその a の href
    （実 URL が直接入っている）、スニペットは p.sw-Card__summary。
    summary 冒頭の日付（span.util-Text--sub と区切りの span.util-Delimiter）
    は本文ではないので読み飛ばす。
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None
        self._div_depth = 0
        self._in_title_link = False
        self._in_h3 = False
        self._in_summary = False
        self._summary_span_stack: list[bool] = []
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr = dict(attrs)
        classes = (attr.get("class") or "").split()
        if tag == "div":
            if self._current is None:
                if "sw-Card" in classes and "Algo" in classes:
                    self._current = {"title": "", "href": "", "snippets": []}
                    self._div_depth = 1
                return
            self._div_depth += 1
        if self._current is None:
            return
        if tag == "a" and "sw-Card__titleInner" in classes and not self._current["href"]:
            self._current["href"] = attr.get("href") or ""
            self._in_title_link = True
        elif tag == "h3" and self._in_title_link:
            self._in_h3 = True
            self._buf = []
        elif tag == "p" and "sw-Card__summary" in classes:
            self._in_summary = True
            self._summary_span_stack = []
            self._buf = []
        elif tag == "span" and self._in_summary:
            self._summary_span_stack.append(
                "util-Text--sub" in classes or "util-Delimiter" in classes
            )

    def handle_data(self, data: str) -> None:
        if self._in_h3:
            self._buf.append(data)
        elif self._in_summary and not any(self._summary_span_stack):
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._current is None:
            return
        if tag == "h3" and self._in_h3:
            self._current["title"] = " ".join("".join(self._buf).split())
            self._in_h3 = False
            self._buf = []
        elif tag == "a" and self._in_title_link:
            self._in_title_link = False
        elif tag == "span" and self._in_summary and self._summary_span_stack:
            self._summary_span_stack.pop()
        elif tag == "p" and self._in_summary:
            text = " ".join("".join(self._buf).split())
            if text:
                self._current["snippets"].append(text)
            self._in_summary = False
            self._summary_span_stack = []
            self._buf = []
        elif tag == "div":
            self._div_depth -= 1
            if self._div_depth <= 0:
                self.results.append(self._current)
                self._current = None
                self._in_title_link = False
                self._in_h3 = False
                self._in_summary = False
                self._summary_span_stack = []
                self._buf = []


def _parse_yahoo_results(html_text: str, limit: int) -> list[dict[str, str]]:
    parser = _YahooResultsParser()
    try:
        parser.feed(html_text)
    except Exception:
        pass
    out: list[dict[str, str]] = []
    for r in parser.results:
        url = str(r.get("href") or "")
        title = str(r.get("title") or "")
        if not url or not title:
            continue
        snippets = [str(s) for s in r.get("snippets") or []]
        snippet = snippets[0] if snippets else ""
        out.append(
            {
                "title": html_lib.unescape(title) or url,
                "url": url,
                "snippet": html_lib.unescape(snippet)[:300],
            }
        )
        if len(out) >= limit:
            break
    return out


class _PageTextExtractor(HTMLParser):
    """HTML からタイトルと本文テキスト（タグ除去）を取り出す。"""

    _SKIP_TAGS = {"script", "style", "noscript", "template", "svg"}
    _BLOCK_TAGS = {
        "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "br", "section", "article", "header", "footer", "table", "ul", "ol",
        "blockquote", "pre",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCK_TAGS:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip_depth == 0:
            self.chunks.append(data)


def _extract_page_text(html_text: str) -> tuple[str, str]:
    parser = _PageTextExtractor()
    try:
        parser.feed(html_text)
    except Exception:
        pass
    title = " ".join("".join(parser.title_parts).split())
    lines: list[str] = []
    for line in "".join(parser.chunks).splitlines():
        cleaned = " ".join(line.split())
        if cleaned:
            lines.append(cleaned)
    return title, "\n".join(lines)


# クエリに含まれていても関連性判定の材料にならない汎用語。
WEB_SEARCH_GENERIC_TOKENS = {
    "おすすめ", "人気", "感想", "評価", "一覧", "まとめ", "ランキング",
    "無料", "最新", "情報", "とは", "について", "方法", "やり方",
}


def _query_needles(query: str) -> set[str]:
    """関連性判定用にクエリを断片化する。英数字の語は単語そのもの、
    日本語などは文字バイグラム（3字以下は語そのもの）を使う。"""
    needles: set[str] = set()
    for token in re.split(r"\s+", query.strip().lower()):
        t = token.strip()
        if len(t) < 2 or t in WEB_SEARCH_GENERIC_TOKENS:
            continue
        if re.fullmatch(r"[a-z0-9_\-\.]+", t):
            needles.add(t)
        elif len(t) <= 3:
            needles.add(t)
        else:
            needles.update(t[i : i + 2] for i in range(len(t) - 1))
    return needles


def _results_relevant(query: str, results: list[dict[str, str]]) -> bool:
    """検索結果がクエリと無関係でないか。Bing は一部のクエリでフィルタにより
    無関係なページだけを返す（実測）。その結果をモデルへ渡すと「的外れなので
    再検索」を繰り返すループの原因になるため、クエリ断片が結果のどこにも
    現れない場合は結果なしと同じ扱いにして次のエンジンへ落とす。
    判定材料が無いクエリ（汎用語のみ等）は、通常クエリを壊さないよう
    常に関連ありとみなす。"""
    needles = _query_needles(query)
    if not needles:
        return True
    for r in results:
        haystack = f"{r.get('title', '')} {r.get('snippet', '')} {r.get('url', '')}".lower()
        if any(n in haystack for n in needles):
            return True
    return False


async def _tool_web_search(args: dict[str, Any]) -> ToolResult:
    query = str(args.get("query", "")).strip()
    if not query:
        raise ToolError("query が指定されていません")
    encoded = urllib.parse.urlencode({"q": query})
    yahoo_encoded = urllib.parse.urlencode({"p": query})
    attempts = [
        ("yahoo", f"{YAHOO_SEARCH_ENDPOINT}?{yahoo_encoded}", _parse_yahoo_results),
        ("bing", f"{BING_SEARCH_ENDPOINT}?{encoded}", _parse_bing_results),
        ("duckduckgo", f"{WEB_SEARCH_ENDPOINT}?{encoded}", _parse_ddg_results),
    ]
    last_error = ""
    saw_irrelevant = False
    results: list[dict[str, str]] = []
    engine_used = ""
    for engine, url, parser in attempts:
        try:
            _final_url, status, content_type, body = await _http_fetch(
                url,
                timeout_sec=WEB_SEARCH_TIMEOUT_SEC,
                max_bytes=WEB_FETCH_MAX_BYTES,
            )
        except ToolError:
            raise
        except Exception as exc:
            last_error = f"{engine}: {exc}"
            continue
        if status != 200:
            last_error = f"{engine}: HTTP {status}"
            continue
        parsed = parser(_decode_body(body, content_type), WEB_SEARCH_MAX_RESULTS)
        if not parsed:
            last_error = f"{engine}: 0件"
            continue
        if not _results_relevant(query, parsed):
            # フィルタ等で無関係な結果しか返らないケース。ゴミ結果をモデルへ
            # 渡すと再検索ループになるため、結果なしと同様に次へ落とす。
            saw_irrelevant = True
            last_error = f"{engine}: クエリと無関係な結果のみ"
            continue
        results = parsed
        engine_used = engine
        break
    if not results:
        if saw_irrelevant:
            raise ToolError(
                "検索結果がクエリと無関係なものしか返りませんでした"
                "（検索エンジン側のフィルタで結果が置き換えられている可能性があります）。"
                "キーワードを変えて web_search を繰り返しても改善しないことが多いので、"
                "再検索を繰り返さず、既知の情報源（ピクシブ百科事典 dic.pixiv.net や DLsite など）を"
                " web_fetch で直接読むか、見つからなかったと報告して終了してください。"
                f"（詳細: {last_error}）"
            )
        raise ToolError(f"検索結果を取得できませんでした（{last_error}）")
    lines = [f'Web検索結果: "{query}" ({len(results)}件)']
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}")
        lines.append(f"   {r['url']}")
        if r["snippet"]:
            lines.append(f"   {r['snippet']}")
    model_out, truncated = _truncate_text("\n".join(lines), MAX_MODEL_OUTPUT_CHARS)
    return ToolResult(
        name="web_search",
        ok=True,
        command=query,
        summary=f"Web検索: {query} ({len(results)}件)",
        model_output=model_out,
        stdout=model_out,
        truncated=truncated,
        meta={
            "query": query,
            "count": len(results),
            "urls": [r["url"] for r in results],
            "engine": engine_used,
        },
    )


async def _tool_web_fetch(args: dict[str, Any]) -> ToolResult:
    raw_url = str(args.get("url", "")).strip()
    if not raw_url:
        raise ToolError("url が指定されていません")
    # 接続前に SSRF 検証（_http_fetch 内でも各ホップで再検証される）
    await asyncio.to_thread(_validate_public_url, raw_url)
    raw_max = args.get("max_chars")
    if raw_max is None:
        max_chars = WEB_FETCH_DEFAULT_CHARS
    else:
        max_chars = max(1000, min(MAX_MODEL_OUTPUT_CHARS, int(raw_max)))
    try:
        final_url, status, content_type, body = await _http_fetch(
            raw_url,
            timeout_sec=WEB_FETCH_TIMEOUT_SEC,
            max_bytes=WEB_FETCH_MAX_BYTES,
        )
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"ページ取得に失敗しました: {exc}") from exc
    if status >= 400:
        raise ToolError(f"ページ取得に失敗しました (HTTP {status}): {raw_url}")
    text = _decode_body(body, content_type)
    if "html" in (content_type or "").lower() or text.lstrip().lower().startswith(
        ("<!doctype", "<html")
    ):
        title, page_text = _extract_page_text(text)
    else:
        title, page_text = "", text
    body_out, truncated = _truncate_text(page_text.strip(), max_chars)
    header = f"[{final_url}]"
    if title:
        header += f"\nタイトル: {title}"
    model_out = (
        f"{header}\n\n{body_out}" if body_out else f"{header}\n(本文を抽出できませんでした)"
    )
    summary_target = title or urllib.parse.urlparse(final_url).netloc or final_url
    return ToolResult(
        name="web_fetch",
        ok=True,
        summary=f"Web取得: {summary_target}",
        model_output=model_out,
        stdout=model_out,
        truncated=truncated,
        meta={"url": final_url, "title": title, "status": status},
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
        elif name == "write_file_chunk":
            res = await asyncio.to_thread(_tool_write_file_chunk, args, workspace_dir, restrict_workspace)
        elif name == "edit_file":
            res = await asyncio.to_thread(_tool_edit_file, args, workspace_dir, restrict_workspace)
        elif name == "run_shell":
            res = await _tool_run_shell(args, workspace_dir, cancel_event=cancel_event)
        elif name == "web_search":
            res = await _tool_web_search(args)
        elif name == "web_fetch":
            res = await _tool_web_fetch(args)
        elif name == "update_plan":
            res = _tool_update_plan(args)
        else:
            raise ToolError(f"未知のツール名です: {name}")
    except ToolError as exc:
        res = ToolResult(
            name=name,
            ok=False,
            path=str(args.get("path")) if args.get("path") else None,
            command=str(args.get("command") or args.get("query") or args.get("url"))
            if (args.get("command") or args.get("query") or args.get("url"))
            else None,
            summary=f"エラー: {exc}",
            model_output=f"ERROR: {exc}",
        )
    except Exception as exc:
        res = ToolResult(
            name=name,
            ok=False,
            path=str(args.get("path")) if args.get("path") else None,
            command=str(args.get("command") or args.get("query") or args.get("url"))
            if (args.get("command") or args.get("query") or args.get("url"))
            else None,
            summary=f"例外: {exc}",
            model_output=f"ERROR: {type(exc).__name__}: {exc}",
        )

    res.duration_ms = int((time.perf_counter() - t0) * 1000)
    return res
