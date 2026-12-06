from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

from .committer import (
    build_assistant_commit_template,
    prepare_commit_payload,
    prepare_user_commit_text,
    resolve_template_family,
)
from .config import HarnessConfig
from .llama_client import LlamaServerClient
from .tools import ToolResult, execute_tool, get_openai_tools


IGNORED_TREE_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
}


def scan_workspace_tree(workspace_dir: str, max_entries: int = 40, max_depth: int = 2) -> list[str]:
    root = Path(workspace_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        return []
    entries: list[str] = []

    def _walk(cur: Path, depth: int) -> None:
        if len(entries) >= max_entries or depth > max_depth:
            return
        try:
            children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError:
            return
        for child in children:
            if len(entries) >= max_entries:
                return
            if child.name.startswith(".") and child.name not in (".env.example",):
                continue
            if child.is_dir() and child.name in IGNORED_TREE_DIRS:
                continue
            rel = str(child.relative_to(root))
            entries.append(rel + ("/" if child.is_dir() else ""))
            if child.is_dir() and depth < max_depth:
                _walk(child, depth + 1)

    _walk(root, 1)
    return entries


# 分割書き込みルール: 全プロファイル・全ターンで常時システムプロンプトへ
# 注入する（ユーザー操作不要）。巨大なツールコールは生成側で JSON が壊れて
# ツール実行前に死ぬため (2026-12-06 本番事象)、生成前に上限を宣言する。
CHUNKED_WRITE_RULE = (
    "【分割書き込みルール（常時適用）】ファイル書き込みのツールコールは、"
    "1 回の content を 3000 字以内 / 80 行以内に収めるのが目安。"
    "多少超えても 12000 字まではハーネスが自動で分割するが、小さいチャンクの方が確実なので小さめに送ること。"
    "それを超えるファイルは write_file_chunk を使い、mode=start で開始し、"
    "mode=append で 1 チャンクずつ追記し、mode=finish で確定すること。"
    "チャンクを送るターンは、1 レスポンスに write_file_chunk を 1 コールだけ送ること。"
    "大きな内容を 1 回の write_file に詰め込んではならない（JSON が壊れて失敗する）。"
)

EDIT_FILE_GUIDANCE = (
    "【edit_file の注意】edit_file の new_text は短く保ち、"
    "複数行の大きな置換は write_file_chunk での書き直しを使うこと。"
)


def build_system_prompt(
    workspace_dir: str,
    ledger: dict[str, Any] | None = None,
    include_ledger: bool = True,
    include_workspace_tree: bool = True,
    planning_mode: bool = True,
    parallel_tool_calls: bool = True,
    handover_summary: str | None = None,
    base_override: str | None = None,
) -> str:
    lines = [
        "あなたは永続記憶（MemT）を備えた作業・コーディング支援エージェントです。",
        f"現在の作業ディレクトリ: {workspace_dir}",
        "ファイル操作やコマンド実行が必要なときは提供されたツール（read_file, view_image, write_file, edit_file, run_shell）を使って正確に作業してください。",
        "外部の最新情報や Web ページの内容が必要なときは web_search で検索し、重要な内容は web_fetch で本文を確認してください。検索結果のスニペットだけで断定しないでください。",
        "画像ファイル（レンダリング結果・生成画像・スクリーンショット等）を生成または受け取ったら、その内容をユーザーへ報告する前に、必ず view_image で実際に画像を確認してください。",
        "view_image で確認していない要素については「できている」「含まれている」と報告せず、未確認であることを明示してください。スクリプトやコードの意図と、実際の画像の内容は別物として扱ってください。",
        CHUNKED_WRITE_RULE,
        EDIT_FILE_GUIDANCE,
        "成果物（ファイルの作成・変更、コマンド実行による生成物など）がある作業では、最終報告の前に自動で検収ステップが入ります。検収では元の依頼と成果物を突き合わせ、不一致があれば報告前に直し、直しきれない点は「未達」として正直に報告してください。",
        "ツール不要な質問・会話・約束事の共有には、ツールを呼ばずに簡潔かつ丁寧に回答してください。",
        "過去の記憶（ユーザーの好み・約束事・前提）がある場合は自然に反映してください。",
    ]

    if base_override and base_override.strip():
        # プロファイル単位の上書き: 固定の指示文ブロックを丸ごと差し替える。
        # 動的セクション（ワークスペース一覧・台帳・引き継ぎ）はこの後ろに従来どおり付く。
        # ただし分割書き込みルールだけは上書き時も常時注入する（安全機構のため）。
        lines = [base_override.strip().replace("{workspace_dir}", workspace_dir), CHUNKED_WRITE_RULE]

    if planning_mode and not (base_override and base_override.strip()):
        lines.append(
            "複数ファイルの作成・ゲーム制作・調査と修正など多段階の作業では、最初に update_plan で短い手順リストを作り、進行に合わせて status を更新してください。"
        )
    if parallel_tool_calls and not (base_override and base_override.strip()):
        lines.append(
            "独立した複数ファイルの読み込みや別ファイルへの書き込みは、1 ステップ内で並列にツール呼び出しして効率化できます。"
        )

    if include_workspace_tree:
        tree = scan_workspace_tree(workspace_dir)
        if tree:
            lines.append("")
            lines.append("【ワークスペース内のファイル一覧（抜粋）】")
            lines.append(", ".join(tree))

    if include_ledger and isinstance(ledger, dict) and ledger.get("enabled"):
        items = ledger.get("items") or []
        if items:
            pending = [str(it.get("text", "")) for it in items if it.get("status") != "done"]
            done = [str(it.get("text", "")) for it in items if it.get("status") == "done"]
            lines.append("")
            lines.append("【現在の台帳（Layer ③）正本】")
            if pending:
                lines.append("未完了: " + "、".join(f"「{p}」" for p in pending))
            else:
                lines.append("未完了: なし（すべて完了）")
            if done:
                lines.append("完了済み: " + "、".join(f"「{d}」" for d in done))
            lines.append("残件やタスク一覧を聞かれたら、上記の台帳（正本）に基づいて正確に答えてください。")

    if handover_summary and handover_summary.strip():
        lines.append("")
        lines.append("【前セッションの引き継ぎ】")
        lines.append(handover_summary.strip())
        lines.append("上記は直前の作業セッションからの引き継ぎ要約です。ユーザーが前の作業の続き・残っている作業・決定事項を尋ねたら、この内容に基づいて正確に答えてください。")

    return "\n".join(lines)


def resolve_enable_thinking(config: HarnessConfig) -> bool:
    """生成時の thinking 有効/無効を決める。

    アクティブプロファイルに enable_thinking の上書きがあればそれを優先し、
    無ければ全体設定 (HarnessConfig.enable_thinking) に従う。
    一部のモデルは thinking OFF だと定型拒否に倒れるため、プロファイル単位で
    ON を強制できるようにしてある（他のプロファイルの挙動は変えない）。
    """
    profile = config.get_active_profile()
    if profile is not None and profile.enable_thinking is not None:
        return profile.enable_thinking
    return config.enable_thinking


SAMPLING_PARAM_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "repeat_penalty",
    "presence_penalty",
    "frequency_penalty",
)


# エージェント用の土台 repeat_penalty。低温度の決定論寄り生成は
# 本文の同一フレーズ反復に陥りやすいため、控えめな反復抑制を既定で敷く
# （2026-12-06 実事象への対策）。
AGENT_BASE_REPEAT_PENALTY = 1.1
# エージェント用 temperature の下限。0.0 のような極端な既定値は廃止し、
# ツールコールの安定より「絶対にループしない」を優先する
# （2026-12-06 ユーザー指示）。0.3 は、構造トークン（JSON の括弧・
# キー名等）の最尤選択がほぼ揺らがない範囲で、greedy な吸着を崩せる
# 下限として選んだ。既存のツールコール破損回復の温度エスカレーション
# （_retry_temperature: 0.3 + 0.2 * attempt を下限とする）とも整合する。
AGENT_BASE_TEMPERATURE = 0.3


def resolve_sampling(config: HarnessConfig, *, agent_mode: bool) -> dict[str, Any]:
    """生成時の実効サンプリングパラメータを決める（会話用／エージェント用）。

    土台はモード別の全体既定（会話用 temperature = temperature_chat
    既定 0.8、エージェント用 temperature = temperature 既定 0.3）。
    エージェント用は加えて repeat_penalty = AGENT_BASE_REPEAT_PENALTY を
    土台とし、greedy な本文反復を抑える。それ以外の項目の土台は
    None = llama-server 既定。
    アクティブプロファイルに sampling_chat / sampling_agent の上書きがあれば、
    モードに対応する側の「None でない項目」だけを上書きする。
    会話用 = そのターンでツールをまだ実行していないステップ（雑談・創作）。
    エージェント用 = ツール実行後のステップ・検収・回復再生成（安定側）。
    """
    params: dict[str, Any] = {key: None for key in SAMPLING_PARAM_KEYS}
    params["temperature"] = config.temperature if agent_mode else config.temperature_chat
    if agent_mode:
        params["repeat_penalty"] = AGENT_BASE_REPEAT_PENALTY
    profile = config.get_active_profile()
    override = None
    if profile is not None:
        override = profile.sampling_agent if agent_mode else profile.sampling_chat
    if override is not None:
        for key in SAMPLING_PARAM_KEYS:
            value = getattr(override, key)
            if value is not None:
                params[key] = value
    if agent_mode:
        # エージェント用 temperature の下限は最後に適用する。全体設定・
        # プロファイル上書きのどちらで指定されても 0.3 を下回らない
        # （エージェント用を 0.0 に落とす経路を残さない）。
        params["temperature"] = max(params["temperature"], AGENT_BASE_TEMPERATURE)
    return params


# ツールごとの必須引数キー。修復した引数を実行してよいか判定するために使う
# （厳密パースが成功した場合は従来どおりツール側の検証に委ね、ここでは縛らない）。
_TOOL_REQUIRED_ARGS: dict[str, tuple[str, ...]] = {
    "read_file": ("path",),
    "view_image": ("path",),
    "write_file": ("path", "content"),
    "write_file_chunk": ("path", "content", "mode"),
    "edit_file": ("path", "old_text", "new_text"),
    "run_shell": ("command",),
    "web_search": ("query",),
    "web_fetch": ("url",),
    "update_plan": ("steps",),
}


def _escape_raw_controls_in_strings(raw: str) -> str:
    """JSON 文字列リテラルの中にある生の制御文字（改行・タブ等）をエスケープする。

    2026-12-06 の本番事象: モデルが edit_file の new_text に生の改行を
    そのまま埋め込み、JSON として不正になった（Expecting ',' delimiter）。
    文字列の外にある改行は JSON の空白として合法なので触らない。
    """
    out: list[str] = []
    in_str = False
    escaped = False
    for ch in raw:
        if in_str:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == "\\":
                out.append(ch)
                escaped = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 0x20:
                out.append(f"\\u{ord(ch):04x}")
            else:
                out.append(ch)
        else:
            out.append(ch)
            if ch == '"':
                in_str = True
    return "".join(out)


def _close_truncated_json(text: str) -> str:
    """打ち切られた JSON を、開いている文字列と括弧をスタック順に閉じて補完する。"""
    stack: list[str] = []
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    out = text
    if in_str:
        if escaped:
            out += '"'
        out += '"'
    closers = {"{": "}", "[": "]"}
    while stack:
        out += closers[stack.pop()]
    return out


def _repair_tool_arguments(raw: str) -> dict[str, Any] | None:
    """壊れたツール引数 JSON の決定的サルベージを試す。直らなければ None。

    (a) 文字列内の生の制御文字をエスケープ、(b) 打ち切りなら文字列と括弧を
    閉じる、の順に試し、 dict としてパースできたらそれを返す。
    """
    candidates: list[str] = []
    escaped = _escape_raw_controls_in_strings(raw)
    if escaped != raw:
        candidates.append(escaped)
    closed = _close_truncated_json(escaped)
    if closed not in candidates:
        candidates.append(closed)
    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_tool_arguments(
    raw_args: str, tool_name: str | None = None
) -> tuple[dict[str, Any], str | None]:
    raw = (raw_args or "").strip()
    if not raw:
        return {}, None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, None
        return {}, f"ツール引数は JSON オブジェクトである必要があります: {raw[:200]}"
    except json.JSONDecodeError as exc:
        repaired = _repair_tool_arguments(raw)
        if repaired is not None:
            required = _TOOL_REQUIRED_ARGS.get(tool_name or "")
            if required is None or all(k in repaired for k in required):
                logger.warning(
                    "tool-call arguments repaired: tool=%s err=%s",
                    tool_name or "?",
                    exc,
                )
                return repaired, None
        return {}, f"ツール引数の JSON パースに失敗しました: {exc} (raw={raw[:200]})"


# --- ツールコール JSON 破損からの自動回復 -------------------------------------
# llama-server は、モデルが生成したツールコール引数の JSON が壊れていると
# HTTP 500 で "Failed to parse tool call arguments as JSON: ..." を返す。
# このクラスだけはターンを落とさず、フィードバックを会話へ追加して再生成する。
#
# 2026-12-05 の本番事象（および実測再現）で判明した本質的な問題:
# 本番は temperature=0.0 のため、同じフィードバックで再生成するとモデルが
# **バイト単位で同一の壊れたツールコールを再現**し、リトライが全て同じ箇所
# （実測では column 2264 が4回連続）で破損した。対策として、
# (1) 再生成時は temperature を段階的に上げて決定論的な再現を崩す、
# (2) フィードバックを失敗回数に応じてエスカレーションする
#     （サイズ上限を 4,000 字 → 2,000 字へ強化し、同一箇所の再破損を明示する）、
# (3) ハーネス側パース失敗（ツール結果として返す経路）も同じターン内カウンタに
#     合算し、誘導文も同じエスカレーションで強める、
# (4) 回復イベントを WARNING ログ（journal）に残す。
MAX_TOOL_CALL_PARSE_RETRIES = 3
# 巨大ツールコール起因の破損は別枠: 同じ大きさの再送を繰り返しても直らない
# ため、分割前提で多めに回復機会を与える（通常の破損は従来どおり 3 回）。
MAX_OVERSIZED_TOOL_CALL_PARSE_RETRIES = 5
# サーバーエラー文中の column がこの値を超え、かつファイル書き込み系の
# 形跡（ツール名 / content / last read 抜粋）がある場合を「巨大」判定する。
# column だけでは判定しない（小さな破損の既存テスト・既存挙動を変えないため）。
OVERSIZED_PARSE_COLUMN = 6000


def _is_oversized_parse_failure(raw: str) -> bool:
    """パース失敗が巨大なファイル書き込みツールコール起因らしいか判定する。"""
    text = raw or ""
    low = text.lower()
    column = _parse_error_column(text)
    has_write_marker = (
        "write_file" in low
        or "edit_file" in low
        or '"content"' in low
        or "last read" in low
    )
    if column is not None and column > OVERSIZED_PARSE_COLUMN and has_write_marker:
        return True
    # エラー文自体が巨大（生の引数をそのまま含むハーネス側エラー等）
    return len(text) > OVERSIZED_PARSE_COLUMN and has_write_marker


def _oversized_split_guidance() -> str:
    """巨大ツールコール破損専用の分割指示。汎用の誘導とは文面を明確に変える。"""
    return (
        "【巨大ツールコールの分割指示】直前のツールコールは大きすぎたため、同じ内容・同じ大きさで再送してはいけません。"
        "ファイルの内容は write_file_chunk で分割してください: mode=start で最初のチャンクだけを送り、"
        "以降は mode=append で 1 チャンクずつ送り、最後に mode=finish で確定します。"
        "1 チャンクは 80 行以内 / 3000 字以内に収め、1 レスポンスに送るチャンクは 1 つだけにしてください。"
        "今回はまずチャンク 1 (start) だけを送ってください。"
        "append=true での追記でも構いませんが、その場合も 1 回 80 行以内 / 3000 字以内を守ってください。"
    )
_TOOL_CALL_PARSE_ERROR_MARKER = "failed to parse tool call arguments"
_KNOWN_TOOL_NAMES = ("write_file", "write_file_chunk", "edit_file", "read_file", "view_image", "run_shell", "update_plan", "web_search", "web_fetch")

logger = logging.getLogger(__name__)


# --- 会話履歴（同一セッション内の生履歴） -------------------------------------
# 同一セッション内では、ターン要約ではなく実際の会話履歴（ユーザー発言と
# アシスタント応答の本文）をそのまま messages に載せる（2026-12-05 ユーザー
# 指示で要約方式を廃止）。チャットを跨いだ持ち越しは MemT の仕事であり、
# ここには混ぜない。圧縮は履歴が長大化した時の安全弁としてのみ働く。
# 予算は 256k コンテキスト前提の概算（1文字≒1トークン＋メッセージ overhead
# で保守的に見積もる）。システムプロンプト・ツール定義・ツール結果・生成の
# ために残りを空けてある。
HISTORY_TOKEN_BUDGET = 150_000  # 履歴全体の上限（概算トークン）
HISTORY_RECENT_RAW_BUDGET = 100_000  # 圧縮時に生のまま残す直近分の上限
HISTORY_DIGEST_BUDGET = 24_000  # 圧縮ダイジェスト自体の上限
HISTORY_DIGEST_EXCERPT_CHARS = 160  # ダイジェスト1発言あたりの抜粋長


def _estimate_history_tokens(text: str) -> int:
    """履歴トークン数の保守的な概算（文字数＋メッセージ overhead）。"""
    return len(text) + 4


def _digest_excerpt(text: str) -> str:
    flat = " ".join((text or "").split())
    if len(flat) > HISTORY_DIGEST_EXCERPT_CHARS:
        return flat[:HISTORY_DIGEST_EXCERPT_CHARS] + "…"
    return flat


def build_history_messages(
    conversation_history: list[dict[str, str]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """生履歴（完了ターンの user/assistant ペア）から messages と内訳を作る。

    通常は全ターンを生のまま載せる。概算が HISTORY_TOKEN_BUDGET を超えた
    場合のみ、古いターンを抜粋ダイジェスト（system メッセージ）へ圧縮し、
    直近ターンを生のまま残す。圧縮の発動は戻り値の info とログで分かる。
    """
    pairs: list[tuple[str, str]] = []
    for prev in conversation_history or []:
        u = (prev.get("user") or "").strip()
        a = (prev.get("assistant") or "").strip()
        if u and a:
            pairs.append((u, a))
    info: dict[str, Any] = {
        "turns_total": len(pairs),
        "turns_raw": len(pairs),
        "turns_compressed": 0,
        "turns_omitted": 0,
        "est_tokens": 0,
        "compressed": False,
    }
    if not pairs:
        return [], info

    pair_costs = [_estimate_history_tokens(u) + _estimate_history_tokens(a) for u, a in pairs]
    total = sum(pair_costs)
    info["est_tokens"] = total
    if total <= HISTORY_TOKEN_BUDGET:
        msgs: list[dict[str, Any]] = []
        for u, a in pairs:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        return msgs, info

    # 安全弁: 直近ターンを生で残し、それより古い分をダイジェストへ圧縮する
    raw_start = len(pairs)
    acc = 0
    while raw_start > 0:
        cost = pair_costs[raw_start - 1]
        if raw_start < len(pairs) and acc + cost > HISTORY_RECENT_RAW_BUDGET:
            break
        acc += cost
        raw_start -= 1
    older = pairs[:raw_start]
    digest_lines: list[str] = []
    digest_cost = 0
    omitted = 0
    for idx, (u, a) in enumerate(older, start=1):
        line = f"{idx}. ユーザー: {_digest_excerpt(u)} / アシスタント: {_digest_excerpt(a)}"
        cost = _estimate_history_tokens(line)
        if digest_cost + cost > HISTORY_DIGEST_BUDGET:
            omitted = len(older) - (idx - 1)
            break
        digest_lines.append(line)
        digest_cost += cost
    info.update(
        {
            "turns_raw": len(pairs) - raw_start,
            "turns_compressed": len(digest_lines),
            "turns_omitted": omitted,
            "est_tokens": acc + digest_cost,
            "compressed": True,
        }
    )
    logger.warning(
        "会話履歴を圧縮しました: 全 %d ターン中、古い %d ターンをダイジェスト化（省略 %d ターン）、直近 %d ターンは生履歴",
        info["turns_total"],
        info["turns_compressed"],
        omitted,
        info["turns_raw"],
    )
    digest_text = (
        "【過去の会話（古い部分は圧縮済み）】\n"
        "このセッションの会話履歴のうち、古いターンは以下のダイジェストに圧縮されています。"
        "この後に続くターンは圧縮されていない実際の会話です。\n" + "\n".join(digest_lines)
    )
    if omitted:
        digest_text += f"\n（さらに古い {omitted} ターンは省略されました）"
    msgs = [{"role": "system", "content": digest_text}]
    for u, a in pairs[raw_start:]:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    return msgs, info


def _is_tool_call_parse_error(exc: BaseException) -> bool:
    """llama-server のツールコール引数 JSON パース失敗エラーかどうかを判定する。"""
    return _TOOL_CALL_PARSE_ERROR_MARKER in str(exc).lower()


def _parse_error_column(raw: str) -> int | None:
    """サーバー/ハーネスのパースエラー文から破損位置（column）を取り出す。"""
    m = re.search(r"column\s+(\d+)", raw)
    return int(m.group(1)) if m else None


def _looks_like_truncation(raw: str) -> bool:
    """生成がトークン上限で打ち切られた形跡（文字列が閉じていない）かどうか。

    実測（2026-12-05）: 破損したツールコール引数は JSON として整形された
    プレフィックスであり、エスケープ漏れではなく生成の途中終了だった。
    thinking 有効時は reasoning が max_tokens を食い、ツールコール本体が
    途中で切れる。打ち切りなら temperature や文面ではなく予算の増量と
    thinking 無効化が効く。
    """
    low = raw.lower()
    return "unterminated string" in low or "missing closing quote" in low


def _escalation_guidance(level: int) -> str:
    """失敗の累積回数に応じた、段階的に強まる分割書き込みの指示文。"""
    if level >= 3:
        return (
            "これまでの失敗が続いています。次は必ず守ってください: "
            "1 回の write_file / edit_file の引数は **2,000 字以内** に収め、"
            "残りは append=true で少しずつ追記すること。"
            "長い行・記号の連続・長い文字列リテラルは短く区切って書くこと。"
        )
    if level == 2:
        return (
            "同じ壊れ方が続いています。次は必ず守ってください: "
            "1 回の write_file / edit_file の引数は **4,000 字以内** に収め、"
            "残りは append=true で追記すること。"
        )
    return (
        "大きなファイルは1回で書こうとせず、write_file で先頭部分を作成し、"
        "残りを append=true で数回に分けて追記してください。"
    )


def _retry_temperature(base: float, attempt: int) -> float:
    """自動回復の再生成で使う temperature。

    temperature=0.0 のままだとモデルが同一の壊れた出力を決定論的に再現する
    （実測で確認）ため、試行ごとに段階的に上げて再現を崩す。
    設定値が既に高い場合はそちらを下回らない。
    """
    return max(base, 0.3 + 0.2 * attempt)


# --- 本文の同一フレーズ反復ループ検知と自動回復 -------------------------------
# 2026-12-06 の本番事象: web_fetch 後の回答ステップはエージェント用
# （temperature=0.0、反復抑制なし）に分類され、本文が同一フレーズの
# 無限反復になった。既存の自動回復はツールコール JSON 破損専用で、
# 通常文の反復は検知対象外だった。対策は2段構え: (1) エージェント用の
# 土台に repeat_penalty を敷く（resolve_sampling 側）、(2) 生成中の本文を
# 監視し、異常反復を検知したらそのステップを反復抑制を強めた
# サンプリングで再生成する（本ブロック）。
MAX_LOOP_RETRIES = 2
_LOOP_MIN_PERIOD = 10
_LOOP_MAX_PERIOD = 240
_LOOP_MIN_REPEATS = 4
_LOOP_MIN_TEXT = 160
_LOOP_CHECK_EVERY = 48
_LOOP_TAIL_WINDOW = 8192


class _RepetitionLoopDetected(Exception):
    """生成中の本文が同一フレーズの異常反復に陥ったことを示す。

    kept_text はループ開始位置＋1 周期分までを残した本文で、回復を
    諦める場合の確定テキストとして使う。
    """

    def __init__(self, kept_text: str, period: int) -> None:
        super().__init__(f"repetition loop detected (period={period})")
        self.kept_text = kept_text
        self.period = period


def _detect_repetition_loop(text: str) -> tuple[int, int] | None:
    """本文末尾が同一フレーズの異常反復に陥っていないか検知する。

    末尾の周期性を調べ、周期 10〜240 字のブロックが末尾に 4 回以上
    連続していればループとみなす。戻り値は (保持位置, 周期) で、
    保持位置は「ループ開始＋1 周期分」＝フレーズの最初の 1 回分は
    正当な本文として残せる位置。
    """
    n = len(text)
    if n < _LOOP_MIN_TEXT:
        return None
    offset = max(0, n - _LOOP_TAIL_WINDOW)
    tail = text[offset:]
    m = len(tail)
    max_period = min(_LOOP_MAX_PERIOD, m // _LOOP_MIN_REPEATS)
    for period in range(_LOOP_MIN_PERIOD, max_period + 1):
        block = tail[m - period :]
        count = 1
        i = m - period
        while i - period >= 0 and tail[i - period : i] == block:
            count += 1
            i -= period
        if count >= _LOOP_MIN_REPEATS:
            return (offset + i + period, period)
    return None


def _edit_file_defect_guidance(*, force_switch: bool = False) -> str:
    """edit_file の JSON 破損に特化した回復指示。"""
    text = (
        "【edit_file の破損対策】new_text/old_text に生の改行を含む複数行編集が壊れている可能性が高い。"
        "edit_fileでの複数行置換をやめ、(a) 1行だけの小さな edit_file に分けるか、"
        "(b) その部分を含むファイルを write_file_chunk で書き直すこと。同じ引数を再送するな。"
    )
    if force_switch:
        text += (
            "【方法の強制切替】同じ箇所の破損が繰り返されたため、次の応答では edit_file を一切使うな。"
            "write_file_chunk でのファイル書き直し、または write_file_chunk で小さなパッチ用 "
            "Python スクリプトを書いて run_shell で実行する方法（heredoc は使うな）に切り替えること。"
        )
    return text


def _build_parse_failure_feedback(
    exc: BaseException,
    *,
    attempt: int,
    level: int | None = None,
    same_failure_column: int | None = None,
    truncated: bool = False,
    oversized: bool | None = None,
    max_retries: int | None = None,
) -> str:
    """自動回復時に会話へ差し込むフィードバック文を組み立てる。

    level はターン内の破損累積回数から決まるエスカレーション段階
    （未指定なら attempt と同じ）。same_failure_column が渡された場合は、
    前回と同一箇所で破損したことを明示して内容の変更を促す。
    truncated の場合は生成が途中で打ち切られた形跡がある旨を添える。
    """
    raw = str(exc)
    if oversized is None:
        oversized = _is_oversized_parse_failure(raw)
    if max_retries is None:
        max_retries = (
            MAX_OVERSIZED_TOOL_CALL_PARSE_RETRIES if oversized else MAX_TOOL_CALL_PARSE_RETRIES
        )
    tool_name: str | None = None
    m = re.search(r'"name"\s*:\s*"([A-Za-z_][A-Za-z0-9_]*)"', raw)
    if m:
        tool_name = m.group(1)
    else:
        tool_name = next((n for n in _KNOWN_TOOL_NAMES if n in raw), None)
    approx_chars = _parse_error_column(raw)
    if level is None:
        level = attempt

    detail = "直前のツールコールは長すぎて JSON が壊れ、サーバーに受理されませんでした"
    extras: list[str] = []
    if tool_name:
        extras.append(f"失敗したツール: {tool_name}")
    if approx_chars:
        extras.append(f"生成は約 {approx_chars} 字付近で破損")
    if truncated:
        extras.append("文字列が閉じておらず、生成が途中で打ち切られた形跡があります")
    if extras:
        detail += "（" + "、".join(extras) + "）"
    same_note = ""
    if same_failure_column is not None:
        same_note = (
            f"【重要】前回と同一箇所（約 {same_failure_column} 字付近）で再び破損しました。"
            "同じ内容をそのまま再送しても同じ結果になります。"
            "破損箇所を含む部分は、さらに小さく分割するか、書き方自体を変えてください。"
        )
    error_note = f"実際のエラー: {' '.join(raw.split())[:240]}"
    defect_note = ""
    if tool_name == "edit_file":
        defect_note = _edit_file_defect_guidance(
            force_switch=(attempt >= 2 and same_failure_column is not None)
        )
    if oversized:
        return (
            f"【システム通知: ツールコールの自動回復 {attempt}/{max_retries} 回目】"
            f"{detail}。{same_note}"
            f"{error_note}。{defect_note}"
            f"{_oversized_split_guidance()}その方法で作業を続行してください。"
        )
    return (
        f"【システム通知: ツールコールの自動回復 {attempt}/{max_retries} 回目】"
        f"{detail}。{same_note}"
        f"{error_note}。{defect_note}"
        f"{_escalation_guidance(level)}その方法で作業を続行してください。"
    )


def _parse_error_tool_result(
    tool_name: str, parse_err: str, raw_args: str, *, level: int = 1
) -> ToolResult:
    """ハーネス側でツール引数 JSON のパースに失敗したときの結果（モデルへの誘導付き）。

    level はターン内の破損累積回数に応じたエスカレーション段階で、
    サーバー側 500 の回復フィードバックと同じ物差しで誘導を強める。
    """
    guidance = ""
    if len(raw_args) > OVERSIZED_PARSE_COLUMN:
        guidance = "\n（注意: " + _oversized_split_guidance() + "）"
    elif tool_name in ("write_file", "write_file_chunk", "edit_file") or len(raw_args) > 4000:
        trunc_note = ""
        if _looks_like_truncation(parse_err):
            trunc_note = "生成が途中で打ち切られた形跡があります。"
        guidance = (
            "\n（注意: ツールコールが長すぎると JSON が壊れます。"
            + trunc_note
            + _escalation_guidance(level)
            + "）"
        )
    if tool_name == "edit_file":
        guidance += "\n（注意: " + _edit_file_defect_guidance(force_switch=(level >= 2)) + "）"
    return ToolResult(
        name=tool_name or "unknown",
        ok=False,
        summary=parse_err,
        model_output=f"ERROR: {parse_err}{guidance}",
    )



# --- プラン自動同期 -------------------------------------------------------------
# 2026-12-06 の本番事象: 実行プラン (update_plan) はモデルが自発的に
# update_plan を呼ばない限り更新されず、Qwen4 は初回の作成以降ほぼ呼ばない
# ため、UI のプランが 0/4・最初の項目が in_progress のまま固まった
# （実際は build.py 作成・Blender 実行・render 確認まで進んでいた）。
# モデルの自発性に依存せず、ハーネス側で同期を強制する仕組みが本ブロック。
# 方針は既存の回復／検収のフィードバック注入と同じ形:
# (1) 陳腐化ナッジ: プランが未完了のまま update_plan 成功から
#     PLAN_SYNC_STALE_STEPS ステップ分のツール実行が過ぎたら、次の
#     ステップ境界で短いフィードバックを 1 回だけ差し込む（ターン内
#     最大 PLAN_SYNC_MAX_NUDGES 回。update_plan 成功でカウンタはリセット）。
# (2) 終了前の強制同期: 未完了項目が残るプランがあるのにモデルが最終
#     回答でターンを終えようとしたら、最初の 1 回だけ差し戻し、
#     update_plan で現実に合わせる追加ステップを必須にする。2 回目は
#     無条件に受け入れる（ターンをループに閉じ込めない）。
# 検収フェーズでは同期しない: 検収は成果物照合専用の枠であり、プラン
# 更新を差し込むと検収指示と競合するため（本ブロックの対象は本体
# フェーズのみ。カウンタの加算も本体フェーズのツール実行だけを数える）。

PLAN_SYNC_STALE_STEPS = 5
PLAN_SYNC_MAX_NUDGES = 3
_PLAN_TERMINAL_STATUSES = ("done", "failed")


class PlanSyncTracker:
    """ターン内のプラン状態と「最後の update_plan 成功からの距離」を追う。

    agent ループから使う小さな状態機械。テスト容易性のためループ本体から
    切り出してある。
    """

    def __init__(self) -> None:
        self.steps: list[dict[str, str]] | None = None
        self.steps_since_update = 0
        self.nudges_used = 0
        self.forced_sync_used = False

    def record_plan(self, steps: list[dict[str, str]]) -> None:
        """update_plan 成功時に呼ぶ。プランを差し替え、カウンタをリセットする。"""
        self.steps = [dict(s) for s in steps]
        self.steps_since_update = 0

    def record_tool_execution(self) -> None:
        """update_plan 以外のツール実行 1 件分を数える。"""
        self.steps_since_update += 1

    @property
    def has_plan(self) -> bool:
        return bool(self.steps)

    def open_items(self) -> list[dict[str, str]]:
        if not self.steps:
            return []
        return [s for s in self.steps if s.get("status") not in _PLAN_TERMINAL_STATUSES]

    @property
    def has_open_plan(self) -> bool:
        return self.has_plan and bool(self.open_items())

    def should_nudge(self) -> bool:
        return (
            self.has_open_plan
            and self.steps_since_update >= PLAN_SYNC_STALE_STEPS
            and self.nudges_used < PLAN_SYNC_MAX_NUDGES
        )

    def note_nudge(self) -> None:
        self.nudges_used += 1
        self.steps_since_update = 0

    def needs_forced_sync(self) -> bool:
        return self.has_open_plan and not self.forced_sync_used

    def mark_forced_sync_used(self) -> None:
        self.forced_sync_used = True


def _plan_open_items_text(tracker: PlanSyncTracker) -> str:
    items = tracker.open_items()
    if not items:
        return ""
    return " / ".join(
        f"{s.get('title', '?')}（{s.get('status', 'pending')}）" for s in items
    )


def _build_plan_nudge_feedback(tracker: PlanSyncTracker) -> str:
    """陳腐化ナッジ: 次の行動の前に update_plan で現実へ合わせるよう促す。"""
    return (
        "【システム通知: プラン同期】実行プランが古いままです。"
        f"未完了の項目: {_plan_open_items_text(tracker)}。"
        "すでに終わった作業がプランへ反映されていません。"
        "次の作業に進む前に、まず update_plan を呼んで各項目の status を"
        "実際の進捗（完了=done / 失敗=failed / 進行中=in_progress）に"
        "合わせてから続けてください。"
    )


def _build_plan_forced_sync_feedback(tracker: PlanSyncTracker) -> str:
    """終了前の強制同期: 最終報告の前にプランを現実へ合わせることを必須にする。"""
    return (
        "【システム通知: プラン同期（必須）】まだ未完了のプラン項目が残っています: "
        f"{_plan_open_items_text(tracker)}。"
        "最終報告の前に、update_plan を呼んで各項目を実際の結果に合わせて"
        "ください（終わったもの=done、できなかったもの=failed）。"
        "本当に終わっていない項目だけ in_progress / pending のまま残して構いません。"
        "プランを同期したら、改めて最終報告をしてください。"
    )


# --- 検収ループ ---------------------------------------------------------------
# 成果物が生まれたターンでは、最終報告の前に「元の依頼と成果物の突き合わせ」を
# 強制する。モデルは検収指示を受け、成果物を種類別に検証する
# （画像→view_image / コード→実行・構文チェック / 文章・その他→read_file で再読）。
# 不一致を直したら再検収する。周回上限は config.verify_max_rounds（0 = 無制限）で、
# 上限後も修正が続く場合は未検収の可能性を最終報告へ正直に注記する。
# 既存の view_image ルール（生成画像は見てから報告）は、この検収の中で適用される。
# 画像の成果物については実物確認を機械的にも強制する: その検収周回の中で
# view_image が成功し、最終報告に画像ごとの構造化判定（【画像検収】名: OK/NG）が
# 揃わない限り合格にしない。空・単色などの NG 判定は、「未達」の明記がない限り
# 報告で済ませず修正へ差し戻す（空の Blender スクリプトが「完走」扱いに
# なった失敗ケースへの対策）。
# 依頼に参照画像が添付されていた場合は、再現度でも機械的に強制する: 添付画像を
# ワークスペース内の .harness_refs/ へ実体化し、検収では参照画像も view_image で
# 見たうえで「要素の有無」ではなく「参照との見比べによる再現度（構図・質感・
# 要素の作り込み）」で判定させる。球体・箱などの代用表現で参照の質感に届いて
# いないものを要素チェックだけで OK とした失敗ケースへの対策（参照写真の楓並木を
# 球体樹冠のローポリで「再現した」と報告した事例）。
# さらに、判定の前に「画像に実際に見えているものだけの棚卸し」
# （【画像棚卸し】見えているもの／見えていないもの）を書かせ、機械チェックでも
# 担保する: 棚卸しが無い画像は合格にせず、棚卸しで「見えていないもの」に
# 要素を挙げた画像を OK と判定したら矛盾として差し戻す。要求文（仕様）から
# 要素を補完し、画像に無い石垣・山並みを「含まれている」と幻覚で報告して
# OK を出した実例への対策。
# ステップ上限で本体が終了したターンも、成果物があれば検収へ移行する
# （上限で切れたターンが未検収のまま終わる穴への対策。Q5 実走で、成果物が
# 成立していたのに検収が skipped になった事例）。検収側のステップ消費は
# 本体の max_steps とは別の枠（config.verify_max_steps）で数える。

# 検収フェーズ専用のステップ予算は config.verify_max_steps（本体ターンの
# max_steps とは別枠で数え、検収が始まった時点からそのステップ数だけ
# 生成・ツール実行を許可する。0 = 無制限）。周回上限（verify_max_rounds）に
# 加えて、検収側の暴走を防ぐための天井。

ARTIFACT_MUTATION_TOOLS = ("write_file", "write_file_chunk", "edit_file")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
CODE_SUFFIXES = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".htm", ".css", ".scss",
    ".json", ".sh", ".bash", ".c", ".h", ".cpp", ".hpp", ".rs", ".go",
    ".java", ".rb", ".php", ".pl", ".lua", ".sql", ".yaml", ".yml", ".toml",
}

_SNAPSHOT_MAX_ENTRIES = 600
_SNAPSHOT_MAX_DEPTH = 4


def classify_artifact_kind(path: str) -> str:
    """成果物パスから検証種別（image / code / text）を判定する。"""
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in CODE_SUFFIXES:
        return "code"
    return "text"


def snapshot_workspace(workspace_dir: str) -> dict[str, tuple[int, int]]:
    """ワークスペース内ファイルの (mtime_ns, size) スナップショットを取る。

    run_shell 等で生成された成果物をターン前後の差分で検出するために使う。
    走査には上限を設け、隠し要素や依存ツリー等の巨大ディレクトリは対象外にする。
    """
    root = Path(workspace_dir).expanduser().resolve()
    result: dict[str, tuple[int, int]] = {}
    if not root.exists() or not root.is_dir():
        return result

    def _walk(cur: Path, depth: int) -> None:
        if len(result) >= _SNAPSHOT_MAX_ENTRIES or depth > _SNAPSHOT_MAX_DEPTH:
            return
        try:
            children = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for child in children:
            if len(result) >= _SNAPSHOT_MAX_ENTRIES:
                return
            if child.name.startswith("."):
                continue
            if child.is_dir():
                if child.name in IGNORED_TREE_DIRS:
                    continue
                _walk(child, depth + 1)
            elif child.is_file():
                try:
                    st = child.stat()
                    rel = str(child.relative_to(root))
                except (OSError, ValueError):
                    continue
                result[rel] = (st.st_mtime_ns, st.st_size)

    _walk(root, 1)
    return result


def diff_workspace_snapshots(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> list[str]:
    """ターン中に新規作成・変更されたファイルの相対パス一覧を返す。"""
    return sorted(rel for rel, sig in after.items() if before.get(rel) != sig)


def collect_artifacts(
    tool_results: list[ToolResult],
    snapshot_changed: list[str] | None = None,
) -> list[dict[str, str]]:
    """検収対象の成果物一覧（パスと種別）を集める。

    write_file / edit_file の成功結果を正とし、スナップショット差分で見つかった
    変更ファイル（run_shell による生成物など）を補う。
    """
    seen: dict[str, str] = {}
    for tr in tool_results:
        if tr.ok and tr.name in ARTIFACT_MUTATION_TOOLS and tr.path:
            seen[tr.path] = classify_artifact_kind(tr.path)
    for rel in snapshot_changed or []:
        if rel not in seen:
            seen[rel] = classify_artifact_kind(rel)
    return [{"path": p, "kind": k} for p, k in sorted(seen.items())]


_REFERENCE_DIR_NAME = ".harness_refs"
_REFERENCE_MIME_SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def materialize_reference_images(
    images: list[str] | None, workspace_dir: str
) -> list[str]:
    """依頼に添付された画像（data URI）をワークスペース内へ実体化する。

    検収で参照画像も view_image に渡せるよう、ファイルとして置く。置き場所は
    .harness_refs/（ドット始まり）で、スナップショット差分・ワークスペース
    ツリー走査の対象外になるため成果物と誤認されない。実体化に失敗した
    添付はスキップし、ターン自体は止めない。返り値はワークスペース相対パス。
    """
    if not images:
        return []
    root = Path(workspace_dir).expanduser().resolve()
    ref_dir = root / _REFERENCE_DIR_NAME
    written: list[str] = []
    for idx, item in enumerate(images, start=1):
        try:
            if not isinstance(item, str) or not item.startswith("data:"):
                continue
            header, _, payload = item.partition(",")
            if not payload:
                continue
            mime = header[5:].split(";")[0].strip().lower()
            suffix = _REFERENCE_MIME_SUFFIXES.get(mime, ".png")
            raw = base64.b64decode(payload)
            if not raw:
                continue
            ref_dir.mkdir(parents=True, exist_ok=True)
            name = f"reference_{idx}{suffix}"
            (ref_dir / name).write_bytes(raw)
            written.append(f"{_REFERENCE_DIR_NAME}/{name}")
        except Exception:
            continue
    return written


_VERIFICATION_KIND_GUIDANCE = {
    "image": "view_image で実際に画像を見て、依頼どおりの内容になっているか確認する（最終報告に画像ごとの判定を【画像検収】ファイル名: OK/NG の形式で書くこと。実物を見ていない・判定が無い画像があると検収は完了しない）",
    "code": "実行・構文チェック（例: python -m py_compile）・可能ならテストで動作を確認する",
    "text": "read_file で読み直し、依頼の要件（個数・名前・条件など）と食い違いがないか照合する",
}


def build_verification_instruction(
    *,
    user_text: str,
    artifacts: list[dict[str, str]],
    round_no: int,
    max_rounds: int,
    is_recheck: bool,
    reference_images: list[str] | None = None,
) -> str:
    """検収ステップでモデルへ差し込む指示文を組み立てる。"""
    if max_rounds and max_rounds > 0:
        round_label = f"検収 {round_no}/{max_rounds} 周目"
    else:
        round_label = f"検収 {round_no} 周目（周回上限なし）"
    lines = [
        f"【システム通知: {round_label}】最終報告の前に、成果物の検収を行ってください。",
    ]
    if is_recheck:
        lines.append(
            "前回の検収で修正が行われました。修正後の成果物を、改めて元の依頼と突き合わせて再検収してください。"
        )
    lines.append("")
    lines.append("■ 元の依頼")
    lines.append(user_text.strip() or "（依頼文なし）")
    lines.append("")
    lines.append("■ 検収対象の成果物と確認方法")
    for art in artifacts:
        guidance = _VERIFICATION_KIND_GUIDANCE.get(art["kind"], _VERIFICATION_KIND_GUIDANCE["text"])
        lines.append(f"- {art['path']}（{art['kind']}）: {guidance}")
    lines.append("上記以外にも、この作業で run_shell 等により生成・変更された成果物があれば同様に確認してください。")
    image_paths = [art["path"] for art in artifacts if art["kind"] == "image"]
    if image_paths:
        lines.append("")
        lines.append("■ 画像の実物確認（必須）")
        lines.append("対象画像: " + "、".join(image_paths))
        lines.append("各画像を view_image で実際に見て、判定の前に、画像ごとに「実際に見えているものだけの棚卸し」を次の形式で書いてください:")
        lines.append("【画像棚卸し】ファイル名:")
        lines.append("見えているもの: （画像に実際に見えている要素だけを書く。依頼文や参照画像からの推測で補わない）")
        lines.append("見えていないもの: （依頼・参照画像にあるのに、この画像には見えていない要素。無ければ「なし」）")
        lines.append("棚卸しは判定の根拠です。棚卸しの「見えているもの」に無い要素を、報告で「含まれている」「再現している」と書いてはいけません。依頼文に書かれている要素でも、画像に見えていなければ「見えていないもの」に入れてください。")
        lines.append("「見えていないもの」に依頼・参照の要素が入った画像は OK にできません（NG として直すか、最終報告に「未達」を明記してください）。")
        lines.append("棚卸しの後に、最終報告に画像ごとに次の形式で1行ずつ判定を書いてください:")
        lines.append("【画像検収】ファイル名: OK（依頼どおり描けている）")
        lines.append("【画像検収】ファイル名: NG（理由。例: 単色の空画像だった）")
        lines.append("単色・空・エラー画像・依頼と違う内容は NG です。NG の画像は報告で済ませず、原因を直して再生成し、直した画像を改めて view_image で確認してください。どうしても直せない場合のみ、最終報告にその画像の「未達」を明記してください。")
    if image_paths and reference_images:
        lines.append("")
        lines.append("■ 参照画像との照合（必須・再現度で判定）")
        lines.append("参照画像: " + "、".join(reference_images))
        lines.append("この依頼には参照画像が添付されています。各参照画像も view_image で実際に見て、成果物の画像と見比べてください。参照画像を見ていない検収は完了しません。")
        lines.append("判定基準は「要素の名前が揃っているか」ではなく「参照の再現度」です。構図・質感・要素の作り込み（密度・形状・素材感・奥行き）を照合してください。")
        lines.append("球体・箱・平坦な色面などの代用表現でごまかし、参照の質感や作り込みに届いていない場合は NG です。要素が「ある」ことだけを理由に OK にしないでください（例: 写真の楓の樹冠をファセット球で代用したものは、木が描けていても再現にはなっていません）。")
        lines.append("参照画像にある要素が、成果画像の棚卸しの「見えているもの」に無ければ、その要素は「なし＝不足」として扱い、NG 側に倒してください。")
        lines.append("NG の場合は、判定行の理由に「どの要素が・参照と比べてどう不足しているか・どう作り込むべきか」の具体的な修正指示を書き、可能な範囲で自分で直して再生成し、直した画像を参照と改めて見比べてください。どうしても届かない場合のみ、最終報告に「未達」を明記してください。")
        lines.append("OK と判定する場合は、判定行に参照と見比べて何が再現できているか（構図・質感・作り込み）を具体的に書いてください。")
    if any(art["kind"] == "code" for art in artifacts):
        lines.append("画像を生成するスクリプト（Blender のレンダリング等）が成果物にある場合は、スクリプトを読み直すだけでなく、実際に実行して生成された画像も view_image で確認してください（生成された画像も上記の実物確認の対象です）。")
    lines.append("")
    lines.append("■ 進め方")
    lines.append("1. 成果物を上記の方法で実際に確認する（推測で済ませない）。")
    lines.append("2. 依頼と食い違う点があれば、報告の前に自分で直し、直した箇所を再確認する。")
    lines.append("3. 直しきれない点・確認できなかった点は、最終報告に「未達」として正直に書く（できたことにしない）。")
    lines.append("4. 最終報告には検収結果（何を確認したか／何を直したか／未達があるか）を必ず含める。")
    return "\n".join(lines)


_IMAGE_JUDGMENT_RE = re.compile(r"【画像検収】\s*(.+?)\s*[:：]\s*(OK|NG)", re.IGNORECASE)


def _canonical_workspace_path(path: str, workspace_dir: str) -> str:
    """成果物パスとツール結果のパスを比較可能な形へ寄せる。

    ツール結果の path はワークスペース内なら相対パス、スナップショット差分も
    相対パスで返る。絶対パスで来た場合はワークスペース相対へ変換して揃える。
    """
    p = Path(path)
    if p.is_absolute():
        ws = Path(workspace_dir).expanduser().resolve()
        try:
            return str(p.resolve().relative_to(ws))
        except ValueError:
            return str(p)
    return str(p)


def parse_image_judgments(reply_text: str) -> dict[str, str]:
    """最終報告から【画像検収】名: OK/NG の構造化判定を取り出す。"""
    judgments: dict[str, str] = {}
    for m in _IMAGE_JUDGMENT_RE.finditer(reply_text or ""):
        judgments[m.group(1).strip()] = m.group(2).upper()
    return judgments


def _judgment_for_image(judgments: dict[str, str], path: str) -> str | None:
    base = Path(path).name
    for name, verdict in judgments.items():
        if name == path or name == base or Path(name).name == base:
            return verdict
    return None


_IMAGE_INVENTORY_RE = re.compile(
    r"【画像棚卸し】\s*(.+?)\s*[:：]\s*\n(.*?)(?=\n【|\Z)", re.DOTALL
)
_INVENTORY_MISSING_RE = re.compile(r"見えていないもの\s*[:：]\s*(.+)")
_NO_MISSING_TOKENS = {"なし", "無し", "ない", "ありません", "特になし", "無し（なし）"}


def parse_image_inventories(reply_text: str) -> dict[str, str]:
    """最終報告の【画像棚卸し】ブロックから、画像ごとの「見えていないもの」欄を取り出す。

    棚卸しは「画像に実際に見えているものだけ」を書かせるための仕掛けで、
    要求文（仕様）から要素を補完して「含まれている」と幻覚で報告する
    失敗（石垣・山並みが無い画像に「含まれている」と書いて OK を出した
    実例）への対策。ブロック自体が無い画像は未棚卸しとして扱う。
    """
    inventories: dict[str, str] = {}
    for m in _IMAGE_INVENTORY_RE.finditer(reply_text or ""):
        name = m.group(1).strip()
        mm = _INVENTORY_MISSING_RE.search(m.group(2))
        inventories[name] = mm.group(1).strip() if mm else ""
    return inventories


def _inventory_for_image(inventories: dict[str, str], path: str) -> str | None:
    base = Path(path).name
    for name, missing in inventories.items():
        if name == path or name == base or Path(name).name == base:
            return missing
    return None


def _inventory_missing_declared(missing_text: str) -> bool:
    """棚卸しの「見えていないもの」欄に、実際に欠けている要素が書かれているか。"""
    t = (missing_text or "").strip().rstrip("。").strip()
    if not t:
        return False
    if t in _NO_MISSING_TOKENS:
        return False
    if t.startswith(("なし", "無し", "ありません", "特になし")):
        return False
    return True


def check_image_verification(
    *,
    artifacts: list[dict[str, str]],
    viewed_images: set[str],
    reply_text: str,
    workspace_dir: str,
    reference_images: list[str] | None = None,
) -> dict[str, list[str]]:
    """画像成果物の実物確認状況を機械判定する。

    required: 検収対象の画像 / unviewed: この検収周回で view_image が
    成功していない / unjudged: 最終報告に構造化判定が無い /
    failed: NG（単色・空など）と判定された /
    unviewed_refs: 参照画像があるのに、この検収周回で view_image が
    成功していない参照画像（参照照合が前提の検収では合格にしない） /
    uninventoried: 最終報告に【画像棚卸し】ブロックが無い /
    inventory_contradictions: 棚卸しで「見えていないもの」に要素を挙げて
    いるのに OK と判定された（要求文からの補完＝幻覚合格の形）。
    """
    required = [a["path"] for a in artifacts if a["kind"] == "image"]
    judgments = parse_image_judgments(reply_text)
    inventories = parse_image_inventories(reply_text)
    unviewed: list[str] = []
    unjudged: list[str] = []
    failed: list[str] = []
    uninventoried: list[str] = []
    inventory_contradictions: list[str] = []
    for path in required:
        if _canonical_workspace_path(path, workspace_dir) not in viewed_images:
            unviewed.append(path)
        verdict = _judgment_for_image(judgments, path)
        if verdict is None:
            unjudged.append(path)
        elif verdict == "NG":
            failed.append(path)
        missing_field = _inventory_for_image(inventories, path)
        if missing_field is None:
            uninventoried.append(path)
        elif verdict == "OK" and _inventory_missing_declared(missing_field):
            inventory_contradictions.append(path)
    unviewed_refs: list[str] = []
    if required and reference_images:
        for ref in reference_images:
            if _canonical_workspace_path(ref, workspace_dir) not in viewed_images:
                unviewed_refs.append(ref)
    return {
        "required": required,
        "unviewed": unviewed,
        "unjudged": unjudged,
        "failed": failed,
        "unviewed_refs": unviewed_refs,
        "uninventoried": uninventoried,
        "inventory_contradictions": inventory_contradictions,
    }


def build_image_check_notice(check: dict[str, list[str]]) -> str:
    """画像の実物確認が揃っていないときの差し戻し通知文を組み立てる。"""
    lines = [
        "【システム通知: 画像の実物確認が未完了です】検収を完了できません。",
        "以下を解消してから、最終報告をしてください。",
    ]
    if check["unviewed"]:
        lines.append("")
        lines.append("■ まだ view_image で見ていない画像")
        lines.extend(f"- {p}" for p in check["unviewed"])
    if check["unjudged"]:
        lines.append("")
        lines.append("■ 最終報告に判定が書かれていない画像")
        lines.extend(f"- {p}" for p in check["unjudged"])
        lines.append("判定は画像ごとに1行ずつ、次の形式で書いてください:")
        lines.append("【画像検収】ファイル名: OK（依頼どおり描けている）")
        lines.append("【画像検収】ファイル名: NG（理由）")
    if check.get("unviewed_refs"):
        lines.append("")
        lines.append("■ まだ view_image で見ていない参照画像")
        lines.extend(f"- {p}" for p in check["unviewed_refs"])
        lines.append(
            "参照画像を実際に見て、成果物の画像と見比べてから判定してください。"
            "判定は要素の有無ではなく再現度（構図・質感・要素の作り込み）で行い、"
            "代用表現で参照の質感に届いていなければ NG としてください。"
        )
    if check.get("uninventoried"):
        lines.append("")
        lines.append("■ 棚卸しが書かれていない画像")
        lines.extend(f"- {p}" for p in check["uninventoried"])
        lines.append("判定の前に、画像ごとに次の形式で「実際に見えているものだけの棚卸し」を書いてください:")
        lines.append("【画像棚卸し】ファイル名:")
        lines.append("見えているもの: （画像に実際に見えている要素だけ。推測で補わない）")
        lines.append("見えていないもの: （依頼・参照画像にあるのに画像に見えていない要素。無ければ「なし」）")
    if check.get("inventory_contradictions"):
        lines.append("")
        lines.append("■ 棚卸しと判定が矛盾している画像")
        lines.extend(f"- {p}" for p in check["inventory_contradictions"])
        lines.append(
            "棚卸しの「見えていないもの」に挙げた要素がある画像は OK にできません。"
            "棚卸しに無い要素を「含まれている」「再現している」と報告しないでください。"
            "NG として原因を直して再生成するか、どうしても直せない場合は最終報告に"
            "その画像の「未達」を明記してください。"
        )
    if check["failed"]:
        lines.append("")
        lines.append("■ NG（不合格）と判定された画像")
        lines.extend(f"- {p}" for p in check["failed"])
        lines.append(
            "NG の画像は報告で済ませず、原因を直して再生成し、直した画像を view_image で"
            "再確認してください。どうしても直せない場合は、最終報告にその画像の「未達」を"
            "明記してください（未達が明記されていれば検収は完了として扱います）。"
        )
    return "\n".join(lines)


class AgentRunner:
    def __init__(self, client: LlamaServerClient, config: HarnessConfig) -> None:
        self.client = client
        self.config = config

    async def _run_tool_batch(
        self,
        *,
        step: int,
        tool_calls: list[dict[str, Any]],
        cancel_event: asyncio.Event | None,
        turn_id: str = "",
        failure_counter: list[int] | None = None,
    ) -> list[tuple[str, str, ToolResult]]:
        """
        Execute tool calls in parallel when enabled, with per-path locks for
        file mutations and a shared lock for shell commands to prevent races.

        failure_counter はターン内のツールコール JSON 破損の累積カウンタ
        （[int] の共有セル）。ハーネス側パース失敗もサーバー側 500 と同じ
        物差しで数え、誘導文のエスカレーション段階を決める。
        """
        prepared: list[tuple[str, str, dict[str, Any], str | None, str]] = []
        for idx, tc in enumerate(tool_calls):
            call_id = str(tc.get("id") or f"call_{step}_{idx}")
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "")
            raw_args = str(fn.get("arguments") or "")
            parsed_args, parse_err = _parse_tool_arguments(raw_args, tool_name=tool_name)
            prepared.append((call_id, tool_name, parsed_args, parse_err, raw_args))

        def _make_parse_error_result(
            tool_name: str, parse_err: str, raw_args: str
        ) -> ToolResult:
            level = 1
            if failure_counter is not None:
                failure_counter[0] += 1
                level = min(failure_counter[0], 3)
            logger.warning(
                "tool-call parse failure (harness-side): turn=%s step=%s tool=%s "
                "level=%s total=%s err=%s",
                turn_id,
                step,
                tool_name,
                level,
                failure_counter[0] if failure_counter is not None else "?",
                parse_err[:200],
            )
            return _parse_error_tool_result(
                tool_name, parse_err, raw_args, level=level
            )

        if not self.config.parallel_tool_calls or len(prepared) <= 1:
            results: list[tuple[str, str, ToolResult]] = []
            for call_id, tool_name, parsed_args, parse_err, raw_args in prepared:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if parse_err is not None:
                    tr = _make_parse_error_result(tool_name, parse_err, raw_args)
                else:
                    tr = await execute_tool(
                        name=tool_name,
                        args=parsed_args,
                        workspace_dir=self.config.workspace_dir,
                        restrict_workspace=self.config.restrict_workspace,
                        view_image_extra_read_dirs=self.config.view_image_extra_read_dirs,
                        cancel_event=cancel_event,
                    )
                results.append((call_id, tool_name, tr))
            return results

        path_locks: dict[str, asyncio.Lock] = {}
        shell_lock = asyncio.Lock()

        async def _exec_one(
            call_id: str,
            tool_name: str,
            parsed_args: dict[str, Any],
            parse_err: str | None,
            raw_args: str,
        ) -> tuple[str, str, ToolResult]:
            if parse_err is not None:
                return (
                    call_id,
                    tool_name,
                    _make_parse_error_result(tool_name, parse_err, raw_args),
                )
            if tool_name == "run_shell":
                async with shell_lock:
                    tr = await execute_tool(
                        name=tool_name,
                        args=parsed_args,
                        workspace_dir=self.config.workspace_dir,
                        restrict_workspace=self.config.restrict_workspace,
                        view_image_extra_read_dirs=self.config.view_image_extra_read_dirs,
                        cancel_event=cancel_event,
                    )
                    return call_id, tool_name, tr
            if tool_name in ("write_file", "write_file_chunk", "edit_file") and parsed_args.get("path"):
                key = str(Path(self.config.workspace_dir, str(parsed_args["path"])).resolve())
                lock = path_locks.setdefault(key, asyncio.Lock())
                async with lock:
                    tr = await execute_tool(
                        name=tool_name,
                        args=parsed_args,
                        workspace_dir=self.config.workspace_dir,
                        restrict_workspace=self.config.restrict_workspace,
                        view_image_extra_read_dirs=self.config.view_image_extra_read_dirs,
                        cancel_event=cancel_event,
                    )
                    return call_id, tool_name, tr

            # Read-only tools (read_file) and update_plan run concurrently
            tr = await execute_tool(
                name=tool_name,
                args=parsed_args,
                workspace_dir=self.config.workspace_dir,
                restrict_workspace=self.config.restrict_workspace,
                view_image_extra_read_dirs=self.config.view_image_extra_read_dirs,
                cancel_event=cancel_event,
            )
            return call_id, tool_name, tr

        return list(await asyncio.gather(*(_exec_one(*item) for item in prepared)))

    async def run_turn(
        self,
        *,
        user_text: str,
        images: list[str] | None = None,
        recent_history: list[dict[str, str]] | None = None,
        conversation_history: list[dict[str, str]] | None = None,
        cancel_event: asyncio.Event | None = None,
        handover_summary: str | None = None,
        memt_read: bool | None = None,
        gate_reason: str = "disabled",
        gate_flipped: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        turn_id = uuid.uuid4().hex[:10]
        t_start = time.perf_counter()
        images = images or []
        recent_history = recent_history or []

        status = await self.client.get_status()
        if not status.connected:
            yield {
                "type": "error",
                "message": status.error or "llama-server に接続できません。",
            }
            return

        if images and not status.vision_enabled:
            yield {
                "type": "error",
                "message": (
                    "画像が添付されていますが、接続先の llama-server は画像入力が無効です。"
                    "サーバーを --mmproj <mmproj.gguf> 付きで起動してください。"
                ),
            }
            return

        # 話題ゲート: MemT の無いサーバーには memt_read フィールド自体を送らない
        effective_memt_read = memt_read if (memt_read is not None and status.memt_enabled) else None

        # 依頼に添付された参照画像は、検収で view_image に渡せるよう
        # ワークスペース内（.harness_refs/）へ実体化しておく。
        reference_image_paths = materialize_reference_images(
            images, self.config.workspace_dir
        )

        ledger = status.ledger if isinstance(status.ledger, dict) else {}
        if ledger:
            yield {"type": "ledger_update", "ledger": ledger}

        base_enable_thinking = resolve_enable_thinking(self.config)
        chat_sampling = resolve_sampling(self.config, agent_mode=False)
        agent_sampling = resolve_sampling(self.config, agent_mode=True)
        active_profile = self.config.get_active_profile()
        prompt_override = active_profile.system_prompt if active_profile is not None else None

        system_prompt = build_system_prompt(
            workspace_dir=self.config.workspace_dir,
            ledger=ledger,
            include_ledger=self.config.include_ledger_in_system,
            include_workspace_tree=self.config.include_workspace_tree,
            planning_mode=self.config.planning_mode,
            parallel_tool_calls=self.config.parallel_tool_calls,
            handover_summary=handover_summary,
            base_override=prompt_override,
        )

        if images:
            user_content: Any = [
                {"type": "text", "text": user_text.strip() or "添付した画像の内容を確認して対応してください。"}
            ]
            for data_uri in images:
                user_content.append({"type": "image_url", "image_url": {"url": data_uri}})
        else:
            user_content = user_text

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]
        # 同一セッション内の文脈は生履歴で保持する（要約で代用しない）。
        # recent_history（ターン要約）は互換のため受け取るが、文脈構築には
        # 使わない（要約は MemT commit と話題ゲート専用）。
        history_messages, history_info = build_history_messages(conversation_history)
        messages.extend(history_messages)
        messages.append({"role": "user", "content": user_content})

        active_tools = get_openai_tools(planning_mode=self.config.planning_mode)
        tool_results: list[ToolResult] = []
        final_reply = ""
        aborted = False
        steps_run = 0
        total_predicted_n = 0
        total_predicted_ms = 0.0
        total_prompt_n = 0
        total_prompt_ms = 0.0
        last_tps: float | None = None
        parse_retries = 0  # ツールコール JSON 破損の連続リトライ回数（成功でリセット）
        # ターン内のツールコール JSON 破損の累積（ハーネス側＋サーバー側の合算）。
        # エスカレーション段階と最終報告の集計に使う（[int] は _run_tool_batch と共有するセル）。
        parse_failure_counter: list[int] = [0]
        server_parse_failures_total = 0  # サーバー側 500（パース失敗）のターン累積
        last_server_failure_column: int | None = None  # 同一箇所の再破損の検出用
        retry_temperature: float | None = None  # 回復再生成時だけ temperature を上げる
        loop_retries = 0  # 反復ループ検知の連続リトライ回数（成功でリセット）
        loop_retry_temperature: float | None = None  # ループ回復時だけの温度上書き
        loop_repeat_penalty: float | None = None  # ループ回復時だけの反復抑制上書き
        # 生成予算ブーストの持ち越し。ツールコールが「打ち切り」で壊れた形跡が
        # ある場合、次の生成では thinking を切り、max_tokens を倍増して再発を防ぐ
        # （実測: reasoning が予算を食いツールコール本体が途中で切れていた）。
        pending_boost = 0
        boosted_generations = 0  # 予算ブーストを適用した生成の回数（報告用）
        # 検収ループの状態（成果物があるターンだけ最終報告の前に発動する）
        workspace_snapshot_before = snapshot_workspace(self.config.workspace_dir)
        verify_triggered = False
        verify_rounds_used = 0
        verify_mutations_in_round = 0
        verify_any_fixes = False
        verify_commit_boundary: int | None = None
        verify_status = "skipped"  # skipped / passed / fixed / incomplete
        # 現在の検収周回で view_image が成功した画像（正規化パス）。
        # 周回が進むごとにリセットし、「その周回で実物を見た」ことの証跡にする。
        verify_viewed_images: set[str] = set()
        cap_hit = False  # 本体ターンがステップ上限で終了し、検収へ移行したか
        # プラン自動同期の状態（本体フェーズのみ。検収では同期しない）
        plan_tracker = PlanSyncTracker()

        step = 0
        main_steps_used = 0
        verify_steps_used = 0
        try:
            while True:
                # --- ステップ予算の判定 ---------------------------------
                # 本体ステップは config.max_steps まで。検収が始まった後は
                # 検収専用の別枠（config.verify_max_steps）で数える。
                if not verify_triggered:
                    if main_steps_used >= self.config.max_steps:
                        # 本体がステップ上限に到達。成果物があるターンでは、
                        # 最終報告を確定する前に検収フェーズへ移行する。
                        artifacts_at_cap = collect_artifacts(
                            tool_results,
                            diff_workspace_snapshots(
                                workspace_snapshot_before,
                                snapshot_workspace(self.config.workspace_dir),
                            ),
                        )
                        if not artifacts_at_cap:
                            final_reply = (
                                f"（最大ステップ数 {self.config.max_steps} に到達したため停止しました）"
                            )
                            break
                        cap_hit = True
                        verify_triggered = True
                        verify_commit_boundary = len(tool_results)
                        verify_rounds_used = 1
                        verify_mutations_in_round = 0
                        verify_viewed_images = set()
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"【システム通知: ステップ上限到達】本体ターンはステップ上限"
                                    f"（{self.config.max_steps}）に達したため、作業ステップはここで終了します。\n"
                                    + build_verification_instruction(
                                        user_text=user_text,
                                        artifacts=artifacts_at_cap,
                                        round_no=1,
                                        max_rounds=self.config.verify_max_rounds,
                                        is_recheck=False,
                                        reference_images=reference_image_paths,
                                    )
                                ),
                            }
                        )
                        yield {
                            "type": "phase",
                            "phase": "verifying",
                            "step": step,
                            "detail": (
                                f"検収 1 周目: ステップ上限到達のため検収へ移行し、"
                                f"成果物 {len(artifacts_at_cap)} 件を元の依頼と照合中..."
                            ),
                        }
                        yield {
                            "type": "verification",
                            "status": "started",
                            "round": 1,
                            "max_rounds": self.config.verify_max_rounds,
                            "artifacts": artifacts_at_cap,
                            "trigger": "step_cap",
                        }
                elif self.config.verify_max_steps > 0 and verify_steps_used >= self.config.verify_max_steps:
                    # 検収側の別枠も使い切った。未検収を正直に注記して終える。
                    if not final_reply:
                        final_reply = (
                            f"（最大ステップ数 {self.config.max_steps} に到達したため停止しました）"
                        )
                    final_reply += (
                        f"\n【検収】検収が完了する前に検収ステップ上限"
                        f"（{self.config.verify_max_steps}）に達したため、"
                        "成果物は未検収の可能性があります。"
                    )
                    verify_status = "incomplete"
                    break

                # --- プラン陳腐化ナッジ ---------------------------------
                # 本体フェーズのみ: 未完了プランのまま update_plan 成功から
                # 一定ステップ過ぎていたら、次の生成の前に同期を促す
                # フィードバックを 1 回差し込む（検収フェーズでは差し込まない）。
                if not verify_triggered and plan_tracker.should_nudge():
                    plan_tracker.note_nudge()
                    messages.append(
                        {"role": "user", "content": _build_plan_nudge_feedback(plan_tracker)}
                    )
                    yield {
                        "type": "plan_sync",
                        "reason": "stale",
                        "step": step,
                        "nudges_used": plan_tracker.nudges_used,
                    }
                    yield {
                        "type": "phase",
                        "phase": "plan_sync",
                        "step": step,
                        "detail": "実行プランが古いため、モデルにプラン同期を促しました",
                    }

                step += 1
                steps_run = step
                if verify_triggered:
                    verify_steps_used += 1
                else:
                    main_steps_used += 1
                if cancel_event is not None and cancel_event.is_set():
                    aborted = True
                    break

                # サンプリング切替（会話用／エージェント用）: このターンで
                # ツールをまだ実行していなければ会話用、ツール実行後と
                # 検収フェーズではエージェント用（安定側）を使う。判定は
                # ステップ開始時点の状態だけで行う（生成前）。
                step_agent_mode = verify_triggered or bool(tool_results)
                step_sampling = agent_sampling if step_agent_mode else chat_sampling

                yield {
                    "type": "phase",
                    "phase": "thinking",
                    "step": step,
                    "sampling_mode": "agent" if step_agent_mode else "chat",
                    "detail": f"ステップ {step}: モデルが応答を生成中...",
                }

                while True:
                    step_content = ""
                    step_tool_calls = []
                    loop_last_check = 0
                    got_first_token = False
                    step_t_first_tok: float | None = None
                    step_chunks = 0
                    last_live_emit = 0.0
                    # この試行の生成予算: 破損が観測された後は thinking を切って
                    # max_tokens を倍増し、ツールコール本体が予算切れで
                    # 打ち切られる再発を防ぐ。
                    boost = max(pending_boost, parse_retries)
                    eff_max_tokens = (
                        min(self.config.max_tokens * (2**boost), 32768)
                        if boost
                        else self.config.max_tokens
                    )
                    eff_thinking = False if boost else base_enable_thinking
                    if boost:
                        boosted_generations += 1

                    # 実効サンプリング: 回復系の上書き（ツールコール破損／
                    # 反復ループ）をステップ既定より優先する。
                    eff_temperature = retry_temperature
                    if eff_temperature is None:
                        eff_temperature = loop_retry_temperature
                    if eff_temperature is None:
                        eff_temperature = step_sampling["temperature"]
                    eff_penalties: dict[str, Any] = {
                        key: step_sampling[key]
                        for key in (
                            "top_p",
                            "top_k",
                            "repeat_penalty",
                            "presence_penalty",
                            "frequency_penalty",
                        )
                        if step_sampling[key] is not None
                    }
                    if loop_repeat_penalty is not None:
                        eff_penalties["repeat_penalty"] = max(
                            eff_penalties.get("repeat_penalty") or 1.0,
                            loop_repeat_penalty,
                        )

                    try:
                        async for ev in self.client.stream_chat_completion(
                            messages=messages,
                            tools=active_tools,
                            slot_id=self.config.slot_id,
                            temperature=eff_temperature,
                            **eff_penalties,
                            max_tokens=eff_max_tokens,
                            enable_thinking=eff_thinking,
                            parallel_tool_calls=self.config.parallel_tool_calls,
                            cache_prompt=(step > 1) and not gate_flipped,
                            **({"memt_read": effective_memt_read} if effective_memt_read is not None else {}),
                            cancel_event=cancel_event,
                        ):
                            if ev.kind == "reasoning":
                                step_chunks += 1
                                if step_t_first_tok is None:
                                    step_t_first_tok = time.perf_counter()
                                yield {"type": "reasoning", "step": step, "text": ev.text}
                            elif ev.kind == "content":
                                step_chunks += 1
                                now_perf = time.perf_counter()
                                if step_t_first_tok is None:
                                    step_t_first_tok = now_perf
                                live_tps: float | None = None
                                if isinstance(ev.timings, dict) and isinstance(ev.timings.get("predicted_per_second"), (int, float)):
                                    live_tps = float(ev.timings["predicted_per_second"])
                                elif step_chunks >= 3 and (now_perf - step_t_first_tok) > 0.1:
                                    live_tps = step_chunks / (now_perf - step_t_first_tok)

                                if not got_first_token or (live_tps is not None and (now_perf - last_live_emit) >= 0.35):
                                    got_first_token = True
                                    last_live_emit = now_perf
                                    tps_label = f" · {live_tps:.1f} tok/s" if live_tps is not None else ""
                                    yield {
                                        "type": "phase",
                                        "phase": "responding",
                                        "step": step,
                                        "tok_per_sec": round(live_tps, 1) if live_tps is not None else None,
                                        "detail": f"ステップ {step}: 応答を出力中...{tps_label}",
                                    }
                                step_content += ev.text
                                yield {"type": "token", "step": step, "text": ev.text}
                                if (
                                    len(step_content) - loop_last_check >= _LOOP_CHECK_EVERY
                                    and len(step_content) >= _LOOP_MIN_TEXT
                                ):
                                    loop_last_check = len(step_content)
                                    _detected = _detect_repetition_loop(step_content)
                                    if _detected is not None:
                                        _keep_until, _period = _detected
                                        raise _RepetitionLoopDetected(
                                            step_content[:_keep_until], _period
                                        )
                            elif ev.kind == "done":
                                step_tool_calls = ev.tool_calls
                                t_info = ev.timings or {}
                                u_info = ev.usage or {}
                                pred_n = t_info.get("predicted_n")
                                if not isinstance(pred_n, int):
                                    pred_n = u_info.get("completion_tokens") if isinstance(u_info.get("completion_tokens"), int) else step_chunks
                                pred_ms = t_info.get("predicted_ms")
                                if not isinstance(pred_ms, (int, float)):
                                    pred_ms = (
                                        (time.perf_counter() - step_t_first_tok) * 1000.0
                                        if step_t_first_tok is not None
                                        else 0.0
                                    )
                                prompt_n = t_info.get("prompt_n")
                                if not isinstance(prompt_n, int):
                                    prompt_n = u_info.get("prompt_tokens") if isinstance(u_info.get("prompt_tokens"), int) else 0
                                prompt_ms = t_info.get("prompt_ms")
                                if not isinstance(prompt_ms, (int, float)):
                                    prompt_ms = 0.0

                                total_predicted_n += max(0, int(pred_n))
                                total_predicted_ms += max(0.0, float(pred_ms))
                                total_prompt_n += max(0, int(prompt_n))
                                total_prompt_ms += max(0.0, float(prompt_ms))
                                if isinstance(t_info.get("predicted_per_second"), (int, float)):
                                    last_tps = float(t_info["predicted_per_second"])
                    except _RepetitionLoopDetected as det:
                        loop_retries += 1
                        if loop_retries > MAX_LOOP_RETRIES:
                            # 回復を諦め、ループ開始＋1周期分までの本文で確定する。
                            logger.warning(
                                "repetition loop recovery exhausted: turn=%s step=%s "
                                "period=%s kept_chars=%s",
                                turn_id,
                                step,
                                det.period,
                                len(det.kept_text),
                            )
                            step_content = det.kept_text
                            step_tool_calls = []
                            yield {"type": "step_reset", "step": step}
                            if det.kept_text:
                                yield {
                                    "type": "token",
                                    "step": step,
                                    "text": det.kept_text,
                                }
                            break
                        loop_retry_temperature = max(
                            step_sampling["temperature"] or 0.0,
                            0.55 + 0.15 * loop_retries,
                        )
                        loop_repeat_penalty = 1.2
                        logger.warning(
                            "repetition loop recovery: turn=%s step=%s attempt=%s/%s "
                            "period=%s retry_temperature=%s repeat_penalty=%s",
                            turn_id,
                            step,
                            loop_retries,
                            MAX_LOOP_RETRIES,
                            det.period,
                            loop_retry_temperature,
                            loop_repeat_penalty,
                        )
                        yield {"type": "step_reset", "step": step}
                        yield {
                            "type": "phase",
                            "phase": "recovering",
                            "step": step,
                            "detail": (
                                f"ステップ {step}: 同じ文の繰り返しを検知し、"
                                f"自動回復を試行中 ({loop_retries}/{MAX_LOOP_RETRIES})"
                            ),
                        }
                        continue
                    except Exception as exc:
                        if not _is_tool_call_parse_error(exc):
                            raise
                        parse_retries += 1
                        server_parse_failures_total += 1
                        parse_failure_counter[0] += 1
                        oversized_failure = _is_oversized_parse_failure(str(exc))
                        retry_budget = (
                            MAX_OVERSIZED_TOOL_CALL_PARSE_RETRIES
                            if oversized_failure
                            else MAX_TOOL_CALL_PARSE_RETRIES
                        )
                        column = _parse_error_column(str(exc))
                        same_column = (
                            column
                            if column is not None
                            and column == last_server_failure_column
                            else None
                        )
                        if column is not None:
                            last_server_failure_column = column
                        if parse_retries > retry_budget:
                            logger.error(
                                "tool-call parse recovery exhausted: turn=%s step=%s "
                                "attempts=%s total_failures=%s column=%s same_column=%s oversized=%s",
                                turn_id,
                                step,
                                retry_budget,
                                parse_failure_counter[0],
                                column,
                                same_column is not None,
                                oversized_failure,
                            )
                            raise RuntimeError(
                                f"{exc}"
                                f"（ツールコール JSON 破損の自動回復を "
                                f"{retry_budget} 回試行しましたが、"
                                "回復できませんでした）"
                            ) from exc
                        level = min(parse_failure_counter[0], 3)
                        # 巨大コールでも温度エスカレーション自体は維持する
                        # (同一出力の決定論的再現を崩すため)。ただし温度だけに
                        # 頼らず、フィードバック側で分割を強制するのが本対策。
                        retry_temperature = _retry_temperature(
                            agent_sampling["temperature"], parse_retries
                        )
                        truncated = _looks_like_truncation(str(exc))
                        logger.warning(
                            "tool-call parse recovery: turn=%s step=%s attempt=%s/%s "
                            "level=%s total_failures=%s column=%s same_column=%s "
                            "truncated=%s retry_temperature=%s next_boost=%s oversized=%s",
                            turn_id,
                            step,
                            parse_retries,
                            retry_budget,
                            level,
                            parse_failure_counter[0],
                            column,
                            same_column is not None,
                            truncated,
                            retry_temperature,
                            max(pending_boost, parse_retries),
                            oversized_failure,
                        )
                        messages.append(
                            {
                                "role": "user",
                                "content": _build_parse_failure_feedback(
                                    exc,
                                    attempt=parse_retries,
                                    level=level,
                                    same_failure_column=same_column,
                                    truncated=truncated,
                                    oversized=oversized_failure,
                                    max_retries=retry_budget,
                                ),
                            }
                        )
                        yield {
                            "type": "phase",
                            "phase": "recovering",
                            "step": step,
                            "detail": (
                                f"ステップ {step}: ツールコールの JSON 破損を検知し、"
                                f"自動回復を試行中 ({parse_retries}/{retry_budget})"
                            ),
                        }
                        continue
                    break

                parse_retries = 0
                retry_temperature = None
                pending_boost = 0
                loop_retries = 0
                loop_retry_temperature = None
                loop_repeat_penalty = None

                if not step_tool_calls:
                    reply_text = step_content.strip()
                    if not verify_triggered and plan_tracker.needs_forced_sync():
                        # 未完了プランを残したままの終了は最初の 1 回だけ
                        # 差し戻し、update_plan での同期を必須にする。
                        # 2 回目（同期後または同期しなかった場合）は無条件に
                        # 受け入れ、ターンをループに閉じ込めない。
                        plan_tracker.mark_forced_sync_used()
                        messages.append({"role": "assistant", "content": reply_text})
                        messages.append(
                            {
                                "role": "user",
                                "content": _build_plan_forced_sync_feedback(plan_tracker),
                            }
                        )
                        yield {
                            "type": "plan_sync",
                            "reason": "forced_before_finish",
                            "step": step,
                        }
                        yield {
                            "type": "phase",
                            "phase": "plan_sync",
                            "step": step,
                            "detail": "未完了のプラン項目があるため、最終報告の前にプラン同期を必須にしました",
                        }
                        continue
                    if not verify_triggered:
                        # 初回の最終応答（ドラフト）。成果物が生まれたターンなら、
                        # 報告を確定する前に検収ステップへ進む。成果物が無い
                        # 雑談・質問応答ターンでは従来どおり即終了する。
                        artifacts = collect_artifacts(
                            tool_results,
                            diff_workspace_snapshots(
                                workspace_snapshot_before,
                                snapshot_workspace(self.config.workspace_dir),
                            ),
                        )
                        if not artifacts:
                            final_reply = reply_text
                            break
                        verify_triggered = True
                        verify_commit_boundary = len(tool_results)
                        verify_rounds_used = 1
                        verify_mutations_in_round = 0
                        verify_viewed_images = set()
                        messages.append({"role": "assistant", "content": reply_text})
                        messages.append(
                            {
                                "role": "user",
                                "content": build_verification_instruction(
                                    user_text=user_text,
                                    artifacts=artifacts,
                                    round_no=1,
                                    max_rounds=self.config.verify_max_rounds,
                                    is_recheck=False,
                                    reference_images=reference_image_paths,
                                ),
                            }
                        )
                        yield {
                            "type": "phase",
                            "phase": "verifying",
                            "step": step,
                            "detail": f"検収 1 周目: 成果物 {len(artifacts)} 件を元の依頼と照合中...",
                        }
                        yield {
                            "type": "verification",
                            "status": "started",
                            "round": 1,
                            "max_rounds": self.config.verify_max_rounds,
                            "artifacts": artifacts,
                        }
                        continue

                    # 検収ラウンドの応答
                    if verify_mutations_in_round > 0:
                        verify_any_fixes = True
                        limit = self.config.verify_max_rounds
                        if limit == 0 or verify_rounds_used < limit:
                            # 直した成果物は再検収する
                            verify_rounds_used += 1
                            verify_mutations_in_round = 0
                            verify_viewed_images = set()
                            artifacts = collect_artifacts(
                                tool_results,
                                diff_workspace_snapshots(
                                    workspace_snapshot_before,
                                    snapshot_workspace(self.config.workspace_dir),
                                ),
                            )
                            messages.append({"role": "assistant", "content": reply_text})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": build_verification_instruction(
                                        user_text=user_text,
                                        artifacts=artifacts,
                                        round_no=verify_rounds_used,
                                        max_rounds=limit,
                                        is_recheck=True,
                                        reference_images=reference_image_paths,
                                    ),
                                }
                            )
                            yield {
                                "type": "phase",
                                "phase": "verifying",
                                "step": step,
                                "detail": f"検収 {verify_rounds_used} 周目: 修正後の成果物を再検収中...",
                            }
                            yield {
                                "type": "verification",
                                "status": "recheck",
                                "round": verify_rounds_used,
                                "max_rounds": limit,
                                "artifacts": artifacts,
                            }
                            continue
                        # 上限到達後も修正が続いた = 未検収の修正が残る可能性がある。
                        # できたことにせず、未達として正直に注記して終える。
                        final_reply = (
                            reply_text
                            + f"\n\n【検収】周回上限（{limit}周）に達したため検収を打ち切りました。"
                            "最終周回でも修正が行われており、未検証の点が残っている可能性があります。"
                        )
                        verify_status = "incomplete"
                        break

                    # 画像成果物がある場合、この周回での実物確認（view_image 成功）と
                    # 画像ごとの構造化判定が揃うまで合格にしない。NG 判定は「未達」の
                    # 明記がない限り、報告で済ませず修正へ差し戻す。
                    img_check = check_image_verification(
                        artifacts=collect_artifacts(
                            tool_results,
                            diff_workspace_snapshots(
                                workspace_snapshot_before,
                                snapshot_workspace(self.config.workspace_dir),
                            ),
                        ),
                        viewed_images=verify_viewed_images,
                        reply_text=reply_text,
                        workspace_dir=self.config.workspace_dir,
                        reference_images=reference_image_paths,
                    )
                    if img_check["required"] and (
                        img_check["unviewed"]
                        or img_check["unjudged"]
                        or img_check["unviewed_refs"]
                        or img_check["uninventoried"]
                        or (img_check["failed"] and "未達" not in reply_text)
                        or (img_check["inventory_contradictions"] and "未達" not in reply_text)
                    ):
                        messages.append({"role": "assistant", "content": reply_text})
                        messages.append(
                            {"role": "user", "content": build_image_check_notice(img_check)}
                        )
                        yield {
                            "type": "phase",
                            "phase": "verifying",
                            "step": step,
                            "detail": "検収: 画像の実物確認が未完了のため差し戻し中...",
                        }
                        yield {
                            "type": "verification",
                            "status": "image_check_required",
                            "round": verify_rounds_used,
                            "max_rounds": self.config.verify_max_rounds,
                            "unviewed": img_check["unviewed"],
                            "unjudged": img_check["unjudged"],
                            "failed": img_check["failed"],
                            "unviewed_refs": img_check["unviewed_refs"],
                            "uninventoried": img_check["uninventoried"],
                            "inventory_contradictions": img_check["inventory_contradictions"],
                        }
                        continue

                    final_reply = reply_text
                    verify_status = "fixed" if verify_any_fixes else "passed"
                    break

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": step_content or "",
                    "tool_calls": step_tool_calls,
                }
                messages.append(assistant_msg)

                is_parallel_batch = self.config.parallel_tool_calls and len(step_tool_calls) > 1
                tool_names = [str((tc.get("function") or {}).get("name") or "?") for tc in step_tool_calls]
                yield {
                    "type": "phase",
                    "phase": "tool",
                    "step": step,
                    "tool": ", ".join(tool_names),
                    "detail": (
                        f"ステップ {step}: {len(step_tool_calls)} 件のツールを並列実行中 ({', '.join(tool_names)})"
                        if is_parallel_batch
                        else f"ステップ {step}: ツール実行中 ({tool_names[0]})"
                    ),
                }

                for idx, tc in enumerate(step_tool_calls):
                    call_id = str(tc.get("id") or f"call_{step}_{idx}")
                    fn = tc.get("function") or {}
                    t_name = str(fn.get("name") or "")
                    raw_args = str(fn.get("arguments") or "")
                    parsed_args, parse_err = _parse_tool_arguments(raw_args, tool_name=t_name)
                    yield {
                        "type": "tool_start",
                        "step": step,
                        "call_id": call_id,
                        "name": t_name,
                        "arguments": parsed_args if parse_err is None else {"_raw": raw_args},
                        "parallel": is_parallel_batch,
                    }

                batch_results = await self._run_tool_batch(
                    step=step,
                    tool_calls=step_tool_calls,
                    cancel_event=cancel_event,
                    turn_id=turn_id,
                    failure_counter=parse_failure_counter,
                )
                # ハーネス側で「打ち切り」形跡のあるパース失敗があったら、
                # 次ステップの生成予算をブーストする（thinking を切り
                # max_tokens を倍増させる）。
                for _cid, _tname, _tr in batch_results:
                    if not _tr.ok and _looks_like_truncation(_tr.summary):
                        pending_boost = max(pending_boost, 1)

                batch_images: list[tuple[str, str]] = []
                # このバッチに update_plan 成功が含まれる場合は、そのステップの
                # 他ツール実行は陳腐化カウンタへ数えない（同じステップで同期
                # されたため）。検収フェーズの実行も数えない（同期対象外）。
                batch_has_plan_update = any(
                    tr.name == "update_plan" and tr.ok and isinstance(tr.meta.get("steps"), list)
                    for _cid, _tn, tr in batch_results
                )
                for call_id, tool_name, tr in batch_results:
                    tool_results.append(tr)
                    if verify_triggered and tr.ok and tr.name in ARTIFACT_MUTATION_TOOLS:
                        # 検収ラウンド中のファイル修正 = 直し作業。再検収の要否判定に使う。
                        verify_mutations_in_round += 1
                    if verify_triggered and tr.ok and tr.name == "view_image" and tr.path:
                        # 検収中の実物確認を記録する（合格判定の機械チェック用）。
                        # view_image の結果自体は commit 要約へ混ぜない（既存の衛生どおり、
                        # 境界後のツール結果は修正系以外コミット対象外）。
                        verify_viewed_images.add(
                            _canonical_workspace_path(tr.path, self.config.workspace_dir)
                        )
                    if tr.name == "update_plan" and tr.ok and isinstance(tr.meta.get("steps"), list):
                        plan_tracker.record_plan(tr.meta["steps"])
                        yield {"type": "plan_update", "steps": tr.meta["steps"]}
                    elif not verify_triggered and not batch_has_plan_update:
                        plan_tracker.record_tool_execution()
                    yield {
                        "type": "tool_result",
                        "step": step,
                        "call_id": call_id,
                        "result": tr.to_ui_dict(),
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": tool_name,
                            "content": tr.model_output,
                        }
                    )
                    if tr.image_data_uri:
                        batch_images.append((tr.path or tool_name, tr.image_data_uri))

                if batch_images:
                    # tool ロールのメッセージには画像を載せられないため、バッチ直後に
                    # user ロールの image_url パートとして提示する（添付画像の既存経路と同形式）。
                    if status.vision_enabled:
                        image_content: list[dict[str, Any]] = []
                        for img_path, data_uri in batch_images:
                            image_content.append(
                                {
                                    "type": "text",
                                    "text": f"【ツール出力の画像: {img_path}】この画像の実際の内容を確認してください。",
                                }
                            )
                            image_content.append(
                                {"type": "image_url", "image_url": {"url": data_uri}}
                            )
                        messages.append({"role": "user", "content": image_content})
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": "（注意: 接続先 llama-server の画像入力が無効なため、ツールが出力した画像を表示できませんでした。画像の内容は未確認として扱ってください）",
                            }
                        )

                if cancel_event is not None and cancel_event.is_set():
                    aborted = True
                    break

                yield {"type": "step_next", "step": step + 1}

        except asyncio.CancelledError:
            aborted = True
        except Exception as exc:
            yield {"type": "error", "message": f"エージェント実行エラー: {exc}"}
            return

        # commit には検収自体の確認作業（読み直し・画像確認・チェック実行）の
        # ログを含めない。ただし検収で直した write_file / edit_file は最終状態の
        # 一部として要約へ反映する。
        if verify_commit_boundary is not None:
            commit_tool_results = tool_results[:verify_commit_boundary] + [
                tr
                for tr in tool_results[verify_commit_boundary:]
                if tr.ok and tr.name in ARTIFACT_MUTATION_TOOLS
            ]
        else:
            commit_tool_results = tool_results

        if aborted and verify_triggered and verify_status == "skipped":
            verify_status = "incomplete"
        # ステップ上限で本体が終了したターンは、検収結果と併せて上限到達の
        # 事実を最終報告へ明記する（モデルの報告文に既に含まれていれば補わない）。
        if (
            cap_hit
            and not aborted
            and final_reply
            and "ステップ上限" not in final_reply
        ):
            final_reply += (
                f"\n\n【検収】本体ターンはステップ上限（{self.config.max_steps}）に達して終了しました。"
                f"成果物の検収は別枠で実施しました（結果: {verify_status}）。"
            )
        if verify_triggered:
            yield {
                "type": "verification",
                "status": verify_status,
                "round": verify_rounds_used,
                "max_rounds": self.config.verify_max_rounds,
            }

        active_profile = self.config.get_active_profile()
        preferred_family = active_profile.template_family if active_profile else "auto"
        resolved_family = resolve_template_family(
            preferred_family if preferred_family != "auto" else None,
            detected=status.template_family,
            is_qwen4_template=status.is_qwen4_template,
        )

        # 3. MemT Commit at turn boundary
        if aborted:
            yield {"type": "commit_status", "status": "aborted"}
            yield {
                "type": "phase",
                "phase": "aborted",
                "step": steps_run,
                "detail": "ユーザーにより停止されました（記憶未保存）",
            }
        elif not self.config.auto_commit or not status.memt_enabled or not final_reply:
            reason = (
                "MemT無効" if not status.memt_enabled
                else "自動commit OFF" if not self.config.auto_commit
                else "空の応答"
            )
            yield {"type": "commit_status", "status": "skipped", "reason": reason}
            yield {
                "type": "phase",
                "phase": "done",
                "step": steps_run,
                "detail": f"完了（記憶未保存: {reason}）",
            }
        else:
            yield {
                "type": "phase",
                "phase": "committing",
                "step": steps_run,
                "detail": f"記憶（MemT / {resolved_family}）に作業要約を書き込み中...",
            }
            yield {"type": "commit_status", "status": "committing"}

            t_commit = time.perf_counter()
            try:
                commit_payload = await prepare_commit_payload(
                    user_text=user_text,
                    image_count=len(images),
                    final_reply=final_reply,
                    tool_results=commit_tool_results,
                    template_family=resolved_family,
                    commit_mode=self.config.commit_mode,
                    max_chars=self.config.commit_max_chars,
                    client=self.client,
                    slot_id=self.config.slot_id,
                )
                await self.client.commit_turn(
                    prompt=commit_payload.raw_prompt,
                    slot_id=self.config.slot_id,
                )
                commit_ms = int((time.perf_counter() - t_commit) * 1000)
                yield {
                    "type": "commit_status",
                    "status": "committed",
                    "commit_ms": commit_ms,
                    "mode_used": commit_payload.mode_used,
                    "template_family": commit_payload.template_family,
                    "user_summary": commit_payload.user_summary,
                    "assistant_summary": commit_payload.assistant_summary,
                }
                try:
                    updated_ledger = await self.client.get_ledger()
                    yield {"type": "ledger_update", "ledger": updated_ledger}
                except Exception:
                    pass
                yield {
                    "type": "phase",
                    "phase": "done",
                    "step": steps_run,
                    "detail": f"完了 · 記憶に書き込み済み ({commit_ms} ms)",
                }
            except Exception as exc:
                yield {"type": "commit_status", "status": "error", "error": str(exc)}
                yield {
                    "type": "phase",
                    "phase": "error",
                    "step": steps_run,
                    "detail": f"記憶書き込みエラー: {exc}",
                }

        turn_user_summary = prepare_user_commit_text(user_text, image_count=len(images))
        turn_assistant_summary = (
            build_assistant_commit_template(final_reply, commit_tool_results, max_chars=self.config.commit_max_chars)
            if final_reply
            else ""
        )
        files_modified = any(tr.ok and tr.name in ("write_file", "write_file_chunk", "edit_file") for tr in tool_results)

        gen_tps: float | None = None
        if total_predicted_n > 0 and total_predicted_ms > 0:
            gen_tps = round(total_predicted_n / (total_predicted_ms / 1000.0), 1)
        elif last_tps is not None:
            gen_tps = round(last_tps, 1)

        prompt_tps: float | None = None
        if total_prompt_n > 0 and total_prompt_ms > 0:
            prompt_tps = round(total_prompt_n / (total_prompt_ms / 1000.0), 1)

        stats = {
            "tok_per_sec": gen_tps,
            "predicted_tokens": total_predicted_n,
            "prompt_tokens": total_prompt_n,
            "prompt_tok_per_sec": prompt_tps,
        }

        yield {
            "type": "turn_complete",
            "turn_id": turn_id,
            "final_reply": final_reply,
            "user_summary": turn_user_summary,
            "assistant_summary": turn_assistant_summary,
            "files_modified": files_modified,
            "aborted": aborted,
            "steps": steps_run,
            "duration_ms": int((time.perf_counter() - t_start) * 1000),
            "stats": stats,
            "memt_gate": {
                "read": memt_read if memt_read is not None else True,
                "reason": gate_reason,
                "flipped": gate_flipped,
            },
            "history": history_info,
            "verification": {
                "triggered": verify_triggered,
                "rounds": verify_rounds_used,
                "max_rounds": self.config.verify_max_rounds,
                "status": verify_status,
                "cap_reached": cap_hit,
            },
            "recovery": {
                "parse_failures": parse_failure_counter[0],
                "server_parse_failures": server_parse_failures_total,
                "boosted_generations": boosted_generations,
                "recovered": parse_failure_counter[0] > 0,
            },
        }
