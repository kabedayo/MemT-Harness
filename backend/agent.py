from __future__ import annotations

import asyncio
import json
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


def build_system_prompt(
    workspace_dir: str,
    ledger: dict[str, Any] | None = None,
    include_ledger: bool = True,
    include_workspace_tree: bool = True,
    planning_mode: bool = True,
    parallel_tool_calls: bool = True,
    handover_summary: str | None = None,
) -> str:
    lines = [
        "あなたは永続記憶（MemT）を備えた作業・コーディング支援エージェントです。",
        f"現在の作業ディレクトリ: {workspace_dir}",
        "ファイル操作やコマンド実行が必要なときは提供されたツール（read_file, view_image, write_file, edit_file, run_shell）を使って正確に作業してください。",
        "画像ファイル（レンダリング結果・生成画像・スクリーンショット等）を生成または受け取ったら、その内容をユーザーへ報告する前に、必ず view_image で実際に画像を確認してください。",
        "view_image で確認していない要素については「できている」「含まれている」と報告せず、未確認であることを明示してください。スクリプトやコードの意図と、実際の画像の内容は別物として扱ってください。",
        "大きなファイル（目安5,000字超）を書くときは、1回の write_file で全文を送らないでください。まず先頭部分を通常の write_file で作成し、残りを append=true で数回に分けて追記してください。1回のツールコールが長すぎると JSON が壊れて失敗します。",
        "ツール不要な質問・会話・約束事の共有には、ツールを呼ばずに簡潔かつ丁寧に回答してください。",
        "過去の記憶（ユーザーの好み・約束事・前提）がある場合は自然に反映してください。",
    ]

    if planning_mode:
        lines.append(
            "複数ファイルの作成・ゲーム制作・調査と修正など多段階の作業では、最初に update_plan で短い手順リストを作り、進行に合わせて status を更新してください。"
        )
    if parallel_tool_calls:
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


def _parse_tool_arguments(raw_args: str) -> tuple[dict[str, Any], str | None]:
    raw = (raw_args or "").strip()
    if not raw:
        return {}, None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed, None
        return {}, f"ツール引数は JSON オブジェクトである必要があります: {raw[:200]}"
    except json.JSONDecodeError as exc:
        return {}, f"ツール引数の JSON パースに失敗しました: {exc} (raw={raw[:200]})"


# --- ツールコール JSON 破損からの自動回復 -------------------------------------
# llama-server は、モデルが生成したツールコール引数の JSON が壊れていると
# HTTP 500 で "Failed to parse tool call arguments as JSON: ..." を返す。
# このクラスだけはターンを落とさず、フィードバックを会話へ追加して再生成する。
MAX_TOOL_CALL_PARSE_RETRIES = 3
_TOOL_CALL_PARSE_ERROR_MARKER = "failed to parse tool call arguments"
_KNOWN_TOOL_NAMES = ("write_file", "edit_file", "read_file", "view_image", "run_shell", "update_plan")


def _is_tool_call_parse_error(exc: BaseException) -> bool:
    """llama-server のツールコール引数 JSON パース失敗エラーかどうかを判定する。"""
    return _TOOL_CALL_PARSE_ERROR_MARKER in str(exc).lower()


def _build_parse_failure_feedback(exc: BaseException, *, attempt: int) -> str:
    """自動回復時に会話へ差し込むフィードバック文を組み立てる。"""
    raw = str(exc)
    tool_name: str | None = None
    m = re.search(r'"name"\s*:\s*"([A-Za-z_][A-Za-z0-9_]*)"', raw)
    if m:
        tool_name = m.group(1)
    else:
        tool_name = next((n for n in _KNOWN_TOOL_NAMES if n in raw), None)
    approx_chars: int | None = None
    m2 = re.search(r"column\s+(\d+)", raw)
    if m2:
        approx_chars = int(m2.group(1))

    detail = "直前のツールコールは長すぎて JSON が壊れ、サーバーに受理されませんでした"
    extras: list[str] = []
    if tool_name:
        extras.append(f"失敗したツール: {tool_name}")
    if approx_chars:
        extras.append(f"生成は約 {approx_chars} 字付近で破損")
    if extras:
        detail += "（" + "、".join(extras) + "）"
    return (
        f"【システム通知: ツールコールの自動回復 {attempt}/{MAX_TOOL_CALL_PARSE_RETRIES} 回目】"
        f"{detail}。"
        "大きなファイルは1回で書こうとせず、write_file で先頭部分を作成し、"
        "残りを append=true で数回に分けて追記してください。その方法で作業を続行してください。"
    )


def _parse_error_tool_result(tool_name: str, parse_err: str, raw_args: str) -> ToolResult:
    """ハーネス側でツール引数 JSON のパースに失敗したときの結果（モデルへの誘導付き）。"""
    guidance = ""
    if tool_name in ("write_file", "edit_file") or len(raw_args) > 4000:
        guidance = (
            "\n（注意: ツールコールが長すぎると JSON が壊れます。"
            "大きなファイルは write_file の append=true を使って数回に分けて書いてください）"
        )
    return ToolResult(
        name=tool_name or "unknown",
        ok=False,
        summary=parse_err,
        model_output=f"ERROR: {parse_err}{guidance}",
    )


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
    ) -> list[tuple[str, str, ToolResult]]:
        """
        Execute tool calls in parallel when enabled, with per-path locks for
        file mutations and a shared lock for shell commands to prevent races.
        """
        prepared: list[tuple[str, str, dict[str, Any], str | None, str]] = []
        for idx, tc in enumerate(tool_calls):
            call_id = str(tc.get("id") or f"call_{step}_{idx}")
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "")
            raw_args = str(fn.get("arguments") or "")
            parsed_args, parse_err = _parse_tool_arguments(raw_args)
            prepared.append((call_id, tool_name, parsed_args, parse_err, raw_args))

        if not self.config.parallel_tool_calls or len(prepared) <= 1:
            results: list[tuple[str, str, ToolResult]] = []
            for call_id, tool_name, parsed_args, parse_err, raw_args in prepared:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if parse_err is not None:
                    tr = _parse_error_tool_result(tool_name, parse_err, raw_args)
                else:
                    tr = await execute_tool(
                        name=tool_name,
                        args=parsed_args,
                        workspace_dir=self.config.workspace_dir,
                        restrict_workspace=self.config.restrict_workspace,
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
                    _parse_error_tool_result(tool_name, parse_err, raw_args),
                )
            if tool_name == "run_shell":
                async with shell_lock:
                    tr = await execute_tool(
                        name=tool_name,
                        args=parsed_args,
                        workspace_dir=self.config.workspace_dir,
                        restrict_workspace=self.config.restrict_workspace,
                        cancel_event=cancel_event,
                    )
                    return call_id, tool_name, tr
            if tool_name in ("write_file", "edit_file") and parsed_args.get("path"):
                key = str(Path(self.config.workspace_dir, str(parsed_args["path"])).resolve())
                lock = path_locks.setdefault(key, asyncio.Lock())
                async with lock:
                    tr = await execute_tool(
                        name=tool_name,
                        args=parsed_args,
                        workspace_dir=self.config.workspace_dir,
                        restrict_workspace=self.config.restrict_workspace,
                        cancel_event=cancel_event,
                    )
                    return call_id, tool_name, tr

            # Read-only tools (read_file) and update_plan run concurrently
            tr = await execute_tool(
                name=tool_name,
                args=parsed_args,
                workspace_dir=self.config.workspace_dir,
                restrict_workspace=self.config.restrict_workspace,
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
        cancel_event: asyncio.Event | None = None,
        handover_summary: str | None = None,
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

        ledger = status.ledger if isinstance(status.ledger, dict) else {}
        if ledger:
            yield {"type": "ledger_update", "ledger": ledger}

        system_prompt = build_system_prompt(
            workspace_dir=self.config.workspace_dir,
            ledger=ledger,
            include_ledger=self.config.include_ledger_in_system,
            include_workspace_tree=self.config.include_workspace_tree,
            planning_mode=self.config.planning_mode,
            parallel_tool_calls=self.config.parallel_tool_calls,
            handover_summary=handover_summary,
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
        if self.config.recent_turns_window > 0 and recent_history:
            for prev in recent_history[-self.config.recent_turns_window :]:
                u = (prev.get("user") or "").strip()
                a = (prev.get("assistant") or "").strip()
                if u and a:
                    messages.append({"role": "user", "content": u})
                    messages.append({"role": "assistant", "content": a})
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

        try:
            for step in range(1, self.config.max_steps + 1):
                steps_run = step
                if cancel_event is not None and cancel_event.is_set():
                    aborted = True
                    break

                yield {
                    "type": "phase",
                    "phase": "thinking",
                    "step": step,
                    "detail": f"ステップ {step}: モデルが応答を生成中...",
                }

                while True:
                    step_content = ""
                    step_tool_calls = []
                    got_first_token = False
                    step_t_first_tok: float | None = None
                    step_chunks = 0
                    last_live_emit = 0.0

                    try:
                        async for ev in self.client.stream_chat_completion(
                            messages=messages,
                            tools=active_tools,
                            slot_id=self.config.slot_id,
                            temperature=self.config.temperature,
                            max_tokens=self.config.max_tokens,
                            enable_thinking=self.config.enable_thinking,
                            parallel_tool_calls=self.config.parallel_tool_calls,
                            cache_prompt=(step > 1),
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
                    except Exception as exc:
                        if not _is_tool_call_parse_error(exc):
                            raise
                        parse_retries += 1
                        if parse_retries > MAX_TOOL_CALL_PARSE_RETRIES:
                            raise
                        messages.append(
                            {
                                "role": "user",
                                "content": _build_parse_failure_feedback(exc, attempt=parse_retries),
                            }
                        )
                        yield {
                            "type": "phase",
                            "phase": "recovering",
                            "step": step,
                            "detail": (
                                f"ステップ {step}: ツールコールの JSON 破損を検知し、"
                                f"自動回復を試行中 ({parse_retries}/{MAX_TOOL_CALL_PARSE_RETRIES})"
                            ),
                        }
                        continue
                    break

                parse_retries = 0

                if not step_tool_calls:
                    final_reply = step_content.strip()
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
                    parsed_args, parse_err = _parse_tool_arguments(raw_args)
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
                )

                batch_images: list[tuple[str, str]] = []
                for call_id, tool_name, tr in batch_results:
                    tool_results.append(tr)
                    if tr.name == "update_plan" and tr.ok and isinstance(tr.meta.get("steps"), list):
                        yield {"type": "plan_update", "steps": tr.meta["steps"]}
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
            else:
                if not final_reply:
                    final_reply = f"（最大ステップ数 {self.config.max_steps} に到達したため停止しました）"

        except asyncio.CancelledError:
            aborted = True
        except Exception as exc:
            yield {"type": "error", "message": f"エージェント実行エラー: {exc}"}
            return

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
                    tool_results=tool_results,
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
            build_assistant_commit_template(final_reply, tool_results, max_chars=self.config.commit_max_chars)
            if final_reply
            else ""
        )
        files_modified = any(tr.ok and tr.name in ("write_file", "edit_file") for tr in tool_results)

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
        }
