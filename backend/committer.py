from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .llama_client import LlamaServerClient
from .tools import ToolResult


FENCED_CODE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n[\s\S]*?```", re.MULTILINE)
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass
class CommitPayload:
    user_summary: str
    assistant_summary: str
    raw_prompt: str
    mode_used: str
    template_family: str = "qwen4"


def strip_code_blocks(text: str, placeholder: str = "[コード省略]") -> str:
    """Remove fenced code blocks so long code does not dilute MemT state."""
    cleaned = FENCED_CODE_RE.sub(placeholder, text)
    cleaned = MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _trim_chars(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip() + "…"


def prepare_user_commit_text(
    user_text: str,
    image_count: int = 0,
    max_chars: int = 600,
) -> str:
    """
    Preserve user instructions/facts/list items faithfully (so Layer 3 ledger
    extraction and MemT recall work reliably), while stripping giant pasted code
    blocks if the user message is very long.
    """
    clean = user_text.strip()
    if not clean and image_count > 0:
        return f"（画像{image_count}枚を共有しました）"

    if len(clean) > max_chars:
        clean = strip_code_blocks(clean, "[貼り付けコード省略]")
        clean = _trim_chars(clean, max_chars)

    if image_count > 0 and "画像" not in clean:
        clean = f"{clean}（画像{image_count}枚添付）"
    return clean


def summarize_tool_actions(tool_results: list[ToolResult]) -> str:
    """Build a compact 1-line tool action digest with zero raw outputs or diffs."""
    if not tool_results:
        return ""
    parts: list[str] = []
    for tr in tool_results:
        if tr.name == "update_plan":
            continue
        if tr.name == "read_file":
            parts.append(f"参照:{tr.path or '?'}")
        elif tr.name == "view_image":
            parts.append(f"画像確認:{tr.path or '?'}")
        elif tr.name == "write_file":
            parts.append(f"作成/書込:{tr.path or '?'}(+{tr.added_lines}/-{tr.removed_lines})")
        elif tr.name == "edit_file":
            parts.append(f"編集:{tr.path or '?'}(+{tr.added_lines}/-{tr.removed_lines})")
        elif tr.name == "run_shell":
            cmd_short = (tr.command or "").strip().splitlines()[0][:40]
            status = f"exit {tr.exit_code}" if tr.exit_code is not None else ("ok" if tr.ok else "err")
            parts.append(f"実行:`{cmd_short}`({status})")
        elif tr.name == "web_search":
            # 検索結果のスニペットは要約に入れず、クエリだけを残す（衛生ルール）
            q = str(tr.meta.get("query") or tr.command or "?")
            parts.append(f"Web検索:\"{q[:40]}\"")
        elif tr.name == "web_fetch":
            # 取得本文は要約に入れず、URL だけを残す（衛生ルール）
            u = str(tr.meta.get("url") or "?")
            parts.append(f"Web取得:{u[:60]}")
        else:
            parts.append(f"{tr.name}({'ok' if tr.ok else 'err'})")
    if not parts:
        return ""
    deduped: list[str] = []
    for p in parts:
        if not deduped or deduped[-1] != p:
            deduped.append(p)
    return "実施した操作: " + "、".join(deduped[:10])


def build_assistant_commit_template(
    final_reply: str,
    tool_results: list[ToolResult],
    max_chars: int = 480,
) -> str:
    cleaned_reply = strip_code_blocks(final_reply)
    action_line = summarize_tool_actions(tool_results)
    if not action_line:
        return _trim_chars(cleaned_reply, max_chars)

    budget_for_reply = max(120, max_chars - len(action_line) - 1)
    reply_part = _trim_chars(cleaned_reply, budget_for_reply)
    return f"{action_line}\n{reply_part}".strip()


def resolve_template_family(
    preferred: str | None,
    detected: str | None = None,
    is_qwen4_template: bool | None = None,
) -> str:
    if preferred in ("qwen4", "qwen3", "gemma"):
        return preferred
    if detected in ("qwen4", "qwen3", "gemma"):
        return detected
    if is_qwen4_template is True:
        return "qwen4"
    if is_qwen4_template is False:
        return "qwen3"
    return "qwen4"


def build_single_turn_ask_prompt(
    user_text: str,
    *,
    template_family: str = "qwen4",
) -> str:
    if template_family == "gemma":
        return f"<start_of_turn>user\n{user_text}<end_of_turn>\n<start_of_turn>model\n"
    if template_family == "qwen3":
        return (
            f"<|im_start|>user\n{user_text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    # Default: qwen4
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


def build_single_turn_commit_prompt(
    user_text: str,
    assistant_text: str,
    is_qwen4_template: bool = True,
    template_family: str | None = None,
) -> str:
    """Exact single-turn prompt format matching Qwen4 / Qwen3.5 / Gemma 27B v2 & server-memt-ledger.cpp."""
    fam = resolve_template_family(template_family, is_qwen4_template=is_qwen4_template)
    ask = build_single_turn_ask_prompt(user_text, template_family=fam)
    end_tok = "<end_of_turn>" if fam == "gemma" else "<|im_end|>"
    return f"{ask}{assistant_text}{end_tok}"


async def prepare_commit_payload(
    *,
    user_text: str,
    image_count: int,
    final_reply: str,
    tool_results: list[ToolResult],
    is_qwen4_template: bool = True,
    template_family: str | None = None,
    commit_mode: Literal["template", "model_summary"] = "template",
    max_chars: int = 480,
    client: LlamaServerClient | None = None,
    slot_id: int = 0,
) -> CommitPayload:
    fam = resolve_template_family(template_family, is_qwen4_template=is_qwen4_template)
    user_summary = prepare_user_commit_text(user_text, image_count=image_count)
    mode_used = "template"

    non_plan_tools = [tr for tr in tool_results if tr.name != "update_plan"]
    if commit_mode == "model_summary" and non_plan_tools and client is not None:
        action_line = summarize_tool_actions(non_plan_tools)
        clean_reply = _trim_chars(strip_code_blocks(final_reply), 900)
        ask_body = (
            "以下の作業ターンについて、将来の記憶として残すべき要点"
            "（決定事項・変更した内容・結果・ユーザーの好みや約束事）だけを"
            "コード片を含めず簡潔に2〜3行の日本語で要約してください。\n\n"
            f"[ユーザー指示]\n{user_summary}\n\n"
            f"[{action_line}]\n\n"
            f"[最終応答]\n{clean_reply}"
        )
        sum_prompt = build_single_turn_ask_prompt(ask_body, template_family=fam)
        stop_tok = ["<end_of_turn>"] if fam == "gemma" else ["<|im_end|>"]
        try:
            summarized = await client.complete_once(
                prompt=sum_prompt,
                slot_id=slot_id,
                max_tokens=180,
                temperature=0.0,
                stop=stop_tok,
            )
            if summarized:
                assistant_summary = _trim_chars(strip_code_blocks(summarized), max_chars)
                mode_used = "model_summary"
            else:
                assistant_summary = build_assistant_commit_template(final_reply, non_plan_tools, max_chars)
        except Exception:
            assistant_summary = build_assistant_commit_template(final_reply, non_plan_tools, max_chars)
    else:
        assistant_summary = build_assistant_commit_template(final_reply, non_plan_tools, max_chars)

    raw_prompt = build_single_turn_commit_prompt(
        user_summary,
        assistant_summary,
        template_family=fam,
    )
    return CommitPayload(
        user_summary=user_summary,
        assistant_summary=assistant_summary,
        raw_prompt=raw_prompt,
        mode_used=mode_used,
        template_family=fam,
    )
