from __future__ import annotations

from typing import Any

from .llama_client import LlamaServerClient
from .sessions import SessionStore


# 引き継ぎ要約の生成に使うトランスクリプトの上限（先頭＋末尾を残して中略する）
MAX_TRANSCRIPT_CHARS = 12_000
MAX_TURN_CHARS = 2_000

SUMMARY_SYSTEM_PROMPT = "あなたは作業セッションの引き継ぎ要約を作成するアシスタントです。"

SUMMARY_INSTRUCTION = """以下は前セッションの会話履歴です。次のセッションへ引き継ぐための要約を作成してください。
要約には次の5点だけを含め、500〜1,000字程度にまとめてください。生の履歴やコード全文は転記しないでください。
①目的（何のための作業か）
②完了したこと
③決定事項（決めた名前・方針・数値など）
④残っている作業
⑤重要なファイルパス・数値
各項目は「①目的: ...」のように見出しを付けて書いてください。履歴から読み取れない項目は「なし」と書いてください。"""


def build_transcript(turns: list[dict[str, Any]]) -> str:
    """セッションの turns から要約生成用のトランスクリプト文字列を組み立てる。"""
    lines: list[str] = []
    for turn in turns:
        role = str(turn.get("role") or "")
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        if role == "user":
            label = "ユーザー"
        elif role == "assistant":
            label = "アシスタント"
        else:
            continue
        if len(text) > MAX_TURN_CHARS:
            text = text[:MAX_TURN_CHARS] + "…（以下省略）"
        lines.append(f"{label}: {text}")
    transcript = "\n".join(lines)
    if len(transcript) > MAX_TRANSCRIPT_CHARS:
        head = transcript[: MAX_TRANSCRIPT_CHARS // 3]
        tail = transcript[-(MAX_TRANSCRIPT_CHARS - MAX_TRANSCRIPT_CHARS // 3) :]
        transcript = head + "\n…（中略）…\n" + tail
    return transcript


async def generate_session_summary(
    client: LlamaServerClient,
    turns: list[dict[str, Any]],
    *,
    slot_id: int = 0,
) -> str:
    """モデル自身に引き継ぎ要約を作らせる。

    推論は LlamaServerClient.stream_chat_completion 経由で行い、その payload は
    常に memt_commit=false（commit は commit_turn 専用）ため、要約作業自体が
    MemT 状態へ書き込まれることはない。
    """
    transcript = build_transcript(turns)
    if not transcript:
        return ""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SUMMARY_INSTRUCTION + "\n\n【前セッションの会話履歴】\n" + transcript,
        },
    ]
    parts: list[str] = []
    async for ev in client.stream_chat_completion(
        messages=messages,
        tools=None,
        slot_id=slot_id,
        temperature=0.0,
        max_tokens=1536,
        enable_thinking=False,
        parallel_tool_calls=False,
        cache_prompt=False,
        cancel_event=None,
    ):
        if ev.kind == "content":
            parts.append(ev.text)
    return "".join(parts).strip()


async def prepare_handover(
    store: SessionStore,
    client: LlamaServerClient,
    *,
    new_session_id: str,
    include_handover: bool = True,
    slot_id: int = 0,
) -> str:
    """新規セッション作成時に、前セッションの要約を用意して引き継ぎとして保存する。

    - 前セッション（メッセージのある直近のもの）に要約が無ければ生成して保存する
    - 要約を新規セッションの handover_summary として保存し、その本文を返す
    - 引き継ぎ不要が選ばれた場合や前セッションが無い場合は空文字を返す
    """
    if not include_handover:
        return ""
    prev = store.latest_with_messages(exclude_id=new_session_id)
    if prev is None:
        return ""
    summary = (prev.summary or "").strip()
    if not summary:
        summary = await generate_session_summary(client, prev.turns, slot_id=slot_id)
        if summary:
            store.set_summary(prev.id, summary)
    if summary:
        store.set_handover(new_session_id, summary)
    return summary
