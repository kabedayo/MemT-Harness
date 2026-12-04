from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx

from .committer import prepare_commit_payload, resolve_template_family
from .config import HarnessConfig, ModelProfile
from .llama_client import LlamaServerClient
from .tools import ToolResult


@dataclass
class ProxyStats:
    total_requests: int = 0
    auto_commits: int = 0
    skipped_tool_turns: int = 0
    last_commit_ms: int | None = None
    last_model: str = ""
    last_user_summary: str = ""
    last_assistant_summary: str = ""
    last_error: str | None = None
    last_commit_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "auto_commits": self.auto_commits,
            "skipped_tool_turns": self.skipped_tool_turns,
            "last_commit_ms": self.last_commit_ms,
            "last_model": self.last_model,
            "last_user_summary": self.last_user_summary,
            "last_assistant_summary": self.last_assistant_summary,
            "last_error": self.last_error,
            "last_commit_at": self.last_commit_at,
        }


def extract_latest_turn_context(messages: list[dict[str, Any]]) -> tuple[str, int, list[ToolResult]]:
    """
    Extract ONLY the latest real user turn text (and image count) plus a tiny
    metadata-only list of tool calls executed after that user turn.
    Never extracts raw tool logs or system prompts!
    """
    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx == -1:
        return "", 0, []

    content = messages[last_user_idx].get("content")
    text_parts: list[str] = []
    image_count = 0
    if isinstance(content, str):
        text_parts.append(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif ptype in ("image_url", "input_image"):
                image_count += 1

    # Summarize tool names invoked after the user message (names only, zero raw outputs)
    tool_digests: list[ToolResult] = []
    for msg in messages[last_user_idx + 1 :]:
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and fn.get("name"):
                    tool_digests.append(
                        ToolResult(
                            name=str(fn["name"]),
                            ok=True,
                            summary=str(fn["name"]),
                            model_output="",
                        )
                    )

    return "\n".join(text_parts).strip(), image_count, tool_digests


class OpenAIMemTProxy:
    """
    OpenAI-compatible /v1/models & /v1/chat/completions proxy for external
    agents (OpenCode, Cline, Codex-compatible tools, etc.) that automatically
    fires dilution-free memt_commit at turn boundaries (never mid-tool-loop).
    """

    def __init__(self) -> None:
        self.stats = ProxyStats()
        self._last_commit_sig: str = ""
        self._commit_lock = asyncio.Lock()

    def resolve_profile(self, cfg: HarnessConfig, requested_model: str | None) -> tuple[ModelProfile | None, str]:
        req = (requested_model or "").strip()
        if req and req not in ("memt-active", "default", "auto"):
            for p in cfg.model_profiles:
                if p.id == req or p.name == req:
                    return p, p.server_url.rstrip("/")
        active = cfg.get_active_profile()
        return active, cfg.llama_server_url.rstrip("/")

    def list_models_response(self, cfg: HarnessConfig) -> dict[str, Any]:
        now = int(time.time())
        active = cfg.get_active_profile()
        data: list[dict[str, Any]] = [
            {
                "id": "memt-active",
                "object": "model",
                "created": now,
                "owned_by": "memt-harness",
                "meta": {
                    "active_profile_id": active.id if active else "",
                    "active_profile_name": active.name if active else "MemT",
                },
            }
        ]
        for p in cfg.model_profiles:
            data.append(
                {
                    "id": p.id,
                    "object": "model",
                    "created": now,
                    "owned_by": "memt-harness",
                    "meta": {
                        "name": p.name,
                        "server_url": p.server_url,
                        "template_family": p.template_family,
                        "ctx_size": p.launch.ctx_size,
                    },
                }
            )
        return {"object": "list", "data": data}

    async def _maybe_commit(
        self,
        *,
        cfg: HarnessConfig,
        profile: ModelProfile | None,
        server_url: str,
        slot_id: int,
        allow_commit: bool,
        user_text: str,
        image_count: int,
        assistant_text: str,
        tool_digests: list[ToolResult],
        saw_tool_calls: bool,
        finish_reason: str | None,
    ) -> None:
        if saw_tool_calls or finish_reason == "tool_calls":
            self.stats.skipped_tool_turns += 1
            return
        if not allow_commit or not cfg.proxy_auto_commit:
            return
        if not user_text.strip() or not assistant_text.strip():
            return

        sig = f"{server_url}|{slot_id}|{user_text[:200]}|{assistant_text[:200]}"
        async with self._commit_lock:
            if sig == self._last_commit_sig:
                return
            client = LlamaServerClient(server_url)
            try:
                status = await client.get_status()
                if not status.connected or not status.memt_enabled:
                    return
                pref = profile.template_family if profile else "auto"
                fam = resolve_template_family(
                    pref if pref != "auto" else None,
                    detected=status.template_family,
                    is_qwen4_template=status.is_qwen4_template,
                )
                payload = await prepare_commit_payload(
                    user_text=user_text,
                    image_count=image_count,
                    final_reply=assistant_text,
                    tool_results=tool_digests,
                    template_family=fam,
                    commit_mode=cfg.commit_mode,
                    max_chars=cfg.commit_max_chars,
                    client=client,
                    slot_id=slot_id,
                )
                t0 = time.perf_counter()
                await client.commit_turn(prompt=payload.raw_prompt, slot_id=slot_id)
                self.stats.auto_commits += 1
                self.stats.last_commit_ms = int((time.perf_counter() - t0) * 1000)
                self.stats.last_model = profile.name if profile else status.model_name
                self.stats.last_user_summary = payload.user_summary
                self.stats.last_assistant_summary = payload.assistant_summary
                self.stats.last_error = None
                self.stats.last_commit_at = time.time()
                self._last_commit_sig = sig
            except Exception as exc:
                self.stats.last_error = str(exc)

    async def proxy_non_streaming(
        self,
        *,
        cfg: HarnessConfig,
        body: dict[str, Any],
        allow_commit: bool = True,
        slot_override: int | None = None,
    ) -> tuple[int, dict[str, Any]]:
        self.stats.total_requests += 1
        profile, server_url = self.resolve_profile(cfg, body.get("model"))
        slot_id = slot_override if slot_override is not None else int(body.get("id_slot", cfg.slot_id))

        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        user_text, image_count, tool_digests = extract_latest_turn_context(messages)

        forward_body = dict(body)
        forward_body["stream"] = False
        forward_body["memt_commit"] = False
        forward_body.setdefault("id_slot", slot_id)

        async with httpx.AsyncClient(base_url=server_url, timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            resp = await client.post("/v1/chat/completions", json=forward_body)
            try:
                data = resp.json()
            except Exception:
                return resp.status_code, {"error": {"message": resp.text}}

        if resp.status_code == 200 and isinstance(data, dict):
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                c0 = choices[0]
                msg = c0.get("message") or {}
                assistant_text = str(msg.get("content") or "")
                saw_tool_calls = bool(msg.get("tool_calls"))
                finish_reason = c0.get("finish_reason")
                await self._maybe_commit(
                    cfg=cfg,
                    profile=profile,
                    server_url=server_url,
                    slot_id=slot_id,
                    allow_commit=allow_commit,
                    user_text=user_text,
                    image_count=image_count,
                    assistant_text=assistant_text,
                    tool_digests=tool_digests,
                    saw_tool_calls=saw_tool_calls,
                    finish_reason=finish_reason,
                )

        return resp.status_code, data

    async def proxy_streaming(
        self,
        *,
        cfg: HarnessConfig,
        body: dict[str, Any],
        allow_commit: bool = True,
        slot_override: int | None = None,
    ) -> AsyncIterator[bytes]:
        self.stats.total_requests += 1
        profile, server_url = self.resolve_profile(cfg, body.get("model"))
        slot_id = slot_override if slot_override is not None else int(body.get("id_slot", cfg.slot_id))

        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        user_text, image_count, tool_digests = extract_latest_turn_context(messages)

        forward_body = dict(body)
        forward_body["stream"] = True
        forward_body["memt_commit"] = False
        forward_body.setdefault("id_slot", slot_id)

        assistant_parts: list[str] = []
        saw_tool_calls = False
        finish_reason: str | None = None

        async with httpx.AsyncClient(base_url=server_url, timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            async with client.stream("POST", "/v1/chat/completions", json=forward_body) as resp:
                if resp.status_code != 200:
                    err_bytes = await resp.aread()
                    yield err_bytes
                    return

                async for raw_line in resp.aiter_lines():
                    yield (raw_line + "\n").encode("utf-8")
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if not payload_str or payload_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    if isinstance(delta.get("content"), str) and delta["content"]:
                        assistant_parts.append(delta["content"])
                    if delta.get("tool_calls"):
                        saw_tool_calls = True

        # Trigger dilution-free commit right after the final non-tool assistant turn finishes
        await self._maybe_commit(
            cfg=cfg,
            profile=profile,
            server_url=server_url,
            slot_id=slot_id,
            allow_commit=allow_commit,
            user_text=user_text,
            image_count=image_count,
            assistant_text="".join(assistant_parts),
            tool_digests=tool_digests,
            saw_tool_calls=saw_tool_calls,
            finish_reason=finish_reason,
        )
