from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx


@dataclass
class ServerStatus:
    connected: bool
    server_url: str
    model_name: str = "MemT"
    total_slots: int = 1
    n_ctx: int | None = None
    supports_tools: bool = True
    template_family: str = "qwen4"  # "qwen4" | "qwen3" | "gemma"
    is_qwen4_template: bool = True
    vision_enabled: bool = False
    memt_enabled: bool = False
    persist_configured: bool = False
    persist_enabled: bool = False
    state_file: str = ""
    ledger: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "server_url": self.server_url,
            "model_name": self.model_name,
            "total_slots": self.total_slots,
            "n_ctx": self.n_ctx,
            "supports_tools": self.supports_tools,
            "template_family": self.template_family,
            "is_qwen4_template": self.is_qwen4_template,
            "vision_enabled": self.vision_enabled,
            "memt_enabled": self.memt_enabled,
            "persist_configured": self.persist_configured,
            "persist_enabled": self.persist_enabled,
            "state_file": self.state_file,
            "ledger": self.ledger,
            "error": self.error,
        }


@dataclass
class StreamEvent:
    kind: str  # "content" | "reasoning" | "tool_call_delta" | "done"
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None


def _parse_short_model_name(raw: str | None) -> str:
    if not raw:
        return "MemT"
    base = re.split(r"[\\/]", raw)[-1] or raw
    base = re.sub(r"\.gguf$", "", base, flags=re.IGNORECASE)
    base = re.sub(r"-(?:UD-)?(?:IQ\d+_[^-]+|Q\d+_[^-]+|F16|BF16).*$", "", base, flags=re.IGNORECASE)
    return base or "MemT"


class LlamaServerClient:
    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _client(self, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout or self.timeout, connect=10.0),
        )

    async def get_status(self) -> ServerStatus:
        status = ServerStatus(connected=False, server_url=self.base_url)
        try:
            async with self._client(timeout=10.0) as client:
                health = await client.get("/health")
                if health.status_code != 200:
                    status.error = f"/health HTTP {health.status_code}: {health.text[:200]}"
                    return status

                status.connected = True

                # /props
                try:
                    props_resp = await client.get("/props")
                    if props_resp.status_code == 200:
                        props = props_resp.json()
                        if isinstance(props.get("total_slots"), int) and props["total_slots"] >= 1:
                            status.total_slots = props["total_slots"]
                        dgs = props.get("default_generation_settings") or {}
                        if isinstance(dgs.get("n_ctx"), int) and dgs["n_ctx"] > 0:
                            status.n_ctx = dgs["n_ctx"]
                        caps = props.get("chat_template_caps") or {}
                        if "supports_tools" in caps:
                            status.supports_tools = bool(caps.get("supports_tools"))
                        raw_name = props.get("model_alias") or props.get("model_path") or ""
                        status.model_name = _parse_short_model_name(str(raw_name))
                        tmpl = str(props.get("chat_template") or "")
                        hint = str(raw_name).lower()
                        if "<start_of_turn>" in tmpl or "gemma" in hint:
                            status.template_family = "gemma"
                            status.is_qwen4_template = False
                        elif "qwen4" in hint or "Reasoning effort is set to off" in tmpl:
                            status.template_family = "qwen4"
                            status.is_qwen4_template = True
                        else:
                            status.template_family = "qwen3"
                            status.is_qwen4_template = False
                        modalities = props.get("modalities") or {}
                        status.vision_enabled = bool(modalities.get("vision", False))
                except Exception:
                    pass

                # /memt/persist
                try:
                    p_resp = await client.get("/memt/persist")
                    if p_resp.status_code == 200:
                        p = p_resp.json()
                        status.memt_enabled = True
                        status.persist_configured = bool(p.get("configured", False))
                        status.persist_enabled = bool(p.get("enabled", False))
                        status.state_file = str(p.get("state_file") or "")
                    elif p_resp.status_code == 501:
                        status.memt_enabled = False
                except Exception:
                    pass

                # /memt/ledger
                try:
                    l_resp = await client.get("/memt/ledger")
                    if l_resp.status_code == 200:
                        status.ledger = l_resp.json()
                except Exception:
                    pass

                return status
        except Exception as exc:
            status.connected = False
            status.error = f"サーバー未接続 ({self.base_url}): {exc}"
            return status

    async def stream_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        slot_id: int,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        repeat_penalty: float | None = None,
        presence_penalty: float | None = None,
        frequency_penalty: float | None = None,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        parallel_tool_calls: bool = True,
        cache_prompt: bool = True,
        memt_read: bool | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "timings_per_token": True,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "id_slot": slot_id,
            "memt_commit": False,
            "cache_prompt": cache_prompt,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        # サンプリングの追加項目は、指定された（None でない）ものだけを送る。
        # 送らなければ llama-server 側の既定が使われる（従来の挙動）。
        for _key, _value in (
            ("top_p", top_p),
            ("top_k", top_k),
            ("repeat_penalty", repeat_penalty),
            ("presence_penalty", presence_penalty),
            ("frequency_penalty", frequency_penalty),
        ):
            if _value is not None:
                payload[_key] = _value
        if memt_read is not None:
            payload["memt_read"] = memt_read
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
            payload["parallel_tool_calls"] = parallel_tool_calls

        accumulated_tool_calls: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None

        async with self._client(timeout=self.timeout) as client:
            async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    detail = body.decode("utf-8", errors="replace")
                    raise RuntimeError(f"/v1/chat/completions HTTP {resp.status_code}: {detail}")

                async for raw_line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("Aborted by user")
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    if isinstance(chunk.get("timings"), dict):
                        timings = chunk["timings"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]

                    delta = choice.get("delta") or {}
                    reasoning = delta.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        yield StreamEvent(kind="reasoning", text=reasoning, timings=timings)

                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        yield StreamEvent(kind="content", text=content, timings=timings)

                    tc_deltas = delta.get("tool_calls")
                    if isinstance(tc_deltas, list):
                        for tc in tc_deltas:
                            idx = int(tc.get("index", 0))
                            entry = accumulated_tool_calls.setdefault(
                                idx,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc.get("id"):
                                entry["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += str(fn["arguments"])
                        yield StreamEvent(kind="tool_call_delta")

        ordered_tcs = [accumulated_tool_calls[k] for k in sorted(accumulated_tool_calls.keys())]
        for i, tc in enumerate(ordered_tcs):
            if not tc["id"]:
                tc["id"] = f"call_{i}"
        yield StreamEvent(
            kind="done",
            tool_calls=ordered_tcs,
            finish_reason=finish_reason,
            usage=usage,
            timings=timings,
        )

    async def complete_once(
        self,
        *,
        prompt: str,
        slot_id: int,
        max_tokens: int = 220,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> str:
        payload = {
            "prompt": prompt,
            "memt_commit": False,
            "id_slot": slot_id,
            "n_predict": max_tokens,
            "temperature": temperature,
            "cache_prompt": False,
            "stream": False,
            "stop": stop or ["<|im_end|>"],
        }
        async with self._client(timeout=120.0) as client:
            resp = await client.post("/completion", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"/completion HTTP {resp.status_code}: {resp.text}")
            data = resp.json()
            return str(data.get("content") or "").strip()

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "memt_commit": True,
            "id_slot": slot_id,
            "cache_prompt": False,
        }
        async with self._client(timeout=120.0) as client:
            resp = await client.post("/completion", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"memt_commit HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def get_ledger(self) -> dict[str, Any]:
        async with self._client(timeout=10.0) as client:
            resp = await client.get("/memt/ledger")
            if resp.status_code != 200:
                raise RuntimeError(f"GET /memt/ledger HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def mutate_ledger(self, payload: dict[str, Any]) -> dict[str, Any]:
        async with self._client(timeout=10.0) as client:
            resp = await client.post("/memt/ledger", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"POST /memt/ledger HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def clear_ledger(self) -> dict[str, Any]:
        async with self._client(timeout=10.0) as client:
            resp = await client.delete("/memt/ledger")
            if resp.status_code != 200:
                raise RuntimeError(f"DELETE /memt/ledger HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def set_persist(self, enabled: bool) -> dict[str, Any]:
        async with self._client(timeout=10.0) as client:
            resp = await client.post("/memt/persist", json={"enabled": enabled})
            if resp.status_code != 200:
                raise RuntimeError(f"POST /memt/persist HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def download_state(self, slot_id: int) -> bytes:
        async with self._client(timeout=60.0) as client:
            resp = await client.get("/memt/state", params={"id_slot": slot_id})
            if resp.status_code != 200:
                raise RuntimeError(f"GET /memt/state HTTP {resp.status_code}: {resp.text}")
            return resp.content

    async def upload_state(self, slot_id: int, data: bytes) -> dict[str, Any]:
        async with self._client(timeout=60.0) as client:
            resp = await client.post(
                "/memt/state",
                params={"id_slot": slot_id},
                content=data,
                headers={"Content-Type": "application/octet-stream"},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"POST /memt/state HTTP {resp.status_code}: {resp.text}")
            return resp.json()

    async def reset_state(self, slot_id: int) -> dict[str, Any]:
        async with self._client(timeout=30.0) as client:
            resp = await client.delete("/memt/state", params={"id_slot": slot_id})
            if resp.status_code != 200:
                raise RuntimeError(f"DELETE /memt/state HTTP {resp.status_code}: {resp.text}")
            return resp.json()
