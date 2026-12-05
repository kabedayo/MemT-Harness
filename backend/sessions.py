from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


DEFAULT_SESSIONS_DIR = Path.home() / ".memt-harness" / "sessions"
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class SessionSummary(BaseModel):
    id: str
    title: str
    workspace_dir: str = ""
    profile_id: str = ""
    created_at: float
    updated_at: float
    message_count: int = 0
    has_summary: bool = False
    has_handover: bool = False
    memory_slot_id: str = ""


class SessionRecord(SessionSummary):
    turns: list[dict[str, Any]] = Field(default_factory=list)
    recent_turns: list[dict[str, str]] = Field(default_factory=list)
    plan_steps: list[dict[str, Any]] = Field(default_factory=list)
    # このセッションの引き継ぎ要約（後継セッション作成時に生成され、このセッションに紐づけて保存される）
    summary: str = ""
    # このセッションが作成時に前セッションから引き継いだ要約（冒頭コンテキストへ差し込まれる）
    handover_summary: str = ""


def derive_title_from_turns(turns: list[dict[str, Any]], fallback: str = "新しいチャット") -> str:
    for t in turns:
        if t.get("role") == "user":
            raw = str(t.get("text") or "").strip()
            if raw:
                first_line = raw.splitlines()[0].strip()
                return first_line[:32] + ("…" if len(first_line) > 32 else "")
            if t.get("images"):
                return "画像を含むチャット"
    return fallback


def make_search_excerpt(text: str, query_folded: str, *, before: int = 40, after: int = 90) -> str:
    """一致箇所の前後を切り出した抜粋を作る（改行・連続空白は1つの空白へ畳む）。"""
    flat = " ".join(str(text).split())
    idx = flat.casefold().find(query_folded)
    if idx < 0:
        return flat[: before + after] + ("…" if len(flat) > before + after else "")
    start = max(0, idx - before)
    end = min(len(flat), idx + len(query_folded) + after)
    excerpt = flat[start:end]
    if start > 0:
        excerpt = "…" + excerpt
    if end < len(flat):
        excerpt += "…"
    return excerpt


class SessionStore:
    def __init__(self, sessions_dir: Path = DEFAULT_SESSIONS_DIR) -> None:
        self._dir = sessions_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    @property
    def workspaces_dir(self) -> Path:
        """セッション専用ワークスペースの置き場（sessions フォルダの兄弟）。"""
        return self._dir.parent / "workspaces"

    def allocate_workspace(self, session_id: str) -> str:
        """セッション専用ワークスペースを作成（既存ならそのまま）してパスを返す。"""
        if not SAFE_ID_RE.match(session_id):
            raise ValueError(f"不正なセッション ID です: {session_id}")
        p = self.workspaces_dir / session_id
        p.mkdir(parents=True, exist_ok=True)
        return str(p)

    def _path(self, session_id: str) -> Path:
        if not SAFE_ID_RE.match(session_id):
            raise ValueError(f"不正なセッション ID です: {session_id}")
        return self._dir / f"{session_id}.json"

    def _write_record(self, rec: SessionRecord) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        target = self._path(rec.id)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(target)

    def create(
        self,
        *,
        title: str = "新しいチャット",
        workspace_dir: str = "",
        profile_id: str = "",
    ) -> SessionRecord:
        now = time.time()
        rec = SessionRecord(
            id=f"chat-{int(now)}-{uuid.uuid4().hex[:6]}",
            title=title.strip() or "新しいチャット",
            workspace_dir=workspace_dir,
            profile_id=profile_id,
            created_at=now,
            updated_at=now,
            message_count=0,
            turns=[],
            recent_turns=[],
            plan_steps=[],
        )
        self._write_record(rec)
        return rec

    def get(self, session_id: str) -> SessionRecord | None:
        try:
            p = self._path(session_id)
        except ValueError:
            return None
        if not p.exists():
            return None
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            return SessionRecord(**raw)
        except Exception:
            return None

    def list_summaries(self, limit: int = 100) -> list[SessionSummary]:
        if not self._dir.exists():
            return []
        items: list[SessionSummary] = []
        for p in self._dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                turns = raw.get("turns") if isinstance(raw.get("turns"), list) else []
                items.append(
                    SessionSummary(
                        id=str(raw.get("id") or p.stem),
                        title=str(raw.get("title") or "無題のチャット"),
                        workspace_dir=str(raw.get("workspace_dir") or ""),
                        profile_id=str(raw.get("profile_id") or ""),
                        created_at=float(raw.get("created_at") or p.stat().st_mtime),
                        updated_at=float(raw.get("updated_at") or p.stat().st_mtime),
                        message_count=int(raw.get("message_count", len(turns))),
                        has_summary=bool(str(raw.get("summary") or "").strip()),
                        has_handover=bool(str(raw.get("handover_summary") or "").strip()),
                        memory_slot_id=str(raw.get("memory_slot_id") or ""),
                    )
                )
            except Exception:
                continue
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items[:limit]

    def search(
        self,
        query: str,
        *,
        limit: int = 30,
        per_session_matches: int = 3,
    ) -> list[dict[str, Any]]:
        """全セッションのタイトルとメッセージ本文を全文検索する。

        大文字小文字を区別しない部分一致。新しいセッション順に、
        セッション情報と一致メッセージの抜粋（最大 per_session_matches 件）を返す。
        """
        q = (query or "").strip().casefold()
        if not q:
            return []
        results: list[dict[str, Any]] = []
        for summary in self.list_summaries(limit=500):
            rec = self.get(summary.id)
            if rec is None:
                continue
            matches: list[dict[str, Any]] = []
            if q in rec.title.casefold():
                matches.append(
                    {"role": "title", "excerpt": make_search_excerpt(rec.title, q)}
                )
            for idx, turn in enumerate(rec.turns):
                if len(matches) >= per_session_matches:
                    break
                text = str(turn.get("text") or "")
                if not text:
                    continue
                if q in text.casefold():
                    matches.append(
                        {
                            "role": str(turn.get("role") or ""),
                            "turn_index": idx,
                            "excerpt": make_search_excerpt(text, q),
                        }
                    )
            if matches:
                results.append(
                    {
                        "session_id": rec.id,
                        "title": rec.title,
                        "created_at": rec.created_at,
                        "updated_at": rec.updated_at,
                        "message_count": rec.message_count,
                        "matches": matches,
                    }
                )
            if len(results) >= limit:
                break
        return results

    def save_full(
        self,
        session_id: str,
        *,
        turns: list[dict[str, Any]],
        plan_steps: list[dict[str, Any]] | None = None,
        recent_turns: list[dict[str, str]] | None = None,
        title: str | None = None,
        workspace_dir: str | None = None,
        profile_id: str | None = None,
    ) -> SessionRecord:
        existing = self.get(session_id)
        now = time.time()
        if existing is None:
            existing = SessionRecord(
                id=session_id,
                title=title or derive_title_from_turns(turns),
                workspace_dir=workspace_dir or "",
                profile_id=profile_id or "",
                created_at=now,
                updated_at=now,
            )

        next_title = title.strip() if isinstance(title, str) and title.strip() else existing.title
        if next_title == "新しいチャット" and turns:
            next_title = derive_title_from_turns(turns, fallback=next_title)

        existing.title = next_title
        existing.turns = turns
        existing.message_count = len(turns)
        existing.updated_at = now
        if plan_steps is not None:
            existing.plan_steps = plan_steps
        if recent_turns is not None:
            existing.recent_turns = recent_turns[-20:]
        if workspace_dir is not None:
            existing.workspace_dir = workspace_dir
        if profile_id is not None:
            existing.profile_id = profile_id

        self._write_record(existing)
        return existing

    def rename(self, session_id: str, title: str) -> SessionRecord | None:
        rec = self.get(session_id)
        if rec is None:
            return None
        clean = title.strip()
        if not clean:
            raise ValueError("チャット名を入力してください")
        rec.title = clean[:80]
        rec.updated_at = time.time()
        self._write_record(rec)
        return rec

    def delete(self, session_id: str) -> bool:
        try:
            p = self._path(session_id)
        except ValueError:
            return False
        if not p.exists():
            return False
        p.unlink()
        return True

    def latest_with_messages(self, exclude_id: str | None = None) -> SessionRecord | None:
        """メッセージのある直近のセッション（updated_at 降順の先頭、exclude_id を除く）を返す。"""
        for summary in self.list_summaries():
            if summary.message_count <= 0:
                continue
            if exclude_id is not None and summary.id == exclude_id:
                continue
            rec = self.get(summary.id)
            if rec is not None and rec.turns:
                return rec
        return None

    def set_summary(self, session_id: str, summary: str) -> SessionRecord | None:
        """セッションの引き継ぎ要約を保存する（updated_at は並び順維持のため変更しない）。"""
        rec = self.get(session_id)
        if rec is None:
            return None
        rec.summary = summary
        rec.has_summary = bool(summary.strip())
        self._write_record(rec)
        return rec

    def set_handover(self, session_id: str, handover_summary: str) -> SessionRecord | None:
        """セッションが前セッションから引き継いだ要約を保存する（updated_at は変更しない）。"""
        rec = self.get(session_id)
        if rec is None:
            return None
        rec.handover_summary = handover_summary
        rec.has_handover = bool(handover_summary.strip())
        self._write_record(rec)
        return rec

    def set_workspace_dir(self, session_id: str, workspace_dir: str) -> SessionRecord | None:
        """セッションのワークスペースを記録する（updated_at は変更しない）。"""
        rec = self.get(session_id)
        if rec is None:
            return None
        if rec.workspace_dir == workspace_dir:
            return rec
        rec.workspace_dir = workspace_dir
        self._write_record(rec)
        return rec

    def set_memory_slot(self, session_id: str, memory_slot_id: str) -> SessionRecord | None:
        """セッションが使用した記憶スロット ID を記録する（updated_at は変更しない）。"""
        rec = self.get(session_id)
        if rec is None:
            return None
        if rec.memory_slot_id == memory_slot_id:
            return rec
        rec.memory_slot_id = memory_slot_id
        self._write_record(rec)
        return rec
