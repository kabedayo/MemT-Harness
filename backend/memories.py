from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


STATE_FILENAME = "state.gguf"
LEDGER_FILENAME = "state.gguf.ledger.json"


class MemorySlot(BaseModel):
    id: str
    name: str
    folder: str
    profile_id: str
    created_at: float
    last_used_at: float
    size_bytes: int = 0
    note: str = ""
    trashed: bool = False
    trashed_at: float | None = None
    migrated_from: str = ""


class MemoryRegistryData(BaseModel):
    version: int = 1
    slots: list[MemorySlot] = Field(default_factory=list)
    active_by_profile: dict[str, str] = Field(default_factory=dict)


_FOLDER_UNSAFE_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def sanitize_folder_name(name: str, fallback: str) -> str:
    s = _FOLDER_UNSAFE_RE.sub("_", name or "")
    s = s.strip().strip(".").strip()
    if len(s) > 64:
        s = s[:64].strip()
    return s or fallback


class MemoryRegistry:
    """記憶スロットのレジストリ（~/.memt-harness/memories.json + memories/ フォルダ群）。"""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.registry_path = self.base_dir / "memories.json"
        self.memories_dir = self.base_dir / "memories"
        self.trash_dir = self.base_dir / "memories-trash"
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.memories_dir.mkdir(parents=True, exist_ok=True)
        self._data = self._load()

    # --- persistence -----------------------------------------------------
    def _load(self) -> MemoryRegistryData:
        if self.registry_path.exists():
            try:
                return MemoryRegistryData(**json.loads(self.registry_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        return MemoryRegistryData()

    def _save(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(self._data.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.registry_path)

    # --- paths -----------------------------------------------------------
    def slot_dir(self, slot: MemorySlot) -> Path:
        root = self.trash_dir if slot.trashed else self.memories_dir
        return root / slot.folder

    def state_path(self, slot: MemorySlot) -> Path:
        return self.slot_dir(slot) / STATE_FILENAME

    def ledger_path(self, slot: MemorySlot) -> Path:
        return self.slot_dir(slot) / LEDGER_FILENAME

    # --- queries ---------------------------------------------------------
    def list_slots(self, include_trashed: bool = True) -> list[MemorySlot]:
        slots = [s for s in self._data.slots if include_trashed or not s.trashed]
        return sorted(slots, key=lambda s: s.last_used_at, reverse=True)

    def get(self, slot_id: str) -> MemorySlot | None:
        return next((s for s in self._data.slots if s.id == slot_id), None)

    def active_map(self) -> dict[str, str]:
        return dict(self._data.active_by_profile)

    def active_for_profile(self, profile_id: str) -> MemorySlot | None:
        slot_id = self._data.active_by_profile.get(profile_id)
        if not slot_id:
            return None
        slot = self.get(slot_id)
        if slot is None or slot.trashed:
            return None
        return slot

    # --- helpers ---------------------------------------------------------
    def _folder_taken(self, folder: str, *, exclude_slot_id: str | None = None) -> bool:
        return any(s.folder == folder and s.id != exclude_slot_id for s in self._data.slots)

    def _unique_folder(self, desired: str, *, exclude_slot_id: str | None = None) -> str:
        candidate = desired
        n = 2
        while self._folder_taken(candidate, exclude_slot_id=exclude_slot_id):
            candidate = f"{desired}-{n}"
            n += 1
        return candidate

    def _refresh_size(self, slot: MemorySlot) -> None:
        d = self.slot_dir(slot)
        total = 0
        if d.exists():
            for f in d.iterdir():
                if f.is_file():
                    try:
                        total += f.stat().st_size
                    except OSError:
                        pass
        slot.size_bytes = total

    def refresh_sizes(self) -> None:
        for slot in self._data.slots:
            self._refresh_size(slot)
        self._save()

    # --- operations ------------------------------------------------------
    def create(
        self,
        *,
        name: str,
        profile_id: str,
        note: str = "",
        source: MemorySlot | None = None,
    ) -> MemorySlot:
        now = time.time()
        slot_id = f"mem-{int(now)}-{uuid.uuid4().hex[:6]}"
        clean_name = (name or "").strip() or "無名の記憶"
        folder = self._unique_folder(sanitize_folder_name(clean_name, slot_id))
        slot = MemorySlot(
            id=slot_id,
            name=clean_name,
            folder=folder,
            profile_id=profile_id,
            created_at=now,
            last_used_at=now,
            note=note,
        )
        dest = self.memories_dir / folder
        dest.mkdir(parents=True, exist_ok=True)
        if source is not None:
            src_dir = self.slot_dir(source)
            if src_dir.exists():
                for f in src_dir.iterdir():
                    if f.is_file():
                        shutil.copy2(f, dest / f.name)
        self._data.slots.append(slot)
        self._refresh_size(slot)
        self._save()
        return slot

    def duplicate(self, slot_id: str, *, name: str | None = None) -> MemorySlot:
        source = self.get(slot_id)
        if source is None:
            raise ValueError(f"記憶スロットが見つかりません: {slot_id}")
        if source.trashed:
            raise ValueError("ゴミ箱にある記憶は複製できません")
        return self.create(
            name=name or f"{source.name} のコピー",
            profile_id=source.profile_id,
            note=source.note,
            source=source,
        )

    def rename(self, slot_id: str, new_name: str) -> MemorySlot:
        slot = self.get(slot_id)
        if slot is None:
            raise ValueError(f"記憶スロットが見つかりません: {slot_id}")
        clean = (new_name or "").strip()
        if not clean:
            raise ValueError("記憶の名前を入力してください")
        new_folder = self._unique_folder(
            sanitize_folder_name(clean, slot.id), exclude_slot_id=slot.id
        )
        if new_folder != slot.folder:
            old_dir = self.slot_dir(slot)
            root = self.trash_dir if slot.trashed else self.memories_dir
            new_dir = root / new_folder
            if old_dir.exists():
                old_dir.rename(new_dir)
            else:
                new_dir.mkdir(parents=True, exist_ok=True)
            slot.folder = new_folder
        slot.name = clean
        self._save()
        return slot

    def update_note(self, slot_id: str, note: str) -> MemorySlot:
        slot = self.get(slot_id)
        if slot is None:
            raise ValueError(f"記憶スロットが見つかりません: {slot_id}")
        slot.note = note
        self._save()
        return slot

    def trash(self, slot_id: str) -> MemorySlot:
        slot = self.get(slot_id)
        if slot is None:
            raise ValueError(f"記憶スロットが見つかりません: {slot_id}")
        if slot.trashed:
            return slot
        if self._data.active_by_profile.get(slot.profile_id) == slot.id:
            raise ValueError(
                "アクティブな記憶はゴミ箱へ移せません。先に別の記憶へ切り替えてください"
            )
        src = self.slot_dir(slot)
        self.trash_dir.mkdir(parents=True, exist_ok=True)
        if src.exists():
            src.rename(self.trash_dir / slot.folder)
        slot.trashed = True
        slot.trashed_at = time.time()
        self._refresh_size(slot)
        self._save()
        return slot

    def restore(self, slot_id: str) -> MemorySlot:
        slot = self.get(slot_id)
        if slot is None:
            raise ValueError(f"記憶スロットが見つかりません: {slot_id}")
        if not slot.trashed:
            return slot
        src = self.slot_dir(slot)  # ゴミ箱側
        if self._folder_taken(slot.folder, exclude_slot_id=slot.id):
            slot.folder = self._unique_folder(slot.folder, exclude_slot_id=slot.id)
        dest = self.memories_dir / slot.folder
        if src.exists():
            src.rename(dest)
        else:
            dest.mkdir(parents=True, exist_ok=True)
        slot.trashed = False
        slot.trashed_at = None
        self._refresh_size(slot)
        self._save()
        return slot

    def delete_permanently(self, slot_id: str) -> bool:
        slot = self.get(slot_id)
        if slot is None:
            return False
        if not slot.trashed:
            raise ValueError("ゴミ箱にある記憶だけ完全削除できます")
        d = self.slot_dir(slot)
        if d.exists():
            shutil.rmtree(d)
        self._data.slots = [s for s in self._data.slots if s.id != slot_id]
        self._save()
        return True

    def set_active(self, profile_id: str, slot_id: str) -> MemorySlot:
        slot = self.get(slot_id)
        if slot is None:
            raise ValueError(f"記憶スロットが見つかりません: {slot_id}")
        if slot.trashed:
            raise ValueError("ゴミ箱にある記憶はアクティブにできません")
        if slot.profile_id != profile_id:
            raise ValueError("記憶スロットの対象プロファイルが一致しません")
        self._data.active_by_profile[profile_id] = slot_id
        slot.last_used_at = time.time()
        self._refresh_size(slot)
        self._save()
        return slot

    # --- migration -------------------------------------------------------
    def migrate_from_profiles(self, profiles: list[Any]) -> list[str]:
        """既存プロファイルの state_file を初回だけスロットとして取り込む（コピー）。

        元ファイルは消さない。移行した（または移行済みの）プロファイル ID の一覧を返す。
        """
        migrated: list[str] = []
        for profile in profiles:
            launch = getattr(profile, "launch", None)
            state_file = str(getattr(launch, "state_file", "") or "").strip()
            if not state_file:
                continue
            if any(s.migrated_from == state_file for s in self._data.slots):
                migrated.append(profile.id)
                continue
            src = Path(state_file).expanduser()
            if not src.exists():
                continue
            slot = self.create(
                name=str(getattr(profile, "name", "") or profile.id),
                profile_id=profile.id,
                note="既存の状態ファイルから自動移行",
            )
            shutil.copy2(src, self.state_path(slot))
            ledger_src = Path(str(src) + ".ledger.json")
            if ledger_src.exists():
                shutil.copy2(ledger_src, self.ledger_path(slot))
            slot.migrated_from = state_file
            self._refresh_size(slot)
            if profile.id not in self._data.active_by_profile:
                self._data.active_by_profile[profile.id] = slot.id
            self._save()
            migrated.append(profile.id)
        return migrated
