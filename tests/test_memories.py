from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.config import ConfigManager, ModelProfile, ServerLaunchConfig
from backend.memories import MemoryRegistry
from backend.sessions import SessionStore


def _registry(tmp_path: Path) -> MemoryRegistry:
    return MemoryRegistry(tmp_path / "home")


def test_registry_create_duplicate_rename(tmp_path: Path) -> None:
    reg = _registry(tmp_path)
    slot = reg.create(name="メイン記憶", profile_id="p1")
    assert (tmp_path / "home" / "memories" / slot.folder).is_dir()
    assert slot.folder == "メイン記憶"

    # 状態ファイルを用意して複製すると中身もコピーされる
    reg.state_path(slot).write_bytes(b"STATE-DATA")
    reg.ledger_path(slot).write_text('{"items": []}', encoding="utf-8")
    dup = reg.duplicate(slot.id)
    assert dup.id != slot.id
    assert reg.state_path(dup).read_bytes() == b"STATE-DATA"
    assert reg.ledger_path(dup).exists()
    assert dup.profile_id == "p1"

    # リネームはフォルダ名にも連動する
    renamed = reg.rename(slot.id, "仕事用/記憶")
    assert renamed.name == "仕事用/記憶"
    assert "/" not in renamed.folder
    assert not (tmp_path / "home" / "memories" / "メイン記憶").exists()
    assert (tmp_path / "home" / "memories" / renamed.folder).is_dir()
    assert reg.state_path(renamed).read_bytes() == b"STATE-DATA"

    # レジストリが再読込でも保持される
    reg2 = _registry(tmp_path)
    assert reg2.get(slot.id) is not None
    assert reg2.get(slot.id).name == "仕事用/記憶"  # type: ignore[union-attr]


def test_registry_trash_restore_delete(tmp_path: Path) -> None:
    reg = _registry(tmp_path)
    slot = reg.create(name="捨てる記憶", profile_id="p1")
    reg.state_path(slot).write_bytes(b"X")

    trashed = reg.trash(slot.id)
    assert trashed.trashed is True
    assert not (tmp_path / "home" / "memories" / slot.folder).exists()
    assert (tmp_path / "home" / "memories-trash" / slot.folder / "state.gguf").exists()

    restored = reg.restore(slot.id)
    assert restored.trashed is False
    assert (tmp_path / "home" / "memories" / slot.folder / "state.gguf").exists()

    # 完全削除はゴミ箱にあるものだけ
    with pytest.raises(ValueError):
        reg.delete_permanently(slot.id)
    reg.trash(slot.id)
    assert reg.delete_permanently(slot.id) is True
    assert reg.get(slot.id) is None
    assert not (tmp_path / "home" / "memories-trash" / slot.folder).exists()


def test_registry_active_and_trash_guard(tmp_path: Path) -> None:
    reg = _registry(tmp_path)
    a = reg.create(name="A", profile_id="p1")
    b = reg.create(name="B", profile_id="p1")
    other = reg.create(name="他モデル用", profile_id="p2")

    reg.set_active("p1", a.id)
    assert reg.active_for_profile("p1").id == a.id  # type: ignore[union-attr]
    assert reg.active_for_profile("p2") is None

    # アクティブな記憶はゴミ箱へ移せない
    with pytest.raises(ValueError):
        reg.trash(a.id)

    # プロファイルが違うスロットはそのプロファイルのアクティブにできない
    with pytest.raises(ValueError):
        reg.set_active("p1", other.id)

    reg.set_active("p1", b.id)
    assert reg.active_for_profile("p1").id == b.id  # type: ignore[union-attr]
    # 切り替え後は元のスロットをゴミ箱へ移せる
    reg.trash(a.id)
    assert reg.get(a.id).trashed is True  # type: ignore[union-attr]


def test_migration_from_profiles(tmp_path: Path) -> None:
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    state = legacy_dir / "old_state.gguf"
    state.write_bytes(b"LEGACY-STATE")
    ledger = Path(str(state) + ".ledger.json")
    ledger.write_text('{"items": [{"id": 1, "text": "残件", "status": "pending"}]}', encoding="utf-8")

    profile = ModelProfile(
        id="qwen4-test",
        name="Qwen4 Test",
        server_url="http://127.0.0.1:18096",
        template_family="qwen4",
        launch=ServerLaunchConfig(state_file=str(state)),
    )
    empty_profile = ModelProfile(
        id="no-state",
        name="No State",
        launch=ServerLaunchConfig(state_file=str(tmp_path / "missing.gguf")),
    )

    reg = _registry(tmp_path)
    migrated = reg.migrate_from_profiles([profile, empty_profile])
    assert migrated == ["qwen4-test"]

    slots = reg.list_slots()
    assert len(slots) == 1
    slot = slots[0]
    assert slot.profile_id == "qwen4-test"
    assert slot.migrated_from == str(state)
    assert reg.state_path(slot).read_bytes() == b"LEGACY-STATE"
    assert reg.ledger_path(slot).exists()
    assert reg.active_for_profile("qwen4-test").id == slot.id  # type: ignore[union-attr]
    # 元ファイルは消されない
    assert state.exists() and ledger.exists()

    # 二回目の移行では増えない（冪等）
    assert reg.migrate_from_profiles([profile]) == ["qwen4-test"]
    assert len(reg.list_slots()) == 1


def test_config_purification(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    profile = ModelProfile(
        id="p1",
        name="P1",
        launch=ServerLaunchConfig(state_file="/tmp/legacy_state.gguf"),
    )
    data = {
        "active_profile_id": "p1",
        "model_profiles": [profile.model_dump()],
        "server_launch": ServerLaunchConfig(state_file="/tmp/legacy_state.gguf").model_dump(),
    }
    cfg_path.write_text(json.dumps(data), encoding="utf-8")

    mgr = ConfigManager(cfg_path)
    assert mgr.config.model_profiles[0].launch.state_file == "/tmp/legacy_state.gguf"
    mgr.clear_profile_state_files(["p1"])
    assert mgr.config.model_profiles[0].launch.state_file == ""
    assert mgr.config.server_launch.state_file == ""

    # 保存されたファイルにも反映される
    mgr2 = ConfigManager(cfg_path)
    assert mgr2.config.model_profiles[0].launch.state_file == ""


def test_session_memory_slot_link(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    rec = store.create(title="作業チャット")
    assert rec.memory_slot_id == ""

    store.set_memory_slot(rec.id, "mem-123")
    loaded = store.get(rec.id)
    assert loaded is not None and loaded.memory_slot_id == "mem-123"

    summaries = {s.id: s for s in store.list_summaries()}
    assert summaries[rec.id].memory_slot_id == "mem-123"
