from __future__ import annotations

from pathlib import Path

import pytest

from backend.sessions import SessionStore


def test_session_store_crud_and_auto_title(tmp_path: Path) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")

    s1 = store.create(workspace_dir="/tmp/proj1", profile_id="qwen4-35b-memt")
    assert s1.title == "新しいチャット"

    saved = store.save_full(
        s1.id,
        turns=[
            {"id": "u1", "role": "user", "text": "HTML5でシューティングゲームを作って"},
            {"id": "a1", "role": "assistant", "text": "作成しました。"},
        ],
        recent_turns=[{"user": "HTML5でシューティングゲームを作って", "assistant": "作成しました。"}],
        plan_steps=[{"title": "HTML作成", "status": "done"}],
    )
    assert saved.title == "HTML5でシューティングゲームを作って"
    assert saved.message_count == 2

    s2 = store.create(title="2つ目のチャット")
    listed = store.list_summaries()
    assert len(listed) == 2
    assert listed[0].id == s2.id  # newest first

    loaded = store.get(s1.id)
    assert loaded is not None
    assert len(loaded.turns) == 2
    assert loaded.recent_turns[0]["user"] == "HTML5でシューティングゲームを作って"
    assert loaded.plan_steps[0]["status"] == "done"

    renamed = store.rename(s1.id, "シューティング制作")
    assert renamed is not None and renamed.title == "シューティング制作"

    assert store.delete(s2.id) is True
    assert len(store.list_summaries()) == 1

    # Invalid session id rejected
    with pytest.raises(ValueError):
        store.save_full("../evil", turns=[])
