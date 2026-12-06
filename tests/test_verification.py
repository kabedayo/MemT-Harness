from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator

import pytest

from backend.agent import (
    AgentRunner,
    build_image_check_notice,
    build_verification_instruction,
    check_image_verification,
    classify_artifact_kind,
    collect_artifacts,
    diff_workspace_snapshots,
    materialize_reference_images,
    parse_image_inventories,
    parse_image_judgments,
    snapshot_workspace,
)
from backend.config import HarnessConfig
from backend.llama_client import ServerStatus, StreamEvent
from backend.tools import ToolResult


class ScriptedClient:
    """応答スクリプトを順に返すフェイククライアント。

    スクリプトの 1 要素 = 1 回の生成呼び出し。
    - ("text", "...")        : テキスト応答のみ（ツールコールなし）
    - ("tool", name, args)   : ツールコール 1 件（args は dict）
    """

    def __init__(self, script: list[tuple]) -> None:
        self.script = list(script)
        self.chat_calls: list[dict[str, Any]] = []
        self.commits: list[dict[str, Any]] = []
        self.ledger: dict[str, Any] = {"enabled": True, "items": []}
        self._idx = 0

    async def get_status(self) -> ServerStatus:
        return ServerStatus(
            connected=True,
            server_url="http://mock",
            model_name="Qwen4-35B-MemT",
            total_slots=1,
            is_qwen4_template=True,
            vision_enabled=True,
            memt_enabled=True,
            persist_configured=True,
            persist_enabled=True,
            state_file="/tmp/mock_state.gguf",
            ledger=self.ledger,
        )

    async def get_ledger(self) -> dict[str, Any]:
        return self.ledger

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
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[StreamEvent]:
        self.chat_calls.append(
            {"messages": list(messages), "slot_id": slot_id, "cache_prompt": cache_prompt}
        )
        if self._idx >= len(self.script):
            yield StreamEvent(kind="content", text="（スクリプト終了）")
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")
            return
        action = self.script[self._idx]
        self._idx += 1
        if action[0] == "text":
            yield StreamEvent(kind="content", text=action[1])
            yield StreamEvent(kind="done", tool_calls=[], finish_reason="stop")
        elif action[0] == "tool":
            _, name, args = action
            yield StreamEvent(
                kind="done",
                tool_calls=[
                    {
                        "id": f"tc_{self._idx}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
                finish_reason="tool_calls",
            )
        else:  # pragma: no cover
            raise AssertionError(f"unknown script action: {action!r}")

    async def commit_turn(self, *, prompt: str, slot_id: int) -> dict[str, Any]:
        self.commits.append({"prompt": prompt, "slot_id": slot_id})
        return {"ok": True}


def _make_runner(client: ScriptedClient, tmp_path: Path, **cfg_kwargs: Any) -> AgentRunner:
    cfg = HarnessConfig(
        llama_server_url="http://mock",
        workspace_dir=str(tmp_path),
        auto_commit=True,
        **cfg_kwargs,
    )
    return AgentRunner(client=client, config=cfg)  # type: ignore[arg-type]


def _turn_complete(events: list[dict[str, Any]]) -> dict[str, Any]:
    completes = [e for e in events if e["type"] == "turn_complete"]
    assert completes, events
    return completes[-1]


def _verification_instructions(client: ScriptedClient) -> list[str]:
    """差し込まれた検収指示文を、重複を除いて差し込み順に集める。

    指示文は会話履歴に残るため、後続の生成呼び出しにも同じ文面が現れる。
    周回ごとに文面（周回ラベル）が変わるので、文字列単位で重複を除けば
    差し込まれた回数と順序が復元できる。
    """
    found: list[str] = []
    for call in client.chat_calls:
        for msg in call["messages"]:
            content = msg.get("content")
            if msg.get("role") == "user" and isinstance(content, str) and "【システム通知: 検収" in content:
                if content not in found:
                    found.append(content)
    return found


# --- 発動条件 -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_verification_triggers_for_artifact_turn_and_passes(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "demo.txt", "content": "hello\n"}),
            ("text", "demo.txt を作成しました。"),
            # 検収ラウンド: 読み直して確認し、問題なしと報告する
            ("tool", "read_file", {"path": "demo.txt"}),
            ("text", "検収結果: demo.txt の内容は依頼どおりでした。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="demo.txt に hello と書いて")]

    assert (tmp_path / "demo.txt").read_text(encoding="utf-8") == "hello\n"

    # 検収指示が元の依頼文と成果物パスを含んで差し込まれている
    instructions = _verification_instructions(client)
    assert len(instructions) == 1
    assert "demo.txt に hello と書いて" in instructions[0]
    assert "demo.txt" in instructions[0]
    assert "read_file" in instructions[0]

    complete = _turn_complete(events)
    assert complete["verification"] == {
        "triggered": True,
        "rounds": 1,
        "max_rounds": 2,
        "status": "passed",
        "cap_reached": False,
    }
    assert any(
        e["type"] == "verification" and e["status"] == "started" for e in events
    )

    # commit はターン全体で 1 回だけ。検収中の読み直しは commit 要約に入らない
    assert len(client.commits) == 1
    committed = client.commits[0]["prompt"]
    assert "作成/書込:demo.txt" in committed
    assert "参照:demo.txt" not in committed


@pytest.mark.asyncio
async def test_verification_not_triggered_for_chat_only_turn(tmp_path: Path) -> None:
    client = ScriptedClient([("text", "こんにちは！")])
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="あいさつして")]

    assert len(client.chat_calls) == 1
    assert _verification_instructions(client) == []
    complete = _turn_complete(events)
    assert complete["verification"]["triggered"] is False
    assert complete["verification"]["status"] == "skipped"
    assert len(client.commits) == 1


@pytest.mark.asyncio
async def test_verification_triggered_by_shell_generated_file(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": "printf 'gen\\n' > gen.txt"}),
            ("text", "gen.txt を生成しました。"),
            ("tool", "read_file", {"path": "gen.txt"}),
            ("text", "検収結果: gen.txt の内容を確認しました。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="gen.txt をシェルで作って")]

    started = [e for e in events if e["type"] == "verification" and e["status"] == "started"]
    assert started, events
    artifact_paths = [a["path"] for a in started[0]["artifacts"]]
    assert "gen.txt" in artifact_paths
    assert _turn_complete(events)["verification"]["status"] == "passed"


# --- 不一致 → 修正 → 再検収 ---------------------------------------------------


@pytest.mark.asyncio
async def test_verification_fix_then_recheck_passes(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "out.txt", "content": "名前: たろう\n個数: 2\n"}),
            ("text", "書きました。"),
            # 検収 1 周目: 読み直して不一致に気づき、その場で直す
            ("tool", "read_file", {"path": "out.txt"}),
            ("tool", "edit_file", {"path": "out.txt", "old_text": "個数: 2", "new_text": "個数: 3"}),
            ("text", "検収で個数の不一致（2→3）を直しました。"),
            # 検収 2 周目（再検収）: 読み直して問題なし
            ("tool", "read_file", {"path": "out.txt"}),
            ("text", "検収結果: 全て依頼どおりです。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [
        ev async for ev in runner.run_turn(user_text="out.txt に「名前: たろう」と「個数: 3」を書いて")
    ]

    assert "個数: 3" in (tmp_path / "out.txt").read_text(encoding="utf-8")

    instructions = _verification_instructions(client)
    assert len(instructions) == 2
    assert "再検収" in instructions[1]

    complete = _turn_complete(events)
    assert complete["verification"]["rounds"] == 2
    assert complete["verification"]["status"] == "fixed"

    # commit は 1 回。検収で直した edit は要約に含み、検収中の読み直しは含めない
    assert len(client.commits) == 1
    committed = client.commits[0]["prompt"]
    assert "編集:out.txt" in committed
    assert "参照:out.txt" not in committed


# --- 周回上限と設定値の反映 ---------------------------------------------------


@pytest.mark.asyncio
async def test_verification_limit_reached_marks_incomplete(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "a.txt", "content": "x"}),
            ("text", "作りました。"),
            # 検収 1 周目で直すが、上限 1 周のため再検収できない
            ("tool", "edit_file", {"path": "a.txt", "old_text": "x", "new_text": "y"}),
            ("text", "直しました。"),
        ]
    )
    runner = _make_runner(client, tmp_path, verify_max_rounds=1)
    events = [ev async for ev in runner.run_turn(user_text="a.txt に x を書いて")]

    complete = _turn_complete(events)
    assert complete["verification"]["rounds"] == 1
    assert complete["verification"]["status"] == "incomplete"
    # 未検収の可能性が最終報告へ正直に注記される
    assert "【検収】" in complete["final_reply"]
    assert "打ち切り" in complete["final_reply"]


@pytest.mark.asyncio
async def test_verification_respects_configured_rounds(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "b.txt", "content": "0"}),
            ("text", "作りました。"),
            ("tool", "edit_file", {"path": "b.txt", "old_text": "0", "new_text": "1"}),
            ("text", "1 に直しました。"),
            ("tool", "edit_file", {"path": "b.txt", "old_text": "1", "new_text": "2"}),
            ("text", "2 に直しました。"),
            ("text", "検収結果: 問題ありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path, verify_max_rounds=3)
    events = [ev async for ev in runner.run_turn(user_text="b.txt を作って")]

    complete = _turn_complete(events)
    # 既定の 2 周では打ち切られず、設定どおり 3 周目で完了する
    assert complete["verification"]["rounds"] == 3
    assert complete["verification"]["status"] == "fixed"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "2"


@pytest.mark.asyncio
async def test_verification_unlimited_rounds_not_cut_off(tmp_path: Path) -> None:
    script: list[tuple] = [
        ("tool", "write_file", {"path": "c.txt", "content": "0"}),
        ("text", "作りました。"),
    ]
    for n in range(4):
        script.append(
            ("tool", "edit_file", {"path": "c.txt", "old_text": str(n), "new_text": str(n + 1)})
        )
        script.append(("text", f"{n + 1} に直しました。"))
    script.append(("text", "検収結果: 問題ありません。"))

    client = ScriptedClient(script)
    runner = _make_runner(client, tmp_path, verify_max_rounds=0)  # 0 = 無制限
    events = [ev async for ev in runner.run_turn(user_text="c.txt を作って")]

    complete = _turn_complete(events)
    # 4 回直して 5 周目でクリーンに終わる（周回数では打ち切られない）
    assert complete["verification"]["rounds"] == 5
    assert complete["verification"]["status"] == "fixed"
    assert "打ち切り" not in complete["final_reply"]
    assert (tmp_path / "c.txt").read_text(encoding="utf-8") == "4"


# --- ヘルパーの単体テスト -------------------------------------------------------


def test_verify_max_rounds_default_is_two() -> None:
    assert HarnessConfig().verify_max_rounds == 2


def test_classify_artifact_kind() -> None:
    assert classify_artifact_kind("output/render.png") == "image"
    assert classify_artifact_kind("photo.JPG") == "image"
    assert classify_artifact_kind("scripts/make.py") == "code"
    assert classify_artifact_kind("index.html") == "code"
    assert classify_artifact_kind("notes/report.md") == "text"


def test_collect_artifacts_merges_tool_results_and_snapshot_diff() -> None:
    results = [
        ToolResult(name="write_file", ok=True, summary="s", model_output="o", path="a.py"),
        ToolResult(name="edit_file", ok=False, summary="s", model_output="o", path="bad.py"),
        ToolResult(name="read_file", ok=True, summary="s", model_output="o", path="a.py"),
    ]
    artifacts = collect_artifacts(results, snapshot_changed=["a.py", "render.png"])
    by_path = {a["path"]: a["kind"] for a in artifacts}
    assert by_path == {"a.py": "code", "render.png": "image"}


def test_snapshot_diff_detects_created_and_modified_files(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("same", encoding="utf-8")
    before = snapshot_workspace(str(tmp_path))
    assert diff_workspace_snapshots(before, snapshot_workspace(str(tmp_path))) == []

    (tmp_path / "new.txt").write_text("new", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("changed!", encoding="utf-8")
    changed = diff_workspace_snapshots(before, snapshot_workspace(str(tmp_path)))
    assert changed == ["keep.txt", "new.txt"]


def test_verification_instruction_includes_kind_guidance_and_round_label() -> None:
    artifacts = [
        {"path": "render.png", "kind": "image"},
        {"path": "make.py", "kind": "code"},
        {"path": "report.md", "kind": "text"},
    ]
    text = build_verification_instruction(
        user_text="シーンを作って",
        artifacts=artifacts,
        round_no=1,
        max_rounds=2,
        is_recheck=False,
    )
    assert "検収 1/2 周目" in text
    assert "シーンを作って" in text
    assert "view_image" in text
    assert "py_compile" in text
    assert "read_file" in text
    assert "未達" in text

    unlimited = build_verification_instruction(
        user_text="シーンを作って",
        artifacts=artifacts,
        round_no=3,
        max_rounds=0,
        is_recheck=True,
    )
    assert "周回上限なし" in unlimited
    assert "再検収" in unlimited


# --- 画像の実物確認（必須化） -------------------------------------------------

# 1x1 transparent PNG（view_image が実際に読み込める実データ）
_TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
_PNG_CMD = f"printf '{_TINY_PNG_B64}' | base64 -d > render.png"


def _image_check_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        e
        for e in events
        if e["type"] == "verification" and e["status"] == "image_check_required"
    ]


def _image_check_notices(client: ScriptedClient) -> list[str]:
    found: list[str] = []
    for call in client.chat_calls:
        for msg in call["messages"]:
            content = msg.get("content")
            if (
                msg.get("role") == "user"
                and isinstance(content, str)
                and "画像の実物確認が未完了" in content
                and content not in found
            ):
                found.append(content)
    return found


@pytest.mark.asyncio
async def test_verification_image_requires_view_and_judgment(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            # 検収: 画像を実物確認せず「問題ありません」とだけ報告 → 差し戻される
            ("text", "検収結果: render.png は問題ありません。"),
            # 差し戻し後: 実物を見て棚卸しと構造化判定を書く
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 色のついた画像\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（依頼どおり描けています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="render.png を作って")]

    blocked = _image_check_events(events)
    assert len(blocked) == 1
    assert blocked[0]["unviewed"] == ["render.png"]
    assert blocked[0]["unjudged"] == ["render.png"]
    assert len(_image_check_notices(client)) == 1

    complete = _turn_complete(events)
    assert complete["verification"]["status"] == "passed"
    assert complete["verification"]["rounds"] == 1

    # commit は 1 回。検収中の view_image（画像確認）は要約へ混ぜない
    assert len(client.commits) == 1
    assert "画像確認:render.png" not in client.commits[0]["prompt"]


@pytest.mark.asyncio
async def test_verification_image_judgment_without_viewing_is_blocked(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            # 判定文だけ書いて実物を見ていない → unviewed で差し戻される
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 色のついた画像\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（描けています）。検収結果: 問題ありません。",
            ),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 色のついた画像\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（実物を確認しました）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="render.png を作って")]

    blocked = _image_check_events(events)
    assert len(blocked) == 1
    assert blocked[0]["unviewed"] == ["render.png"]
    assert blocked[0]["unjudged"] == []
    assert _turn_complete(events)["verification"]["status"] == "passed"


@pytest.mark.asyncio
async def test_verification_blank_image_ng_goes_to_fix_round(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "make_scene.py", "content": "# 空のシーン\n"}),
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "シーンを生成しました。"),
            # 検収 1 周目: スクリプト生成画像を実物確認し、単色の空画像と NG 判定
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 単色の背景のみ\n見えていないもの: 木、地面\n"
                "【画像検収】render.png: NG（単色の空画像でした）",
            ),
            # 差し戻しを受けてスクリプトを直す（修正 → 再検収ラウンドへ）
            (
                "tool",
                "edit_file",
                {"path": "make_scene.py", "old_text": "# 空のシーン", "new_text": "# 木と地面を描くシーン"},
            ),
            ("text", "スクリプトを直しました。"),
            # 再検収: 直した成果の画像を見直して OK
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 木、地面\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（木と地面が描けています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="秋のシーンを作って")]

    blocked = _image_check_events(events)
    assert len(blocked) == 1
    assert blocked[0]["failed"] == ["render.png"]

    instructions = _verification_instructions(client)
    assert len(instructions) == 2
    assert "画像の実物確認（必須）" in instructions[0]
    assert "render.png" in instructions[0]

    complete = _turn_complete(events)
    assert complete["verification"]["rounds"] == 2
    assert complete["verification"]["status"] == "fixed"


@pytest.mark.asyncio
async def test_verification_ng_with_unachieved_note_completes(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            ("tool", "view_image", {"path": "render.png"}),
            # NG だが直せない旨を「未達」として正直に明記 → 検収は完了として扱う
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 単色の背景のみ\n見えていないもの: 依頼の要素一式\n"
                "【画像検収】render.png: NG（単色の空画像でした）。この画像は未達です。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="render.png を作って")]

    assert _image_check_events(events) == []
    assert _turn_complete(events)["verification"]["status"] == "passed"


def test_parse_image_judgments() -> None:
    text = (
        "結果:\n"
        "【画像検収】render.png: OK（依頼どおり）\n"
        "【画像検収】sub/out.jpg: NG（単色の空画像）"
    )
    assert parse_image_judgments(text) == {"render.png": "OK", "sub/out.jpg": "NG"}
    assert parse_image_judgments("判定の記載なし") == {}


def test_check_image_verification_classifies_missing_and_failed() -> None:
    artifacts = [
        {"path": "render.png", "kind": "image"},
        {"path": "make.py", "kind": "code"},
    ]
    check = check_image_verification(
        artifacts=artifacts, viewed_images=set(), reply_text="", workspace_dir="/ws"
    )
    assert check["required"] == ["render.png"]
    assert check["unviewed"] == ["render.png"]
    assert check["unjudged"] == ["render.png"]
    assert check["failed"] == []

    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png"},
        reply_text="【画像検収】render.png: NG（単色の空画像）",
        workspace_dir="/ws",
    )
    assert check["unviewed"] == []
    assert check["unjudged"] == []
    assert check["failed"] == ["render.png"]


def test_image_check_notice_lists_what_is_missing() -> None:
    notice = build_image_check_notice(
        {"required": ["r.png"], "unviewed": ["r.png"], "unjudged": ["r.png"], "failed": []}
    )
    assert "r.png" in notice
    assert "view_image" in notice
    assert "【画像検収】" in notice


def test_verification_instruction_includes_image_section() -> None:
    text = build_verification_instruction(
        user_text="秋のシーンを描いて",
        artifacts=[
            {"path": "render.png", "kind": "image"},
            {"path": "scene.py", "kind": "code"},
        ],
        round_no=1,
        max_rounds=2,
        is_recheck=False,
    )
    assert "画像の実物確認（必須）" in text
    assert "【画像検収】" in text
    assert "render.png" in text
    # 画像生成スクリプトは再読だけで済ませない旨も入っている
    assert "実行して生成された画像" in text


# --- ステップ上限到達時の検収移行 ---------------------------------------------
# 本体がステップ上限で終わっても、成果物があるターンは検収へ入る。
# 検収側のステップは本体の max_steps とは別枠で数える。


@pytest.mark.asyncio
async def test_verification_runs_when_step_cap_hit_with_artifacts(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "demo.txt", "content": "hello\n"}),
            # 最終報告（ドラフト）を出さないまま本体ステップを使い切る
            ("tool", "run_shell", {"command": "ls"}),
            # ここで本体ステップ上限に到達し、検収フェーズへ移行する
            ("tool", "read_file", {"path": "demo.txt"}),
            ("text", "検収結果: demo.txt の内容は依頼どおりでした。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path, max_steps=2)
    events = [ev async for ev in runner.run_turn(user_text="demo.txt に hello と書いて")]

    # 検収は「ステップ上限到達」を理由に発動し、上限到達の通知が差し込まれる
    started = [
        e for e in events if e["type"] == "verification" and e["status"] == "started"
    ]
    assert len(started) == 1
    assert started[0].get("trigger") == "step_cap"
    instructions = _verification_instructions(client)
    assert len(instructions) == 1
    assert "ステップ上限到達" in instructions[0]

    complete = _turn_complete(events)
    assert complete["verification"]["triggered"] is True
    assert complete["verification"]["status"] == "passed"
    assert complete["verification"]["cap_reached"] is True
    # 最終報告に、本体がステップ上限で終了したことと検収結果が明記される
    assert "ステップ上限" in complete["final_reply"]
    assert "passed" in complete["final_reply"]

    # commit は 1 回。検収中の読み直しは要約へ入らない
    assert len(client.commits) == 1
    assert "作成/書込:demo.txt" in client.commits[0]["prompt"]
    assert "参照:demo.txt" not in client.commits[0]["prompt"]


@pytest.mark.asyncio
async def test_verification_not_triggered_when_step_cap_hit_without_artifacts(
    tmp_path: Path,
) -> None:
    client = ScriptedClient(
        [
            ("tool", "read_file", {"path": "missing.txt"}),
            ("tool", "read_file", {"path": "missing.txt"}),
        ]
    )
    runner = _make_runner(client, tmp_path, max_steps=2)
    events = [ev async for ev in runner.run_turn(user_text="missing.txt を読んで")]

    assert len(client.chat_calls) == 2
    assert _verification_instructions(client) == []
    complete = _turn_complete(events)
    assert complete["verification"]["triggered"] is False
    assert complete["verification"]["status"] == "skipped"
    assert complete["verification"]["cap_reached"] is False
    assert "最大ステップ数 2" in complete["final_reply"]


@pytest.mark.asyncio
async def test_verification_fix_at_step_cap_then_recheck_passes(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "demo.txt", "content": "helo\n"}),
            ("tool", "read_file", {"path": "demo.txt"}),
            # 上限到達 → 検収 1 周目: 誤字を見つけて直す
            (
                "tool",
                "edit_file",
                {"path": "demo.txt", "old_text": "helo", "new_text": "hello"},
            ),
            ("text", "検収で誤字を見つけたので直しました。"),
            # 再検収: 読み直して問題なし
            ("tool", "read_file", {"path": "demo.txt"}),
            ("text", "検収結果: demo.txt は依頼どおりでした。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path, max_steps=2)
    events = [ev async for ev in runner.run_turn(user_text="demo.txt に hello と書いて")]

    assert (tmp_path / "demo.txt").read_text(encoding="utf-8") == "hello\n"
    complete = _turn_complete(events)
    assert complete["verification"]["status"] == "fixed"
    assert complete["verification"]["rounds"] == 2
    assert complete["verification"]["cap_reached"] is True
    assert "ステップ上限" in complete["final_reply"]


@pytest.mark.asyncio
async def test_verification_image_check_required_when_step_cap_hit(
    tmp_path: Path,
) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            # ドラフトを出さないまま本体ステップを使い切る
            ("tool", "run_shell", {"command": "ls"}),
            # 上限到達 → 検収へ移行。実物を見ずに報告 → 差し戻される
            ("text", "検収結果: render.png は問題ありません。"),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 色のついた画像\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（依頼どおり描けています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path, max_steps=2)
    events = [ev async for ev in runner.run_turn(user_text="render.png を作って")]

    blocked = _image_check_events(events)
    assert len(blocked) == 1
    assert blocked[0]["unviewed"] == ["render.png"]
    assert blocked[0]["unjudged"] == ["render.png"]

    complete = _turn_complete(events)
    assert complete["verification"]["status"] == "passed"
    assert complete["verification"]["cap_reached"] is True
    assert "ステップ上限" in complete["final_reply"]


# --- 参照画像との照合（再現度で判定） ---------------------------------------
# 依頼に参照画像が添付されていた場合、検収は参照も view_image で見たうえで
# 「要素の有無」ではなく「再現度（構図・質感・作り込み）」で判定する。
# 代用表現（球体樹冠など）で参照に届いていないものを OK にしない。

_TINY_PNG_DATA_URI = f"data:image/png;base64,{_TINY_PNG_B64}"
_REF_PATH = ".harness_refs/reference_1.png"


def test_materialize_reference_images_writes_files(tmp_path: Path) -> None:
    refs = materialize_reference_images([_TINY_PNG_DATA_URI], str(tmp_path))
    assert refs == [_REF_PATH]
    written = tmp_path / ".harness_refs" / "reference_1.png"
    assert written.exists() and written.stat().st_size > 0

    # data URI でない添付や空入力はスキップし、例外にしない
    assert materialize_reference_images(["not-a-data-uri", ""], str(tmp_path)) == []
    assert materialize_reference_images(None, str(tmp_path)) == []
    assert materialize_reference_images([], str(tmp_path)) == []

    # 実体化した参照はスナップショット差分（成果物検出）に現れない
    snap = snapshot_workspace(str(tmp_path))
    assert not any("harness_refs" in rel for rel in snap)


def test_verification_instruction_includes_reference_fidelity_section() -> None:
    artifacts = [{"path": "render.png", "kind": "image"}]
    text = build_verification_instruction(
        user_text="この景色を再現して",
        artifacts=artifacts,
        round_no=1,
        max_rounds=2,
        is_recheck=False,
        reference_images=[_REF_PATH],
    )
    assert "参照画像との照合" in text
    assert _REF_PATH in text
    assert "再現度" in text
    assert "代用表現" in text
    # NG 時は具体的な修正指示まで書かせる
    assert "修正指示" in text

    # 参照が無い場合は従来どおり（照合セクションは付かない）
    plain = build_verification_instruction(
        user_text="画像を作って",
        artifacts=artifacts,
        round_no=1,
        max_rounds=2,
        is_recheck=False,
    )
    assert "参照画像との照合" not in plain


def test_check_image_verification_tracks_unviewed_refs() -> None:
    artifacts = [{"path": "render.png", "kind": "image"}]
    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png"},
        reply_text="【画像検収】render.png: OK（描けています）",
        workspace_dir="/ws",
        reference_images=[_REF_PATH],
    )
    assert check["unviewed"] == []
    assert check["unjudged"] == []
    assert check["unviewed_refs"] == [_REF_PATH]

    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png", _REF_PATH},
        reply_text="【画像検収】render.png: OK（参照と見比べて再現できています）",
        workspace_dir="/ws",
        reference_images=[_REF_PATH],
    )
    assert check["unviewed_refs"] == []

    # 画像成果物が無いターンでは参照の未確認は問わない
    check = check_image_verification(
        artifacts=[{"path": "notes.md", "kind": "text"}],
        viewed_images=set(),
        reply_text="",
        workspace_dir="/ws",
        reference_images=[_REF_PATH],
    )
    assert check["unviewed_refs"] == []


def test_image_check_notice_lists_unviewed_refs() -> None:
    notice = build_image_check_notice(
        {
            "required": ["r.png"],
            "unviewed": [],
            "unjudged": [],
            "failed": [],
            "unviewed_refs": [_REF_PATH],
        }
    )
    assert _REF_PATH in notice
    assert "参照画像" in notice
    assert "再現度" in notice


@pytest.mark.asyncio
async def test_verification_reference_placeholder_ng_goes_to_fix_round(
    tmp_path: Path,
) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            # 検収: 成果物だけ見て OK と報告 → 参照を見ていないため差し戻される
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 道、木、落ち葉\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（道と木と落ち葉があります）。",
            ),
            # 差し戻し後: 参照と見比べ、代用表現で再現になっていないと NG 判定
            ("tool", "view_image", {"path": _REF_PATH}),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 道、球状の樹冠、色紙状の落ち葉\n"
                "見えていないもの: 石垣、山並み、霞、質感のある樹冠\n"
                "【画像検収】render.png: NG（樹冠がファセット球の代用表現で、"
                "参照写真の楓の質感・密度に届いていない。修正指示: 樹冠は葉の"
                "集合として作り込み、道の上に覆い被さる構図にする）",
            ),
            # NG を受けて作り直す（修正 → 再検収ラウンドへ）
            ("tool", "write_file", {"path": "scene.py", "content": "# 作り込んだシーン\n"}),
            ("text", "樹冠と構図を作り直しました。"),
            # 再検収: 参照と見比べて OK
            ("tool", "view_image", {"path": _REF_PATH}),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 道、葉の集合としての樹冠、落ち葉の絨毯、石垣\n"
                "見えていないもの: なし\n"
                "【画像検収】render.png: OK（参照と見比べ、構図と樹冠の作り込みが"
                "再現できています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [
        ev
        async for ev in runner.run_turn(
            user_text="この景色をblenderで再現してみてほしい",
            images=[_TINY_PNG_DATA_URI],
        )
    ]

    # 参照画像がワークスペース内へ実体化され、成果物には含まれない
    assert (tmp_path / ".harness_refs" / "reference_1.png").exists()
    started = [e for e in events if e["type"] == "verification" and e["status"] == "started"]
    assert started, events
    assert _REF_PATH not in [a["path"] for a in started[0]["artifacts"]]

    # 検収指示に参照照合セクションと参照パスが入っている
    instructions = _verification_instructions(client)
    assert len(instructions) == 2
    assert "参照画像との照合" in instructions[0]
    assert _REF_PATH in instructions[0]

    # 差し戻しは2回: 1回目は参照未確認、2回目は NG（再現度不足）
    blocked = _image_check_events(events)
    assert len(blocked) == 2
    assert blocked[0]["unviewed_refs"] == [_REF_PATH]
    assert blocked[0]["unviewed"] == []
    assert blocked[1]["failed"] == ["render.png"]
    notices = _image_check_notices(client)
    assert any("参照画像" in n for n in notices)

    complete = _turn_complete(events)
    assert complete["verification"]["rounds"] == 2
    assert complete["verification"]["status"] == "fixed"


@pytest.mark.asyncio
async def test_verification_reference_viewed_and_ok_passes(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            # 検収: 参照と成果物の両方を見て、再現度で OK 判定 → そのまま合格
            ("tool", "view_image", {"path": _REF_PATH}),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 参照どおりの要素一式\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（参照と見比べ、構図・質感・作り込みが"
                "再現できています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [
        ev
        async for ev in runner.run_turn(
            user_text="この景色を再現して", images=[_TINY_PNG_DATA_URI]
        )
    ]

    assert _image_check_events(events) == []
    assert _turn_complete(events)["verification"]["status"] == "passed"


@pytest.mark.asyncio
async def test_verification_without_reference_has_no_fidelity_section(
    tmp_path: Path,
) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 色のついた画像\n見えていないもの: なし\n"
                "【画像検収】render.png: OK（依頼どおり描けています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="render.png を作って")]

    instructions = _verification_instructions(client)
    assert len(instructions) == 1
    assert "参照画像との照合" not in instructions[0]
    assert _turn_complete(events)["verification"]["status"] == "passed"


# --- 棚卸し（visible inventory）による幻覚合格の防止 -------------------------
# 判定の前に「実際に見えているものだけの棚卸し」を書かせ、棚卸しに無い
# 要素は「なし＝不足」とする。要求文に石垣・山並みと書かれていても画像に
# 無ければ NG 側に倒す（要求文からの補完で「含まれている」と報告して
# OK を出した実例への対策）。


def test_parse_image_inventories() -> None:
    text = (
        "【画像棚卸し】render.png:\n"
        "見えているもの: 道、球状の樹冠、緑の土手\n"
        "見えていないもの: 石垣、山並み、霞\n"
        "【画像検収】render.png: OK（含まれています）"
    )
    assert parse_image_inventories(text) == {"render.png": "石垣、山並み、霞"}
    assert parse_image_inventories("棚卸しなしの報告") == {}

    ok_text = (
        "【画像棚卸し】a.png:\n見えているもの: 道、木\n見えていないもの: なし\n"
        "【画像検収】a.png: OK"
    )
    assert parse_image_inventories(ok_text) == {"a.png": "なし"}


def test_check_image_verification_inventory_rules() -> None:
    artifacts = [{"path": "render.png", "kind": "image"}]

    # 棚卸し自体が無い → uninventoried
    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png"},
        reply_text="【画像検収】render.png: OK（描けています）",
        workspace_dir="/ws",
    )
    assert check["uninventoried"] == ["render.png"]
    assert check["inventory_contradictions"] == []

    # 棚卸しで不足を挙げているのに OK → 矛盾として差し戻し対象
    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png"},
        reply_text=(
            "【画像棚卸し】render.png:\n見えているもの: 道、木\n"
            "見えていないもの: 石垣、山並み\n"
            "【画像検収】render.png: OK（石垣と山並みも含まれています）"
        ),
        workspace_dir="/ws",
    )
    assert check["uninventoried"] == []
    assert check["inventory_contradictions"] == ["render.png"]
    assert check["failed"] == []

    # 不足が「なし」で OK → 問題なし
    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png"},
        reply_text=(
            "【画像棚卸し】render.png:\n見えているもの: 道、石垣、山並み\n"
            "見えていないもの: なし\n"
            "【画像検収】render.png: OK（描けています）"
        ),
        workspace_dir="/ws",
    )
    assert check["uninventoried"] == []
    assert check["inventory_contradictions"] == []

    # 不足を挙げて NG → 矛盾ではなく failed（通常の差し戻し）
    check = check_image_verification(
        artifacts=artifacts,
        viewed_images={"render.png"},
        reply_text=(
            "【画像棚卸し】render.png:\n見えているもの: 道、木\n"
            "見えていないもの: 石垣、山並み\n"
            "【画像検収】render.png: NG（石垣と山並みが無い）"
        ),
        workspace_dir="/ws",
    )
    assert check["inventory_contradictions"] == []
    assert check["failed"] == ["render.png"]


def test_image_check_notice_lists_inventory_problems() -> None:
    notice = build_image_check_notice(
        {
            "required": ["r.png"],
            "unviewed": [],
            "unjudged": [],
            "failed": [],
            "unviewed_refs": [],
            "uninventoried": ["r.png"],
            "inventory_contradictions": ["r.png"],
        }
    )
    assert "棚卸し" in notice
    assert "見えていないもの" in notice
    assert "含まれている" in notice


@pytest.mark.asyncio
async def test_verification_hallucinated_elements_in_request_are_ng(
    tmp_path: Path,
) -> None:
    # 実例の再現: 要求文には石垣・霞んだ山並みとあるが、生成画像には無い。
    # 検収モデルが棚卸しでは不足を認めながら「含まれている」と OK を出すと、
    # 矛盾として差し戻される。
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "autumn_scene.png を生成しました。"),
            ("tool", "view_image", {"path": "render.png"}),
            (
                "text",
                "【画像棚卸し】render.png:\n"
                "見えているもの: 道、球状の樹冠、緑の平らな土手、灰色の背景\n"
                "見えていないもの: 石垣、山並み、霞\n"
                "【画像検収】render.png: OK（石垣と霞んだ山並みも含まれています）",
            ),
            # 差し戻し後: 棚卸しどおり NG とし、直せない点は未達として明記する
            (
                "text",
                "【画像棚卸し】render.png:\n"
                "見えているもの: 道、球状の樹冠、緑の平らな土手、灰色の背景\n"
                "見えていないもの: 石垣、山並み、霞\n"
                "【画像検収】render.png: NG（石垣・山並み・霞が画像のどこにも無い）。"
                "この画像は未達です。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [
        ev
        async for ev in runner.run_turn(
            user_text="石垣と霞んだ山並みのある秋の並木道を再現して"
        )
    ]

    blocked = _image_check_events(events)
    assert len(blocked) == 1
    assert blocked[0]["inventory_contradictions"] == ["render.png"]
    assert blocked[0]["failed"] == []
    notices = _image_check_notices(client)
    assert any("棚卸しと判定が矛盾" in n for n in notices)

    # NG＋未達の明記で検収は完了として扱われる（幻覚の OK にはならない）
    assert _turn_complete(events)["verification"]["status"] == "passed"


@pytest.mark.asyncio
async def test_verification_missing_inventory_is_blocked(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "run_shell", {"command": _PNG_CMD}),
            ("text", "render.png を生成しました。"),
            ("tool", "view_image", {"path": "render.png"}),
            # 棚卸しなしで判定だけ書く → 差し戻される
            ("text", "【画像検収】render.png: OK（描けています）。"),
            (
                "text",
                "【画像棚卸し】render.png:\n見えているもの: 色のついた画像\n"
                "見えていないもの: なし\n"
                "【画像検収】render.png: OK（描けています）。検収結果: 問題ありません。",
            ),
        ]
    )
    runner = _make_runner(client, tmp_path)
    events = [ev async for ev in runner.run_turn(user_text="render.png を作って")]

    blocked = _image_check_events(events)
    assert len(blocked) == 1
    assert blocked[0]["uninventoried"] == ["render.png"]
    assert _turn_complete(events)["verification"]["status"] == "passed"


# --- 検収ステップ予算の設定化（verify_max_steps） -------------------------------


def test_verify_max_steps_default_is_two_hundred() -> None:
    assert HarnessConfig().verify_max_steps == 200


def test_max_steps_default_is_three_hundred() -> None:
    assert HarnessConfig().max_steps == 300


def test_config_update_max_steps_cap_is_one_thousand() -> None:
    from pydantic import ValidationError

    from backend.config import ConfigUpdate

    assert ConfigUpdate(max_steps=1000).max_steps == 1000
    assert HarnessConfig(max_steps=1000).max_steps == 1000
    with pytest.raises(ValidationError):
        ConfigUpdate(max_steps=1001)
    with pytest.raises(ValidationError):
        HarnessConfig(max_steps=1001)


def test_config_update_persists_verify_max_steps(tmp_path: Path) -> None:
    from backend.config import ConfigManager, ConfigUpdate

    path = tmp_path / "config.json"
    mgr = ConfigManager(path)
    assert mgr.config.verify_max_steps == 200
    mgr.update(ConfigUpdate(verify_max_steps=7))
    assert mgr.config.verify_max_steps == 7
    # ファイルへ保存され、読み直しても保持される（= 次のターンから効く）
    reloaded = ConfigManager(path)
    assert reloaded.config.verify_max_steps == 7
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["verify_max_steps"] == 7


@pytest.mark.asyncio
async def test_verification_step_budget_cutoff_marks_incomplete(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "demo.txt", "content": "hello\n"}),
            ("text", "demo.txt を作成しました。"),
            # 検収フェーズ: 読み直しを続けるが、検収ステップ上限 (1) で打ち切られる
            ("tool", "read_file", {"path": "demo.txt"}),
            ("tool", "read_file", {"path": "demo.txt"}),
            ("text", "検収結果: demo.txt の内容は依頼どおりでした。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path, verify_max_steps=1)
    events = [ev async for ev in runner.run_turn(user_text="demo.txt に hello と書いて")]

    complete = _turn_complete(events)
    assert complete["verification"]["triggered"] is True
    assert complete["verification"]["status"] == "incomplete"
    assert "未検収の可能性" in complete["final_reply"]
    assert "検収ステップ上限（1）" in complete["final_reply"]
    # 生成は 本体2回 + 検収1回 で止まり、それ以上進まない
    assert len(client.chat_calls) == 3


@pytest.mark.asyncio
async def test_verification_step_budget_zero_is_unlimited(tmp_path: Path) -> None:
    client = ScriptedClient(
        [
            ("tool", "write_file", {"path": "demo.txt", "content": "hello\n"}),
            ("text", "demo.txt を作成しました。"),
            ("tool", "read_file", {"path": "demo.txt"}),
            ("tool", "read_file", {"path": "demo.txt"}),
            ("text", "検収結果: demo.txt の内容は依頼どおりでした。未達はありません。"),
        ]
    )
    runner = _make_runner(client, tmp_path, verify_max_steps=0)  # 0 = 無制限
    events = [ev async for ev in runner.run_turn(user_text="demo.txt に hello と書いて")]

    complete = _turn_complete(events)
    assert complete["verification"]["status"] == "passed"
    assert len(client.chat_calls) == 5
