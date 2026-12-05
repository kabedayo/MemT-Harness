from __future__ import annotations

from types import SimpleNamespace

from backend.agent import build_history_messages
from backend.main import build_conversation_history


def test_build_history_messages_empty() -> None:
    msgs, info = build_history_messages(None)
    assert msgs == []
    assert info["turns_total"] == 0
    assert info["compressed"] is False


def test_build_history_messages_passes_raw_history_verbatim() -> None:
    history = [
        {"user": "果物を3つ挙げて", "assistant": "りんご、バナナ、みかんです。"},
        {"user": "合言葉は「青い鳥」だよ", "assistant": "了解しました。"},
    ]
    msgs, info = build_history_messages(history)
    assert msgs == [
        {"role": "user", "content": "果物を3つ挙げて"},
        {"role": "assistant", "content": "りんご、バナナ、みかんです。"},
        {"role": "user", "content": "合言葉は「青い鳥」だよ"},
        {"role": "assistant", "content": "了解しました。"},
    ]
    assert info["turns_total"] == 2
    assert info["turns_raw"] == 2
    assert info["compressed"] is False


def test_build_history_messages_skips_incomplete_pairs() -> None:
    history = [
        {"user": "", "assistant": "応答だけ"},
        {"user": "質問だけ", "assistant": "  "},
        {"user": "有効な質問", "assistant": "有効な応答"},
    ]
    msgs, info = build_history_messages(history)
    assert info["turns_total"] == 1
    assert msgs[0] == {"role": "user", "content": "有効な質問"}


def test_build_history_messages_compresses_only_when_huge() -> None:
    big = "あ" * 10_000
    history = [
        {"user": f"質問{i} {big}", "assistant": f"回答{i} {big}"} for i in range(30)
    ]
    msgs, info = build_history_messages(history)
    assert info["compressed"] is True
    assert info["turns_total"] == 30
    # 直近は生のまま残り、古い分はダイジェスト (system) になる
    assert info["turns_raw"] == 4
    assert info["turns_compressed"] == 26
    assert msgs[0]["role"] == "system"
    assert "圧縮" in msgs[0]["content"]
    assert "質問0" in msgs[0]["content"]
    # 最後の生ペアは最新のターン
    assert msgs[-2] == {"role": "user", "content": history[-1]["user"]}
    assert msgs[-1] == {"role": "assistant", "content": history[-1]["assistant"]}
    # 予算内に収まっている (概算)
    assert info["est_tokens"] <= 100_000 + 24_000 + 1_000


def _rec(turns: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(turns=turns)


def test_build_conversation_history_pairs_turns() -> None:
    rec = _rec(
        [
            {"role": "user", "text": "読んで"},
            {"role": "assistant", "text": "読みました。要点は3つです。"},
            {"role": "user", "text": "2番目は？"},
            {"role": "assistant", "text": "2番目は妊娠描写です。"},
        ]
    )
    assert build_conversation_history(rec) == [
        {"user": "読んで", "assistant": "読みました。要点は3つです。"},
        {"user": "2番目は？", "assistant": "2番目は妊娠描写です。"},
    ]


def test_build_conversation_history_drops_unpaired_and_empty() -> None:
    rec = _rec(
        [
            {"role": "user", "text": "中断された質問"},
            {"role": "assistant", "text": ""},
            {"role": "user", "text": "次の質問"},
            {"role": "assistant", "text": "答え"},
            {"role": "user", "text": "送信直後の質問（未応答）"},
        ]
    )
    assert build_conversation_history(rec) == [
        {"user": "次の質問", "assistant": "答え"}
    ]


def test_build_conversation_history_image_only_user_turn() -> None:
    rec = _rec(
        [
            {"role": "user", "text": "", "images": ["data:image/png;base64,xxx"]},
            {"role": "assistant", "text": "画像を確認しました。"},
        ]
    )
    assert build_conversation_history(rec) == [
        {"user": "（画像を添付しました）", "assistant": "画像を確認しました。"}
    ]


def test_build_conversation_history_falls_back_to_segments() -> None:
    # 保存タイミングの競合で text が空でも、segments に本文があれば拾う
    rec = _rec(
        [
            {"role": "user", "text": "読んで"},
            {
                "role": "assistant",
                "text": "",
                "segments": [
                    {"step": 1, "text": "", "reasoning": "", "tools": []},
                    {
                        "step": 2,
                        "text": "読みました。要点は3つです。",
                        "reasoning": "",
                        "tools": [],
                    },
                ],
            },
            {"role": "user", "text": "1番目は？"},
            {"role": "assistant", "text": "1番目は触手による性的行為です。"},
        ]
    )
    assert build_conversation_history(rec) == [
        {"user": "読んで", "assistant": "読みました。要点は3つです。"},
        {"user": "1番目は？", "assistant": "1番目は触手による性的行為です。"},
    ]
