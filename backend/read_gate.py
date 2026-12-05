"""話題ゲート付き想起（MemT read gate）。

ターン開始時にユーザーの発言を判定し、そのターンで MemT の読み出し
（llama-server の memt_read）を効かせるかどうかを決める。

判定は優先順に:

1. 想起トリガー: 「覚えてる」「前回」「だっけ」など、想起の意図を示す
   言い回しは索引との重なりに関係なく ON。
2. 個人カテゴリ: 名前・好きなもの・約束・予定など、ユーザー自身や
   関係性についての質問・言及は ON。
3. 話題一致: スロットの話題索引（index.jsonl = 過去ターンの commit 要約）
   との文字 bigram 重なりが閾値以上なら ON。
4. 継続（ヒステリシス）: 直前ターンが ON で、明確に無関係な新規話題の
   開始と判定できない場合は ON を維持する。「違うよ」「それで？」の
   ような短い相づち・訂正ターンで OFF に落とさない。
5. それ以外（明確に無関係な新規話題）は OFF。

索引はスロットフォルダの index.jsonl にターン完了ごとに1行ずつ追記され、
{ts, user, assistant} の JSON オブジェクトが入る。
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

INDEX_FILENAME = "index.jsonl"

# --- キーワード表 -----------------------------------------------------------

# 想起の意図を示す言い回し（台帳側 is_recall_query の発想を流用・拡張）
RECALL_TRIGGERS: tuple[str, ...] = (
    "覚えて", "おぼえて", "思い出", "思いだ",
    "前回", "この前", "さっき", "前にも", "前に話し", "前に言っ",
    "話したこと", "言ったこと", "教えたこと",
    "だっけ", "何だっけ", "なんだっけ", "なんだった",
    "残って", "残りは", "あと何が", "あとなに",
    "まだ作って", "まだやって", "まだ終わって", "まだ買って",
    "メモした", "メモって", "リストアップした",
    "台帳",
)

# ユーザー自身・関係性についてのカテゴリ（名前／好み／約束／予定／履歴）
PERSONAL_TRIGGERS: tuple[str, ...] = (
    "名前", "なんて呼", "何て呼", "呼び方", "自己紹介", "プロフィール",
    "好きな", "好きだっ", "好み", "苦手な", "嫌いな",
    "約束", "予定", "誕生日", "年齢", "何歳",
    "私の", "僕の", "俺の", "わたしの", "あたしの",
    "私のこと", "僕のこと", "俺のこと",
    "家族", "ペット",
)

# 短い相づち・訂正（正規化後に完全一致で判定する）
BACKCHANNEL_PHRASES: frozenset[str] = frozenset({
    "違うよ", "違う", "違います", "違うって", "そうじゃない", "じゃない",
    "それで", "で", "うん", "うんうん", "そう", "そうそう", "そうだね",
    "そうなんだ", "なんで", "どうして", "なぜ", "本当", "ほんと", "本当に",
    "へえ", "ふーん", "なるほど", "続き", "つづき", "それから", "他は",
    "ほかは", "はい", "お願い", "やって", "見せて", "あと", "もう一度",
    "もう一回", "なにそれ", "どういうこと", "え", "ん",
})

# 「明確に無関係な新規話題」とみなすための最小文字数（正規化後）。
# これより短い発言は、重なりゼロでも継続側に倒す（ヒステリシス）。
NEW_TOPIC_MIN_CHARS = 16
# 話題一致とみなすための bigram 最小一致数と被覆率
TOPIC_MIN_MATCHES = 3
TOPIC_MIN_COVERAGE = 0.22

# 照合前に取り除く定型の依頼表現（話題の内容ではないため、一致の材料にしない）。
# 実測で「教えてください」等の bigram が無関係な長文エントリへ誤一致したための対策。
FORMULA_PHRASES: tuple[str, ...] = (
    "教えてください", "教えて下さい", "教えて",
    "お願いいたします", "おねがいします", "お願いします",
    "してください", "してほしい",
    "ください", "下さい",
)

_PUNCT_RE = re.compile(r"[\s、。・,.!?！？:：;；「」『』（）()\[\]【】…〜~\-_/\\|]+")
_QUESTION_TAIL_RE = re.compile(r"(は|の|って|だ)\?$")


def normalize_text(text: str) -> str:
    """空白と句読点を除いた比較用文字列にする。"""
    return _PUNCT_RE.sub("", (text or "").strip().lower())


def _bigrams(normalized: str) -> set[str]:
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    return {normalized[i : i + 2] for i in range(len(normalized) - 1)}


def _match_normalize(text: str) -> str:
    """照合専用の正規化: 定型の依頼表現を除いてから句読点を落とす。"""
    stripped = text or ""
    for phrase in FORMULA_PHRASES:
        stripped = stripped.replace(phrase, "")
    return normalize_text(stripped)


def topic_coverage(user_text: str, entries: Iterable[dict[str, Any]]) -> tuple[float, int]:
    """ユーザー発言の bigram が索引エントリにどれだけ含まれるか。

    戻り値は (最大被覆率, その時の一致 bigram 数)。被覆率は
    「発言側 bigram のうちエントリに存在する割合」。
    定型の依頼表現（教えてください等）は両側から除いて照合する。
    """
    grams = _bigrams(_match_normalize(user_text))
    if not grams:
        return 0.0, 0
    best_cov = 0.0
    best_hits = 0
    for entry in entries:
        combined = f"{entry.get('user', '')} {entry.get('assistant', '')}"
        entry_grams = _bigrams(_match_normalize(combined))
        hits = len(grams & entry_grams)
        if hits:
            cov = hits / len(grams)
            if cov > best_cov:
                best_cov = cov
                best_hits = hits
    return best_cov, best_hits


def _is_backchannel(normalized: str) -> bool:
    if not normalized:
        return False
    if normalized in BACKCHANNEL_PHRASES:
        return True
    # 疑問の語尾だけが付いた短い断片（例: 「それは？」）も相づち扱い
    stripped = _QUESTION_TAIL_RE.sub("", normalized)
    return stripped in BACKCHANNEL_PHRASES


@dataclass(frozen=True)
class GateDecision:
    read: bool
    # "recall_trigger" | "personal" | "topic_match" | "continuation" | "off"
    reason: str


def decide_gate(
    user_text: str,
    entries: list[dict[str, Any]],
    prev_on: bool | None,
) -> GateDecision:
    """このターンの memt_read を判定する。

    prev_on は同一セッション・同一スロットでの直前ターンの判定結果
    （無ければ None）。継続判定（ヒステリシス）にだけ使う。
    """
    text = user_text or ""
    normalized = normalize_text(text)

    # 1. 想起トリガー
    if any(kw in text for kw in RECALL_TRIGGERS):
        return GateDecision(True, "recall_trigger")

    # 2. 個人カテゴリ
    if any(kw in text for kw in PERSONAL_TRIGGERS):
        return GateDecision(True, "personal")

    # 3. 話題一致
    cov, hits = topic_coverage(text, entries)
    if hits >= TOPIC_MIN_MATCHES and cov >= TOPIC_MIN_COVERAGE:
        return GateDecision(True, "topic_match")

    # 4. 継続: 直前が ON で、明確に無関係な新規話題でなければ維持する
    if prev_on:
        clearly_new = (
            len(normalized) >= NEW_TOPIC_MIN_CHARS
            and hits == 0
            and not _is_backchannel(normalized)
        )
        if not clearly_new:
            return GateDecision(True, "continuation")

    # 5. 明確に無関係な新規話題
    return GateDecision(False, "off")


# --- 索引ファイル -----------------------------------------------------------

def index_path(slot_dir: Path) -> Path:
    return Path(slot_dir) / INDEX_FILENAME


def load_index(slot_dir: Path) -> list[dict[str, Any]]:
    path = index_path(slot_dir)
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def append_index(
    slot_dir: Path,
    *,
    user_summary: str,
    assistant_summary: str,
    ts: float | None = None,
) -> None:
    """ターン完了時に1行追記する。呼び出し側で例外を握る前提。"""
    slot_dir = Path(slot_dir)
    slot_dir.mkdir(parents=True, exist_ok=True)
    entry = {
        "ts": ts if ts is not None else time.time(),
        "user": user_summary,
        "assistant": assistant_summary,
    }
    with index_path(slot_dir).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def backfill_index(slot_dir: Path, records: Iterable[Any], *, max_entries: int = 200) -> int:
    """既存セッション記録から索引を初回生成する。

    索引ファイルが既に存在する（空でない）場合は何もしない。
    records は SessionRecord 相当（recent_turns / turns を持つ）。
    戻り値は生成したエントリ数。
    """
    path = index_path(slot_dir)
    if path.exists() and path.stat().st_size > 0:
        return 0

    entries: list[dict[str, Any]] = []
    for rec in records:
        created = float(getattr(rec, "created_at", 0.0) or 0.0)
        recent = getattr(rec, "recent_turns", None) or []
        if recent:
            for pair in recent:
                u = str(pair.get("user") or "").strip()
                a = str(pair.get("assistant") or "").strip()
                if u and a:
                    entries.append({"ts": created, "user": u[:300], "assistant": a[:300]})
            continue
        turns = getattr(rec, "turns", None) or []
        pending_user: str | None = None
        for turn in turns:
            role = str(turn.get("role") or "")
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            if role == "user":
                pending_user = text
            elif role == "assistant" and pending_user:
                entries.append(
                    {"ts": created, "user": pending_user[:300], "assistant": text[:300]}
                )
                pending_user = None

    if not entries:
        return 0
    entries = entries[-max_entries:]
    slot_dir = Path(slot_dir)
    slot_dir.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return len(entries)
