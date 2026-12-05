"""検索機能のテスト。

- web_search: モック HTTP（_http_fetch 差し替え）で結果を整形して返すこと
- web_fetch: SSRF 拒否（内部アドレス・非 http スキーム）と本文の切り捨て
- コミット要約の衛生: Web ツールの結果本文・スニペットが要約へ混入しないこと
- セッション検索エンドポイント: 一致・不一致・抜粋・大文字小文字非区別
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

# backend.main のモジュールレベル create_app() が本番ホームを触らないよう、
# import 前に分離ホームへ向ける（test_nomemt.py と同じ作法）。
_MODULE_HOME = tempfile.mkdtemp(prefix="memt-harness-search-import-")
os.environ.setdefault("MEMT_HARNESS_HOME", _MODULE_HOME)

import backend.tools as tools_mod  # noqa: E402
from backend.committer import summarize_tool_actions  # noqa: E402
from backend.config import ConfigManager  # noqa: E402
from backend.main import create_app  # noqa: E402
from backend.sessions import SessionStore  # noqa: E402
from backend.tools import ToolResult, execute_tool  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


DDG_HTML = """
<html><body>
<div class="result results_links">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage1&amp;rut=aaa">Example Page 1</a>
  <a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">Snippet one: 最初の結果の説明文です</a>
</div>
<div class="result results_links">
  <a class="result__a" href="https://example.org/direct">Direct Result 2</a>
  <a class="result__snippet" href="https://example.org/direct">Snippet two text</a>
</div>
<div class="result results_links">
  <a class="result__a" href="https://example.net/third">Third Result</a>
  <a class="result__snippet" href="https://example.net/third">Snippet three text</a>
</div>
</body></html>
""".encode("utf-8")


@pytest.fixture
def mock_fetch(monkeypatch: pytest.MonkeyPatch):
    """backend.tools._http_fetch を差し替える。返す値を差し替え側で設定できる。"""
    state: dict = {
        "response": ("https://html.duckduckgo.com/html/", 200, "text/html; charset=utf-8", DDG_HTML),
        "calls": [],
    }

    async def fake_fetch(url: str, *, timeout_sec: float, max_bytes: int):
        state["calls"].append(url)
        return state["response"]

    monkeypatch.setattr(tools_mod, "_http_fetch", fake_fetch)
    return state


@pytest.mark.asyncio
async def test_web_search_formats_results(tmp_path: Path, mock_fetch) -> None:
    res = await execute_tool("web_search", {"query": "Example Page"}, str(tmp_path))
    assert res.ok
    # DDG リダイレクト URL が実 URL へ展開されている
    assert "https://example.com/page1" in res.model_output
    assert "Example Page 1" in res.model_output
    assert "Snippet one" in res.model_output
    assert "Direct Result 2" in res.model_output
    assert res.meta["count"] == 3
    assert res.meta["urls"][0] == "https://example.com/page1"
    # 検索エンドポイントへクエリが渡っている（主経路の Yahoo! JAPAN は p= パラメータ）
    assert "p=Example" in mock_fetch["calls"][0]


BING_HTML = """
<html><body><ol id="b_results">
<li class="b_algo"><h2><a target="_blank" href="https://www.bing.com/ck/a?!&amp;&amp;p=xyz&amp;u=a1aHR0cHM6Ly9leGFtcGxlLmNvbS9iaW5nLXBhZ2U&amp;ntb=1">Bing <strong>Result</strong> Title</a></h2><div class="b_caption"><p>Bing snippet text here</p></div></li>
<li class="b_algo"><h2><a href="https://example.org/plain">Plain Title</a></h2><div class="b_caption"><p>Plain snippet</p></div></li>
</ol></body></html>
""".encode("utf-8")


@pytest.mark.asyncio
async def test_web_search_bing_results(tmp_path: Path, mock_fetch) -> None:
    mock_fetch["response"] = ("https://www.bing.com/search", 200, "text/html; charset=utf-8", BING_HTML)
    res = await execute_tool("web_search", {"query": "bing query"}, str(tmp_path))
    assert res.ok
    assert res.meta["engine"] == "bing"
    assert res.meta["count"] == 2
    # /ck/a リダイレクトが実 URL へ展開され、タイトル内の <strong> が除去されている
    assert res.meta["urls"][0] == "https://example.com/bing-page"
    assert "Bing Result Title" in res.model_output
    assert "Bing snippet text here" in res.model_output
    assert "Plain snippet" in res.model_output


YAHOO_HTML = """
<html><body>
<div class="sw-CardBase"><div class="sw-Card Algo"><section>
<div class="sw-Card__section sw-Card__section--header"><div class="sw-Card__title"><a href="https://dic.pixiv.net/a/%E8%A7%A6%E6%89%8B" class="sw-Card__titleInner"><h3 class="sw-Card__titleMain"><span>触手 (しょくしゅ)とは【ピクシブ百科事典】</span></h3></a></div></div>
<div class="sw-Card__section"><p class="sw-Card__summary">
    <span class="util-Text--sub">2025/12/1</span>
    <span class="util-Delimiter">-</span>触手とは、イカやタコなどの頭足類が持つ腕のこと。創作における触手についても解説する。</p></div>
</section></div></div>
<div class="sw-CardBase"><div class="sw-Card AnswerAuction"><section>
<div class="sw-Card__section sw-Card__section--header"><div class="sw-Card__title"><a href="https://auctions.yahoo.co.jp/search/search?p=x" class="sw-Card__titleInner"><h3 class="sw-Card__titleMain"><span>触手をすべて見る（999件）</span></h3></a></div></div>
</section></div></div>
<div class="sw-CardBase"><div class="sw-Card Algo Algo-anotherSuggest"><section>
<div class="sw-Card__section sw-Card__section--header"><div class="sw-Card__title"><a href="https://ja.wikipedia.org/wiki/%E8%A7%A6%E6%89%8B%E8%B2%AC%E3%82%81" class="sw-Card__titleInner"><h3 class="sw-Card__titleMain"><span>触手責め - Wikipedia</span></h3></a></div></div>
<div class="sw-Card__section"><p class="sw-Card__summary">触手責めとは、フィクションにおけるシチュエーションのこと。</p></div>
</section></div></div>
</body></html>
""".encode("utf-8")


@pytest.mark.asyncio
async def test_web_search_yahoo_results(tmp_path: Path, mock_fetch) -> None:
    mock_fetch["response"] = ("https://search.yahoo.co.jp/search", 200, "text/html; charset=utf-8", YAHOO_HTML)
    res = await execute_tool("web_search", {"query": "触手"}, str(tmp_path))
    assert res.ok
    assert res.meta["engine"] == "yahoo"
    # Answer 系の自社サービス誘導カードは結果に含めない
    assert res.meta["count"] == 2
    assert res.meta["urls"][0] == "https://dic.pixiv.net/a/%E8%A7%A6%E6%89%8B"
    assert "ピクシブ百科事典" in res.model_output
    assert "触手責め - Wikipedia" in res.model_output
    # スニペット冒頭の日付は本文に含めない
    assert "2025/12/1" not in res.model_output
    # 主経路として Yahoo! JAPAN へ最初に問い合わせている
    assert "search.yahoo.co.jp" in mock_fetch["calls"][0]


def _routing_fetch(monkeypatch: pytest.MonkeyPatch, by_host: dict[str, bytes]):
    """ホスト名で返す HTML を切り替える _http_fetch フェイク。"""

    async def fake_fetch(url: str, *, timeout_sec: float, max_bytes: int):
        for host, body in by_host.items():
            if host in url:
                return (url, 200, "text/html; charset=utf-8", body)
        return (url, 200, "text/html; charset=utf-8", b"<html></html>")

    monkeypatch.setattr(tools_mod, "_http_fetch", fake_fetch)


@pytest.mark.asyncio
async def test_web_search_yahoo_empty_falls_back_to_bing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Yahoo のページ構造が変わって抽出 0 件になった場合は Bing が引き受ける
    _routing_fetch(monkeypatch, {"yahoo": b"<html></html>", "bing": BING_RELEVANT_HTML})
    res = await execute_tool("web_search", {"query": "触手エロ小説 おすすめ"}, str(tmp_path))
    assert res.ok
    assert res.meta["engine"] == "bing"


YAHOO_IRRELEVANT_HTML = """
<html><body>
<div class="sw-CardBase"><div class="sw-Card Algo"><section>
<div class="sw-Card__section sw-Card__section--header"><div class="sw-Card__title"><a href="https://www.nyny.co.jp/salon/112818/" class="sw-Card__titleInner"><h3 class="sw-Card__titleMain"><span>美容室 NYNY 阪急西宮北口店</span></h3></a></div></div>
<div class="sw-Card__section"><p class="sw-Card__summary">ヘアサロン・美容院のご予約はこちら</p></div>
</section></div></div>
</body></html>
""".encode("utf-8")


@pytest.mark.asyncio
async def test_web_search_yahoo_irrelevant_falls_back_to_bing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Yahoo が無関係な結果しか返さない場合も関連性ゲートで弾いて Bing へ落とす
    _routing_fetch(monkeypatch, {"yahoo": YAHOO_IRRELEVANT_HTML, "bing": BING_RELEVANT_HTML})
    res = await execute_tool("web_search", {"query": "触手エロ小説 おすすめ"}, str(tmp_path))
    assert res.ok
    assert res.meta["engine"] == "bing"
    assert "ピクシブ百科事典" in res.model_output


@pytest.mark.asyncio
async def test_web_search_bing_filtered_adult_query_succeeds_via_yahoo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 本命ケース: Bing がフィルタで無関係な結果を返す成人向けクエリでも、
    # 主経路の Yahoo が実結果を返すため検索が成功する
    _routing_fetch(monkeypatch, {"yahoo": YAHOO_HTML, "bing": BING_IRRELEVANT_HTML})
    res = await execute_tool("web_search", {"query": "触手エロ小説 おすすめ"}, str(tmp_path))
    assert res.ok
    assert res.meta["engine"] == "yahoo"
    assert "ピクシブ百科事典" in res.model_output


@pytest.mark.asyncio
async def test_web_search_zero_results_is_error(tmp_path: Path, mock_fetch) -> None:
    mock_fetch["response"] = ("https://html.duckduckgo.com/html/", 200, "text/html", b"<html></html>")
    res = await execute_tool("web_search", {"query": "何もヒットしない"}, str(tmp_path))
    assert not res.ok
    assert "検索結果" in res.model_output


BING_IRRELEVANT_HTML = """
<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://www.nyny.co.jp/salon/112818/">美容室 NYNY 阪急西宮北口店</a></h2><div class="b_caption"><p>ヘアサロン・美容院のご予約はこちら</p></div></li>
<li class="b_algo"><h2><a href="https://example.jp/lms/">WebClass ログイン</a></h2><div class="b_caption"><p>学習管理システムのログインページです</p></div></li>
</ol></body></html>
""".encode("utf-8")


@pytest.mark.asyncio
async def test_web_search_irrelevant_results_become_guidance_error(tmp_path: Path, mock_fetch) -> None:
    # Bing がフィルタで無関係な結果だけを返すケース: ゴミ結果をモデルへ渡すと
    # 再検索ループになるため、直接取得への誘導を含むエラーにする
    mock_fetch["response"] = ("https://www.bing.com/search", 200, "text/html; charset=utf-8", BING_IRRELEVANT_HTML)
    res = await execute_tool("web_search", {"query": "触手エロ小説 おすすめ"}, str(tmp_path))
    assert not res.ok
    assert "無関係" in res.model_output
    assert "web_fetch" in res.model_output


BING_RELEVANT_HTML = """
<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://dic.pixiv.net/a/%E8%A7%A6%E6%89%8B">触手 (しょくしゅ)とは【ピクシブ百科事典】</a></h2><div class="b_caption"><p>触手とは、イカやタコなどの頭足類が持つ腕のこと。創作における触手についても解説する。</p></div></li>
</ol></body></html>
""".encode("utf-8")


@pytest.mark.asyncio
async def test_web_search_relevant_japanese_results_pass(tmp_path: Path, mock_fetch) -> None:
    mock_fetch["response"] = ("https://www.bing.com/search", 200, "text/html; charset=utf-8", BING_RELEVANT_HTML)
    res = await execute_tool("web_search", {"query": "触手エロ小説 おすすめ"}, str(tmp_path))
    assert res.ok
    assert res.meta["engine"] == "bing"
    assert "ピクシブ百科事典" in res.model_output


@pytest.mark.asyncio
async def test_web_search_generic_only_query_skips_relevance_gate(tmp_path: Path, mock_fetch) -> None:
    # 汎用語だけのクエリは判定材料が無いため、ゲートをかけず従来どおり返す
    mock_fetch["response"] = ("https://www.bing.com/search", 200, "text/html; charset=utf-8", BING_IRRELEVANT_HTML)
    res = await execute_tool("web_search", {"query": "おすすめ ランキング"}, str(tmp_path))
    assert res.ok
    assert res.meta["count"] == 2


@pytest.mark.asyncio
async def test_web_fetch_rejects_private_and_loopback(tmp_path: Path) -> None:
    for url in (
        "http://127.0.0.1:8787/api/status",
        "http://192.168.1.10/admin",
        "http://[::1]:8080/",
        "file:///etc/passwd",
        "ftp://example.com/file",
    ):
        res = await execute_tool("web_fetch", {"url": url}, str(tmp_path))
        assert not res.ok, url
        assert "禁止" in res.model_output or "許可" in res.model_output, url


@pytest.mark.asyncio
async def test_web_fetch_extracts_text_and_truncates(tmp_path: Path, mock_fetch) -> None:
    long_body = "これは本文の段落です。" * 2000  # 約22,000字
    page = (
        "<html><head><title>テストページタイトル</title>"
        "<style>.x{color:red}</style></head><body>"
        "<script>var secret = 1;</script>"
        f"<h1>見出し</h1><p>{long_body}</p>"
        "</body></html>"
    ).encode("utf-8")
    mock_fetch["response"] = ("https://example.com/article", 200, "text/html; charset=utf-8", page)
    res = await execute_tool("web_fetch", {"url": "https://example.com/article"}, str(tmp_path))
    assert res.ok
    assert "テストページタイトル" in res.model_output
    assert "見出し" in res.model_output
    # script / style の中身は本文に含まれない
    assert "var secret" not in res.model_output
    assert "color:red" not in res.model_output
    # 既定上限（8000字 + ヘッダ）で切り捨てられている
    assert res.truncated
    assert len(res.model_output) < 9000
    assert res.meta["url"] == "https://example.com/article"


def test_commit_summary_excludes_web_bodies() -> None:
    search_res = ToolResult(
        name="web_search",
        ok=True,
        summary="Web検索: クエリ (1件)",
        model_output="SECRET_SNIPPET_TEXT",
        meta={"query": "MemT ハーネス", "count": 1, "urls": ["https://example.com/page1"]},
    )
    fetch_res = ToolResult(
        name="web_fetch",
        ok=True,
        summary="Web取得: 例",
        model_output="SECRET_FETCHED_BODY",
        meta={"url": "https://example.com/page1", "title": "例", "status": 200},
    )
    line = summarize_tool_actions([search_res, fetch_res])
    assert "SECRET_SNIPPET_TEXT" not in line
    assert "SECRET_FETCHED_BODY" not in line
    assert "MemT ハーネス" in line
    assert "https://example.com/page1" in line


# --- セッション検索エンドポイント --------------------------------------------


def _make_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, SessionStore]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("MEMT_HARNESS_HOME", str(home))
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "llama_server_url": "http://127.0.0.1:1",
                "workspace_dir": str(tmp_path),
                "auto_commit": False,
            }
        ),
        encoding="utf-8",
    )
    cfg_mgr = ConfigManager(path=cfg_path)
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")
    app = create_app(config_manager=cfg_mgr, session_store=sessions)
    return TestClient(app), sessions


def test_session_search_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, sessions = _make_client(tmp_path, monkeypatch)

    s1 = sessions.create(title="Blender 作業")
    sessions.save_full(
        s1.id,
        turns=[
            {"id": "u1", "role": "user", "text": "Blenderで秋のシーンを作ってください"},
            {"id": "a1", "role": "assistant", "text": "レンダリングが完了しました。木と落ち葉を配置しています。"},
        ],
    )
    s2 = sessions.create(title="設定メモ")
    sessions.save_full(
        s2.id,
        turns=[
            {"id": "u1", "role": "user", "text": "LLAMA server のポートを教えて"},
            {"id": "a1", "role": "assistant", "text": "18085 です。"},
        ],
    )

    # 一致（ユーザー発言）
    resp = client.get("/api/sessions/search", params={"q": "Blender"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["query"] == "Blender"
    assert len(data["results"]) == 1
    r0 = data["results"][0]
    assert r0["session_id"] == s1.id
    assert r0["title"] == "Blender 作業"
    assert r0["updated_at"] > 0
    excerpts = [m["excerpt"] for m in r0["matches"]]
    assert any("Blender" in e for e in excerpts)
    roles = [m["role"] for m in r0["matches"]]
    assert "user" in roles

    # アシスタント発言への一致
    resp = client.get("/api/sessions/search", params={"q": "落ち葉"})
    results = resp.json()["results"]
    assert len(results) == 1
    assert any(m["role"] == "assistant" for m in results[0]["matches"])

    # 大文字小文字を区別しない
    resp = client.get("/api/sessions/search", params={"q": "llama"})
    results = resp.json()["results"]
    assert len(results) == 1
    assert results[0]["session_id"] == s2.id

    # 不一致
    resp = client.get("/api/sessions/search", params={"q": "存在しないキーワード"})
    assert resp.json()["results"] == []

    # 空クエリ
    resp = client.get("/api/sessions/search")
    assert resp.json()["results"] == []

    # 通常のセッション取得が検索ルートに邪魔されていないこと
    resp = client.get(f"/api/sessions/{s1.id}")
    assert resp.status_code == 200
    assert resp.json()["id"] == s1.id


def test_session_store_search_excerpt_window() -> None:
    from backend.sessions import make_search_excerpt

    text = "あ" * 100 + "キーワード" + "い" * 200
    excerpt = make_search_excerpt(text, "キーワード")
    assert "キーワード" in excerpt
    assert excerpt.startswith("…")
    assert excerpt.endswith("…")
    assert len(excerpt) < 160
