# MemT-Harness

**MemT 対応 llama-server のための、ローカル WebUI 型エージェントハーネス。**
MemT モデルを「あなたのことを覚えた状態で、コーディングや作業ができる」実用品にするための実行基盤です。

![MemT-Harness WebUI](docs/screenshot.png)

> 動作デモ（再起動を跨いだ想起・台帳の残件回答）は Hugging Face のモデルページに GIF と動画があります:
> https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b

## 特徴

- **希釈防止 MemT Commit**: ターン終了時に「ユーザー指示」と「作業結果の短い要約」だけを `memt_commit` で記憶に書き込みます。長いコードブロックや生のツール出力（ファイル全文・シェルログ・差分全文）は記憶に混ぜません。各ターンで「何を commit したか」をインスペクタで確認できます。
- **純粋な MemT 想起設計**: 1ターン内のツールループ中のみ会話を積み上げ、次のユーザーターンでは過去ログを再送せず、MemT の記憶状態から引き出します。
- **話題ゲート付き想起**: 記憶の読み出し（`memt_read`）をターンごとに制御し、関係ない話題では記憶を効かせず、関係する話題が出た時だけ思い出させます。想起トリガー（「覚えてる？」「前回」等）と個人的な質問は常時 ON、話題が続く間は ON を維持し、判定結果と理由はターンの表示に小さく出ます。設定でゲート自体の ON/OFF も可能です（対応バイナリは HF の配布 zip）。
- **ツール 6 種**: `read_file` / `write_file` / `edit_file` / `run_shell` / `view_image` / `update_plan`（並列実行・パス単位ロック付き）
- **画像入力**: チャット欄へ `Ctrl+V` でスクリーンショットを直接貼り付け（ドラッグ＆ドロップ対応、mmproj 経由でモデルへ）
- **view_image**: エージェントが自分で生成した画像（レンダリング結果など）を実際に見てから報告します。「作ったつもり」報告を防ぎます
- **Layer ③ 台帳パネル**: サーバー内蔵の台帳（`/memt/ledger`）と双方向連動。タスクリストを会話で伝えると自動で仕分けされ、「残件は？」に台帳から正確に答えます（集合の差分計算は MemT 本体ではなく台帳の仕事、という設計です）
- **記憶スロット管理**: 記憶（状態ファイル＋台帳）を名前付きスロットとして複数保持。モデル別グループ表示・名前変更（フォルダ名連動）・複製・ゴミ箱（復旧可）・記憶⇔チャットの双方向表示。起動時は最後に使った記憶を開きます
- **セッション要約の自動引き継ぎ**: 新しいチャットを開くと、前セッションの要約（目的／完了／決定事項／残作業／重要パス・数値）が自動生成されて冒頭に差し込まれます。要約生成自体は記憶に commit されません
- **検収ループ**: 成果物（ファイル作成・変更、シェルによる生成物）が生まれたターンでは、最終報告の前に元の依頼と成果物を突き合わせて検証します。画像は `view_image`、コードは実行・構文チェック、文章やファイルは読み直して要件と照合し、不一致があれば直してから再検収します。周回上限は設定で変更可能（1/2/3/5/無制限、既定 2）。直しきれなかった点は「未達」として正直に報告します
- **自動回復**: 大きなファイルは最初から分割書き込みするよう誘導し、ツールコールの JSON が生成途中で壊れてもフィードバックを返して自動リトライ（連続3回まで）。失敗したターンは commit しません
- **設定 UI**: 接続中サーバーの実コンテキスト長（`n_ctx`）を自動取得・表示。コンテキスト長・KV キャッシュ量子化・最大出力トークン・Temperature 等に加え、llama-server の起動設定（モデルパス・MemT パス・mmproj・状態ファイル等）を GUI から編集・起動できます
- **OpenAI 互換プロキシ**: 外部クライアントからも auto-commit 付きで利用可能

## 必要なもの

| もの | 入手先 |
|---|---|
| MemT 対応 llama-server バイナリ | [HF: kabe0515/memt-Qwen4-35b-a3b](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b) の配布 zip（Linux x86_64 + NVIDIA GPU 用、CUDA 12 ランタイム同梱、sm_70〜sm_120） |
| MemT モデル一式（ベース GGUF・MemT サイドカー・mmproj） | 同 HF リポジトリ |
| Python 3.11+ | OS のパッケージ等 |
| [uv](https://docs.astral.sh/uv/)（推奨） | 無い場合は自動で python venv + pip にフォールバックします |
| Node.js | **通常は不要**（フロントはビルド済みを同梱）。フロントを再ビルドする場合のみ |

個人の設定・記憶データは `~/.memt-harness/`（config.json・状態ファイル・記憶スロット）に分離されており、このリポジトリには含まれません。

## クイックスタート

配布は GitHub のほか、Hugging Face のモデルリポジトリ [kabe0515/memt-Qwen4-35b-a3b](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b) にある `MemT-Harness.zip` からも取得できます（zip を展開して `./start.sh`）。

```bash
git clone https://github.com/kabedayo/MemT-Harness.git
cd MemT-Harness
./start.sh
```

ブラウザで `http://127.0.0.1:8787` を開きます（依存導入は初回のみ自動で行われます）。

llama-server の起動は2通り:

- **方法 A（GUI から起動）**: サイドバーの「モデル・コンテキスト設定」→「サーバー＆コンテキスト起動設定」で、HF から取得したバイナリ・モデル・MemT サイドカーのパスとコンテキスト長を入力し、「保存して起動」。
- **方法 B（CLI から起動）**: `.env.example` を `.env` にコピーしてパス等を設定し、`./start-llama-server.sh`。

画像入力を使う場合は mmproj のパス（`--mmproj`）も設定してください。

### 既定のモデルプロファイル

- **Qwen4-35B-A3B MemT**（ポート 18085）
- **Qwen3.5-9B MemT**（ポート 18087）

モデルパス等は空欄で同梱されています。設定モーダルで自分の環境のパスを入れてください。プロファイルは追加・編集・削除が可能です。

## 開発・テスト

```bash
# バックエンドテスト（33件）
uv run pytest

# フロントエンド再ビルド
cd frontend && npm ci && npm run build
```

## English summary

**MemT-Harness** is a local WebUI agent harness for MemT-enabled llama-server. It turns a MemT model into a practical working partner that remembers you while it codes and works:

- **Dilution-proof memory commits** — only your instruction and a short result summary are committed per turn; raw logs and code never pollute the memory state.
- **Recall from memory state, not from replayed logs** — past turns are not re-sent; the model recalls from its MemT state.
- Tools: file read/write/edit, shell, `view_image` (the agent actually looks at images it generated before reporting), and planning.
- Image input via clipboard paste (mmproj), a Layer-3 ledger panel for exact task/list management, named **memory slots** (per-model, renameable, trash/restore, bidirectional session links), automatic **session handover summaries**, and **self-recovery** from malformed tool-call JSON (chunked writes + bounded retries; failed turns are never committed).
- You also need the MemT-enabled llama-server binary and a MemT model: <https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b>

Quickstart: `./start.sh`, then open `http://127.0.0.1:8787`.

## ライセンス / License

Apache License 2.0（`LICENSE` ファイル参照）。モデル本体（Qwen4-35B-A3B MemT）も Apache-2.0 です。
