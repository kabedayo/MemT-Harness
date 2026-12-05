import { useEffect, useRef, useState } from "react";
import {
  Brain,
  CheckCircle2,
  Circle,
  Download,
  MessageSquare,
  MessageSquarePlus,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Pencil,
  Plus,
  Power,
  RefreshCw,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Sun,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type {
  ChatSessionSummary,
  HarnessConfig,
  ManagedServerInfo,
  MemorySlot,
  ServerStatus,
  SessionSearchResult,
} from "../types";
import { searchSessions } from "../api";

function formatShortTime(tsSec: number): string {
  const d = new Date(tsSec * 1000);
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hh = String(d.getHours()).padStart(2, "0");
  const mi = String(d.getMinutes()).padStart(2, "0");
  return `${mm}/${dd} ${hh}:${mi}`;
}

function formatSize(bytes: number): string {
  if (!bytes) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function Sidebar({
  collapsed,
  onToggleCollapse,
  darkMode,
  onToggleTheme,
  busy,
  config,
  server,
  onRefresh,
  onUpdateConfig,
  onTogglePersist,
  onAddLedger,
  onCompleteLedger,
  onClearLedger,
  onUploadState,
  onResetState,
  onClearChat,
  onNewChat,
  sessions,
  activeSessionId,
  onSelectSession,
  onRenameSession,
  onDeleteSession,
  memories,
  activeMemoryId,
  memoryBusy,
  onActivateMemory,
  onCreateMemory,
  onDuplicateMemory,
  onRenameMemory,
  onTrashMemory,
  onRestoreMemory,
  onDeleteMemory,
  onSelectProfile,
  onOpenSettings,
  onShutdown,
  proxyAutoCommits,
  managedServer,
}: {
  collapsed: boolean;
  onToggleCollapse: () => void;
  darkMode: boolean;
  onToggleTheme: () => void;
  busy: boolean;
  config: HarnessConfig | null;
  server: ServerStatus | null;
  managedServer: ManagedServerInfo | null;
  proxyAutoCommits: number;
  sessions: ChatSessionSummary[];
  activeSessionId: string | null;
  onRefresh: () => void;
  onUpdateConfig: (patch: Partial<HarnessConfig>) => Promise<void>;
  onTogglePersist: (enabled: boolean) => Promise<void>;
  onAddLedger: (text: string) => Promise<void>;
  onCompleteLedger: (id: number) => Promise<void>;
  onClearLedger: () => Promise<void>;
  onUploadState: (file: File) => Promise<void>;
  onResetState: () => Promise<void>;
  onClearChat: () => void;
  onNewChat: () => Promise<void>;
  onSelectSession: (sessionId: string) => Promise<void>;
  onRenameSession: (sessionId: string, title: string) => Promise<void>;
  onDeleteSession: (sessionId: string) => Promise<void>;
  memories: MemorySlot[];
  activeMemoryId: string | null;
  memoryBusy: boolean;
  onActivateMemory: (slot: MemorySlot) => Promise<void>;
  onCreateMemory: () => Promise<void>;
  onDuplicateMemory: (slot: MemorySlot) => Promise<void>;
  onRenameMemory: (slot: MemorySlot) => Promise<void>;
  onTrashMemory: (slot: MemorySlot) => Promise<void>;
  onRestoreMemory: (slot: MemorySlot) => Promise<void>;
  onDeleteMemory: (slot: MemorySlot) => Promise<void>;
  onSelectProfile: (profileId: string) => Promise<void>;
  onOpenSettings: (tab?: "inference" | "server" | "proxy") => void;
  onShutdown: () => void;
}) {
  const [wsInput, setWsInput] = useState("");
  const [urlInput, setUrlInput] = useState("");
  const [newTask, setNewTask] = useState("");
  const stateInputRef = useRef<HTMLInputElement | null>(null);

  // 会話全文検索: 入力がある間は履歴一覧を検索結果に切り替える
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<SessionSearchResult[] | null>(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const searching = searchQuery.trim().length > 0;

  useEffect(() => {
    const q = searchQuery.trim();
    if (!q) {
      setSearchResults(null);
      setSearchLoading(false);
      return;
    }
    setSearchLoading(true);
    let cancelled = false;
    const timer = setTimeout(async () => {
      try {
        const results = await searchSessions(q);
        if (!cancelled) {
          setSearchResults(results);
          setSearchLoading(false);
        }
      } catch {
        if (!cancelled) {
          setSearchResults([]);
          setSearchLoading(false);
        }
      }
    }, 300);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [searchQuery]);

  const ledger = server?.ledger;
  const items = ledger?.items ?? [];
  const memtDisabled = server != null && !server.memt_enabled;

  if (collapsed) {
    return (
      <aside className="sidebar collapsed">
        <div className="sidebar-header" style={{ flexDirection: "column", gap: 6 }}>
          <button type="button" className="icon-btn" onClick={onToggleCollapse} title="サイドバーを開く">
            <PanelLeftOpen size={17} />
          </button>
          <button
            type="button"
            className="icon-btn"
            disabled={busy}
            onClick={onNewChat}
            title="新しいチャットを開く"
          >
            <MessageSquarePlus size={17} />
          </button>
          <button
            type="button"
            className="icon-btn shutdown-icon-btn"
            disabled={busy}
            onClick={onShutdown}
            title="サーバーとハーネスを停止する"
          >
            <Power size={17} />
          </button>
        </div>
      </aside>
    );
  }

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <div className="brand">
          <Brain size={17} style={{ color: "var(--accent)", flexShrink: 0 }} />
          <span>MemT Harness</span>
          <span className="brand-badge">v1</span>
        </div>
        <div style={{ display: "flex", gap: 2 }}>
          <button type="button" className="icon-btn" onClick={() => onOpenSettings("inference")} title="コンテキスト・モデル・OpenCode設定">
            <SlidersHorizontal size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={onToggleTheme} title="テーマ切替">
            {darkMode ? <Sun size={15} /> : <Moon size={15} />}
          </button>
          <button type="button" className="icon-btn" onClick={onRefresh} disabled={busy} title="接続再確認">
            <RefreshCw size={15} />
          </button>
          <button type="button" className="icon-btn" onClick={onToggleCollapse} title="閉じる">
            <PanelLeftClose size={15} />
          </button>
        </div>
      </div>

      <div style={{ padding: "8px 12px 0" }}>
        <button
          type="button"
          className="shutdown-btn"
          disabled={busy}
          onClick={onShutdown}
          title="モデルサーバーとハーネス本体を停止します"
        >
          <Power size={14} />
          サーバーを停止
        </button>
      </div>

      <div className="sidebar-scroll">
        {/* New Chat + Past Chat History */}
        <section className="sidebar-section">
          <button
            type="button"
            className="btn primary"
            style={{ width: "100%", padding: "7px 10px" }}
            disabled={busy}
            onClick={onNewChat}
          >
            <MessageSquarePlus size={14} />
            新しいチャット
          </button>

          <div className="section-title" style={{ marginTop: 4 }}>
            <span>チャット履歴</span>
            <span>
              {searching
                ? searchLoading
                  ? "検索中..."
                  : `検索結果 ${(searchResults ?? []).length} 件`
                : `${sessions.length} 件`}
            </span>
          </div>

          <div className="input-row" style={{ marginBottom: 4 }}>
            <Search size={13} style={{ color: "var(--muted-fg)", flexShrink: 0 }} />
            <input
              className="text-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="過去の会話を検索..."
              disabled={busy}
            />
            {searchQuery && (
              <button
                type="button"
                className="icon-btn"
                style={{ padding: 3 }}
                title="検索をクリア"
                onClick={() => setSearchQuery("")}
              >
                <X size={13} />
              </button>
            )}
          </div>

          <div className="history-list">
            {searching ? (
              searchLoading && searchResults === null ? (
                <div style={{ fontSize: 11.5, color: "var(--muted-fg)", padding: "6px 6px" }}>
                  検索中...
                </div>
              ) : (searchResults ?? []).length === 0 ? (
                <div style={{ fontSize: 11.5, color: "var(--muted-fg)", padding: "6px 6px" }}>
                  一致する会話がありません
                </div>
              ) : (
                (searchResults ?? []).map((r) => {
                  const isActive = r.session_id === activeSessionId;
                  return (
                    <div
                      key={r.session_id}
                      className={`history-item ${isActive ? "active" : ""}`}
                      style={{ alignItems: "flex-start" }}
                      onClick={() => {
                        if (!busy && !isActive) onSelectSession(r.session_id);
                      }}
                      title={`${r.title}\n更新: ${formatShortTime(r.updated_at)}`}
                    >
                      <MessageSquare size={13} style={{ flexShrink: 0, opacity: 0.7, marginTop: 2 }} />
                      <div className="history-item-meta">
                        <span className="history-item-title">{r.title}</span>
                        <span className="history-item-sub">
                          {formatShortTime(r.updated_at)} · {Math.ceil(r.message_count / 2)}ターン
                        </span>
                        {r.matches.map((m, i) => (
                          <span key={i} className="search-excerpt">
                            <span className="search-excerpt-role">
                              {m.role === "user"
                                ? "あなた"
                                : m.role === "assistant"
                                  ? "アシスタント"
                                  : "タイトル"}
                              :
                            </span>{" "}
                            {m.excerpt}
                          </span>
                        ))}
                      </div>
                    </div>
                  );
                })
              )
            ) : sessions.length === 0 ? (
              <div style={{ fontSize: 11.5, color: "var(--muted-fg)", padding: "6px 6px" }}>
                まだ履歴がありません
              </div>
            ) : (
              sessions.map((s) => {
                const isActive = s.id === activeSessionId;
                return (
                  <div
                    key={s.id}
                    className={`history-item ${isActive ? "active" : ""}`}
                    onClick={() => {
                      if (!busy && !isActive) onSelectSession(s.id);
                    }}
                    title={`${s.title}\n更新: ${formatShortTime(s.updated_at)}`}
                  >
                    <MessageSquare size={13} style={{ flexShrink: 0, opacity: 0.7 }} />
                    <div className="history-item-meta">
                      <span className="history-item-title">{s.title}</span>
                      <span className="history-item-sub">
                        {formatShortTime(s.updated_at)} · {Math.ceil(s.message_count / 2)}ターン
                      </span>
                    </div>
                    <div className="history-item-actions" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className="icon-btn"
                        style={{ padding: 3 }}
                        disabled={busy}
                        title="名前を変更"
                        onClick={() => {
                          const next = window.prompt("チャット名を入力", s.title);
                          if (next && next.trim() && next.trim() !== s.title) {
                            onRenameSession(s.id, next.trim());
                          }
                        }}
                      >
                        <Pencil size={12} />
                      </button>
                      <button
                        type="button"
                        className="icon-btn"
                        style={{ padding: 3, color: "var(--err)" }}
                        disabled={busy}
                        title="この履歴を削除"
                        onClick={() => onDeleteSession(s.id)}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </section>

        {/* Memory Slots (記憶スロット) */}
        <section className="sidebar-section">
          <div className="section-title">
            <span>記憶スロット</span>
            <span>{memories.filter((m) => !m.trashed).length} 件</span>
          </div>
          {(() => {
            const active = memories.find((m) => m.id === activeMemoryId) ?? null;
            return (
              <div
                style={{
                  padding: "6px 8px",
                  border: "1px solid var(--border)",
                  borderRadius: 6,
                  fontSize: 12,
                  marginBottom: 6,
                }}
              >
                いまの記憶: <strong>{active ? active.name : "（未選択）"}</strong>
                {active && (
                  <span style={{ color: "var(--muted-fg)", marginLeft: 6 }}>
                    {active.profile_name} / {formatSize(active.size_bytes)}
                  </span>
                )}
              </div>
            );
          })()}
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {(() => {
              const groups = new Map<string, MemorySlot[]>();
              for (const m of memories.filter((x) => !x.trashed)) {
                const key = m.profile_name || m.profile_id;
                groups.set(key, [...(groups.get(key) ?? []), m]);
              }
              return [...groups.entries()].map(([groupName, slots]) => (
                <div key={groupName}>
                  <div style={{ fontSize: 11, color: "var(--muted-fg)", margin: "4px 0 2px" }}>
                    {groupName}
                  </div>
                  {slots.map((m) => {
                    const isActive = m.id === activeMemoryId;
                    const incompatible = !m.compatible;
                    const memtUnavailable = m.memt_available === false;
                    return (
                      <div
                        key={m.id}
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: 4,
                          padding: "4px 6px",
                          borderRadius: 6,
                          background: isActive ? "var(--surface-2, rgba(127,127,127,0.12))" : "transparent",
                          opacity: (incompatible || memtUnavailable) && !isActive ? 0.55 : 1,
                        }}
                        title={
                          memtUnavailable
                            ? "このプロファイルには MemT サイドカーが無いため、記憶スロットは使えません"
                            : incompatible
                              ? `対象モデル: ${m.profile_name}（現在は ${config?.model_profiles.find((p) => p.id === config?.active_profile_id)?.name ?? "別モデル"} を使用中。切替でモデルも切り替わります）`
                              : m.folder
                        }
                      >
                        <span style={{ flex: 1, fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {m.name}
                          {isActive && <span style={{ color: "var(--accent)", marginLeft: 4 }}>●使用中</span>}
                          {incompatible && !isActive && (
                            <span style={{ color: "var(--muted-fg)", marginLeft: 4 }}>対象モデル: {m.profile_name}</span>
                          )}
                          {memtUnavailable && !isActive && (
                            <span style={{ color: "var(--muted-fg)", marginLeft: 4 }}>MemTなし</span>
                          )}
                        </span>
                        {!isActive && (
                          <button
                            type="button"
                            className="btn"
                            style={{ padding: "2px 8px", fontSize: 11 }}
                            disabled={busy || memoryBusy || memtUnavailable}
                            title={
                              memtUnavailable
                                ? "このプロファイルには MemT サイドカーが無いため、記憶スロットは使えません"
                                : undefined
                            }
                            onClick={() => onActivateMemory(m)}
                          >
                            切替
                          </button>
                        )}
                        <button type="button" className="icon-btn" style={{ padding: 3 }} disabled={busy || memoryBusy} title="複製" onClick={() => onDuplicateMemory(m)}>
                          <Plus size={12} />
                        </button>
                        <button type="button" className="icon-btn" style={{ padding: 3 }} disabled={busy || memoryBusy} title="名前変更" onClick={() => onRenameMemory(m)}>
                          <Pencil size={12} />
                        </button>
                        {!isActive && (
                          <button type="button" className="icon-btn" style={{ padding: 3, color: "var(--err)" }} disabled={busy || memoryBusy} title="ゴミ箱へ" onClick={() => onTrashMemory(m)}>
                            <Trash2 size={12} />
                          </button>
                        )}
                      </div>
                    );
                  })}
                </div>
              ));
            })()}
          </div>
          <button
            type="button"
            className="btn"
            style={{ width: "100%", padding: "5px 10px", marginTop: 6 }}
            disabled={busy || memoryBusy}
            onClick={onCreateMemory}
          >
            <Plus size={13} /> 新しい記憶
          </button>
          {memories.some((m) => m.trashed) && (
            <div style={{ marginTop: 8 }}>
              <div style={{ fontSize: 11, color: "var(--muted-fg)", marginBottom: 2 }}>ゴミ箱</div>
              {memories
                .filter((m) => m.trashed)
                .map((m) => (
                  <div key={m.id} style={{ display: "flex", alignItems: "center", gap: 4, padding: "3px 6px", opacity: 0.75 }}>
                    <span style={{ flex: 1, fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {m.name}
                    </span>
                    <button type="button" className="btn" style={{ padding: "2px 8px", fontSize: 11 }} disabled={busy || memoryBusy} onClick={() => onRestoreMemory(m)}>
                      復旧
                    </button>
                    <button type="button" className="icon-btn" style={{ padding: 3, color: "var(--err)" }} disabled={busy || memoryBusy} title="完全に削除" onClick={() => onDeleteMemory(m)}>
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
            </div>
          )}
        </section>

        {/* Server Connection & Model Switcher */}
        <section className="sidebar-section">
          <div className="section-title">
            <span>モデル / llama-server</span>
            <span>Slot {config?.slot_id ?? 0}</span>
          </div>
          {config && config.model_profiles.length > 0 && (
            <select
              className="select-input"
              value={config.active_profile_id}
              disabled={busy}
              onChange={(e) => onSelectProfile(e.target.value)}
              title="使用する MemT モデルプロファイルを切り替え"
            >
              {config.model_profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name} ({p.template_family})
                </option>
              ))}
            </select>
          )}
          {config &&
            managedServer?.managed_running &&
            managedServer.launched_profile_id &&
            managedServer.launched_profile_id !== config.active_profile_id && (
              <div className="pill warn" style={{ marginTop: 6, whiteSpace: "normal" }}>
                注意: サーバーは「
                {config.model_profiles.find((p) => p.id === managedServer.launched_profile_id)?.name ??
                  managedServer.launched_profile_id}
                」で稼働中です。選択中のプロファイルとは異なります
              </div>
            )}
          <div className="status-card">
            <div className="status-line">
              <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
                <span className={`dot ${server?.connected ? "ok" : "err"}`} />
                {server?.connected ? server.model_name : "未接続"}
              </span>
              <button type="button" className="btn sm" onClick={onClearChat} disabled={busy}>
                表示クリア
              </button>
            </div>

            <div className="pill-row">
              <span className={`pill ${server?.memt_enabled ? "ok" : "err"}`}>
                MemT {server?.memt_enabled ? "有効" : "無効"}
              </span>
              {server?.template_family && (
                <span className="pill">{server.template_family}</span>
              )}
              {server?.n_ctx && (
                <span
                  className={`pill ${server.n_ctx < 8192 ? "warn" : "ok"}`}
                  title="接続中 llama-server のコンテキスト長 (n_ctx)"
                >
                  ctx {server.n_ctx.toLocaleString()}
                </span>
              )}
              <span className={`pill ${server?.vision_enabled ? "ok" : ""}`}>
                Vision {server?.vision_enabled ? "ON" : "OFF"}
              </span>
              {server?.persist_configured && (
                <span className={`pill ${server.persist_enabled ? "ok" : "warn"}`}>
                  永続化 {server.persist_enabled ? "ON" : "OFF"}
                </span>
              )}
            </div>

            <div className="input-row" style={{ marginTop: 2 }}>
              <button
                type="button"
                className="btn sm"
                style={{ flex: 1 }}
                onClick={() => onOpenSettings("server")}
              >
                <SlidersHorizontal size={12} />
                モデル・コンテキスト設定
              </button>
              <button
                type="button"
                className="btn sm"
                onClick={() => onOpenSettings("proxy")}
                title="OpenCode 等の既存エージェント向け OpenAI 互換プロキシ"
              >
                OpenCode ({proxyAutoCommits})
              </button>
            </div>

            {server?.state_file && (
              <div
                style={{ fontSize: 11, color: "var(--muted-fg)", wordBreak: "break-all" }}
                title={server.state_file}
              >
                state: {server.state_file.split("/").pop()}
              </div>
            )}
            {server?.error && (
              <div style={{ fontSize: 11, color: "var(--err)", wordBreak: "break-word" }}>
                {server.error}
              </div>
            )}
          </div>
        </section>

        {/* Layer 3 Ledger */}
        <section className="sidebar-section">
          <div className="section-title">
            <span>Layer ③ 台帳（残件正本）</span>
            <span>
              {ledger?.enabled
                ? `未完 ${ledger.pending_count} · 完了 ${ledger.done_count}`
                : "無効"}
            </span>
          </div>
          <div className="ledger-box" style={memtDisabled ? { opacity: 0.55 } : undefined}>
            <form
              className="input-row"
              onSubmit={async (e) => {
                e.preventDefault();
                const t = newTask.trim();
                if (!t) return;
                await onAddLedger(t);
                setNewTask("");
              }}
            >
              <input
                className="text-input"
                value={newTask}
                onChange={(e) => setNewTask(e.target.value)}
                placeholder="タスクを台帳に追加..."
                disabled={busy || !ledger?.enabled}
              />
              <button
                type="submit"
                className="btn sm"
                disabled={busy || !ledger?.enabled || !newTask.trim()}
                title="追加"
              >
                <Plus size={13} />
              </button>
            </form>

            <div className="ledger-list">
              {items.length === 0 ? (
                <div style={{ fontSize: 11.5, color: "var(--muted-fg)", padding: "6px 4px" }}>
                  {memtDisabled
                    ? "MemT が無効なため台帳は使えません"
                    : "登録項目なし（会話でリストを伝えるか上から追加）"}
                </div>
              ) : (
                items.map((it) => {
                  const isDone = it.status === "done";
                  return (
                    <div key={it.id} className={`ledger-item ${isDone ? "done" : ""}`}>
                      <button
                        type="button"
                        className="ledger-check"
                        disabled={busy || isDone}
                        onClick={() => onCompleteLedger(it.id)}
                        title={isDone ? "完了済み" : "完了にする"}
                      >
                        {isDone ? (
                          <CheckCircle2 size={14} style={{ color: "var(--ok)" }} />
                        ) : (
                          <Circle size={14} />
                        )}
                      </button>
                      <span className="ledger-item-text">{it.text}</span>
                    </div>
                  );
                })
              )}
            </div>

            {items.length > 0 && (
              <button
                type="button"
                className="btn sm danger"
                disabled={busy}
                onClick={onClearLedger}
              >
                <Trash2 size={12} />
                台帳をクリア
              </button>
            )}
          </div>
        </section>

        {/* Memory & Commit controls */}
        {config && (
          <section className="sidebar-section">
            <div className="section-title">
              <span>記憶（MemT）設定</span>
            </div>

            <div className="toggle-row">
              <span>ターン終了時に自動 commit</span>
              <button
                type="button"
                className="switch"
                role="switch"
                aria-checked={config.auto_commit}
                disabled={busy}
                onClick={() => onUpdateConfig({ auto_commit: !config.auto_commit })}
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="toggle-row">
              <span>状態ファイルへ自動保存</span>
              <button
                type="button"
                className="switch"
                role="switch"
                aria-checked={Boolean(server?.persist_enabled)}
                disabled={busy || !server?.persist_configured}
                onClick={() => onTogglePersist(!server?.persist_enabled)}
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="field-group">
              <span className="field-label">commit 要約モード</span>
              <select
                className="select-input"
                value={config.commit_mode}
                disabled={busy}
                onChange={(e) =>
                  onUpdateConfig({ commit_mode: e.target.value as "template" | "model_summary" })
                }
              >
                <option value="template">テンプレート＋コード除去 (高速)</option>
                <option value="model_summary">モデル要約 (高密度)</option>
              </select>
            </div>

            <div className="toggle-row">
              <span>思考トークン (Thinking)</span>
              <button
                type="button"
                className="switch"
                role="switch"
                aria-checked={config.enable_thinking}
                disabled={busy}
                onClick={() => onUpdateConfig({ enable_thinking: !config.enable_thinking })}
              >
                <span className="switch-thumb" />
              </button>
            </div>

            <div className="pill-row">
              <a
                href="/api/state/download"
                className="btn sm"
                style={{ textDecoration: "none", flex: 1 }}
              >
                <Download size={12} />
                状態保存
              </a>
              <input
                ref={stateInputRef}
                type="file"
                accept=".gguf,application/octet-stream"
                style={{ display: "none" }}
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (f) await onUploadState(f);
                  e.target.value = "";
                }}
              />
              <button
                type="button"
                className="btn sm"
                style={{ flex: 1 }}
                disabled={busy}
                onClick={() => stateInputRef.current?.click()}
              >
                <Upload size={12} />
                状態読込
              </button>
              <button
                type="button"
                className="btn sm danger"
                disabled={busy}
                onClick={onResetState}
                title="現在のスロットの MemT 状態をリセット"
              >
                <RotateCcw size={12} />
              </button>
            </div>
          </section>
        )}

        {/* Workspace & Server URL */}
        {config && (
          <section className="sidebar-section">
            <div className="section-title">
              <span>ワークスペース・接続先</span>
            </div>

            <form
              className="field-group"
              onSubmit={async (e) => {
                e.preventDefault();
                if (!wsInput.trim()) return;
                await onUpdateConfig({ workspace_dir: wsInput.trim() });
                setWsInput("");
              }}
            >
              <span className="field-label">作業ディレクトリ（共有・既存チャット用）</span>
              <div className="input-row">
                <input
                  className="text-input mono"
                  value={wsInput}
                  onChange={(e) => setWsInput(e.target.value)}
                  placeholder={config.workspace_dir}
                  disabled={busy}
                />
                <button type="submit" className="btn sm" disabled={busy || !wsInput.trim()}>
                  変更
                </button>
              </div>
            </form>

            <div className="field-group">
              <label
                style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, cursor: "pointer" }}
                title="ON のとき、新しいチャットは専用フォルダ（~/.memt-harness/workspaces/<チャットID>/）を使い、他のチャットのファイルが混ざりません。既存チャットの参照先は変わりません"
              >
                <input
                  type="checkbox"
                  checked={config.per_session_workspace}
                  disabled={busy}
                  onChange={async (e) => {
                    await onUpdateConfig({ per_session_workspace: e.target.checked });
                  }}
                />
                チャットごとに作業ディレクトリを分ける
              </label>
            </div>

            <form
              className="field-group"
              onSubmit={async (e) => {
                e.preventDefault();
                if (!urlInput.trim()) return;
                await onUpdateConfig({ llama_server_url: urlInput.trim() });
                setUrlInput("");
              }}
            >
              <span className="field-label">llama-server URL</span>
              <div className="input-row">
                <input
                  className="text-input mono"
                  value={urlInput}
                  onChange={(e) => setUrlInput(e.target.value)}
                  placeholder={config.llama_server_url}
                  disabled={busy}
                />
                <button type="submit" className="btn sm" disabled={busy || !urlInput.trim()}>
                  適用
                </button>
              </div>
            </form>
          </section>
        )}
      </div>
    </aside>
  );
}
