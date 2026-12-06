import { useEffect, useState } from "react";
import {
  Check,
  Copy,
  Play,
  Plug,
  Plus,
  RefreshCw,
  Server,
  SlidersHorizontal,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type { ConfigPatch } from "../api";
import {
  deleteModelProfile,
  fetchManagedServer,
  fetchProxyStats,
  selectModelProfile,
  startManagedServer,
  stopManagedServer,
  upsertModelProfile,
} from "../api";
import type {
  HarnessConfig,
  ManagedServerInfo,
  ModelProfile,
  ProxyStats,
  ServerLaunchConfig,
  SamplingOverride,
  ServerStatus,
  TemplateFamily,
} from "../types";

const CTX_PRESETS = [8192, 16384, 32768, 65536, 131072];
const MAX_TOKEN_PRESETS = [2048, 4096, 8192, 16384];

const SAMPLING_FIELD_DEFS: {
  key: keyof SamplingOverride;
  label: string;
  step: number;
  min: number;
  max: number;
}[] = [
  { key: 'temperature', label: 'temperature', step: 0.05, min: 0, max: 2 },
  { key: 'repeat_penalty', label: 'repeat_penalty', step: 0.01, min: 0.5, max: 2 },
  { key: 'top_p', label: 'top_p', step: 0.01, min: 0, max: 1 },
  { key: 'top_k', label: 'top_k', step: 1, min: 0, max: 1000 },
  { key: 'presence_penalty', label: 'presence_penalty', step: 0.1, min: -2, max: 2 },
  { key: 'frequency_penalty', label: 'frequency_penalty', step: 0.1, min: -2, max: 2 },
];

function SamplingFields({
  value,
  onChange,
}: {
  value: SamplingOverride | null;
  onChange: (v: SamplingOverride | null) => void;
}) {
  const cur: SamplingOverride = value ?? {};
  const setKey = (key: keyof SamplingOverride, raw: string) => {
    const next: SamplingOverride = { ...cur };
    if (raw.trim() === '') {
      next[key] = null;
    } else {
      const n = Number(raw);
      if (Number.isNaN(n)) return;
      next[key] = n;
    }
    onChange(next);
  };
  return (
    <div className='preset-row' style={{ flexWrap: 'wrap', gap: 8 }}>
      {SAMPLING_FIELD_DEFS.map((f) => (
        <label
          key={f.key}
          style={{ display: 'flex', flexDirection: 'column', gap: 2, fontSize: 11 }}
        >
          <span>{f.label}</span>
          <input
            type='number'
            className='text-input mono'
            style={{ width: 92 }}
            step={f.step}
            min={f.min}
            max={f.max}
            value={cur[f.key] ?? ''}
            placeholder='既定'
            onChange={(e) => setKey(f.key, e.target.value)}
          />
        </label>
      ))}
    </div>
  );
}

export function SettingsModal({
  open,
  initialTab = "inference",
  onClose,
  config,
  server,
  managedInitial,
  proxyStatsInitial,
  busy,
  onSaveConfig,
  onRefreshStatus,
  onToast,
}: {
  open: boolean;
  initialTab?: "inference" | "server" | "proxy";
  onClose: () => void;
  config: HarnessConfig;
  server: ServerStatus | null;
  managedInitial: ManagedServerInfo | null;
  proxyStatsInitial: ProxyStats | null;
  busy: boolean;
  onSaveConfig: (patch: ConfigPatch) => Promise<void>;
  onRefreshStatus: () => Promise<void>;
  onToast: (msg: string) => void;
}) {
  const [tab, setTab] = useState<"inference" | "server" | "proxy">(initialTab);
  const [draft, setDraft] = useState<HarnessConfig>(config);
  const [editingProfile, setEditingProfile] = useState<ModelProfile | null>(null);
  const [managed, setManaged] = useState<ManagedServerInfo | null>(managedInitial);
  const [proxyStats, setProxyStats] = useState<ProxyStats | null>(proxyStatsInitial);
  const [saving, setSaving] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setTab(initialTab);
      setDraft(config);
      setManaged(managedInitial);
      setProxyStats(proxyStatsInitial);
      const active =
        config.model_profiles.find((p) => p.id === config.active_profile_id) ||
        config.model_profiles[0] ||
        null;
      setEditingProfile(active ? structuredClone(active) : null);
    }
  }, [open, initialTab, config, managedInitial, proxyStatsInitial]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    const poll = async () => {
      try {
        if (tab === "server") {
          const info = await fetchManagedServer();
          if (!cancelled) setManaged(info);
        } else if (tab === "proxy") {
          const st = await fetchProxyStats();
          if (!cancelled) setProxyStats(st);
        }
      } catch {
        // ignore
      }
    };
    poll();
    const id = window.setInterval(poll, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [open, tab]);

  if (!open) return null;

  const sl: ServerLaunchConfig = editingProfile?.launch ?? draft.server_launch;
  const setSL = (patch: Partial<ServerLaunchConfig>) => {
    if (editingProfile) {
      setEditingProfile({ ...editingProfile, launch: { ...editingProfile.launch, ...patch } });
    } else {
      setDraft((cur) => ({ ...cur, server_launch: { ...cur.server_launch, ...patch } }));
    }
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      if (tab === "server" && editingProfile) {
        await upsertModelProfile(
          {
            ...editingProfile,
            launch: {
              ...editingProfile.launch,
              ctx_size: Number(editingProfile.launch.ctx_size),
              n_gpu_layers: Number(editingProfile.launch.n_gpu_layers),
              port: Number(editingProfile.launch.port),
            },
          },
          true
        );
        await onRefreshStatus();
        const info = await fetchManagedServer();
        setManaged(info);
        onToast(`モデルプロファイル「${editingProfile.name}」を保存しました`);
      } else {
        await onSaveConfig({
          temperature: Number(draft.temperature),
          temperature_chat: Number(draft.temperature_chat ?? 0.8),
          max_tokens: Number(draft.max_tokens),
          max_steps: Number(draft.max_steps),
          verify_max_rounds: Number(draft.verify_max_rounds ?? 2),
          verify_max_steps: Number(draft.verify_max_steps ?? 200),
          handover_enabled: draft.handover_enabled ?? false,
          memt_read_gate: draft.memt_read_gate ?? true,
          parallel_tool_calls: draft.parallel_tool_calls,
          planning_mode: draft.planning_mode,
          proxy_auto_commit: draft.proxy_auto_commit,
          commit_mode: draft.commit_mode,
          commit_max_chars: Number(draft.commit_max_chars),
          enable_thinking: draft.enable_thinking,
          restrict_workspace: draft.restrict_workspace,
          view_image_extra_read_dirs: (draft.view_image_extra_read_dirs ?? [])
            .map((s) => s.trim())
            .filter(Boolean),
          include_ledger_in_system: draft.include_ledger_in_system,
          include_workspace_tree: draft.include_workspace_tree,
          recent_turns_window: Number(draft.recent_turns_window),
        });
      }
    } catch (err) {
      onToast(`保存エラー: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const handleCreateProfile = () => {
    const nextPort = 18085 + draft.model_profiles.length;
    const created: ModelProfile = {
      id: `memt-${Date.now().toString(36).slice(-4)}`,
      name: "新しい MemT モデル",
      server_url: `http://127.0.0.1:${nextPort}`,
      template_family: "auto",
      launch: {
        ...draft.server_launch,
        model_path: "",
        memt_path: "",
        port: nextPort,
        ctx_size: 32768,
      },
    };
    setEditingProfile(created);
  };

  const handleDeleteProfile = async (id: string) => {
    if (!window.confirm("このモデルプロファイルを削除しますか？")) return;
    setSaving(true);
    try {
      const updated = await deleteModelProfile(id);
      setDraft(updated);
      const active =
        updated.model_profiles.find((p) => p.id === updated.active_profile_id) ||
        updated.model_profiles[0] ||
        null;
      setEditingProfile(active ? structuredClone(active) : null);
      await onRefreshStatus();
      onToast("プロファイルを削除しました");
    } catch (err) {
      onToast(`削除エラー: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const handleSwitchProfile = async (p: ModelProfile) => {
    setEditingProfile(structuredClone(p));
    try {
      const res = await selectModelProfile(p.id, true);
      setDraft(res.config);
      setManaged(res.managed_server);
      await onRefreshStatus();
    } catch {
      // ignore if unsaved profile
    }
  };

  const handleStartOrRestart = async () => {
    setSaving(true);
    try {
      if (editingProfile) {
        await upsertModelProfile(
          {
            ...editingProfile,
            launch: {
              ...editingProfile.launch,
              ctx_size: Number(editingProfile.launch.ctx_size),
              n_gpu_layers: Number(editingProfile.launch.n_gpu_layers),
              port: Number(editingProfile.launch.port),
            },
          },
          true
        );
      }
      const info = await startManagedServer();
      setManaged(info);
      onToast("llama-server を起動しました（モデル読み込み完了まで少しお待ちください）");
      setTimeout(() => {
        onRefreshStatus();
      }, 2000);
    } catch (err) {
      onToast(`サーバー起動エラー: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const handleStop = async () => {
    setSaving(true);
    try {
      const info = await stopManagedServer();
      setManaged(info);
      onToast("管理下の llama-server を停止しました");
      await onRefreshStatus();
    } catch (err) {
      onToast(`停止エラー: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSaving(false);
    }
  };

  const copyText = async (key: string, text: string) => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1500);
    } catch {
      // ignore
    }
  };

  const proxyBaseUrl = `${window.location.origin}/v1`;
  const opencodeModels: Record<string, { name: string }> = {
    "memt-active": { name: "MemT (現在選択中のプロファイル)" },
  };
  for (const p of draft.model_profiles) {
    opencodeModels[p.id] = { name: p.name };
  }
  const opencodeSnippet = JSON.stringify(
    {
      $schema: "https://opencode.ai/config.json",
      provider: {
        "memt-harness": {
          npm: "@ai-sdk/openai-compatible",
          name: "MemT Harness",
          options: {
            baseURL: proxyBaseUrl,
            apiKey: "memt-local",
          },
          models: opencodeModels,
        },
      },
      model: "memt-harness/memt-active",
    },
    null,
    2
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="settings-modal" onClick={(e) => e.stopPropagation()}>
        <div className="settings-header">
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, fontSize: 15 }}>
            <SlidersHorizontal size={16} style={{ color: "var(--accent)" }} />
            設定（モデル切替・コンテキスト・並列＆プラン・OpenCode 互換）
          </div>
          <button type="button" className="icon-btn" onClick={onClose} title="閉じる">
            <X size={16} />
          </button>
        </div>

        <div className="settings-tabs">
          <button
            type="button"
            className={`settings-tab ${tab === "inference" ? "active" : ""}`}
            onClick={() => setTab("inference")}
          >
            <SlidersHorizontal size={13} />
            推論・並列・記憶
          </button>
          <button
            type="button"
            className={`settings-tab ${tab === "server" ? "active" : ""}`}
            onClick={() => setTab("server")}
          >
            <Server size={13} />
            モデル切替＆コンテキスト
          </button>
          <button
            type="button"
            className={`settings-tab ${tab === "proxy" ? "active" : ""}`}
            onClick={() => setTab("proxy")}
          >
            <Plug size={13} />
            OpenCode 互換プロキシ (/v1)
          </button>
        </div>

        <div className="settings-body">
          {tab === "inference" ? (
            <div className="settings-grid">
              <div className="status-card" style={{ gridColumn: "1 / -1" }}>
                <div className="status-line">
                  <span style={{ fontWeight: 600 }}>接続中サーバーの実コンテキスト長 (n_ctx)</span>
                  <span className={`pill ${server?.n_ctx && server.n_ctx < 8192 ? "warn" : "ok"}`}>
                    {server?.n_ctx ? `${server.n_ctx.toLocaleString()} tokens` : "未取得"}
                  </span>
                </div>
                <div style={{ fontSize: 11.5, color: "var(--muted-fg)" }}>
                  コンテキスト長（<code>-c</code>）や使用モデルの変更は「モデル切替＆コンテキスト」タブから行えます。
                </div>
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">
                  <span>1 回の最大出力トークン (max_tokens)</span>
                  <span>コード・ゲーム生成では 4096〜8192 推奨</span>
                </span>
                <div className="preset-row">
                  {MAX_TOKEN_PRESETS.map((v) => (
                    <button
                      key={v}
                      type="button"
                      className={`btn sm ${draft.max_tokens === v ? "primary" : ""}`}
                      onClick={() => setDraft((c) => ({ ...c, max_tokens: v }))}
                    >
                      {v.toLocaleString()}
                    </button>
                  ))}
                  <input
                    type="number"
                    min={64}
                    max={131072}
                    step={256}
                    className="text-input mono"
                    style={{ width: 120 }}
                    value={draft.max_tokens}
                    onChange={(e) => setDraft((c) => ({ ...c, max_tokens: Number(e.target.value) || 2048 }))}
                  />
                </div>
              </div>

              <div className="field-group">
                <span className="field-label">Temperature（エージェント用）(0.0〜2.0)</span>
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  className="text-input mono"
                  value={draft.temperature}
                  onChange={(e) => setDraft((c) => ({ ...c, temperature: Number(e.target.value) }))}
                />
              </div>

              <div className="field-group">
                <span className="field-label">Temperature（会話用）(0.0〜2.0)</span>
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  className="text-input mono"
                  value={draft.temperature_chat ?? 0.8}
                  onChange={(e) => setDraft((c) => ({ ...c, temperature_chat: Number(e.target.value) }))}
                />
              </div>

              <div className="field-group">
                <span className="field-label">
                  <span>1 ターンの最大ツール実行ステップ数</span>
                  <span>本体の作業ステップの上限。届かなかった作業は未完として報告され、成果物があれば検収へ移行します</span>
                </span>
                <input
                  type="number"
                  min={1}
                  max={1000}
                  className="text-input mono"
                  value={draft.max_steps}
                  onChange={(e) => setDraft((c) => ({ ...c, max_steps: Number(e.target.value) || 300 }))}
                />
              </div>

              <div className="field-group">
                <span className="field-label">
                  <span>検収ループの最大周回数</span>
                  <span>成果物があるターンで、最終報告の前に元の依頼と成果物を照合する回数（直すたびに再検収）</span>
                </span>
                <div className="preset-row">
                  {[1, 2, 3, 5, 0].map((n) => (
                    <button
                      key={n}
                      type="button"
                      className={`btn sm ${(draft.verify_max_rounds ?? 2) === n ? "primary" : ""}`}
                      onClick={() => setDraft((c) => ({ ...c, verify_max_rounds: n }))}
                    >
                      {n === 0 ? "無制限" : `${n}周`}
                    </button>
                  ))}
                </div>
              </div>

              <div className="field-group">
                <span className="field-label">
                  <span>検収フェーズの最大ステップ数</span>
                  <span>検収だけに使えるステップの上限（本体とは別枠）。0 = 無制限。これらの上限は再起動なしで次のターンから反映されます</span>
                </span>
                <input
                  type="number"
                  min={0}
                  max={999}
                  className="text-input mono"
                  value={draft.verify_max_steps ?? 200}
                  onChange={(e) =>
                    setDraft((c) => ({
                      ...c,
                      verify_max_steps: e.target.value === "" ? 200 : Number(e.target.value),
                    }))
                  }
                />
              </div>

              <div className="field-group">
                <span className="field-label">MemT commit 要約モード</span>
                <select
                  className="select-input"
                  value={draft.commit_mode}
                  onChange={(e) =>
                    setDraft((c) => ({ ...c, commit_mode: e.target.value as "template" | "model_summary" }))
                  }
                >
                  <option value="template">テンプレート＋コード除去 (高速)</option>
                  <option value="model_summary">モデル要約 (高密度)</option>
                </select>
              </div>

              <div className="field-group">
                <span className="field-label">commit 要約の上限文字数（希釈防止）</span>
                <input
                  type="number"
                  min={120}
                  max={4000}
                  step={40}
                  className="text-input mono"
                  value={draft.commit_max_chars}
                  onChange={(e) =>
                    setDraft((c) => ({ ...c, commit_max_chars: Number(e.target.value) || 480 }))
                  }
                />
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">
                  <span>view_image の追加読み取り許可フォルダ</span>
                  <span>画像の読み取り（view_image）だけを緩和します。1行に1パス。書き込み・read_file はワークスペース内のみのままです</span>
                </span>
                <textarea
                  rows={3}
                  className="text-input mono"
                  value={(draft.view_image_extra_read_dirs ?? []).join("\n")}
                  onChange={(e) =>
                    setDraft((c) => ({
                      ...c,
                      view_image_extra_read_dirs: e.target.value
                        .split(/[\n,]/)
                        .map((s) => s.trim())
                        .filter(Boolean),
                    }))
                  }
                  placeholder="/tmp"
                />
              </div>

              <div style={{ gridColumn: "1 / -1", display: "flex", flexDirection: "column", gap: 6 }}>
                <label className="toggle-row">
                  <span>並列ツール実行を有効化（独立したファイル読込・別ファイル書込を同時実行）</span>
                  <input
                    type="checkbox"
                    checked={draft.parallel_tool_calls}
                    onChange={(e) =>
                      setDraft((c) => ({ ...c, parallel_tool_calls: e.target.checked }))
                    }
                  />
                </label>
                <label className="toggle-row">
                  <span>高度なプランニングモード（update_plan ツール＋進捗チェックリスト UI）</span>
                  <input
                    type="checkbox"
                    checked={draft.planning_mode}
                    onChange={(e) => setDraft((c) => ({ ...c, planning_mode: e.target.checked }))}
                  />
                </label>
                <label className="toggle-row">
                  <span>ワークスペースのファイル一覧を自動でモデルへ共有</span>
                  <input
                    type="checkbox"
                    checked={draft.include_workspace_tree}
                    onChange={(e) =>
                      setDraft((c) => ({ ...c, include_workspace_tree: e.target.checked }))
                    }
                  />
                </label>
                <label className="toggle-row">
                  <span>思考トークン (Thinking) を有効化</span>
                  <input
                    type="checkbox"
                    checked={draft.enable_thinking}
                    onChange={(e) => setDraft((c) => ({ ...c, enable_thinking: e.target.checked }))}
                  />
                </label>
                <label className="toggle-row">
                  <span>Layer ③ 台帳の残件をシステムプロンプトへ自動反映</span>
                  <input
                    type="checkbox"
                    checked={draft.include_ledger_in_system}
                    onChange={(e) =>
                      setDraft((c) => ({ ...c, include_ledger_in_system: e.target.checked }))
                    }
                  />
                </label>
                <label className="toggle-row">
                  <span>
                    セッション引き継ぎ（新しいチャットを始めたとき、前のセッションの要約を引き継ぐ。切ると完全に新しい状態から始まります）
                  </span>
                  <input
                    type="checkbox"
                    checked={draft.handover_enabled ?? false}
                    onChange={(e) =>
                      setDraft((c) => ({ ...c, handover_enabled: e.target.checked }))
                    }
                  />
                </label>
                <label className="toggle-row">
                  <span>
                    話題ゲート付き想起（関係する話題のときだけ記憶（MemT）を読み出す。想起の言い回し・名前や好きなもの等の話題・直前の話題の継続では自動で ON になる。切ると記憶は常時読み出し）
                  </span>
                  <input
                    type="checkbox"
                    checked={draft.memt_read_gate ?? true}
                    onChange={(e) =>
                      setDraft((c) => ({ ...c, memt_read_gate: e.target.checked }))
                    }
                  />
                </label>
                <label className="toggle-row">
                  <span>ワークスペース外へのファイルアクセスを禁止（安全ガード）</span>
                  <input
                    type="checkbox"
                    checked={draft.restrict_workspace}
                    onChange={(e) => setDraft((c) => ({ ...c, restrict_workspace: e.target.checked }))}
                  />
                </label>
              </div>
            </div>
          ) : tab === "server" ? (
            <div className="settings-grid">
              {/* Profile Selector Bar */}
              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">
                  <span>登録済みモデルプロファイル（Qwen4 / 27B v2 / Qwen3.5-9B 等）</span>
                  <button type="button" className="btn sm" onClick={handleCreateProfile}>
                    <Plus size={12} />
                    新規プロファイル追加
                  </button>
                </span>
                <div className="preset-row">
                  {draft.model_profiles.map((p) => {
                    const selected = editingProfile?.id === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        className={`btn sm ${selected ? "primary" : ""}`}
                        onClick={() => handleSwitchProfile(p)}
                      >
                        {p.name}
                      </button>
                    );
                  })}
                </div>
              </div>

              {editingProfile && (
                <>
                  <div className="field-group">
                    <span className="field-label">プロファイル名</span>
                    <input
                      className="text-input"
                      value={editingProfile.name}
                      onChange={(e) =>
                        setEditingProfile({ ...editingProfile, name: e.target.value })
                      }
                    />
                  </div>

                  <div className="field-group">
                    <span className="field-label">
                      <span>テンプレート系統（commit 形式）</span>
                      {draft.model_profiles.length > 1 && (
                        <button
                          type="button"
                          className="icon-btn"
                          style={{ padding: 2, color: "var(--err)" }}
                          onClick={() => handleDeleteProfile(editingProfile.id)}
                          title="このプロファイルを削除"
                        >
                          <Trash2 size={12} />
                        </button>
                      )}
                    </span>
                    <select
                      className="select-input"
                      value={editingProfile.template_family}
                      onChange={(e) =>
                        setEditingProfile({
                          ...editingProfile,
                          template_family: e.target.value as TemplateFamily,
                        })
                      }
                    >
                      <option value="auto">auto（/props から自動判定）</option>
                      <option value="qwen4">qwen4（Qwen4-35B 等）</option>
                      <option value="qwen3">qwen3（Qwen3 / Qwen3.5-9B 等）</option>
                      <option value="gemma">gemma（27B v2 等）</option>
                    </select>
                  </div>

                  <div className="field-group">
                    <span className="field-label">
                      <span>思考 (thinking) の扱い</span>
                      <span>OFF だと定型拒否に倒れるモデル向けの上書き</span>
                    </span>
                    <select
                      className="select-input"
                      value={
                        editingProfile.enable_thinking == null
                          ? "inherit"
                          : editingProfile.enable_thinking
                            ? "on"
                            : "off"
                      }
                      onChange={(e) =>
                        setEditingProfile({
                          ...editingProfile,
                          enable_thinking:
                            e.target.value === "inherit" ? null : e.target.value === "on",
                        })
                      }
                    >
                      <option value="inherit">全体設定に従う</option>
                      <option value="on">このプロファイルでは常に ON</option>
                      <option value="off">このプロファイルでは常に OFF</option>
                    </select>
                  </div>

                  <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                    <span className="field-label">
                      <span>システムプロンプトの上書き</span>
                      <span>
                        空欄なら既定の自動生成プロンプト。固定の指示文だけを差し替えます（ワークスペース一覧・台帳は自動で後ろに付きます）。{"{workspace_dir}"}{" "}
                        は実際のパスに置換されます
                      </span>
                    </span>
                    <textarea
                      className="text-input"
                      rows={6}
                      value={editingProfile.system_prompt ?? ""}
                      onChange={(e) =>
                        setEditingProfile({ ...editingProfile, system_prompt: e.target.value })
                      }
                      placeholder="例: あなたは作業支援エージェントです。提供されたツールは実際に使える前提で作業してください…"
                    />
                  </div>

                  <div className='field-group' style={{ gridColumn: '1 / -1' }}>
                    <span className='field-label'>
                      <span>サンプリング上書き（会話用）</span>
                      <span>ツールをまだ使っていない会話・創作ステップ用。空欄の項目は全体設定／サーバー既定に従います</span>
                    </span>
                    <SamplingFields
                      value={editingProfile.sampling_chat ?? null}
                      onChange={(v) =>
                        setEditingProfile({ ...editingProfile, sampling_chat: v })
                      }
                    />
                  </div>

                  <div className='field-group' style={{ gridColumn: '1 / -1' }}>
                    <span className='field-label'>
                      <span>サンプリング上書き（エージェント用）</span>
                      <span>ツール実行後の作業ステップ・検収・回復再生成用（安定側）。空欄の項目は全体設定／サーバー既定に従います</span>
                    </span>
                    <SamplingFields
                      value={editingProfile.sampling_agent ?? null}
                      onChange={(v) =>
                        setEditingProfile({ ...editingProfile, sampling_agent: v })
                      }
                    />
                  </div>

                  <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                    <span className="field-label">接続先 URL（既に別起動しているサーバーに繋ぐ場合）</span>
                    <input
                      className="text-input mono"
                      value={editingProfile.server_url}
                      onChange={(e) =>
                        setEditingProfile({ ...editingProfile, server_url: e.target.value })
                      }
                      placeholder="http://127.0.0.1:18085"
                    />
                  </div>
                </>
              )}

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">
                  <span>コンテキスト長 (-c / ctx_size)</span>
                  <span>VRAM に合わせて選択</span>
                </span>
                <div className="preset-row">
                  {CTX_PRESETS.map((v) => (
                    <button
                      key={v}
                      type="button"
                      className={`btn sm ${sl.ctx_size === v ? "primary" : ""}`}
                      onClick={() => setSL({ ctx_size: v })}
                    >
                      {v >= 1024 ? `${Math.round(v / 1024)}K` : v}
                    </button>
                  ))}
                  <input
                    type="number"
                    min={1024}
                    max={524288}
                    step={1024}
                    className="text-input mono"
                    style={{ width: 120 }}
                    value={sl.ctx_size}
                    onChange={(e) => setSL({ ctx_size: Number(e.target.value) || 32768 })}
                  />
                </div>
              </div>

              <div className="field-group">
                <span className="field-label">KV キャッシュ量子化 (-ctk / -ctv)</span>
                <select
                  className="select-input"
                  value={sl.kv_cache_type}
                  onChange={(e) =>
                    setSL({ kv_cache_type: e.target.value as "f16" | "q8_0" | "q4_0" })
                  }
                >
                  <option value="f16">f16（標準・高品質）</option>
                  <option value="q8_0">q8_0（省 VRAM・推奨）</option>
                  <option value="q4_0">q4_0（最大節約）</option>
                </select>
              </div>

              <div className="field-group">
                <span className="field-label">Flash Attention (-fa)</span>
                <select
                  className="select-input"
                  value={sl.flash_attn}
                  onChange={(e) => setSL({ flash_attn: e.target.value as "auto" | "on" | "off" })}
                >
                  <option value="auto">auto（既定）</option>
                  <option value="on">on</option>
                  <option value="off">off</option>
                </select>
              </div>

              <div className="field-group">
                <span className="field-label">GPU レイヤー数 (-ngl)</span>
                <input
                  type="number"
                  min={0}
                  max={999}
                  className="text-input mono"
                  value={sl.n_gpu_layers}
                  onChange={(e) => setSL({ n_gpu_layers: Number(e.target.value) || 0 })}
                />
              </div>

              <div className="field-group">
                <span className="field-label">Host / Port</span>
                <div className="input-row">
                  <input
                    className="text-input mono"
                    value={sl.host}
                    onChange={(e) => setSL({ host: e.target.value })}
                    placeholder="127.0.0.1"
                  />
                  <input
                    type="number"
                    className="text-input mono"
                    style={{ width: 96 }}
                    value={sl.port}
                    onChange={(e) => setSL({ port: Number(e.target.value) || 18085 })}
                  />
                </div>
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">llama-server バイナリパス</span>
                <input
                  className="text-input mono"
                  value={sl.binary_path}
                  onChange={(e) => setSL({ binary_path: e.target.value })}
                  placeholder="/path/to/llama-server"
                />
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">モデル GGUF パス (-m)</span>
                <input
                  className="text-input mono"
                  value={sl.model_path}
                  onChange={(e) => setSL({ model_path: e.target.value })}
                  placeholder="/path/to/model.gguf"
                />
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">MemT アダプタパス (--memt)</span>
                <input
                  className="text-input mono"
                  value={sl.memt_path}
                  onChange={(e) => setSL({ memt_path: e.target.value })}
                  placeholder="/path/to/memt.gguf"
                />
              </div>

              <div className="field-group">
                <span className="field-label">状態ファイル (--memt-state-file、モデル別推奨)</span>
                <input
                  className="text-input mono"
                  value={sl.state_file}
                  onChange={(e) => setSL({ state_file: e.target.value })}
                  placeholder="~/.memt-harness/states/model_state.gguf"
                />
              </div>

              <div className="field-group">
                <span className="field-label">画像用 mmproj（任意・Ctrl+V 画像向け）</span>
                <input
                  className="text-input mono"
                  value={sl.mmproj_path}
                  onChange={(e) => setSL({ mmproj_path: e.target.value })}
                  placeholder="/path/to/mmproj.gguf"
                />
              </div>

              <div className="field-group">
                <span className="field-label">CUDA_VISIBLE_DEVICES（任意）</span>
                <input
                  className="text-input mono"
                  value={sl.cuda_visible_devices}
                  onChange={(e) => setSL({ cuda_visible_devices: e.target.value })}
                  placeholder="0"
                />
              </div>

              <div className="field-group">
                <span className="field-label">追加引数（任意）</span>
                <input
                  className="text-input mono"
                  value={sl.extra_args}
                  onChange={(e) => setSL({ extra_args: e.target.value })}
                  placeholder="--threads 8"
                />
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">
                  <span>生成される起動コマンド</span>
                  <button
                    type="button"
                    className="btn sm"
                    onClick={() => copyText("cmd", managed?.command || "")}
                  >
                    {copiedKey === "cmd" ? <Check size={12} /> : <Copy size={12} />}
                    コピー
                  </button>
                </span>
                <pre className="cmd-preview">{managed?.command || "（設定を保存すると表示されます）"}</pre>
              </div>

              <div
                style={{
                  gridColumn: "1 / -1",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span className={`pill ${managed?.managed_running ? "ok" : ""}`}>
                    管理サーバー: {managed?.managed_running ? `稼働中 (PID ${managed.pid})` : "停止中"}
                  </span>
                  <button
                    type="button"
                    className="btn sm"
                    onClick={() => onRefreshStatus()}
                    disabled={saving}
                  >
                    <RefreshCw size={12} />
                    接続確認
                  </button>
                </div>

                <div style={{ display: "flex", gap: 6 }}>
                  {managed?.managed_running && (
                    <button
                      type="button"
                      className="btn danger"
                      disabled={saving || busy}
                      onClick={handleStop}
                    >
                      <Square size={12} />
                      停止
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn primary"
                    disabled={saving || busy || !sl.model_path.trim()}
                    onClick={handleStartOrRestart}
                  >
                    <Play size={12} />
                    {managed?.managed_running ? "保存して再起動" : "保存して起動"}
                  </button>
                </div>
              </div>

              {managed && managed.logs.length > 0 && (
                <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                  <span className="field-label">管理サーバーログ（最新）</span>
                  <pre className="cmd-preview" style={{ maxHeight: 150 }}>
                    {managed.logs.slice(-30).join("\n")}
                  </pre>
                </div>
              )}
            </div>
          ) : (
            <div className="settings-grid">
              <div className="status-card" style={{ gridColumn: "1 / -1" }}>
                <div className="status-line">
                  <span style={{ fontWeight: 600 }}>OpenAI 互換 Auto-Commit プロキシ</span>
                  <span className="pill ok">{proxyBaseUrl}</span>
                </div>
                <div style={{ fontSize: 12, color: "var(--muted-fg)" }}>
                  OpenCode・Cline 等の既存エージェントの接続先 Base URL を <code>{proxyBaseUrl}</code> に向けるだけで、
                  ツール呼び出し中は <code>memt_commit: false</code> で中継し、<strong>最終回答の節目だけ生ツールログを省いた要約を自動で commit</strong> します。
                </div>
              </div>

              <div style={{ gridColumn: "1 / -1" }}>
                <label className="toggle-row">
                  <span>外部エージェント（/v1/chat/completions）経由の自動 commit を有効化</span>
                  <input
                    type="checkbox"
                    checked={draft.proxy_auto_commit}
                    onChange={(e) => setDraft((c) => ({ ...c, proxy_auto_commit: e.target.checked }))}
                  />
                </label>
              </div>

              <div className="status-card" style={{ gridColumn: "1 / -1" }}>
                <div className="pill-row">
                  <span className="pill">受信リクエスト: {proxyStats?.total_requests ?? 0}</span>
                  <span className="pill ok">自動 commit 済: {proxyStats?.auto_commits ?? 0}</span>
                  <span className="pill">ツール途中スキップ: {proxyStats?.skipped_tool_turns ?? 0}</span>
                  {proxyStats?.last_commit_ms != null && (
                    <span className="pill accent">直近 commit: {proxyStats.last_commit_ms} ms</span>
                  )}
                </div>
                {proxyStats?.last_user_summary && (
                  <div style={{ fontSize: 11.5 }}>
                    <div style={{ color: "var(--muted-fg)" }}>直近のプロキシ commit ({proxyStats.last_model}):</div>
                    <pre className="cmd-preview" style={{ marginTop: 4 }}>
                      User: {proxyStats.last_user_summary}
                      {"\n"}Assistant: {proxyStats.last_assistant_summary}
                    </pre>
                  </div>
                )}
                {proxyStats?.last_error && (
                  <div style={{ fontSize: 11.5, color: "var(--err)" }}>
                    直近エラー: {proxyStats.last_error}
                  </div>
                )}
              </div>

              <div className="field-group" style={{ gridColumn: "1 / -1" }}>
                <span className="field-label">
                  <span>OpenCode 用設定例（opencode.json）</span>
                  <button
                    type="button"
                    className="btn sm"
                    onClick={() => copyText("opencode", opencodeSnippet)}
                  >
                    {copiedKey === "opencode" ? <Check size={12} /> : <Copy size={12} />}
                    コピー
                  </button>
                </span>
                <pre className="cmd-preview" style={{ maxHeight: 220 }}>
                  {opencodeSnippet}
                </pre>
              </div>
            </div>
          )}
        </div>

        <div className="settings-footer">
          <button type="button" className="btn" onClick={onClose}>
            閉じる
          </button>
          <button type="button" className="btn primary" disabled={saving || busy} onClick={handleSave}>
            {tab === "server" ? "プロファイルを保存" : "設定を保存"}
          </button>
        </div>
      </div>
    </div>
  );
}
