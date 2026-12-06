import { useCallback, useEffect, useRef, useState } from "react";
import {
  abortChat,
  activateMemory,
  addLedgerItem,
  clearLedger,
  clearSessionHistory,
  completeLedgerItem,
  type ConfigPatch,
  createMemory,
  createSession,
  deleteMemoryPermanently,
  deleteSession,
  fetchMemories,
  fetchPreviewFiles,
  fetchStatus,
  getSession,
  listSessions,
  renameSession,
  resetState,
  restoreMemory,
  saveSession,
  selectModelProfile,
  setPersist,
  shutdownHarness,
  streamChatTurn,
  trashMemory,
  updateConfig,
  updateMemory,
  uploadStateFile,
} from "./api";
import { Composer } from "./components/Composer";
import { MessageBubble } from "./components/MessageBubble";
import { PlanBanner } from "./components/PlanBanner";
import { PreviewPane } from "./components/PreviewPane";
import { ProgressBar } from "./components/ProgressBar";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import type {
  AssistantSegment,
  ChatSessionSummary,
  ChatTurn,
  CommitInfo,
  HarnessConfig,
  LedgerData,
  LiveProgress,
  ManagedServerInfo,
  MemtGateInfo,
  MemorySlot,
  PlanStep,
  ProxyStats,
  ServerStatus,
  ToolExecutionUI,
} from "./types";

const QUICK_HINTS = [
  {
    title: "好み・約束事を記憶させる",
    desc: "セッション再起動後も反映されるか検証",
    prompt: "これからはPythonコードを書くとき必ず型ヒントを付けて、コメントは日本語にしてね。覚えておいて。",
  },
  {
    title: "作業ディレクトリの確認",
    desc: "read_file / run_shell でファイル構成を調査",
    prompt: "現在のワークスペースのファイル一覧を確認して、どんなプロジェクトか簡潔に教えて。",
  },
  {
    title: "タスクを台帳（Layer ③）に登録",
    desc: "リストを伝えて残件管理をテスト",
    prompt: "今日やる3つのタスクを覚えておいて：「READMEの更新」「ユニットテスト実行」「設定ファイル確認」",
  },
  {
    title: "残件を確認する",
    desc: "台帳経由で未完了タスクを回答",
    prompt: "残っているタスクは何がある？",
  },
];

export function App() {
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    const saved = localStorage.getItem("memt-harness-theme");
    if (saved) return saved === "dark";
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  });
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsTab, setSettingsTab] = useState<"inference" | "server" | "proxy">("inference");
  const [previewOpen, setPreviewOpen] = useState(false);
  const [previewFiles, setPreviewFiles] = useState<string[]>([]);
  const [selectedPreviewFile, setSelectedPreviewFile] = useState<string>("");
  const [previewReloadKey, setPreviewReloadKey] = useState<number>(1);
  const [autoReloadPreview, setAutoReloadPreview] = useState<boolean>(true);
  const [planSteps, setPlanSteps] = useState<PlanStep[]>([]);
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [memories, setMemories] = useState<MemorySlot[]>([]);
  const [activeMemoryId, setActiveMemoryId] = useState<string | null>(null);
  const [memoryBusy, setMemoryBusy] = useState(false);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(() =>
    localStorage.getItem("memt-harness-active-session")
  );
  const [config, setConfig] = useState<HarnessConfig | null>(null);
  const [server, setServer] = useState<ServerStatus | null>(null);
  const [managedServer, setManagedServer] = useState<ManagedServerInfo | null>(null);
  const [proxyStats, setProxyStats] = useState<ProxyStats | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [busy, setBusy] = useState(false);
  const [harnessStopped, setHarnessStopped] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [previewImage, setPreviewImage] = useState<string | null>(null);
  const [progress, setProgress] = useState<LiveProgress>({
    active: false,
    phase: "idle",
    step: 0,
    detail: "",
  });

  const abortCtrlRef = useRef<AbortController | null>(null);
  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);
  // ユーザーが最下部付近にいる時だけ自動スクロールする。下方向へ読み戻して
  // いる間はストリーミング更新で勝手に引き戻さない。
  const nearBottomRef = useRef(true);
  const [showScrollToBottom, setShowScrollToBottom] = useState(false);

  const scrollChatToBottom = useCallback(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "auto" });
  }, []);

  const handleChatScroll = useCallback(() => {
    const el = chatScrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    const near = distance <= 120;
    nearBottomRef.current = near;
    setShowScrollToBottom(!near);
  }, []);
  const turnsRef = useRef<ChatTurn[]>([]);
  const planStepsRef = useRef<PlanStep[]>([]);
  const activeSessionIdRef = useRef<string | null>(activeSessionId);

  useEffect(() => {
    activeSessionIdRef.current = activeSessionId;
  }, [activeSessionId]);

  // 表示用ワークスペース: アクティブセッションの専用フォルダ（無ければ共有）
  const activeWorkspaceDir =
    sessions.find((s) => s.id === activeSessionId)?.workspace_dir ||
    config?.workspace_dir ||
    "";

  useEffect(() => {
    turnsRef.current = turns;
  }, [turns]);

  useEffect(() => {
    planStepsRef.current = planSteps;
  }, [planSteps]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    localStorage.setItem("memt-harness-theme", darkMode ? "dark" : "light");
  }, [darkMode]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 4000);
  }, []);

  const refreshMemories = useCallback(async () => {
    try {
      const data = await fetchMemories();
      setMemories(data.memories);
      setActiveMemoryId(data.active_slot_id);
      return data;
    } catch {
      return null;
    }
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const data = await fetchStatus(activeSessionIdRef.current);
      setConfig(data.config);
      setServer(data.server);
      setManagedServer(data.managed_server ?? null);
      setProxyStats(data.proxy_stats ?? null);
      const pFiles = data.preview_files ?? [];
      setPreviewFiles(pFiles);
      setSelectedPreviewFile((cur) => (cur && pFiles.includes(cur) ? cur : pFiles[0] || ""));
    } catch (err) {
      showToast(`ステータス取得エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  }, [showToast]);

  const refreshSessions = useCallback(async () => {
    try {
      const list = await listSessions();
      setSessions(list);
      return list;
    } catch {
      return [];
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    refreshMemories();
    (async () => {
      const list = await refreshSessions();
      const savedId = localStorage.getItem("memt-harness-active-session");
      if (savedId && list.some((s) => s.id === savedId)) {
        try {
          const rec = await getSession(savedId);
          setActiveSessionId(rec.id);
          setTurns(rec.turns || []);
          setPlanSteps(rec.plan_steps || []);
        } catch {
          setActiveSessionId(null);
        }
      } else {
        setActiveSessionId(null);
      }
    })();
  }, [refreshStatus, refreshSessions]);

  // セッション切り替え時は最下部から始める（この effect は下の
  // turns effect より先に宣言し、同コミットではこちらが先に走る）。
  useEffect(() => {
    nearBottomRef.current = true;
    setShowScrollToBottom(false);
  }, [activeSessionId]);

  useEffect(() => {
    if (!nearBottomRef.current) return;
    scrollChatToBottom();
  }, [turns, scrollChatToBottom]);

  const handleUpdateConfig = async (patch: ConfigPatch) => {
    try {
      const updated = await updateConfig(patch);
      setConfig(updated);
      await refreshStatus();
      showToast("設定を更新しました");
    } catch (err) {
      showToast(`設定エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleShutdown = async () => {
    if (
      !window.confirm(
        "モデルサーバーとハーネスを停止しますか？\n（MemT の状態は保存されてから停止します）"
      )
    )
      return;
    try {
      await shutdownHarness();
      setHarnessStopped(true);
    } catch {
      // 応答が届く前に接続が切れた可能性もあるため、落ちていれば停止扱いにする
      await new Promise((r) => setTimeout(r, 1200));
      try {
        await fetchStatus();
        showToast("停止に失敗しました");
      } catch {
        setHarnessStopped(true);
      }
    }
  };

  const handleSelectProfile = async (profileId: string) => {
    try {
      const res = await selectModelProfile(profileId, true);
      setConfig(res.config);
      setManagedServer(res.managed_server);
      await refreshStatus();
      const prof = res.config.model_profiles.find((p) => p.id === profileId);
      showToast(
        res.server_restarted
          ? `モデルプロファイルを「${prof?.name || profileId}」に切り替えました（サーバーを再起動しました）`
          : `モデルプロファイルを「${prof?.name || profileId}」に切り替えました`
      );
    } catch (err) {
      showToast(`モデル切替エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleTogglePersist = async (enabled: boolean) => {
    try {
      const res = await setPersist(enabled);
      setServer((prev) =>
        prev ? { ...prev, persist_enabled: res.enabled, state_file: res.state_file } : prev
      );
      showToast(res.enabled ? "状態ファイルの自動保存を ON にしました" : "自動保存を OFF にしました");
    } catch (err) {
      showToast(`永続化切替エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleAddLedger = async (text: string) => {
    try {
      const ledger = await addLedgerItem(text);
      setServer((prev) => (prev ? { ...prev, ledger } : prev));
    } catch (err) {
      showToast(`台帳追加エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleCompleteLedger = async (id: number) => {
    try {
      const ledger = await completeLedgerItem(id);
      setServer((prev) => (prev ? { ...prev, ledger } : prev));
    } catch (err) {
      showToast(`台帳更新エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleClearLedger = async () => {
    try {
      const ledger = await clearLedger();
      setServer((prev) => (prev ? { ...prev, ledger } : prev));
      showToast("台帳をクリアしました");
    } catch (err) {
      showToast(`台帳クリアエラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleUploadState = async (file: File) => {
    try {
      await uploadStateFile(file);
      showToast(`記憶状態 ${file.name} を読み込みました`);
      await refreshStatus();
    } catch (err) {
      showToast(`状態読込エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleResetState = async () => {
    if (!window.confirm("現在のスロットの MemT 記憶状態を初期化しますか？")) return;
    try {
      await resetState();
      showToast("MemT 記憶状態をリセットしました");
      await refreshStatus();
    } catch (err) {
      showToast(`リセットエラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleNewChat = async () => {
    if (busy) return;
    try {
      await clearSessionHistory();
    } catch {
      // ignore
    }
    setActiveSessionId(null);
    localStorage.removeItem("memt-harness-active-session");
    setTurns([]);
    setPlanSteps([]);
    setProgress({ active: false, phase: "idle", step: 0, detail: "新しいチャットを開始しました（MemT 記憶は維持）" });
  };

  // --- Memory slot handlers ---
  const handleActivateMemory = async (slot: MemorySlot) => {
    if (memoryBusy || busy) return;
    setMemoryBusy(true);
    showToast(`記憶「${slot.name}」へ切り替え中…（サーバー再起動）`);
    try {
      const res = await activateMemory(slot.id);
      await refreshMemories();
      await refreshStatus();
      await handleNewChat();
      showToast(
        res.server_connected
          ? `記憶を「${slot.name}」に切り替えました`
          : `記憶を「${slot.name}」に切り替えました（サーバー接続を確認中）`
      );
    } catch (err) {
      showToast(`記憶の切り替えに失敗: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setMemoryBusy(false);
    }
  };

  const handleCreateMemory = async () => {
    const name = window.prompt("新しい記憶の名前を入力してください");
    if (!name || !name.trim()) return;
    try {
      await createMemory({ name: name.trim() });
      await refreshMemories();
      showToast(`記憶「${name.trim()}」を作成しました`);
    } catch (err) {
      showToast(`記憶の作成に失敗: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDuplicateMemory = async (slot: MemorySlot) => {
    try {
      const dup = await createMemory({ name: `${slot.name} のコピー`, source_slot_id: slot.id });
      await refreshMemories();
      showToast(`記憶「${dup.name}」を作成しました（複製）`);
    } catch (err) {
      showToast(`複製に失敗: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRenameMemory = async (slot: MemorySlot) => {
    const name = window.prompt("記憶の新しい名前", slot.name);
    if (!name || !name.trim() || name.trim() === slot.name) return;
    setMemoryBusy(true);
    try {
      await updateMemory(slot.id, { name: name.trim() });
      await refreshMemories();
      await refreshStatus();
      showToast(`記憶の名前を「${name.trim()}」に変更しました`);
    } catch (err) {
      showToast(`名前変更に失敗: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setMemoryBusy(false);
    }
  };

  const handleTrashMemory = async (slot: MemorySlot) => {
    if (!window.confirm(`記憶「${slot.name}」をゴミ箱へ移しますか？`)) return;
    try {
      await trashMemory(slot.id);
      await refreshMemories();
      showToast(`記憶「${slot.name}」をゴミ箱へ移しました`);
    } catch (err) {
      showToast(`ゴミ箱への移動に失敗: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRestoreMemory = async (slot: MemorySlot) => {
    try {
      await restoreMemory(slot.id);
      await refreshMemories();
      showToast(`記憶「${slot.name}」を復旧しました`);
    } catch (err) {
      showToast(`復旧に失敗: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDeleteMemory = async (slot: MemorySlot) => {
    if (!window.confirm(`記憶「${slot.name}」を完全に削除しますか？（元に戻せません）`)) return;
    try {
      await deleteMemoryPermanently(slot.id);
      await refreshMemories();
      showToast(`記憶「${slot.name}」を完全に削除しました`);
    } catch (err) {
      showToast(`完全削除に失敗: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleSelectSession = async (sessionId: string) => {
    if (busy) return;
    try {
      const rec = await getSession(sessionId);
      setActiveSessionId(rec.id);
      localStorage.setItem("memt-harness-active-session", rec.id);
      setTurns(rec.turns || []);
      setPlanSteps(rec.plan_steps || []);
      setProgress({ active: false, phase: "idle", step: 0, detail: `履歴を読み込みました: ${rec.title}` });
    } catch (err) {
      showToast(`履歴読み込みエラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleRenameSession = async (sessionId: string, title: string) => {
    try {
      await renameSession(sessionId, title);
      await refreshSessions();
      showToast("チャット名を変更しました");
    } catch (err) {
      showToast(`名前変更エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleDeleteSession = async (sessionId: string) => {
    if (!window.confirm("このチャット履歴を削除しますか？（MemT の記憶状態は削除されません）")) return;
    try {
      await deleteSession(sessionId);
      if (activeSessionId === sessionId) {
        setActiveSessionId(null);
        localStorage.removeItem("memt-harness-active-session");
        setTurns([]);
        setPlanSteps([]);
        await clearSessionHistory();
      }
      await refreshSessions();
      showToast("チャット履歴を削除しました");
    } catch (err) {
      showToast(`削除エラー: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleAbort = async () => {
    try {
      await abortChat();
    } catch {
      // ignore
    }
    abortCtrlRef.current?.abort();
  };

  const handleSend = async (text: string, images: string[]) => {
    if (busy) return;
    let sessionId = activeSessionId;
    if (!sessionId) {
      try {
        const firstLine = text.trim().split("\n")[0].trim();
        const title = firstLine
          ? firstLine.slice(0, 32) + (firstLine.length > 32 ? "…" : "")
          : "画像を含むチャット";
        const created = await createSession(title);
        sessionId = created.id;
        setActiveSessionId(sessionId);
        localStorage.setItem("memt-harness-active-session", sessionId);
      } catch {
        // proceed even if session creation fails
      }
    }

    const now = Date.now();
    const userId = `u-${now}`;
    const assistantId = `a-${now + 1}`;

    const userTurn: ChatTurn = {
      id: userId,
      role: "user",
      text,
      images,
      createdAt: now,
    };
    const assistantTurn: ChatTurn = {
      id: assistantId,
      role: "assistant",
      text: "",
      segments: [{ step: 1, text: "", reasoning: "", tools: [] }],
      createdAt: now + 1,
    };

    const nextTurns = [...turnsRef.current, userTurn, assistantTurn];
    turnsRef.current = nextTurns;
    setTurns(nextTurns);
    // 自分で送信した時は最下部へ移動し、以後は自動スクロールを再開する。
    nearBottomRef.current = true;
    setShowScrollToBottom(false);
    requestAnimationFrame(() => scrollChatToBottom());
    setBusy(true);
    setProgress({ active: true, phase: "thinking", step: 1, detail: "llama-server に送信中..." });

    const ctrl = new AbortController();
    abortCtrlRef.current = ctrl;

    const patchAssistant = (updater: (cur: ChatTurn) => ChatTurn) => {
      // turnsRef は finally のセッション保存が参照するため、React の
      // 再描画（setTurns の updater 実行）を待たず同期的に最新化する。
      // updater 経由だけだと、保存時点で turn_complete の反映（text や
      // stats）が未適用のまま保存されることがある。
      const updated = turnsRef.current.map((t) =>
        t.id === assistantId ? updater(t) : t
      );
      turnsRef.current = updated;
      setTurns(updated);
    };

    try {
      await streamChatTurn(
        { message: text, images, session_id: sessionId },
        (ev) => {
          const type = String(ev.type || "");
          if (type === "phase") {
            const phase = String(ev.phase || "thinking") as LiveProgress["phase"];
            setProgress({
              active: !["done", "aborted", "error"].includes(phase),
              phase,
              step: Number(ev.step || 1),
              tool: ev.tool ? String(ev.tool) : undefined,
              detail: String(ev.detail || ""),
            });
          } else if (type === "ledger_update" && ev.ledger) {
            const ledger = ev.ledger as LedgerData;
            setServer((prev) => (prev ? { ...prev, ledger } : prev));
          } else if (type === "step_next") {
            const nextStep = Number(ev.step || 1);
            patchAssistant((cur) => ({
              ...cur,
              segments: [
                ...(cur.segments || []),
                { step: nextStep, text: "", reasoning: "", tools: [] },
              ],
            }));
          } else if (type === "step_reset") {
            // バックエンドが同じステップを再生成する（反復ループ回復等）。
            // ストリーミング済みの本文・思考を消してから受け直す。
            const stepNo = Number(ev.step || 1);
            patchAssistant((cur) => {
              const segs = [...(cur.segments || [])];
              const idx = segs.findIndex((s) => s.step === stepNo);
              if (idx === -1) return cur;
              segs[idx] = { ...segs[idx], text: "", reasoning: "" };
              return { ...cur, segments: segs };
            });
          } else if (type === "token" || type === "reasoning") {
            const step = Number(ev.step || 1);
            const delta = String(ev.text || "");
            patchAssistant((cur) => {
              const segs: AssistantSegment[] = [...(cur.segments || [])];
              let idx = segs.findIndex((s) => s.step === step);
              if (idx === -1) {
                segs.push({ step, text: "", reasoning: "", tools: [] });
                idx = segs.length - 1;
              }
              const target = { ...segs[idx] };
              if (type === "token") target.text += delta;
              else target.reasoning = (target.reasoning || "") + delta;
              segs[idx] = target;
              return { ...cur, segments: segs };
            });
          } else if (type === "plan_update" && Array.isArray(ev.steps)) {
            const steps = ev.steps as PlanStep[];
            planStepsRef.current = steps;
            setPlanSteps(steps);
          } else if (type === "tool_start") {
            const step = Number(ev.step || 1);
            const newTool: ToolExecutionUI = {
              call_id: String(ev.call_id || ""),
              step,
              name: String(ev.name || ""),
              arguments: (ev.arguments as Record<string, unknown>) || {},
              status: "running",
              parallel: Boolean(ev.parallel),
            };
            patchAssistant((cur) => {
              const segs = [...(cur.segments || [])];
              let idx = segs.findIndex((s) => s.step === step);
              if (idx === -1) {
                segs.push({ step, text: "", reasoning: "", tools: [] });
                idx = segs.length - 1;
              }
              segs[idx] = { ...segs[idx], tools: [...segs[idx].tools, newTool] };
              return { ...cur, segments: segs };
            });
          } else if (type === "tool_result") {
            const step = Number(ev.step || 1);
            const callId = String(ev.call_id || "");
            const res = (ev.result as Record<string, unknown>) || {};
            patchAssistant((cur) => {
              const segs = (cur.segments || []).map((seg) => {
                if (seg.step !== step) return seg;
                return {
                  ...seg,
                  tools: seg.tools.map((t) =>
                    t.call_id === callId
                      ? {
                          ...t,
                          status: "done" as const,
                          ok: Boolean(res.ok),
                          summary: String(res.summary || ""),
                          duration_ms: Number(res.duration_ms || 0),
                          path: (res.path as string | null) ?? null,
                          command: (res.command as string | null) ?? null,
                          diff: (res.diff as string | null) ?? null,
                          added_lines: Number(res.added_lines || 0),
                          removed_lines: Number(res.removed_lines || 0),
                          exit_code: (res.exit_code as number | null) ?? null,
                          output: String(res.output || ""),
                          truncated: Boolean(res.truncated),
                        }
                      : t
                  ),
                };
              });
              return { ...cur, segments: segs };
            });
          } else if (type === "commit_status") {
            const info: CommitInfo = {
              status: String(ev.status || "skipped") as CommitInfo["status"],
              commit_ms: typeof ev.commit_ms === "number" ? ev.commit_ms : undefined,
              mode_used: ev.mode_used ? String(ev.mode_used) : undefined,
              user_summary: ev.user_summary ? String(ev.user_summary) : undefined,
              assistant_summary: ev.assistant_summary ? String(ev.assistant_summary) : undefined,
              reason: ev.reason ? String(ev.reason) : undefined,
              error: ev.error ? String(ev.error) : undefined,
            };
            patchAssistant((cur) => ({ ...cur, commit: info }));
          } else if (type === "error") {
            const msg = String(ev.message || "不明なエラー");
            patchAssistant((cur) => ({ ...cur, error: msg }));
            setProgress({ active: false, phase: "error", step: 0, detail: msg });
          } else if (type === "turn_complete") {
            const turnStats = ev.stats as ChatTurn["stats"] | undefined;
            const gateInfo = (ev as unknown as { memt_gate?: MemtGateInfo }).memt_gate;
            patchAssistant((cur) => ({
              ...cur,
              text: String(ev.final_reply || ""),
              duration_ms: Number(ev.duration_ms || 0),
              stats: turnStats,
              memt_gate: gateInfo ?? cur.memt_gate,
            }));
            if (Array.isArray(ev.preview_files)) {
              const pFiles = ev.preview_files.map(String);
              setPreviewFiles(pFiles);
              setSelectedPreviewFile((cur) => (cur && pFiles.includes(cur) ? cur : pFiles[0] || ""));
            }
            if (ev.files_modified && autoReloadPreview) {
              setPreviewReloadKey((k) => k + 1);
            }
          }
        },
        ctrl.signal
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        patchAssistant((cur) => ({
          ...cur,
          commit: { status: "aborted" },
        }));
        setProgress({ active: false, phase: "aborted", step: 0, detail: "停止されました（記憶未保存）" });
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        patchAssistant((cur) => ({ ...cur, error: msg }));
        setProgress({ active: false, phase: "error", step: 0, detail: msg });
      }
    } finally {
      setBusy(false);
      abortCtrlRef.current = null;
      if (sessionId) {
        try {
          await saveSession(sessionId, {
            turns: turnsRef.current,
            plan_steps: planStepsRef.current,
          });
          await refreshSessions();
        } catch {
          // ignore persistence failure
        }
      }
    }
  };

  if (harnessStopped) {
    return (
      <div
        className="app-layout"
        style={{ alignItems: "center", justifyContent: "center" }}
      >
        <div style={{ textAlign: "center", padding: 24, maxWidth: 480 }}>
          <h2 style={{ marginBottom: 12 }}>停止しました</h2>
          <p style={{ color: "var(--muted-fg)", lineHeight: 1.8, fontSize: 13.5 }}>
            モデルサーバーとハーネスを停止しました。
            <br />
            もう一度起動するときは、デスクトップのランチャーを開くか、
            <br />
            ターミナルで <code>memt-start</code> を実行してください。
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="app-layout">
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((v) => !v)}
        darkMode={darkMode}
        onToggleTheme={() => setDarkMode((v) => !v)}
        busy={busy}
        config={config}
        server={server}
        managedServer={managedServer}
        proxyAutoCommits={proxyStats?.auto_commits ?? 0}
        sessions={sessions}
        activeSessionId={activeSessionId}
        onRefresh={refreshStatus}
        onUpdateConfig={handleUpdateConfig}
        onTogglePersist={handleTogglePersist}
        onAddLedger={handleAddLedger}
        onCompleteLedger={handleCompleteLedger}
        onClearLedger={handleClearLedger}
        onUploadState={handleUploadState}
        onResetState={handleResetState}
        onClearChat={handleNewChat}
        onNewChat={handleNewChat}
        onSelectSession={handleSelectSession}
        onRenameSession={handleRenameSession}
        onDeleteSession={handleDeleteSession}
        memories={memories}
        activeMemoryId={activeMemoryId}
        memoryBusy={memoryBusy}
        onActivateMemory={handleActivateMemory}
        onCreateMemory={handleCreateMemory}
        onDuplicateMemory={handleDuplicateMemory}
        onRenameMemory={handleRenameMemory}
        onTrashMemory={handleTrashMemory}
        onRestoreMemory={handleRestoreMemory}
        onDeleteMemory={handleDeleteMemory}
        onSelectProfile={handleSelectProfile}
        onShutdown={handleShutdown}
        onOpenSettings={(tab = "inference") => {
          setSettingsTab(tab);
          setSettingsOpen(true);
        }}
      />

      <main className="main-pane">
        <ProgressBar
          progress={progress}
          workspaceDir={activeWorkspaceDir}
          ledger={server?.ledger || null}
          previewOpen={previewOpen}
          previewCount={previewFiles.length}
          onTogglePreview={async () => {
            const next = !previewOpen;
            setPreviewOpen(next);
            if (next) {
              const files = await fetchPreviewFiles(activeSessionId);
              setPreviewFiles(files);
              setSelectedPreviewFile((cur) => (cur && files.includes(cur) ? cur : files[0] || ""));
              setPreviewReloadKey((k) => k + 1);
            }
          }}
        />

        {toast && (
          <div
            style={{
              padding: "6px 18px",
              background: "var(--accent-soft)",
              color: "var(--accent)",
              fontSize: 12,
              borderBottom: "1px solid var(--border)",
            }}
          >
            {toast}
          </div>
        )}

        <PlanBanner steps={planSteps} onClear={() => setPlanSteps([])} />

        <div className="workspace-split">
          <div className="chat-column">
            <div className="chat-scroll" ref={chatScrollRef} onScroll={handleChatScroll}>
              <div className="chat-container">
                {turns.length === 0 ? (
                  <div className="empty-state">
                    <h2>MemT ハーネス v1</h2>
                    <p>
                      ターンの節目で作業要約だけを MemT 記憶に commit し、生ツールログで記憶を希釈させない実行基盤です。
                      <br />
                      Ctrl+V でのスクリーンショット貼り付け・色付き差分表示・Layer ③ 台帳連動・HTML ゲームプレビューに対応しています。
                    </p>
                    <div className="hint-grid">
                      {QUICK_HINTS.map((h) => (
                        <button
                          key={h.title}
                          type="button"
                          className="hint-card"
                          disabled={busy}
                          onClick={() => handleSend(h.prompt, [])}
                        >
                          <strong>{h.title}</strong>
                          <span>{h.desc}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                ) : (
                  turns.map((turn) => (
                    <MessageBubble key={turn.id} turn={turn} onPreviewImage={setPreviewImage} />
                  ))
                )}
                <div ref={scrollEndRef} />
              </div>
            </div>

            {showScrollToBottom && (
              <button
                type="button"
                className="scroll-to-bottom-btn"
                onClick={() => {
                  nearBottomRef.current = true;
                  setShowScrollToBottom(false);
                  scrollChatToBottom();
                }}
              >
                ↓ 最新へ
              </button>
            )}

            <Composer
              busy={busy}
              visionEnabled={Boolean(server?.vision_enabled)}
              onSend={handleSend}
              onAbort={handleAbort}
            />
          </div>

          {previewOpen && (
            <PreviewPane
              files={previewFiles}
              selectedFile={selectedPreviewFile}
              reloadKey={previewReloadKey}
              autoReload={autoReloadPreview}
              sessionId={activeSessionId}
              onSelectFile={(f) => {
                setSelectedPreviewFile(f);
                setPreviewReloadKey((k) => k + 1);
              }}
              onReload={async () => {
                const files = await fetchPreviewFiles(activeSessionId);
                setPreviewFiles(files);
                setPreviewReloadKey((k) => k + 1);
              }}
              onToggleAutoReload={() => setAutoReloadPreview((v) => !v)}
              onClose={() => setPreviewOpen(false)}
            />
          )}
        </div>
      </main>

      {config && (
        <SettingsModal
          open={settingsOpen}
          initialTab={settingsTab}
          onClose={() => setSettingsOpen(false)}
          config={config}
          server={server}
          managedInitial={managedServer}
          proxyStatsInitial={proxyStats}
          busy={busy}
          onSaveConfig={handleUpdateConfig}
          onRefreshStatus={refreshStatus}
          onToast={showToast}
        />
      )}

      {previewImage && (
        <div className="modal-backdrop" onClick={() => setPreviewImage(null)}>
          <img src={previewImage} alt="プレビュー" />
        </div>
      )}
    </div>
  );
}
