import { CheckCircle2, FolderOpen, Gamepad2, ListTodo, Loader2, Sparkles } from "lucide-react";
import type { LedgerData, LiveProgress } from "../types";

const PHASES = [
  { key: "thinking", label: "思考" },
  { key: "tool", label: "ツール実行" },
  { key: "responding", label: "回答" },
  { key: "committing", label: "記憶 commit" },
] as const;

export function ProgressBar({
  progress,
  workspaceDir,
  ledger,
  previewOpen,
  previewCount,
  onTogglePreview,
}: {
  progress: LiveProgress;
  workspaceDir: string;
  ledger: LedgerData | null;
  previewOpen: boolean;
  previewCount: number;
  onTogglePreview: () => void;
}) {
  const pendingCount = ledger?.enabled ? ledger.pending_count : 0;
  const phaseOrder = ["thinking", "tool", "responding", "committing", "done"];
  const curIdx = phaseOrder.indexOf(progress.phase);

  return (
    <header className="progress-bar">
      <div className="progress-left">
        {progress.active ? (
          <>
            <Loader2 size={15} className="spin" style={{ color: "var(--accent)", flexShrink: 0 }} />
            <div className="progress-stepper">
              {PHASES.map((p) => {
                const idx = phaseOrder.indexOf(p.key);
                const isActive = progress.phase === p.key;
                const isDone = curIdx > idx;
                return (
                  <span
                    key={p.key}
                    className={`step-chip ${isActive ? "active" : isDone ? "done" : ""}`}
                  >
                    {p.label}
                  </span>
                );
              })}
            </div>
            <span className="progress-detail" title={progress.detail}>
              {progress.detail}
            </span>
          </>
        ) : (
          <>
            {progress.phase === "done" ? (
              <CheckCircle2 size={15} style={{ color: "var(--ok)", flexShrink: 0 }} />
            ) : (
              <Sparkles size={15} style={{ color: "var(--accent)", flexShrink: 0 }} />
            )}
            <span className="progress-detail" title={progress.detail || workspaceDir}>
              {progress.detail || "待機中 · 指示を入力するか Ctrl+V で画像・テキストを貼り付けてください"}
            </span>
          </>
        )}
      </div>

      <div className="pill-row" style={{ flexShrink: 0 }}>
        <span className="pill" title={workspaceDir}>
          <FolderOpen size={11} />
          {workspaceDir.split("/").filter(Boolean).slice(-1)[0] || workspaceDir}
        </span>
        {ledger?.enabled && (
          <span className={`pill ${pendingCount > 0 ? "accent" : "ok"}`}>
            <ListTodo size={11} />
            台帳 残件 {pendingCount}
          </span>
        )}
        <button
          type="button"
          className={`btn sm ${previewOpen ? "primary" : previewCount > 0 ? "" : ""}`}
          onClick={onTogglePreview}
          title="ワークスペースの HTML ゲーム／ページを画面内でプレビュー"
        >
          <Gamepad2 size={13} />
          プレビュー{previewCount > 0 ? ` (${previewCount})` : ""}
        </button>
      </div>
    </header>
  );
}
