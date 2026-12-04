import { CheckCircle2, Circle, ListChecks, Loader2, X, XCircle } from "lucide-react";
import type { PlanStep } from "../types";

export function PlanBanner({
  steps,
  onClear,
}: {
  steps: PlanStep[];
  onClear: () => void;
}) {
  if (!steps.length) return null;
  const doneCount = steps.filter((s) => s.status === "done").length;

  return (
    <div className="plan-banner">
      <div className="plan-banner-header">
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600, fontSize: 12 }}>
          <ListChecks size={14} style={{ color: "var(--accent)" }} />
          <span>実行プラン</span>
          <span className="pill accent">
            {doneCount}/{steps.length}
          </span>
        </div>
        <button type="button" className="icon-btn" onClick={onClear} title="プラン表示を閉じる">
          <X size={13} />
        </button>
      </div>
      <div className="plan-steps-row">
        {steps.map((step, i) => (
          <div key={i} className={`plan-step-chip ${step.status}`}>
            {step.status === "done" ? (
              <CheckCircle2 size={13} style={{ color: "var(--ok)", flexShrink: 0 }} />
            ) : step.status === "in_progress" ? (
              <Loader2 size={13} className="spin" style={{ color: "var(--accent)", flexShrink: 0 }} />
            ) : step.status === "failed" ? (
              <XCircle size={13} style={{ color: "var(--err)", flexShrink: 0 }} />
            ) : (
              <Circle size={13} style={{ color: "var(--muted-fg)", flexShrink: 0 }} />
            )}
            <span>{step.title}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
