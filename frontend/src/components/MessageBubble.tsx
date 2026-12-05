import { Fragment, useState } from "react";
import { Check, Copy, Database, AlertTriangle, Gauge, Loader2, MinusCircle } from "lucide-react";
import type { ChatTurn } from "../types";
import { ToolCard } from "./ToolCard";

async function copyToClipboard(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // fallback below
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

const GATE_REASON_LABELS: Record<string, string> = {
  recall_trigger: "想起トリガー",
  personal: "個人カテゴリ",
  topic_match: "話題一致",
  continuation: "話題継続",
  off: "無関係",
  disabled: "ゲート無効",
};

function gateReasonLabel(reason: string): string {
  return GATE_REASON_LABELS[reason] ?? reason;
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const onCopy = async () => {
    if (await copyToClipboard(code)) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    }
  };

  return (
    <div className="code-block">
      <div className="code-block-header">
        <span>{lang || "code"}</span>
        <button type="button" className="icon-btn" onClick={onCopy} title="コピー">
          {copied ? <Check size={13} /> : <Copy size={13} />}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

function renderInline(line: string) {
  const tokens = line.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return tokens.map((tok, i) => {
    if (tok.startsWith("`") && tok.endsWith("`") && tok.length >= 2) {
      return <code key={i}>{tok.slice(1, -1)}</code>;
    }
    if (tok.startsWith("**") && tok.endsWith("**") && tok.length >= 4) {
      return <strong key={i}>{tok.slice(2, -2)}</strong>;
    }
    return <Fragment key={i}>{tok}</Fragment>;
  });
}

function MarkdownText({ text }: { text: string }) {
  if (!text) return null;
  const parts = text.split(/(```[\s\S]*?```)/g);
  return (
    <div className="assistant-text">
      {parts.map((part, idx) => {
        if (part.startsWith("```") && part.endsWith("```") && part.length >= 6) {
          const m = part.match(/^```([a-zA-Z0-9_+-]*)\s*\n?/);
          const lang = m ? m[1] : "";
          const inner = part.slice(m ? m[0].length : 3, -3).replace(/\n$/, "");
          return <CodeBlock key={idx} lang={lang} code={inner} />;
        }
        const paras = part.split(/\n{2,}/).filter((p) => p.trim().length > 0);
        return paras.map((para, pIdx) => {
          const lines = para.split("\n");
          return (
            <p key={`${idx}-${pIdx}`}>
              {lines.map((ln, lIdx) => (
                <Fragment key={lIdx}>
                  {lIdx > 0 && <br />}
                  {renderInline(ln)}
                </Fragment>
              ))}
            </p>
          );
        });
      })}
    </div>
  );
}

export function MessageBubble({
  turn,
  onPreviewImage,
}: {
  turn: ChatTurn;
  onPreviewImage: (src: string) => void;
}) {
  const [showCommit, setShowCommit] = useState(false);
  const [copiedReply, setCopiedReply] = useState(false);

  if (turn.role === "user") {
    return (
      <div className="msg-user-row">
        <div className="msg-user-bubble">
          {turn.images && turn.images.length > 0 && (
            <div className="msg-images">
              {turn.images.map((src, i) => (
                <img
                  key={i}
                  src={src}
                  alt={`添付画像 ${i + 1}`}
                  className="msg-image-thumb"
                  onClick={() => onPreviewImage(src)}
                />
              ))}
            </div>
          )}
          {turn.text && <div>{turn.text}</div>}
        </div>
      </div>
    );
  }

  const segments = turn.segments || [];
  const commit = turn.commit;
  const fullAssistantText = (
    turn.text ||
    segments
      .map((s) => s.text)
      .filter((t) => t && t.trim().length > 0)
      .join("\n\n")
  ).trim();

  const handleCopyReply = async () => {
    if (!fullAssistantText) return;
    if (await copyToClipboard(fullAssistantText)) {
      setCopiedReply(true);
      setTimeout(() => setCopiedReply(false), 1600);
    }
  };

  return (
    <div className="msg-assistant-card">
      {segments.map((seg, i) => (
        <Fragment key={`${seg.step}-${i}`}>
          {seg.reasoning && (
            <details className="tool-card">
              <summary className="tool-card-header" style={{ listStyle: "none" }}>
                <span className="tool-summary" style={{ color: "var(--muted-fg)" }}>
                  思考プロセス (Step {seg.step})
                </span>
              </summary>
              <div className="tool-card-body">
                <pre className="tool-log">{seg.reasoning}</pre>
              </div>
            </details>
          )}
          {seg.text && <MarkdownText text={seg.text} />}
          {seg.tools.map((tool) => (
            <ToolCard key={tool.call_id} tool={tool} />
          ))}
        </Fragment>
      ))}

      {turn.error && <div className="alert-banner">{turn.error}</div>}

      {(commit || typeof turn.duration_ms === "number" || fullAssistantText) && (
        <div className="turn-footer">
          {fullAssistantText && (
            <button
              type="button"
              className={`commit-pill ${copiedReply ? "committed" : ""}`}
              onClick={handleCopyReply}
              title="この応答をクリップボードにコピー"
            >
              {copiedReply ? <Check size={12} /> : <Copy size={12} />}
              {copiedReply ? "コピー済み" : "コピー"}
            </button>
          )}
          {commit && commit.status === "committing" && (
            <span className="commit-pill committing">
              <Loader2 size={12} className="spin" />
              記憶に書き込み中...
            </span>
          )}
          {commit && commit.status === "committed" && (
            <button
              type="button"
              className="commit-pill committed"
              onClick={() => setShowCommit((v) => !v)}
              title="クリックして記憶へ書き込んだ要約を確認"
            >
              <Database size={12} />
              記憶に書き込み済み ({commit.commit_ms ?? 0} ms · {commit.mode_used || "template"})
            </button>
          )}
          {commit && commit.status === "skipped" && (
            <span className="commit-pill">
              <MinusCircle size={12} />
              記憶未保存 ({commit.reason || "OFF"})
            </span>
          )}
          {commit && commit.status === "aborted" && (
            <span className="commit-pill">
              <MinusCircle size={12} />
              停止 (記憶未保存)
            </span>
          )}
          {commit && commit.status === "error" && (
            <span className="commit-pill error">
              <AlertTriangle size={12} />
              記憶書き込み失敗: {commit.error}
            </span>
          )}
          {turn.stats?.tok_per_sec != null && (
            <span
              className="pill accent"
              title={
                turn.stats.prompt_tokens > 0
                  ? `生成: ${turn.stats.predicted_tokens} tok (${turn.stats.tok_per_sec.toFixed(1)} tok/s) / プロンプト: ${turn.stats.prompt_tokens} tok${
                      turn.stats.prompt_tok_per_sec != null
                        ? ` (${turn.stats.prompt_tok_per_sec.toFixed(1)} tok/s)`
                        : ""
                    }`
                  : `生成: ${turn.stats.predicted_tokens} tok`
              }
            >
              <Gauge size={11} />
              {turn.stats.tok_per_sec.toFixed(1)} tok/s · {turn.stats.predicted_tokens} tok
            </span>
          )}
          {turn.memt_gate && (
            <span
              className="pill"
              title={
                turn.memt_gate.read
                  ? `話題ゲート判定: 記憶ON（理由: ${gateReasonLabel(turn.memt_gate.reason)}）`
                  : "話題ゲート判定: 記憶OFF（関係ない話題と判定）"
              }
            >
              <Database size={11} />
              {turn.memt_gate.read
                ? `記憶ON（${gateReasonLabel(turn.memt_gate.reason)}）`
                : "記憶OFF"}
            </span>
          )}
          {typeof turn.duration_ms === "number" && (
            <span>{(turn.duration_ms / 1000).toFixed(2)}s</span>
          )}
        </div>
      )}

      {showCommit && commit?.status === "committed" && (
        <div className="commit-drawer">
          <div style={{ fontWeight: 600 }}>MemT へ commit した内容（生ツールログ除外）</div>
          <div>
            <span style={{ color: "var(--muted-fg)" }}>User:</span>
            <pre>{commit.user_summary}</pre>
          </div>
          <div>
            <span style={{ color: "var(--muted-fg)" }}>Assistant 要約:</span>
            <pre>{commit.assistant_summary}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
