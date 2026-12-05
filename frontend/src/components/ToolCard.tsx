import { useState } from "react";
import {
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  FileCode2,
  FilePenLine,
  FilePlus2,
  Globe,
  Loader2,
  Search,
  Terminal,
  XCircle,
} from "lucide-react";
import type { ToolExecutionUI } from "../types";

function renderDiff(diffText: string) {
  const lines = diffText.split("\n");
  return (
    <div className="diff-view">
      {lines.map((line, i) => {
        let cls = "diff-line";
        if (line.startsWith("+++") || line.startsWith("---")) cls += " meta";
        else if (line.startsWith("@@")) cls += " hunk";
        else if (line.startsWith("+")) cls += " add";
        else if (line.startsWith("-")) cls += " del";
        return (
          <div key={i} className={cls}>
            {line || " "}
          </div>
        );
      })}
    </div>
  );
}

export function ToolCard({ tool }: { tool: ToolExecutionUI }) {
  const hasDiff = Boolean(tool.diff && tool.diff.trim().length > 0);
  const [open, setOpen] = useState<boolean>(
    hasDiff || (tool.name === "run_shell" && tool.ok === false)
  );
  const [copied, setCopied] = useState(false);

  const copyPayload = hasDiff && tool.diff ? tool.diff : tool.output || "";
  const handleCopyTool = async (e: React.MouseEvent) => {
    e.stopPropagation();
    if (!copyPayload) return;
    try {
      await navigator.clipboard.writeText(copyPayload);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignore
    }
  };

  const icon =
    tool.status === "running" ? (
      <Loader2 size={14} className="spin" />
    ) : tool.ok === false ? (
      <XCircle size={14} style={{ color: "var(--err)" }} />
    ) : tool.name === "read_file" ? (
      <FileCode2 size={14} style={{ color: "var(--accent)" }} />
    ) : tool.name === "write_file" ? (
      <FilePlus2 size={14} style={{ color: "var(--ok)" }} />
    ) : tool.name === "edit_file" ? (
      <FilePenLine size={14} style={{ color: "var(--ok)" }} />
    ) : tool.name === "run_shell" ? (
      <Terminal size={14} style={{ color: "var(--accent)" }} />
    ) : tool.name === "web_search" ? (
      <Search size={14} style={{ color: "var(--accent)" }} />
    ) : tool.name === "web_fetch" ? (
      <Globe size={14} style={{ color: "var(--accent)" }} />
    ) : (
      <CheckCircle2 size={14} style={{ color: "var(--ok)" }} />
    );

  const fallbackSummary =
    tool.summary ||
    (tool.arguments?.path
      ? String(tool.arguments.path)
      : tool.arguments?.command
      ? String(tool.arguments.command)
      : tool.arguments?.query
      ? String(tool.arguments.query)
      : tool.arguments?.url
      ? String(tool.arguments.url)
      : "実行中...");

  return (
    <div className="tool-card">
      <button type="button" className="tool-card-header" onClick={() => setOpen((v) => !v)}>
        <div className="tool-card-left">
          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
          {icon}
          <span className="tool-name-tag">{tool.name}</span>
          {tool.parallel && <span className="pill accent">並列</span>}
          <span className="tool-summary" title={fallbackSummary}>
            {fallbackSummary}
          </span>
        </div>
        <div className="tool-card-right">
          {typeof tool.added_lines === "number" && (tool.added_lines > 0 || (tool.removed_lines ?? 0) > 0) && (
            <span>
              <span className="diff-stat-add">+{tool.added_lines}</span>{" "}
              <span className="diff-stat-del">-{tool.removed_lines ?? 0}</span>
            </span>
          )}
          {tool.name === "run_shell" && typeof tool.exit_code === "number" && (
            <span className={`pill ${tool.exit_code === 0 ? "ok" : "err"}`}>
              exit {tool.exit_code}
            </span>
          )}
          {typeof tool.duration_ms === "number" && <span>{tool.duration_ms} ms</span>}
          {copyPayload && (
            <span
              role="button"
              tabIndex={0}
              className="icon-btn"
              style={{ padding: 2 }}
              onClick={handleCopyTool}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  handleCopyTool(e as unknown as React.MouseEvent);
                }
              }}
              title="出力・差分をコピー"
            >
              {copied ? <Check size={12} /> : <Copy size={12} />}
            </span>
          )}
        </div>
      </button>

      {open && (
        <div className="tool-card-body">
          {hasDiff && tool.diff ? (
            renderDiff(tool.diff)
          ) : tool.output ? (
            <pre className="tool-log">{tool.output}</pre>
          ) : (
            <pre className="tool-log">{JSON.stringify(tool.arguments, null, 2)}</pre>
          )}
        </div>
      )}
    </div>
  );
}
