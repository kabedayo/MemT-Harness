import { ExternalLink, Gamepad2, RefreshCw, X } from "lucide-react";

export function PreviewPane({
  files,
  selectedFile,
  reloadKey,
  autoReload,
  sessionId,
  onSelectFile,
  onReload,
  onToggleAutoReload,
  onClose,
}: {
  files: string[];
  selectedFile: string;
  reloadKey: number;
  autoReload: boolean;
  sessionId?: string | null;
  onSelectFile: (file: string) => void;
  onReload: () => void;
  onToggleAutoReload: () => void;
  onClose: () => void;
}) {
  const activeFile = selectedFile || files[0] || "index.html";
  const encodedPath = activeFile
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
  const sessionQs = sessionId ? `session_id=${encodeURIComponent(sessionId)}` : "";
  const previewUrl = `/preview/${encodedPath}?t=${reloadKey}${sessionQs ? `&${sessionQs}` : ""}`;
  const rawOpenUrl = `/preview/${encodedPath}${sessionQs ? `?${sessionQs}` : ""}`;

  return (
    <section className="preview-pane">
      <div className="preview-header">
        <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0, flex: 1 }}>
          <Gamepad2 size={15} style={{ color: "var(--accent)", flexShrink: 0 }} />
          {files.length > 0 ? (
            <select
              className="select-input mono"
              style={{ maxWidth: 230, padding: "3px 7px" }}
              value={activeFile}
              onChange={(e) => onSelectFile(e.target.value)}
            >
              {files.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          ) : (
            <span style={{ fontSize: 12, fontWeight: 600 }}>HTML プレビュー</span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <label
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
              fontSize: 11.5,
              color: "var(--muted-fg)",
              marginRight: 4,
              cursor: "pointer",
            }}
            title="ファイル編集後に自動でプレビューを再読込"
          >
            <input type="checkbox" checked={autoReload} onChange={onToggleAutoReload} />
            自動更新
          </label>
          <button type="button" className="icon-btn" onClick={onReload} title="再読み込み">
            <RefreshCw size={14} />
          </button>
          {files.length > 0 && (
            <a
              href={rawOpenUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="icon-btn"
              title="別タブで全画面表示"
            >
              <ExternalLink size={14} />
            </a>
          )}
          <button type="button" className="icon-btn" onClick={onClose} title="プレビューを閉じる">
            <X size={15} />
          </button>
        </div>
      </div>

      <div className="preview-body">
        {files.length === 0 ? (
          <div className="preview-empty">
            <Gamepad2 size={28} style={{ color: "var(--muted-fg)" }} />
            <div style={{ fontWeight: 600 }}>HTML ファイルがまだありません</div>
            <div style={{ fontSize: 12, color: "var(--muted-fg)", maxWidth: 280 }}>
              ワークスペースに <code>index.html</code> などのゲーム／Webページを作成すると、ここでそのまま動かして遊べます。
            </div>
          </div>
        ) : (
          <iframe
            key={`${activeFile}-${reloadKey}`}
            src={previewUrl}
            title={`Preview ${activeFile}`}
            className="preview-iframe"
            sandbox="allow-scripts allow-same-origin allow-pointer-lock allow-forms"
          />
        )}
      </div>
    </section>
  );
}
