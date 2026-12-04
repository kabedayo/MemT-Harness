import { useEffect, useRef, useState } from "react";
import { ImagePlus, Send, Square, X, AlertTriangle } from "lucide-react";

function readFileAsDataUri(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("画像の読み込みに失敗しました"));
    reader.readAsDataURL(file);
  });
}

export function Composer({
  busy,
  visionEnabled,
  onSend,
  onAbort,
}: {
  busy: boolean;
  visionEnabled: boolean;
  onSend: (text: string, images: string[]) => void;
  onAbort: () => void;
}) {
  const [text, setText] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const [dragging, setDragging] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [text]);

  const appendImageBlobs = async (blobs: Blob[]) => {
    const uris: string[] = [];
    for (const blob of blobs) {
      if (!blob.type.startsWith("image/")) continue;
      try {
        uris.push(await readFileAsDataUri(blob));
      } catch {
        // ignore
      }
    }
    if (uris.length > 0) {
      setImages((prev) => [...prev, ...uris]);
    }
  };

  const handlePaste = async (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imageBlobs: Blob[] = [];
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const f = item.getAsFile();
        if (f) imageBlobs.push(f);
      }
    }
    if (imageBlobs.length > 0) {
      e.preventDefault();
      await appendImageBlobs(imageBlobs);
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const files = Array.from(e.dataTransfer?.files || []);
    await appendImageBlobs(files);
  };

  const submit = () => {
    if (busy) return;
    const trimmed = text.trim();
    if (!trimmed && images.length === 0) return;
    onSend(trimmed, images);
    setText("");
    setImages([]);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };

  return (
    <div className="composer-wrap">
      <div
        className={`composer-box ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
      >
        {images.length > 0 && (
          <>
            <div className="paste-preview-row">
              {images.map((src, idx) => (
                <div key={idx} className="paste-chip">
                  <img src={src} alt={`貼り付け画像 ${idx + 1}`} />
                  <button
                    type="button"
                    className="paste-chip-remove"
                    onClick={() => setImages((prev) => prev.filter((_, i) => i !== idx))}
                    title="画像を削除"
                  >
                    <X size={12} />
                  </button>
                </div>
              ))}
            </div>
            {!visionEnabled && (
              <div className="pill warn" style={{ alignSelf: "flex-start" }}>
                <AlertTriangle size={12} />
                接続先サーバーは --mmproj 未設定のため画像送信できません
              </div>
            )}
          </>
        )}

        <textarea
          ref={textareaRef}
          className="composer-textarea"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onPaste={handlePaste}
          onKeyDown={handleKeyDown}
          placeholder="指示を入力... (Ctrl+V でスクリーンショット画像もそのまま貼れます / Enter で送信, Shift+Enter で改行)"
          rows={2}
        />

        <div className="composer-actions">
          <div className="composer-hint">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              style={{ display: "none" }}
              onChange={async (e) => {
                const files = Array.from(e.target.files || []);
                await appendImageBlobs(files);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              className="btn sm"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              title="画像を添付"
            >
              <ImagePlus size={13} />
              画像添付
            </button>
            <span>Ctrl+V 画像貼付 {visionEnabled ? "対応中" : "(要 --mmproj)"}</span>
          </div>

          {busy ? (
            <button type="button" className="btn danger" onClick={onAbort}>
              <Square size={13} />
              停止
            </button>
          ) : (
            <button
              type="button"
              className="btn primary"
              disabled={!text.trim() && images.length === 0}
              onClick={submit}
            >
              <Send size={13} />
              送信
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
