import type {
  ChatSessionRecord,
  ChatSessionSummary,
  ChatTurn,
  HarnessConfig,
  LedgerData,
  ManagedServerInfo,
  MemoriesResponse,
  MemorySlot,
  ModelProfile,
  PlanStep,
  ProxyStats,
  ServerLaunchConfig,
  SessionSearchResult,
  StatusResponse,
} from "./types";

async function parseError(resp: Response): Promise<string> {
  const txt = await resp.text();
  try {
    const j = JSON.parse(txt);
    if (j?.detail) return typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
    if (j?.error?.message) return j.error.message;
  } catch {
    // ignore
  }
  return txt || `HTTP ${resp.status}`;
}

export async function fetchStatus(sessionId?: string | null): Promise<StatusResponse> {
  const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const resp = await fetch(`/api/status${qs}`, { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export type ConfigPatch = Omit<Partial<HarnessConfig>, "server_launch"> & {
  server_launch?: Partial<ServerLaunchConfig>;
};

export async function updateConfig(patch: ConfigPatch): Promise<HarnessConfig> {
  const resp = await fetch("/api/config", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function fetchManagedServer(): Promise<ManagedServerInfo> {
  const resp = await fetch("/api/server/managed", { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function startManagedServer(): Promise<ManagedServerInfo> {
  const resp = await fetch("/api/server/start", { method: "POST" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function stopManagedServer(): Promise<ManagedServerInfo> {
  const resp = await fetch("/api/server/stop", { method: "POST" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function shutdownHarness(): Promise<{ shutting_down: boolean }> {
  const resp = await fetch("/api/shutdown", { method: "POST" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function selectModelProfile(
  profileId: string,
  restartServer = false
): Promise<{ config: HarnessConfig; managed_server: ManagedServerInfo; server_restarted?: boolean }> {
  const resp = await fetch(`/api/profiles/${encodeURIComponent(profileId)}/select`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ restart_server: restartServer }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function upsertModelProfile(
  profile: Omit<ModelProfile, "id"> & { id?: string },
  activate = false
): Promise<HarnessConfig> {
  const resp = await fetch(`/api/profiles?activate=${activate ? "true" : "false"}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function deleteModelProfile(profileId: string): Promise<HarnessConfig> {
  const resp = await fetch(`/api/profiles/${encodeURIComponent(profileId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function fetchProxyStats(): Promise<ProxyStats> {
  const resp = await fetch("/api/proxy/stats", { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function listSessions(): Promise<ChatSessionSummary[]> {
  const resp = await fetch("/api/sessions", { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  const data = await resp.json();
  return Array.isArray(data.sessions) ? data.sessions : [];
}

export async function searchSessions(query: string): Promise<SessionSearchResult[]> {
  const resp = await fetch(`/api/sessions/search?q=${encodeURIComponent(query)}`, {
    cache: "no-store",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  const data = await resp.json();
  return Array.isArray(data.results) ? data.results : [];
}

export async function createSession(title = "新しいチャット"): Promise<ChatSessionRecord> {
  const resp = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function getSession(sessionId: string): Promise<ChatSessionRecord> {
  const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function saveSession(
  sessionId: string,
  payload: { title?: string; turns: ChatTurn[]; plan_steps: PlanStep[] }
): Promise<ChatSessionRecord> {
  const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function renameSession(sessionId: string, title: string): Promise<ChatSessionRecord> {
  const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function deleteSession(sessionId: string): Promise<void> {
  const resp = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
}

export async function abortChat(): Promise<void> {
  await fetch("/api/chat/abort", { method: "POST" });
}

export async function clearSessionHistory(): Promise<void> {
  await fetch("/api/session/clear", { method: "POST" });
}

export async function fetchPreviewFiles(sessionId?: string | null): Promise<string[]> {
  const qs = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : "";
  const resp = await fetch(`/api/preview/files${qs}`, { cache: "no-store" });
  if (!resp.ok) return [];
  const data = await resp.json();
  return Array.isArray(data.files) ? data.files : [];
}

export async function streamChatTurn(
  payload: { message: string; images: string[]; session_id?: string | null },
  onEvent: (event: Record<string, unknown>) => void,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  if (!resp.body) {
    throw new Error("レスポンスストリームが空です");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const raw of lines) {
      const line = raw.trim();
      if (!line.startsWith("data:")) continue;
      const body = line.slice(5).trim();
      if (!body || body === "[DONE]") continue;
      try {
        const parsed = JSON.parse(body) as Record<string, unknown>;
        onEvent(parsed);
      } catch {
        // ignore malformed chunk
      }
    }
  }
}

export async function addLedgerItem(text: string): Promise<LedgerData> {
  const resp = await fetch("/api/ledger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "add", text }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function completeLedgerItem(id: number): Promise<LedgerData> {
  const resp = await fetch("/api/ledger", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "complete", id }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function clearLedger(): Promise<LedgerData> {
  const resp = await fetch("/api/ledger", { method: "DELETE" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function setPersist(enabled: boolean): Promise<{ configured: boolean; enabled: boolean; state_file: string }> {
  const resp = await fetch("/api/persist", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function uploadStateFile(file: File): Promise<Record<string, unknown>> {
  const form = new FormData();
  form.append("file", file);
  const resp = await fetch("/api/state/upload", { method: "POST", body: form });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function resetState(): Promise<Record<string, unknown>> {
  const resp = await fetch("/api/state/reset", { method: "DELETE" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

// --- Memory Slots (記憶スロット) ---

export async function fetchMemories(): Promise<MemoriesResponse> {
  const resp = await fetch("/api/memories", { cache: "no-store" });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function createMemory(payload: {
  name: string;
  profile_id?: string;
  note?: string;
  source_slot_id?: string;
}): Promise<MemorySlot> {
  const resp = await fetch("/api/memories", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function activateMemory(
  slotId: string
): Promise<{ memory: MemorySlot; server_connected: boolean }> {
  const resp = await fetch(`/api/memories/${encodeURIComponent(slotId)}/activate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ restart_server: true }),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function updateMemory(
  slotId: string,
  patch: { name?: string; note?: string }
): Promise<MemorySlot> {
  const resp = await fetch(`/api/memories/${encodeURIComponent(slotId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function trashMemory(slotId: string): Promise<MemorySlot> {
  const resp = await fetch(`/api/memories/${encodeURIComponent(slotId)}/trash`, {
    method: "POST",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function restoreMemory(slotId: string): Promise<MemorySlot> {
  const resp = await fetch(`/api/memories/${encodeURIComponent(slotId)}/restore`, {
    method: "POST",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
  return resp.json();
}

export async function deleteMemoryPermanently(slotId: string): Promise<void> {
  const resp = await fetch(`/api/memories/${encodeURIComponent(slotId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(await parseError(resp));
}
