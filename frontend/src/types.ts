export interface ServerLaunchConfig {
  binary_path: string;
  model_path: string;
  memt_path: string;
  state_file: string;
  ledger_file: string;
  mmproj_path: string;
  ctx_size: number;
  n_gpu_layers: number;
  kv_cache_type: "f16" | "q8_0" | "q4_0";
  flash_attn: "auto" | "on" | "off";
  host: string;
  port: number;
  extra_args: string;
  cuda_visible_devices: string;
  ld_library_path: string;
}

export interface ManagedServerInfo {
  managed_running: boolean;
  pid: number | null;
  exit_code: number | null;
  command: string;
  last_command: string;
  launched_profile_id: string | null;
  launched_command: string;
  logs: string[];
}

export type TemplateFamily = "auto" | "qwen4" | "qwen3" | "gemma";

export interface SamplingOverride {
  temperature?: number | null;
  top_p?: number | null;
  top_k?: number | null;
  repeat_penalty?: number | null;
  presence_penalty?: number | null;
  frequency_penalty?: number | null;
}

export interface ModelProfile {
  id: string;
  name: string;
  server_url: string;
  template_family: TemplateFamily;
  // thinking のプロファイル単位の上書き (null/未設定 = 全体設定に従う)
  enable_thinking?: boolean | null;
  // システムプロンプトのプロファイル単位の上書き (null/空 = 既定の自動生成)
  system_prompt?: string | null;
  // サンプリングのプロファイル単位の上書き (null = 全体設定/サーバー既定に従う)
  // sampling_chat: 会話・創作用 / sampling_agent: ツール作業用（安定側）
  sampling_chat?: SamplingOverride | null;
  sampling_agent?: SamplingOverride | null;
  launch: ServerLaunchConfig;
}

export interface ProxyStats {
  total_requests: number;
  auto_commits: number;
  skipped_tool_turns: number;
  last_commit_ms: number | null;
  last_model: string;
  last_user_summary: string;
  last_assistant_summary: string;
  last_error: string | null;
  last_commit_at: number | null;
}

export interface PlanStep {
  title: string;
  status: "pending" | "in_progress" | "done" | "failed";
}

export interface ChatSessionSummary {
  id: string;
  title: string;
  workspace_dir: string;
  profile_id: string;
  created_at: number;
  updated_at: number;
  message_count: number;
  has_summary?: boolean;
  has_handover?: boolean;
  memory_slot_id?: string;
}

export interface SessionSearchMatch {
  role: string; // "user" | "assistant" | "title"
  excerpt: string;
  turn_index?: number;
}

export interface SessionSearchResult {
  session_id: string;
  title: string;
  created_at: number;
  updated_at: number;
  message_count: number;
  matches: SessionSearchMatch[];
}

export interface MemorySlot {
  id: string;
  name: string;
  folder: string;
  profile_id: string;
  created_at: number;
  last_used_at: number;
  size_bytes: number;
  note: string;
  trashed: boolean;
  trashed_at: number | null;
  migrated_from: string;
  state_path: string;
  ledger_path: string;
  is_active: boolean;
  compatible: boolean;
  profile_name: string;
  memt_available?: boolean;
}

export interface MemoriesResponse {
  memories: MemorySlot[];
  active_by_profile: Record<string, string>;
  active_slot_id: string | null;
  active_profile_id: string;
}

export interface ChatSessionRecord extends ChatSessionSummary {
  turns: ChatTurn[];
  plan_steps: PlanStep[];
}

export interface HarnessConfig {
  llama_server_url: string;
  active_profile_id: string;
  model_profiles: ModelProfile[];
  workspace_dir: string;
  per_session_workspace: boolean;
  slot_id: number;
  auto_commit: boolean;
  commit_mode: "template" | "model_summary";
  enable_thinking: boolean;
  temperature: number;
  temperature_chat: number;
  max_tokens: number;
  max_steps: number;
  verify_max_rounds: number;
  verify_max_steps: number;
  handover_enabled: boolean;
  memt_read_gate: boolean;
  parallel_tool_calls: boolean;
  planning_mode: boolean;
  proxy_auto_commit: boolean;
  restrict_workspace: boolean;
  view_image_extra_read_dirs: string[];
  include_ledger_in_system: boolean;
  include_workspace_tree: boolean;
  recent_turns_window: number;
  commit_max_chars: number;
  server_launch: ServerLaunchConfig;
}

export interface LedgerItem {
  id: number;
  text: string;
  status: "pending" | "done";
}

export interface LedgerData {
  enabled: boolean;
  ledger_file?: string;
  pending_count: number;
  done_count: number;
  items: LedgerItem[];
}

export interface ServerStatus {
  connected: boolean;
  server_url: string;
  model_name: string;
  total_slots: number;
  n_ctx: number | null;
  supports_tools: boolean;
  template_family?: string;
  is_qwen4_template: boolean;
  vision_enabled: boolean;
  memt_enabled: boolean;
  persist_configured: boolean;
  persist_enabled: boolean;
  state_file: string;
  ledger: LedgerData;
  error: string | null;
}

export interface StatusResponse {
  config: HarnessConfig;
  server: ServerStatus;
  managed_server?: ManagedServerInfo;
  active_memory?: MemorySlot | null;
  proxy_stats?: ProxyStats;
  preview_files?: string[];
  recent_turns_count?: number;
  busy: boolean;
}

export interface ToolExecutionUI {
  call_id: string;
  step: number;
  name: string;
  arguments: Record<string, unknown>;
  status: "running" | "done";
  ok?: boolean;
  summary?: string;
  duration_ms?: number;
  path?: string | null;
  command?: string | null;
  diff?: string | null;
  added_lines?: number;
  removed_lines?: number;
  exit_code?: number | null;
  output?: string;
  truncated?: boolean;
  parallel?: boolean;
}

export interface CommitInfo {
  status: "pending" | "committing" | "committed" | "skipped" | "aborted" | "error";
  commit_ms?: number;
  mode_used?: string;
  template_family?: string;
  user_summary?: string;
  assistant_summary?: string;
  reason?: string;
  error?: string;
}

export interface AssistantSegment {
  step: number;
  text: string;
  reasoning?: string;
  tools: ToolExecutionUI[];
}

export interface TurnStats {
  tok_per_sec: number | null;
  predicted_tokens: number;
  prompt_tokens: number;
  prompt_tok_per_sec: number | null;
}

export interface MemtGateInfo {
  read: boolean;
  reason: string;
  flipped?: boolean;
}

export interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  images?: string[];
  segments?: AssistantSegment[];
  commit?: CommitInfo;
  duration_ms?: number;
  stats?: TurnStats;
  memt_gate?: MemtGateInfo;
  error?: string;
  createdAt: number;
}

export interface LiveProgress {
  active: boolean;
  phase: "idle" | "thinking" | "tool" | "responding" | "committing" | "done" | "aborted" | "error";
  step: number;
  tool?: string;
  detail: string;
}
