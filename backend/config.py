from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


DEFAULT_CONFIG_PATH = Path.home() / ".memt-harness" / "config.json"

TemplateFamily = Literal["auto", "qwen4", "qwen3", "gemma"]


class ServerLaunchConfig(BaseModel):
    binary_path: str = Field(default_factory=lambda: os.environ.get("LLAMA_SERVER_BIN", "llama-server"))
    model_path: str = Field(default_factory=lambda: os.environ.get("MEMT_MODEL_PATH", ""))
    memt_path: str = Field(default_factory=lambda: os.environ.get("MEMT_ADAPTER_PATH", ""))
    state_file: str = Field(
        default_factory=lambda: os.environ.get(
            "MEMT_STATE_FILE", str(Path.home() / ".memt-harness" / "memt_state.gguf")
        )
    )
    ledger_file: str = Field(default_factory=lambda: os.environ.get("MEMT_LEDGER_FILE", ""))
    mmproj_path: str = Field(default_factory=lambda: os.environ.get("MEMT_MMPROJ_PATH", ""))
    ctx_size: int = Field(
        default_factory=lambda: int(os.environ.get("MEMT_CTX_SIZE", "32768")),
        ge=1024,
        le=524288,
    )
    n_gpu_layers: int = Field(
        default_factory=lambda: int(os.environ.get("MEMT_NGL", "99")),
        ge=0,
        le=999,
    )
    kv_cache_type: Literal["f16", "q8_0", "q4_0"] = Field(
        default_factory=lambda: os.environ.get("MEMT_KV_CACHE_TYPE", "f16")  # type: ignore[arg-type]
    )
    flash_attn: Literal["auto", "on", "off"] = Field(
        default_factory=lambda: os.environ.get("MEMT_FLASH_ATTN", "auto")  # type: ignore[arg-type]
    )
    host: str = Field(default_factory=lambda: os.environ.get("MEMT_SERVER_HOST", "127.0.0.1"))
    port: int = Field(default_factory=lambda: int(os.environ.get("MEMT_SERVER_PORT", "18085")), ge=1, le=65535)
    extra_args: str = Field(default_factory=lambda: os.environ.get("MEMT_EXTRA_ARGS", ""))
    cuda_visible_devices: str = Field(default_factory=lambda: os.environ.get("MEMT_CUDA_VISIBLE_DEVICES", ""))
    ld_library_path: str = Field(default_factory=lambda: os.environ.get("MEMT_LD_LIBRARY_PATH", ""))


class ServerLaunchUpdate(BaseModel):
    binary_path: str | None = None
    model_path: str | None = None
    memt_path: str | None = None
    state_file: str | None = None
    ledger_file: str | None = None
    mmproj_path: str | None = None
    ctx_size: int | None = Field(default=None, ge=1024, le=524288)
    n_gpu_layers: int | None = Field(default=None, ge=0, le=999)
    kv_cache_type: Literal["f16", "q8_0", "q4_0"] | None = None
    flash_attn: Literal["auto", "on", "off"] | None = None
    host: str | None = None
    port: int | None = Field(default=None, ge=1, le=65535)
    extra_args: str | None = None
    cuda_visible_devices: str | None = None
    ld_library_path: str | None = None


class SamplingOverride(BaseModel):
    """サンプリングパラメータの部分上書き（プロファイル単位）。

    各項目 None = 上書きしない（全体設定または llama-server 既定に従う）。
    llama-server の OpenAI 互換 API が受け付ける項目だけを持つ。
    """

    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=1000)
    repeat_penalty: float | None = Field(default=None, ge=0.5, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)


class ModelProfile(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str
    server_url: str = "http://127.0.0.1:18085"
    template_family: TemplateFamily = "auto"
    # プロファイル単位の thinking 上書き（None = 全体設定 HarnessConfig.enable_thinking に従う）。
    # thinking OFF だと SFT 由来の定型拒否に倒れるモデル（例: Uncensored 系）向けに、
    # プロファイル側で ON を強制できるようにするためのもの。
    enable_thinking: bool | None = None
    # プロファイル単位のシステムプロンプト上書き（None/空 = 既定の自動生成プロンプト）。
    # 固定の指示文ブロックだけを差し替え、ワークスペース一覧・台帳・引き継ぎの
    # 動的セクションは従来どおり後ろに付く。"{workspace_dir}" は実際のパスに置換される。
    system_prompt: str | None = None
    # プロファイル単位のサンプリング上書き（会話用／エージェント用の2系統）。
    # sampling_chat: そのターンでツールをまだ実行していないステップ用
    #   （雑談・創作など。長文生成の同一文ループ対策に温度と反復抑制を使う）。
    # sampling_agent: ツール実行後のステップ・検収・回復再生成用（安定側）。
    #   エージェント用は土台に repeat_penalty=1.1 が敷かれる（agent.py の
    #   AGENT_BASE_REPEAT_PENALTY。本文の greedy 反復ループ対策）。
    # None = その系統の上書きなし。項目ごとの None は「その項目は上書きしない」。
    # 切替判定は agent.resolve_sampling と run_turn 側で行う。
    sampling_chat: SamplingOverride | None = None
    sampling_agent: SamplingOverride | None = None
    launch: ServerLaunchConfig = Field(default_factory=ServerLaunchConfig)


def default_model_profiles() -> list[ModelProfile]:
    default_url = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:18085").rstrip("/")
    state_dir = Path.home() / ".memt-harness" / "states"
    return [
        ModelProfile(
            id="qwen4-35b-memt",
            name="Qwen4-35B-A3B MemT",
            server_url=default_url,
            template_family="qwen4",
            launch=ServerLaunchConfig(
                state_file=os.environ.get("MEMT_STATE_FILE", str(state_dir / "qwen4_35b_state.gguf")),
                ctx_size=int(os.environ.get("MEMT_CTX_SIZE", "32768")),
                port=int(os.environ.get("MEMT_SERVER_PORT", "18085")),
            ),
        ),
        ModelProfile(
            id="gemma-27b-v2-memt",
            name="27B v2 MemT (Gemma)",
            server_url="http://127.0.0.1:18086",
            template_family="gemma",
            launch=ServerLaunchConfig(
                state_file=str(state_dir / "gemma_27b_v2_state.gguf"),
                ctx_size=32768,
                port=18086,
            ),
        ),
        ModelProfile(
            id="qwen35-9b-memt",
            name="Qwen3.5-9B MemT",
            server_url="http://127.0.0.1:18087",
            template_family="qwen3",
            launch=ServerLaunchConfig(
                state_file=str(state_dir / "qwen35_9b_state.gguf"),
                ctx_size=32768,
                port=18087,
            ),
        ),
    ]


class HarnessConfig(BaseModel):
    llama_server_url: str = Field(
        default_factory=lambda: os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:18085")
    )
    active_profile_id: str = "qwen4-35b-memt"
    model_profiles: list[ModelProfile] = Field(default_factory=default_model_profiles)
    workspace_dir: str = Field(
        default_factory=lambda: os.environ.get("MEMT_WORKSPACE", str(Path.cwd()))
    )
    # チャット（セッション）ごとに専用ワークスペースを分けるか（既定 ON）。
    # ON のとき新規セッションは <データ領域>/workspaces/<session-id>/ を専用に持ち、
    # プロンプトのファイル一覧・ファイル操作・プレビューの範囲はそこへ閉じる。
    # OFF のときは従来どおり全セッションが workspace_dir を共有する。
    # 既存セッションは記録済みの workspace_dir を使い続けるため、この切替で
    # 既存セッションの参照先は変わらない。
    per_session_workspace: bool = True
    slot_id: int = Field(default=0, ge=0)
    auto_commit: bool = True
    commit_mode: Literal["template", "model_summary"] = "template"
    enable_thinking: bool = False
    # エージェント用（ツール実行後のステップ・検収・回復）の全体既定
    # temperature。0.0 の決定論生成は本文の反復ループに陥るため既定は
    # 0.3 とし、resolve_sampling でも下限 0.3 を保証する（2026-12-06
    # ユーザー指示: エージェント側も極端な値はやめ、ループしないことを
    # ツールコールの安定より優先する）。
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    # 会話用（そのターンでツールをまだ実行していないステップ）の全体既定
    # temperature。会話・創作では適度な温度が要るため 0.8 を既定にする
    # （2026-12-05 ユーザー指示: Uncensored に関わらず会話用には
    # temperature を付けた方が良い）。プロファイルの sampling_chat が
    # あればそちらが優先される（agent.resolve_sampling 参照）。
    temperature_chat: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=64, le=131072)
    max_steps: int = Field(default=300, ge=1, le=1000)
    # 検収ループの最大周回数（成果物があるターンで、報告前に依頼と成果物を照合する回数）。0 = 無制限
    verify_max_rounds: int = Field(default=2, ge=0, le=99)
    # 検収フェーズ専用のステップ予算（本体の max_steps とは別枠で数える）。0 = 無制限
    verify_max_steps: int = Field(default=200, ge=0, le=999)
    # セッション引き継ぎ: 新規セッション開始時に前セッションの要約を生成・差し込むか（既定 OFF）
    handover_enabled: bool = False
    # 話題ゲート付き想起: 関係する話題のターンだけ MemT 読み出しを効かせる（既定 ON）。切ると常時読み出し（従来どおり）
    memt_read_gate: bool = True
    parallel_tool_calls: bool = True
    planning_mode: bool = True
    proxy_auto_commit: bool = True
    restrict_workspace: bool = True
    # view_image 専用の追加読み取り許可フォルダ（読み取りのみ緩和。write_file / edit_file / read_file は対象外）
    view_image_extra_read_dirs: list[str] = Field(default_factory=lambda: ["/tmp"])
    include_ledger_in_system: bool = True
    include_workspace_tree: bool = True
    # 廃止（2026-12-05）: 会話履歴は要約件数ではなく生履歴を常に渡す方式に
    # なったため未使用。既存 config の読み込み互換のためにだけ残す。
    recent_turns_window: int = Field(default=2, ge=0, le=10)
    commit_max_chars: int = Field(default=480, ge=120, le=4000)
    server_launch: ServerLaunchConfig = Field(default_factory=ServerLaunchConfig)

    def get_active_profile(self) -> ModelProfile | None:
        for p in self.model_profiles:
            if p.id == self.active_profile_id:
                return p
        return self.model_profiles[0] if self.model_profiles else None


class ConfigUpdate(BaseModel):
    llama_server_url: str | None = None
    active_profile_id: str | None = None
    workspace_dir: str | None = None
    per_session_workspace: bool | None = None
    slot_id: int | None = Field(default=None, ge=0)
    auto_commit: bool | None = None
    commit_mode: Literal["template", "model_summary"] | None = None
    enable_thinking: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    temperature_chat: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=64, le=131072)
    max_steps: int | None = Field(default=None, ge=1, le=1000)
    verify_max_rounds: int | None = Field(default=None, ge=0, le=99)
    verify_max_steps: int | None = Field(default=None, ge=0, le=999)
    handover_enabled: bool | None = None
    memt_read_gate: bool | None = None
    parallel_tool_calls: bool | None = None
    planning_mode: bool | None = None
    proxy_auto_commit: bool | None = None
    restrict_workspace: bool | None = None
    view_image_extra_read_dirs: list[str] | None = None
    include_ledger_in_system: bool | None = None
    include_workspace_tree: bool | None = None
    recent_turns_window: int | None = Field(default=None, ge=0, le=10)
    commit_max_chars: int | None = Field(default=None, ge=120, le=4000)
    server_launch: ServerLaunchUpdate | None = None


class ProfileUpsert(BaseModel):
    id: str | None = None
    name: str
    server_url: str = "http://127.0.0.1:18085"
    template_family: TemplateFamily = "auto"
    enable_thinking: bool | None = None
    system_prompt: str | None = None
    sampling_chat: SamplingOverride | None = None
    sampling_agent: SamplingOverride | None = None
    launch: ServerLaunchConfig = Field(default_factory=ServerLaunchConfig)


class ConfigManager:
    def __init__(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        self._path = path
        self._config = self._load()

    def _load(self) -> HarnessConfig:
        base = HarnessConfig()
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                merged = base.model_dump()
                for k, v in raw.items():
                    if k == "server_launch" and isinstance(v, dict):
                        sl = merged["server_launch"]
                        for sk, sv in v.items():
                            if sk in sl and sv is not None:
                                sl[sk] = sv
                    elif k == "model_profiles" and isinstance(v, list) and len(v) > 0:
                        merged["model_profiles"] = v
                    elif k in merged and v is not None:
                        merged[k] = v
                cfg = HarnessConfig(**merged)
                if "LLAMA_SERVER_URL" in os.environ:
                    cfg.llama_server_url = os.environ["LLAMA_SERVER_URL"].rstrip("/")
                if "MEMT_WORKSPACE" in os.environ:
                    cfg.workspace_dir = os.environ["MEMT_WORKSPACE"]
                return cfg
            except Exception:
                return base
        return base

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(self._config.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def clear_profile_state_files(self, profile_ids: list[str]) -> HarnessConfig:
        """記憶スロットへ移行済みのプロファイルから state_file を外す（プロファイル純化）。

        対象プロファイルの launch.state_file と、アクティブプロファイルが対象の場合は
        トップレベルの server_launch.state_file を空にする。
        """
        if not profile_ids:
            return self._config
        targets = set(profile_ids)
        data = self._config.model_dump()
        changed = False
        for p in data.get("model_profiles", []):
            if p.get("id") in targets and p.get("launch", {}).get("state_file"):
                p["launch"]["state_file"] = ""
                changed = True
        if data.get("active_profile_id") in targets and data.get("server_launch", {}).get("state_file"):
            data["server_launch"]["state_file"] = ""
            changed = True
        if changed:
            self._config = HarnessConfig(**data)
            self.save()
        return self._config

    @property
    def config(self) -> HarnessConfig:
        return self._config

    def _sync_active_profile_fields(self, data: dict) -> None:
        profiles = data.get("model_profiles") or []
        active_id = data.get("active_profile_id")
        for p in profiles:
            if p.get("id") == active_id:
                p["server_url"] = data["llama_server_url"]
                p["launch"] = dict(data["server_launch"])
                return

    def update(self, patch: ConfigUpdate) -> HarnessConfig:
        data = self._config.model_dump()
        raw_patch = patch.model_dump(exclude_none=True)
        sl_patch = raw_patch.pop("server_launch", None)
        switching_profile = "active_profile_id" in raw_patch and raw_patch["active_profile_id"] != data.get("active_profile_id")

        if switching_profile:
            target_id = raw_patch["active_profile_id"]
            found = next((p for p in data["model_profiles"] if p["id"] == target_id), None)
            if not found:
                raise ValueError(f"モデルプロファイルが見つかりません: {target_id}")
            data["active_profile_id"] = target_id
            data["llama_server_url"] = str(found["server_url"]).rstrip("/")
            data["server_launch"] = dict(found["launch"])

        for k, v in raw_patch.items():
            if k == "active_profile_id":
                continue
            if k == "llama_server_url":
                v = v.rstrip("/")
            if k == "workspace_dir":
                p = Path(v).expanduser().resolve()
                if not p.exists() or not p.is_dir():
                    raise ValueError(f"ワークスペースディレクトリが存在しません: {p}")
                v = str(p)
            data[k] = v

        if isinstance(sl_patch, dict):
            data["server_launch"].update(sl_patch)

        if not switching_profile:
            self._sync_active_profile_fields(data)

        self._config = HarnessConfig(**data)
        self.save()
        return self._config

    def upsert_profile(self, item: ProfileUpsert, activate: bool = False) -> HarnessConfig:
        data = self._config.model_dump()
        profiles: list[dict] = list(data["model_profiles"])
        prof = ModelProfile(
            id=(item.id or "").strip() or uuid.uuid4().hex[:8],
            name=item.name.strip() or "Custom MemT",
            server_url=item.server_url.rstrip("/"),
            template_family=item.template_family,
            enable_thinking=item.enable_thinking,
            system_prompt=item.system_prompt,
            sampling_chat=item.sampling_chat,
            sampling_agent=item.sampling_agent,
            launch=item.launch,
        )
        prof_dict = prof.model_dump()
        replaced = False
        for i, existing in enumerate(profiles):
            if existing["id"] == prof.id:
                profiles[i] = prof_dict
                replaced = True
                break
        if not replaced:
            profiles.append(prof_dict)
        data["model_profiles"] = profiles

        if activate or data["active_profile_id"] == prof.id:
            data["active_profile_id"] = prof.id
            data["llama_server_url"] = prof.server_url
            data["server_launch"] = prof.launch.model_dump()

        self._config = HarnessConfig(**data)
        self.save()
        return self._config

    def delete_profile(self, profile_id: str) -> HarnessConfig:
        data = self._config.model_dump()
        profiles = [p for p in data["model_profiles"] if p["id"] != profile_id]
        if not profiles:
            raise ValueError("最低 1 つのモデルプロファイルが必要です")
        data["model_profiles"] = profiles
        if data["active_profile_id"] == profile_id:
            first = profiles[0]
            data["active_profile_id"] = first["id"]
            data["llama_server_url"] = str(first["server_url"]).rstrip("/")
            data["server_launch"] = dict(first["launch"])
        self._config = HarnessConfig(**data)
        self.save()
        return self._config
