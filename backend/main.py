from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import AgentRunner
from .config import DEFAULT_CONFIG_PATH, ConfigManager, ConfigUpdate, ProfileUpsert, ServerLaunchConfig
from .handover import prepare_handover
from .llama_client import LlamaServerClient
from .memories import MemoryRegistry, MemorySlot
from .read_gate import append_index, backfill_index, decide_gate, load_index
from .openai_proxy import OpenAIMemTProxy
from .server_manager import ManagedServerManager
from .sessions import SessionStore


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"


class ChatRequest(BaseModel):
    message: str = ""
    images: list[str] = Field(default_factory=list)
    session_id: str | None = None


class SessionCreateRequest(BaseModel):
    title: str = "新しいチャット"
    # False のときは前セッションの引き継ぎ要約を生成・適用しない
    include_handover: bool = True


class SessionSaveRequest(BaseModel):
    title: str | None = None
    turns: list[dict[str, Any]] = Field(default_factory=list)
    plan_steps: list[dict[str, Any]] = Field(default_factory=list)


class SessionRenameRequest(BaseModel):
    title: str


class PersistRequest(BaseModel):
    enabled: bool


class LedgerActionRequest(BaseModel):
    action: str
    text: str | None = None
    id: int | None = None
    items: list[Any] | None = None


class ProfileSelectRequest(BaseModel):
    restart_server: bool = False


class MemoryCreateRequest(BaseModel):
    name: str
    profile_id: str | None = None
    note: str = ""
    source_slot_id: str | None = None


class MemoryUpdateRequest(BaseModel):
    name: str | None = None
    note: str | None = None


class MemoryActivateRequest(BaseModel):
    restart_server: bool = True


def _turn_body_text(turn: Any) -> str:
    """ターンの本文。`text` が空なら `segments` の本文を連結して補う。

    フロント側の保存タイミングによっては、完了ターンの `text`（turn_complete
    で入る最終応答）が空のまま保存され、本文が `segments` 側にだけ残る
    ことがある。その場合でも履歴から落とさないためのフォールバック。
    """
    text = str(turn.get("text") or "").strip()
    if text:
        return text
    segs = turn.get("segments")
    if isinstance(segs, list):
        joined = "".join(
            str(seg.get("text") or "") for seg in segs if isinstance(seg, dict)
        ).strip()
        if joined:
            return joined
    return ""


def build_conversation_history(rec: Any) -> list[dict[str, str]]:
    """セッション記録の turns から、生の会話履歴（完了ターンのペア）を作る。

    同一セッション内の文脈保持はこの生履歴が担う（ターン要約で代用しない）。
    応答が無いユーザー発言（中断されたターン等）と、本文が空の応答は
    履歴に含めない。画像のみの発言は添付した旨だけを残す（画像データ
    自体は再送しない）。
    """
    pairs: list[dict[str, str]] = []
    pending_user: str | None = None
    for turn in getattr(rec, "turns", None) or []:
        role = str(turn.get("role") or "")
        text = _turn_body_text(turn)
        if role == "user":
            if not text and turn.get("images"):
                text = "（画像を添付しました）"
            pending_user = text or None
        elif role == "assistant":
            if pending_user and text:
                pairs.append({"user": pending_user, "assistant": text})
            pending_user = None
    return pairs


def create_app(
    config_manager: ConfigManager | None = None,
    session_store: SessionStore | None = None,
) -> FastAPI:
    cfg_mgr = config_manager or ConfigManager()
    sessions = session_store or SessionStore()
    server_mgr = ManagedServerManager()
    oai_proxy = OpenAIMemTProxy()

    # --- Memory slots (記憶スロット) ---
    harness_home = Path(os.environ.get("MEMT_HARNESS_HOME") or DEFAULT_CONFIG_PATH.parent)
    memory_registry = MemoryRegistry(harness_home)
    # 初回のみ: 既存プロファイルの state_file をスロットへ移行（コピー）し、
    # 移行済みプロファイルからは state_file を外す（プロファイル純化）。
    try:
        migrated_profiles = memory_registry.migrate_from_profiles(cfg_mgr.config.model_profiles)
        if migrated_profiles:
            cfg_mgr.clear_profile_state_files(migrated_profiles)
    except Exception:
        pass

    def effective_launch_config_for(profile_id: str) -> ServerLaunchConfig:
        """指定プロファイルの起動設定（そのプロファイルのアクティブスロットで上書き）。"""
        prof = next(
            (p for p in cfg_mgr.config.model_profiles if p.id == profile_id), None
        )
        if prof is None:
            return cfg_mgr.config.server_launch
        slot = memory_registry.active_for_profile(profile_id)
        if slot is not None:
            return prof.launch.model_copy(
                update={"state_file": str(memory_registry.state_path(slot))}
            )
        return prof.launch

    def effective_launch_config() -> ServerLaunchConfig:
        """アクティブな記憶スロットの状態ファイルで上書きした起動設定を返す。"""
        sl = cfg_mgr.config.server_launch
        slot = memory_registry.active_for_profile(cfg_mgr.config.active_profile_id)
        if slot is not None:
            return sl.model_copy(update={"state_file": str(memory_registry.state_path(slot))})
        return sl

    def memory_payload(slot: MemorySlot) -> dict[str, Any]:
        data = slot.model_dump()
        profile = next(
            (p for p in cfg_mgr.config.model_profiles if p.id == slot.profile_id), None
        )
        data.update(
            {
                "state_path": str(memory_registry.state_path(slot)),
                "ledger_path": str(memory_registry.ledger_path(slot)),
                "is_active": memory_registry.active_map().get(slot.profile_id) == slot.id,
                "compatible": slot.profile_id == cfg_mgr.config.active_profile_id,
                "profile_name": profile.name if profile else slot.profile_id,
                # 記憶スロットは MemT 専用機能。対象プロファイルにサイドカーが
                # 無ければ UI 側で切替をグレーアウトするために使う。
                "memt_available": bool(profile and profile.launch.memt_path.strip()),
            }
        )
        return data

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await server_mgr.stop()

    app = FastAPI(title="MemT Harness v1", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    turn_lock = asyncio.Lock()
    active_cancel_event: dict[str, asyncio.Event | None] = {"event": None}
    recent_turns: list[dict[str, str]] = []
    # 話題ゲートの継続状態（同一セッション・同一スロットでの直前ターンの判定結果）
    gate_state: dict[str, Any] = {"on": None, "slot_id": None, "session_id": None}
    gate_index_ready: set[str] = set()

    # --- ハーネス全体の停止（UI の停止ボタン用） ---
    shutdown_state: dict[str, bool] = {"requested": False}

    def schedule_process_exit() -> None:
        """応答を返し終えた頃に自プロセスを正常終了（exit 0）させる。

        まず SIGTERM で uvicorn のグレースフルシャットダウンを促し、
        一定時間たっても終了しない場合の保険として os._exit(0) を使う。
        テストでは app.state.schedule_exit を差し替えて無効化できる。
        """

        async def _exit_sequence() -> None:
            await asyncio.sleep(0.7)
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except Exception:
                pass
            await asyncio.sleep(5.0)
            os._exit(0)

        asyncio.ensure_future(_exit_sequence())

    app.state.schedule_exit = schedule_process_exit  # type: ignore[attr-defined]

    def get_client() -> LlamaServerClient:
        return LlamaServerClient(cfg_mgr.config.llama_server_url)

    MEMT_DISABLED_MESSAGE = (
        "MemT が無効なため使えません（接続中のサーバーで MemT が有効になっていません）"
    )

    async def memt_unavailable() -> bool:
        """接続中サーバーで MemT だけが無効な状態かどうか。

        サーバー未接続のときは False を返し、従来どおり下流の接続エラーにする。
        接続できていて MemT が無効な場合のみ True（台帳・永続化を意図的な
        無効応答に切り替えるため）。
        """
        st = await get_client().get_status()
        return st.connected and not st.memt_enabled

    def resolve_session_workspace(session_id: str | None) -> str:
        """セッションに紐づくワークスペースを返す。

        セッションレコードに記録された workspace_dir が正本。記録が無い／
        空のセッション（分離導入前など）は共有ワークスペースへフォールバック
        する（既存セッションの参照先は変えない）。
        """
        if session_id:
            rec = sessions.get(session_id)
            if rec is not None and (rec.workspace_dir or "").strip():
                return rec.workspace_dir
        return cfg_mgr.config.workspace_dir

    def initial_workspace_for_new_session(session_id: str) -> str:
        """新規セッションへ割り当てるワークスペース。

        per_session_workspace が ON なら専用フォルダを作成して返す。
        作成に失敗した場合は共有ワークスペースへフォールバックする。
        """
        if cfg_mgr.config.per_session_workspace:
            try:
                return sessions.allocate_workspace(session_id)
            except Exception:
                return cfg_mgr.config.workspace_dir
        return cfg_mgr.config.workspace_dir

    def list_preview_html_files(root_dir: str | None = None) -> list[str]:
        root = Path(root_dir or cfg_mgr.config.workspace_dir).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            return []
        ignored = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
        found: list[str] = []

        def _walk(cur: Path, depth: int) -> None:
            if len(found) >= 50 or depth > 3:
                return
            try:
                children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                return
            for child in children:
                if len(found) >= 50:
                    return
                if child.is_dir():
                    if child.name.startswith(".") or child.name in ignored:
                        continue
                    _walk(child, depth + 1)
                elif child.suffix.lower() in (".html", ".htm"):
                    found.append(str(child.relative_to(root)))

        _walk(root, 1)
        # Prioritize root index.html first
        found.sort(key=lambda p: (p != "index.html", not p.endswith("/index.html"), p.count("/"), p))
        return found

    @app.get("/api/status")
    async def api_status(session_id: str | None = None) -> dict[str, Any]:
        client = get_client()
        server_status = await client.get_status()
        active_slot = memory_registry.active_for_profile(cfg_mgr.config.active_profile_id)
        return {
            "config": cfg_mgr.config.model_dump(),
            "server": server_status.to_dict(),
            "managed_server": server_mgr.get_info(effective_launch_config()),
            "active_memory": memory_payload(active_slot) if active_slot is not None else None,
            "proxy_stats": oai_proxy.stats.to_dict(),
            "preview_files": list_preview_html_files(resolve_session_workspace(session_id)),
            "recent_turns_count": len(recent_turns),
            "busy": turn_lock.locked(),
        }

    # --- Model Profiles ---
    @app.get("/api/profiles")
    async def api_list_profiles() -> dict[str, Any]:
        return {
            "active_profile_id": cfg_mgr.config.active_profile_id,
            "profiles": [p.model_dump() for p in cfg_mgr.config.model_profiles],
        }

    @app.post("/api/profiles")
    async def api_upsert_profile(item: ProfileUpsert, activate: bool = False) -> dict[str, Any]:
        updated = cfg_mgr.upsert_profile(item, activate=activate)
        return updated.model_dump()

    @app.delete("/api/profiles/{profile_id}")
    async def api_delete_profile(profile_id: str) -> dict[str, Any]:
        try:
            updated = cfg_mgr.delete_profile(profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return updated.model_dump()

    @app.post("/api/profiles/{profile_id}/select")
    async def api_select_profile(profile_id: str, body: ProfileSelectRequest | None = None) -> dict[str, Any]:
        if turn_lock.locked():
            raise HTTPException(status_code=409, detail="実行中のターンが完了してからモデルを切り替えてください")
        target = next(
            (p for p in cfg_mgr.config.model_profiles if p.id == profile_id), None
        )
        if target is None:
            raise HTTPException(status_code=404, detail=f"モデルプロファイルが見つかりません: {profile_id}")
        profile_changed = profile_id != cfg_mgr.config.active_profile_id
        target_cfg = effective_launch_config_for(profile_id)
        was_running = server_mgr.is_running()
        # 稼働中サーバーが旧プロファイルのまま残る事故を防ぐ: プロファイルが
        # 変わる／実起動コマンドと食い違う場合は、restart_server フラグの有無に
        # 関わらず必ず新プロファイルの構成で再起動する。再起動が必要な場合は
        # 先に起動設定を検証し、失敗したら config もサーバーも切り替えない
        # （表示と実ロードが食い違った状態を作らない）。
        restart_needed = was_running and (
            profile_changed or server_mgr.needs_restart_for(target_cfg)
        )
        if restart_needed:
            try:
                ManagedServerManager.validate_config(target_cfg)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        updated = cfg_mgr.update(ConfigUpdate(active_profile_id=profile_id))
        recent_turns.clear()
        managed_info = server_mgr.get_info(effective_launch_config())
        restarted = False
        if restart_needed or (not was_running and body and body.restart_server):
            try:
                managed_info = await server_mgr.start(
                    effective_launch_config(), profile_id=profile_id
                )
                restarted = True
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            sl = updated.server_launch
            connect_host = "127.0.0.1" if sl.host in ("0.0.0.0", "::") else sl.host
            updated = cfg_mgr.update(ConfigUpdate(llama_server_url=f"http://{connect_host}:{sl.port}"))
        return {
            "config": updated.model_dump(),
            "managed_server": managed_info,
            "server_restarted": restarted,
        }

    # --- OpenAI-compatible Auto-Commit Proxy (for OpenCode / Cline / external agents) ---
    @app.get("/api/proxy/stats")
    async def api_proxy_stats() -> dict[str, Any]:
        return oai_proxy.stats.to_dict()

    @app.get("/v1/models")
    async def oai_list_models() -> dict[str, Any]:
        return oai_proxy.list_models_response(cfg_mgr.config)

    @app.post("/v1/chat/completions")
    async def oai_chat_completions(raw_request: Request):
        try:
            body = await raw_request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        hdr_commit = raw_request.headers.get("x-memt-commit", "").strip().lower()
        allow_commit = hdr_commit not in ("false", "0", "off", "no")
        hdr_slot = raw_request.headers.get("x-memt-slot", "").strip()
        slot_override = int(hdr_slot) if hdr_slot.isdigit() else None

        is_stream = bool(body.get("stream", False))
        if is_stream:
            return StreamingResponse(
                oai_proxy.proxy_streaming(
                    cfg=cfg_mgr.config,
                    body=body,
                    allow_commit=allow_commit,
                    slot_override=slot_override,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        status_code, data = await oai_proxy.proxy_non_streaming(
            cfg=cfg_mgr.config,
            body=body,
            allow_commit=allow_commit,
            slot_override=slot_override,
        )
        return JSONResponse(status_code=status_code, content=data)

    @app.post("/api/session/clear")
    async def api_session_clear() -> dict[str, Any]:
        recent_turns.clear()
        return {"cleared": True, "recent_turns_count": 0}

    # --- Chat Sessions (New Chat & Past Chat History) ---
    @app.get("/api/sessions")
    async def api_list_sessions() -> dict[str, Any]:
        return {"sessions": [s.model_dump() for s in sessions.list_summaries()]}

    # NOTE: "/api/sessions/{session_id}" より前に登録すること（"search" が
    # セッション ID として解釈されないように）。
    @app.get("/api/sessions/search")
    async def api_search_sessions(q: str = "", limit: int = 30) -> dict[str, Any]:
        bounded = max(1, min(100, limit))
        return {"query": q, "results": sessions.search(q, limit=bounded)}

    @app.post("/api/sessions")
    async def api_create_session(body: SessionCreateRequest | None = None) -> dict[str, Any]:
        recent_turns.clear()
        rec = sessions.create(
            title=body.title if body else "新しいチャット",
            workspace_dir="",
            profile_id=cfg_mgr.config.active_profile_id,
        )
        # ワークスペース割当: 分離 ON なら専用フォルダを作って記録する
        assigned_ws = initial_workspace_for_new_session(rec.id)
        stamped_ws = sessions.set_workspace_dir(rec.id, assigned_ws)
        if stamped_ws is not None:
            rec = stamped_ws
        # 前セッションの引き継ぎ: 要約が無ければ生成し、新セッションへ差し込む。
        # 要約生成の失敗でセッション作成自体を失敗させない。
        # 設定 handover_enabled が OFF のときは、リクエスト側の指定より優先して引き継がない。
        if cfg_mgr.config.handover_enabled and (body is None or body.include_handover):
            try:
                await prepare_handover(
                    sessions,
                    get_client(),
                    new_session_id=rec.id,
                    include_handover=True,
                    slot_id=cfg_mgr.config.slot_id,
                )
                refreshed = sessions.get(rec.id)
                if refreshed is not None:
                    rec = refreshed
            except Exception:
                pass
        # 使用する記憶スロットを記録する（記憶⇔チャットの双方向表示の土台）
        active_slot = memory_registry.active_for_profile(cfg_mgr.config.active_profile_id)
        if active_slot is not None:
            stamped = sessions.set_memory_slot(rec.id, active_slot.id)
            if stamped is not None:
                rec = stamped
        return rec.model_dump()

    @app.get("/api/sessions/{session_id}")
    async def api_get_session(session_id: str) -> dict[str, Any]:
        rec = sessions.get(session_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="チャット履歴が見つかりません")
        # Restore compact recent-turn window for continuing this thread
        recent_turns.clear()
        recent_turns.extend(rec.recent_turns[-20:])
        data = rec.model_dump()
        slot = memory_registry.get(rec.memory_slot_id) if rec.memory_slot_id else None
        data["memory_slot"] = memory_payload(slot) if slot is not None else None
        return data

    @app.put("/api/sessions/{session_id}")
    async def api_save_session(session_id: str, body: SessionSaveRequest) -> dict[str, Any]:
        # ワークスペースはセッション作成時の割当を維持する（保存のたびに
        # 共有ワークスペースへ巻き戻さない）。レコードが無い新規 ID のときだけ
        # 作成時と同じ規則で割り当てる。
        existing = sessions.get(session_id)
        if existing is not None and (existing.workspace_dir or "").strip():
            save_workspace_dir = existing.workspace_dir
        else:
            save_workspace_dir = initial_workspace_for_new_session(session_id)
        try:
            rec = sessions.save_full(
                session_id,
                turns=body.turns,
                plan_steps=body.plan_steps,
                recent_turns=list(recent_turns),
                title=body.title,
                workspace_dir=save_workspace_dir,
                profile_id=cfg_mgr.config.active_profile_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return rec.model_dump()

    @app.patch("/api/sessions/{session_id}")
    async def api_rename_session(session_id: str, body: SessionRenameRequest) -> dict[str, Any]:
        try:
            rec = sessions.rename(session_id, body.title)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if rec is None:
            raise HTTPException(status_code=404, detail="チャット履歴が見つかりません")
        return rec.model_dump()

    @app.delete("/api/sessions/{session_id}")
    async def api_delete_session(session_id: str) -> dict[str, Any]:
        deleted = sessions.delete(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="チャット履歴が見つかりません")
        return {"deleted": True, "id": session_id}

    @app.get("/api/preview/files")
    async def api_preview_files(session_id: str | None = None) -> dict[str, Any]:
        return {"files": list_preview_html_files(resolve_session_workspace(session_id))}

    @app.get("/preview/{file_path:path}")
    async def serve_workspace_preview(file_path: str, session_id: str | None = None):
        root = Path(resolve_session_workspace(session_id)).expanduser().resolve()
        rel = file_path or "index.html"
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="ワークスペース外のファイルはプレビューできません") from exc
        if target.is_dir():
            target = target / "index.html"
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail=f"プレビュー対象が見つかりません: {rel}")
        return FileResponse(
            str(target),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/server/managed")
    async def api_server_managed() -> dict[str, Any]:
        return server_mgr.get_info(effective_launch_config())

    @app.post("/api/server/start")
    async def api_server_start() -> dict[str, Any]:
        if turn_lock.locked():
            raise HTTPException(status_code=409, detail="実行中のターンが完了してからサーバーを起動してください")
        sl = cfg_mgr.config.server_launch
        try:
            info = await server_mgr.start(effective_launch_config(), profile_id=cfg_mgr.config.active_profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # Sync harness URL to the managed server's host & port
        connect_host = "127.0.0.1" if sl.host in ("0.0.0.0", "::") else sl.host
        cfg_mgr.update(ConfigUpdate(llama_server_url=f"http://{connect_host}:{sl.port}"))
        return info

    @app.post("/api/server/stop")
    async def api_server_stop() -> dict[str, Any]:
        stopped = await server_mgr.stop()
        return {
            "stopped": stopped,
            **server_mgr.get_info(effective_launch_config()),
        }

    @app.post("/api/shutdown")
    async def api_shutdown() -> dict[str, Any]:
        """ハーネス全体を停止する（UI 左上の停止ボタン用）。

        管理下 llama-server を通常停止（状態保存）してから、自プロセスを
        正常終了させる。二重リクエストは2回目以降を既受理として返す。
        """
        if turn_lock.locked():
            raise HTTPException(status_code=409, detail="実行中のターンが完了してから停止してください")
        if shutdown_state["requested"]:
            return {"shutting_down": True, "server_stopped": False, "already_requested": True}
        shutdown_state["requested"] = True
        stopped = await server_mgr.stop()
        scheduler = getattr(app.state, "schedule_exit", None) or schedule_process_exit
        scheduler()
        return {"shutting_down": True, "server_stopped": stopped, "already_requested": False}

    # --- Memory Slots (記憶スロット) ---
    @app.get("/api/memories")
    async def api_list_memories() -> dict[str, Any]:
        memory_registry.refresh_sizes()
        slots = memory_registry.list_slots()
        active = memory_registry.active_for_profile(cfg_mgr.config.active_profile_id)
        return {
            "memories": [memory_payload(s) for s in slots],
            "active_by_profile": memory_registry.active_map(),
            "active_slot_id": active.id if active is not None else None,
            "active_profile_id": cfg_mgr.config.active_profile_id,
        }

    @app.post("/api/memories")
    async def api_create_memory(body: MemoryCreateRequest) -> dict[str, Any]:
        profile_id = body.profile_id or cfg_mgr.config.active_profile_id
        if not any(p.id == profile_id for p in cfg_mgr.config.model_profiles):
            raise HTTPException(status_code=404, detail=f"モデルプロファイルが見つかりません: {profile_id}")
        source = None
        if body.source_slot_id:
            source = memory_registry.get(body.source_slot_id)
            if source is None:
                raise HTTPException(status_code=404, detail="複製元の記憶スロットが見つかりません")
            if source.trashed:
                raise HTTPException(status_code=400, detail="ゴミ箱にある記憶は複製できません")
        try:
            slot = memory_registry.create(
                name=body.name,
                profile_id=profile_id,
                note=body.note,
                source=source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return memory_payload(slot)

    @app.patch("/api/memories/{slot_id}")
    async def api_update_memory(slot_id: str, body: MemoryUpdateRequest) -> dict[str, Any]:
        slot = memory_registry.get(slot_id)
        if slot is None:
            raise HTTPException(status_code=404, detail="記憶スロットが見つかりません")
        if body.name is not None and body.name.strip() and body.name.strip() != slot.name:
            # アクティブな記憶のリネームはフォルダ移動を伴うため、稼働中サーバーを挟んで付け替える
            is_active_here = (
                slot.profile_id == cfg_mgr.config.active_profile_id
                and memory_registry.active_map().get(slot.profile_id) == slot.id
            )
            was_running = is_active_here and server_mgr.is_running()
            if was_running:
                await server_mgr.stop()
            try:
                slot = memory_registry.rename(slot_id, body.name)
            except ValueError as exc:
                if was_running:
                    await server_mgr.start(effective_launch_config(), profile_id=cfg_mgr.config.active_profile_id)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if was_running:
                await server_mgr.start(effective_launch_config(), profile_id=cfg_mgr.config.active_profile_id)
        if body.note is not None:
            slot = memory_registry.update_note(slot_id, body.note)
        return memory_payload(slot)

    @app.post("/api/memories/{slot_id}/activate")
    async def api_activate_memory(slot_id: str, body: MemoryActivateRequest | None = None) -> dict[str, Any]:
        if turn_lock.locked():
            raise HTTPException(status_code=409, detail="実行中のターンが完了してから記憶を切り替えてください")
        slot = memory_registry.get(slot_id)
        if slot is None:
            raise HTTPException(status_code=404, detail="記憶スロットが見つかりません")
        if slot.trashed:
            raise HTTPException(status_code=400, detail="ゴミ箱にある記憶はアクティブにできません")
        # 記憶スロットは MemT 専用機能。対象プロファイルに MemT サイドカーが
        # 無い場合は、状態ファイル引数で素のサーバーを落とさないよう、
        # プロファイル切替やサーバー再起動の前に有効化自体をブロックする。
        target_profile = next(
            (p for p in cfg_mgr.config.model_profiles if p.id == slot.profile_id), None
        )
        if target_profile is None:
            raise HTTPException(
                status_code=404,
                detail=f"モデルプロファイルが見つかりません: {slot.profile_id}",
            )
        if not target_profile.launch.memt_path.strip():
            raise HTTPException(
                status_code=400,
                detail="このプロファイルには MemT サイドカーが設定されていないため、記憶スロットは使えません",
            )
        restart_server = body.restart_server if body else True

        # 対象モデルが違う場合はプロファイルも一緒に切り替える
        if slot.profile_id != cfg_mgr.config.active_profile_id:
            try:
                cfg_mgr.update(ConfigUpdate(active_profile_id=slot.profile_id))
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            memory_registry.set_active(slot.profile_id, slot.id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        recent_turns.clear()

        managed_info = server_mgr.get_info(effective_launch_config())
        connected = False
        if restart_server:
            try:
                managed_info = await server_mgr.start(effective_launch_config(), profile_id=cfg_mgr.config.active_profile_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            sl = cfg_mgr.config.server_launch
            connect_host = "127.0.0.1" if sl.host in ("0.0.0.0", "::") else sl.host
            cfg_mgr.update(ConfigUpdate(llama_server_url=f"http://{connect_host}:{sl.port}"))
            client = get_client()
            for _ in range(40):
                st = await client.get_status()
                if st.connected:
                    connected = True
                    break
                await asyncio.sleep(1.5)
        return {
            "memory": memory_payload(memory_registry.get(slot.id) or slot),
            "managed_server": managed_info,
            "server_connected": connected,
            "new_session_recommended": True,
        }

    @app.post("/api/memories/{slot_id}/trash")
    async def api_trash_memory(slot_id: str) -> dict[str, Any]:
        try:
            slot = memory_registry.trash(slot_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return memory_payload(slot)

    @app.post("/api/memories/{slot_id}/restore")
    async def api_restore_memory(slot_id: str) -> dict[str, Any]:
        try:
            slot = memory_registry.restore(slot_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return memory_payload(slot)

    @app.delete("/api/memories/{slot_id}")
    async def api_delete_memory(slot_id: str) -> dict[str, Any]:
        try:
            deleted = memory_registry.delete_permanently(slot_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="記憶スロットが見つかりません")
        return {"deleted": True, "id": slot_id}

    @app.get("/api/memories/{slot_id}/sessions")
    async def api_memory_sessions(slot_id: str) -> dict[str, Any]:
        slot = memory_registry.get(slot_id)
        if slot is None:
            raise HTTPException(status_code=404, detail="記憶スロットが見つかりません")
        used = [s for s in sessions.list_summaries(limit=500) if s.memory_slot_id == slot_id]
        return {
            "memory": memory_payload(slot),
            "sessions": [s.model_dump() for s in used],
        }

    @app.get("/api/config")
    async def api_get_config() -> dict[str, Any]:
        return cfg_mgr.config.model_dump()

    @app.patch("/api/config")
    async def api_patch_config(patch: ConfigUpdate) -> dict[str, Any]:
        try:
            updated = cfg_mgr.update(patch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if patch.workspace_dir is not None:
            recent_turns.clear()
        return updated.model_dump()

    @app.post("/api/chat/abort")
    async def api_chat_abort() -> dict[str, Any]:
        ev = active_cancel_event.get("event")
        if ev is not None:
            ev.set()
            return {"aborted": True}
        return {"aborted": False}

    @app.post("/api/chat/stream")
    async def api_chat_stream(req: ChatRequest, raw_request: Request) -> StreamingResponse:
        if not req.message.strip() and not req.images:
            raise HTTPException(status_code=400, detail="メッセージまたは画像を入力してください")

        async def event_stream():
            async with turn_lock:
                cancel_event = asyncio.Event()
                active_cancel_event["event"] = cancel_event
                # このセッションのワークスペースでターンを実行する（プロンプトの
                # ファイル一覧・ファイル操作・検収スナップショットはすべて
                # config.workspace_dir 経由なので、コピーへ差し替えるだけで閉じる）
                turn_workspace = resolve_session_workspace(req.session_id)
                if turn_workspace != cfg_mgr.config.workspace_dir:
                    runner_config = cfg_mgr.config.model_copy(
                        update={"workspace_dir": turn_workspace}
                    )
                else:
                    runner_config = cfg_mgr.config
                runner = AgentRunner(get_client(), runner_config)

                async def watch_disconnect() -> None:
                    while not cancel_event.is_set():
                        if await raw_request.is_disconnected():
                            cancel_event.set()
                            return
                        await asyncio.sleep(0.3)

                watcher = asyncio.create_task(watch_disconnect())
                # 話題ゲート付き想起: このターンで MemT 読み出しを効かせるか判定する
                gate_slot = memory_registry.active_for_profile(cfg_mgr.config.active_profile_id)
                gate_slot_dir: Path | None = None
                memt_read_arg: bool | None = None
                gate_reason = "disabled"
                gate_flipped = False
                if cfg_mgr.config.memt_read_gate and gate_slot is not None:
                    gate_slot_dir = memory_registry.slot_dir(gate_slot)
                    if gate_slot.id not in gate_index_ready:
                        try:
                            recs = []
                            for s in sessions.list_summaries(limit=500):
                                if s.memory_slot_id == gate_slot.id:
                                    rec = sessions.get(s.id)
                                    if rec is not None:
                                        recs.append(rec)
                            backfill_index(gate_slot_dir, recs)
                        except Exception:
                            pass
                        gate_index_ready.add(gate_slot.id)
                    prev_on = (
                        gate_state["on"]
                        if gate_state["slot_id"] == gate_slot.id
                        and gate_state["session_id"] == req.session_id
                        else None
                    )
                    decision = decide_gate(req.message, load_index(gate_slot_dir), prev_on)
                    memt_read_arg = decision.read
                    gate_reason = decision.reason
                    gate_flipped = prev_on is not None and decision.read != prev_on
                # このターンで使う記憶スロットをセッションへ記録する
                if req.session_id:
                    try:
                        active_slot = memory_registry.active_for_profile(
                            cfg_mgr.config.active_profile_id
                        )
                        if active_slot is not None:
                            sessions.set_memory_slot(req.session_id, active_slot.id)
                    except Exception:
                        pass
                # セッションに紐づく引き継ぎ要約があれば、最初の推論から差し込む
                handover_summary: str | None = None
                # 同一セッション内の文脈は、セッション記録に残っている生の
                # 会話履歴が担う（ターン要約で代用しない）
                conversation_history: list[dict[str, str]] = []
                if req.session_id:
                    try:
                        rec = sessions.get(req.session_id)
                    except Exception:
                        rec = None
                    if rec is not None:
                        if (rec.handover_summary or "").strip():
                            handover_summary = rec.handover_summary
                        conversation_history = build_conversation_history(rec)
                try:
                    async for event in runner.run_turn(
                        user_text=req.message,
                        images=req.images,
                        recent_history=list(recent_turns),
                        conversation_history=conversation_history,
                        cancel_event=cancel_event,
                        handover_summary=handover_summary,
                        memt_read=memt_read_arg,
                        gate_reason=gate_reason,
                        gate_flipped=gate_flipped,
                    ):
                        if event.get("type") == "turn_complete" and not event.get("aborted"):
                            u_sum = str(event.get("user_summary") or "").strip()
                            a_sum = str(event.get("assistant_summary") or "").strip()
                            if u_sum and a_sum:
                                recent_turns.append({"user": u_sum, "assistant": a_sum})
                                if len(recent_turns) > 20:
                                    del recent_turns[:-20]
                            if memt_read_arg is not None and gate_slot is not None:
                                gate_state["on"] = memt_read_arg
                                gate_state["slot_id"] = gate_slot.id
                                gate_state["session_id"] = req.session_id
                                if u_sum and a_sum and gate_slot_dir is not None:
                                    try:
                                        append_index(
                                            gate_slot_dir,
                                            user_summary=u_sum,
                                            assistant_summary=a_sum,
                                        )
                                    except Exception:
                                        pass
                            event["preview_files"] = list_preview_html_files(turn_workspace)
                            event["recent_turns_count"] = len(recent_turns)
                        payload = json.dumps(event, ensure_ascii=False)
                        yield f"data: {payload}\n\n"
                finally:
                    cancel_event.set()
                    watcher.cancel()
                    try:
                        await watcher
                    except asyncio.CancelledError:
                        pass
                    if active_cancel_event.get("event") is cancel_event:
                        active_cancel_event["event"] = None
                    yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/ledger")
    async def api_get_ledger() -> dict[str, Any]:
        if await memt_unavailable():
            # MemT 無効時はサーバー側 404 の生文でなく、意図的な無効応答を返す
            return {
                "enabled": False,
                "memt_enabled": False,
                "items": [],
                "pending_count": 0,
                "done_count": 0,
                "message": MEMT_DISABLED_MESSAGE,
            }
        try:
            return await get_client().get_ledger()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/ledger")
    async def api_post_ledger(body: LedgerActionRequest) -> dict[str, Any]:
        if await memt_unavailable():
            raise HTTPException(status_code=400, detail=MEMT_DISABLED_MESSAGE)
        payload: dict[str, Any] = {"action": body.action}
        if body.text is not None:
            payload["text"] = body.text
        if body.id is not None:
            payload["id"] = body.id
        if body.items is not None:
            payload["items"] = body.items
        try:
            return await get_client().mutate_ledger(payload)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.delete("/api/ledger")
    async def api_delete_ledger() -> dict[str, Any]:
        if await memt_unavailable():
            raise HTTPException(status_code=400, detail=MEMT_DISABLED_MESSAGE)
        try:
            return await get_client().clear_ledger()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/persist")
    async def api_post_persist(body: PersistRequest) -> dict[str, Any]:
        if await memt_unavailable():
            raise HTTPException(status_code=400, detail=MEMT_DISABLED_MESSAGE)
        try:
            return await get_client().set_persist(body.enabled)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/state/download")
    async def api_download_state() -> Response:
        slot = cfg_mgr.config.slot_id
        try:
            data = await get_client().download_state(slot)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="memt_state_slot{slot}.gguf"'},
        )

    @app.post("/api/state/upload")
    async def api_upload_state(file: UploadFile = File(...)) -> dict[str, Any]:
        slot = cfg_mgr.config.slot_id
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="空のファイルです")
        try:
            return await get_client().upload_state(slot, data)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.delete("/api/state/reset")
    async def api_reset_state() -> dict[str, Any]:
        slot = cfg_mgr.config.slot_id
        try:
            return await get_client().reset_state(slot)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    # Serve built frontend SPA when available
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            candidate = FRONTEND_DIST / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(FRONTEND_DIST / "index.html"))

    return app


app = create_app()
