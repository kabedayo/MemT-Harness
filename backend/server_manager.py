from __future__ import annotations

import asyncio
import os
import shlex
import signal
from collections import deque
from pathlib import Path
from typing import Any

from .config import ServerLaunchConfig


def build_launch_args(cfg: ServerLaunchConfig) -> list[str]:
    binary = cfg.binary_path.strip() or "llama-server"
    args: list[str] = [binary]

    if cfg.model_path.strip():
        args.extend(["-m", str(Path(cfg.model_path.strip()).expanduser())])
    # MemT 系の引数はサイドカー（--memt）がある場合だけ付ける。
    # サイドカー未設定の素の llama-server は --memt-state-file 等を知らず
    # "invalid argument" で起動失敗するため、state_file の既定値が残っていても付けない。
    if cfg.memt_path.strip():
        args.extend(["--memt", str(Path(cfg.memt_path.strip()).expanduser())])
        if cfg.state_file.strip():
            args.extend(["--memt-state-file", str(Path(cfg.state_file.strip()).expanduser())])
        if cfg.ledger_file.strip():
            args.extend(["--memt-ledger-file", str(Path(cfg.ledger_file.strip()).expanduser())])
    if cfg.mmproj_path.strip():
        args.extend(["--mmproj", str(Path(cfg.mmproj_path.strip()).expanduser())])

    args.extend(
        [
            "--host",
            cfg.host.strip() or "127.0.0.1",
            "--port",
            str(cfg.port),
            "-ngl",
            str(cfg.n_gpu_layers),
            "-c",
            str(cfg.ctx_size),
            "-np",
            "1",
        ]
    )

    if cfg.kv_cache_type != "f16":
        args.extend(["-ctk", cfg.kv_cache_type, "-ctv", cfg.kv_cache_type])
    if cfg.flash_attn in ("on", "off"):
        args.extend(["-fa", cfg.flash_attn])

    if cfg.extra_args.strip():
        args.extend(shlex.split(cfg.extra_args.strip()))

    return args


def build_launch_command_string(cfg: ServerLaunchConfig) -> str:
    env_parts: list[str] = []
    if cfg.cuda_visible_devices.strip():
        env_parts.append(f"CUDA_VISIBLE_DEVICES={shlex.quote(cfg.cuda_visible_devices.strip())}")
    if cfg.ld_library_path.strip():
        env_parts.append(f"LD_LIBRARY_PATH={shlex.quote(cfg.ld_library_path.strip())}")
    cmd_str = " ".join(shlex.quote(a) for a in build_launch_args(cfg))
    return (" ".join(env_parts) + " " if env_parts else "") + cmd_str


class ManagedServerManager:
    """Optionally spawns and stops llama-server with user-configured ctx_size & flags."""

    def __init__(self) -> None:
        self._proc: asyncio.subprocess.Process | None = None
        self._log_task: asyncio.Task[None] | None = None
        self._logs: deque[str] = deque(maxlen=120)
        self._last_command: str = ""
        # 実際に起動中のサーバーがどのプロファイルで立ったか。config 側の
        # active_profile_id と食い違っていないかを表示・判定するために保持する。
        self._launched_profile_id: str | None = None
        self._lock = asyncio.Lock()

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    @property
    def launched_profile_id(self) -> str | None:
        return self._launched_profile_id if self.is_running() else None

    def needs_restart_for(self, cfg: ServerLaunchConfig) -> bool:
        """稼働中サーバーの実起動コマンドと cfg が食い違えば再起動が必要。"""
        if not self.is_running():
            return False
        return build_launch_command_string(cfg) != self._last_command

    @staticmethod
    def validate_config(cfg: ServerLaunchConfig) -> None:
        """起動前にファイルの実在を検証する（start と同じ条件・文言）。

        プロファイル切替時に、稼働中サーバーを止める前に検証するために使う。
        検証失敗時は config もサーバーも変更されない。
        """
        if not cfg.model_path.strip():
            raise ValueError("モデルパス (-m) が未設定です")
        model_p = Path(cfg.model_path.strip()).expanduser()
        if not model_p.exists():
            raise ValueError(f"モデルファイルが見つかりません: {model_p}")

        if cfg.memt_path.strip():
            memt_p = Path(cfg.memt_path.strip()).expanduser()
            if not memt_p.exists():
                raise ValueError(f"MemT ファイルが見つかりません: {memt_p}")

        if cfg.mmproj_path.strip():
            mm_p = Path(cfg.mmproj_path.strip()).expanduser()
            if not mm_p.exists():
                raise ValueError(f"mmproj ファイルが見つかりません: {mm_p}")

    def get_info(self, cfg: ServerLaunchConfig) -> dict[str, Any]:
        running = self.is_running()
        return {
            "managed_running": running,
            "pid": self._proc.pid if running and self._proc else None,
            "exit_code": self._proc.returncode if self._proc and not running else None,
            "command": build_launch_command_string(cfg),
            "last_command": self._last_command,
            # 実際にロード中の側（真実はこちら）。command は現在の config から
            # 組み立てた「次回起動時の」コマンドなので、切替未反映の検出には
            # launched_* を見ること。
            "launched_profile_id": self._launched_profile_id if running else None,
            "launched_command": self._last_command if running else "",
            "logs": list(self._logs),
        }

    async def _read_logs(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout is not None
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                self._logs.append(line.decode("utf-8", errors="replace").rstrip())
        except asyncio.CancelledError:
            pass

    async def stop(self) -> bool:
        async with self._lock:
            return await self._stop_unlocked()

    async def _stop_unlocked(self) -> bool:
        proc = self._proc
        if proc is None:
            return False
        if proc.returncode is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                await proc.wait()
        if self._log_task and not self._log_task.done():
            self._log_task.cancel()
        self._proc = None
        self._launched_profile_id = None
        return True

    async def start(
        self, cfg: ServerLaunchConfig, profile_id: str | None = None
    ) -> dict[str, Any]:
        # 検証は旧サーバーを止める前に行う。失敗時は旧サーバーが残る。
        self.validate_config(cfg)

        if cfg.memt_path.strip() and cfg.state_file.strip():
            Path(cfg.state_file.strip()).expanduser().parent.mkdir(parents=True, exist_ok=True)

        async with self._lock:
            await self._stop_unlocked()
            self._logs.clear()

            args = build_launch_args(cfg)
            self._last_command = build_launch_command_string(cfg)
            env = os.environ.copy()
            if cfg.cuda_visible_devices.strip():
                env["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices.strip()
            if cfg.ld_library_path.strip():
                existing = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = (
                    f"{cfg.ld_library_path.strip()}:{existing}" if existing else cfg.ld_library_path.strip()
                )

            try:
                proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
            except FileNotFoundError as exc:
                raise ValueError(f"llama-server バイナリが見つかりません: {args[0]}") from exc

            self._proc = proc
            self._launched_profile_id = profile_id
            self._log_task = asyncio.create_task(self._read_logs(proc))
            self._logs.append(f"[memt-harness] Started PID {proc.pid}: {self._last_command}")
            return self.get_info(cfg)
