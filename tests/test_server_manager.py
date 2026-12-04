from __future__ import annotations

from pathlib import Path

from backend.config import ConfigManager, ConfigUpdate, ServerLaunchConfig, ServerLaunchUpdate
from backend.server_manager import build_launch_args, build_launch_command_string


def test_build_launch_args_with_ctx_and_kv_quant() -> None:
    cfg = ServerLaunchConfig(
        binary_path="/usr/local/bin/llama-server",
        model_path="/models/qwen4.gguf",
        memt_path="/models/memt.gguf",
        state_file="/data/state.gguf",
        mmproj_path="/models/mmproj.gguf",
        ctx_size=65536,
        n_gpu_layers=99,
        kv_cache_type="q8_0",
        flash_attn="on",
        host="127.0.0.1",
        port=18085,
        extra_args="--threads 8",
    )
    args = build_launch_args(cfg)
    assert args[0] == "/usr/local/bin/llama-server"
    assert "-c" in args and args[args.index("-c") + 1] == "65536"
    assert "-ctk" in args and args[args.index("-ctk") + 1] == "q8_0"
    assert "-ctv" in args and args[args.index("-ctv") + 1] == "q8_0"
    assert "-fa" in args and args[args.index("-fa") + 1] == "on"
    assert "--mmproj" in args
    assert "--threads" in args

    cmd = build_launch_command_string(cfg)
    assert "-c 65536" in cmd
    assert "-ctk q8_0" in cmd


def test_config_manager_persists_ctx_and_inference_settings(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    mgr = ConfigManager(path=cfg_path)
    updated = mgr.update(
        ConfigUpdate(
            max_tokens=8192,
            temperature=0.2,
            max_steps=25,
            server_launch=ServerLaunchUpdate(ctx_size=32768, kv_cache_type="q8_0"),
        )
    )
    assert updated.max_tokens == 8192
    assert updated.server_launch.ctx_size == 32768
    assert updated.server_launch.kv_cache_type == "q8_0"

    # Reload from disk
    mgr2 = ConfigManager(path=cfg_path)
    assert mgr2.config.max_tokens == 8192
    assert mgr2.config.max_steps == 25
    assert mgr2.config.server_launch.ctx_size == 32768
    assert mgr2.config.server_launch.kv_cache_type == "q8_0"
