# MemT-Harness

English | [日本語](README.ja.md)

**A local WebUI agent harness for MemT-enabled llama-server.**
MemT-Harness is the runtime that turns a MemT model into a practical working partner — one that remembers you while it codes and works for you.

![MemT-Harness WebUI](docs/screenshot.png)

> A demo (recall across restarts, answering outstanding items from the ledger) is available as a GIF and video on the Hugging Face model page:
> https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b

## Features

- **Dilution-proof MemT Commit**: At the end of each turn, only your instruction and a short summary of the result are written to memory via `memt_commit`. Long code blocks and raw tool output (full file contents, shell logs, full diffs) never pollute the memory state. You can inspect exactly what was committed on every turn.
- **Pure MemT recall design**: The conversation is only accumulated within a single turn's tool loop. On the next user turn, past logs are not re-sent — the model recalls from its MemT memory state instead.
- **Topic-gated recall**: Memory reads (`memt_read`) are controlled per turn, so memory stays inactive on unrelated topics and only kicks in when a related topic comes up. Recall triggers (e.g. "do you remember?", "last time") and personal questions are always ON, ON is maintained while a topic continues, and the decision and its reason are shown small in the turn display. The gate itself can be turned ON/OFF in the settings (the supporting binary is in the HF distribution zip).
- **7 tools**: `read_file` / `write_file` / `write_file_chunk` / `edit_file` / `run_shell` / `view_image` / `update_plan` (parallel execution, with per-path locks)
- **Image input**: Paste screenshots directly into the chat box with `Ctrl+V` (drag & drop supported; images go to the model via mmproj)
- **view_image**: The agent actually looks at images it generated (rendering results, etc.) before reporting. This prevents "I thought I made it" reports.
- **Layer-3 ledger panel**: Two-way integration with the server's built-in ledger (`/memt/ledger`). Tell it a task list in conversation and it is sorted automatically; ask "what's left?" and it answers exactly from the ledger (set-difference calculation is the ledger's job, not the MemT model's — that is the design).
- **Memory slot management**: Keep multiple memories (state file + ledger) as named slots. Per-model grouping, renaming (linked to folder names), duplication, trash (restorable), and bidirectional memory⇔chat views. On startup, the last-used memory is opened.
- **Automatic session handover summaries**: When you open a new chat, a summary of the previous session (goal / completed / decisions / remaining work / important paths and numbers) is generated automatically and inserted at the top. The summary generation itself is not committed to memory.
- **Verification loop**: On turns that produce artifacts (files created/changed, shell-generated outputs), the result is checked against the original request before the final report. Images are checked with `view_image`, code by running / syntax-checking it, text and files by re-reading them; mismatches are fixed and re-verified. The round limit is configurable (1/2/3/5/unlimited, default 2). Anything that could not be fixed is honestly reported as "not achieved".
- **Automatic plan sync**: The execution plan (`update_plan`) is kept in sync by the harness, not left to the model's initiative. The harness nudges when the plan goes stale and forces one sync before a turn ends.
- **Chat scrolling**: Auto-scroll only engages when you are already near the bottom. While you are scrolled up reading earlier steps, the view is never rolled back (a "↓ Latest" button is provided).
- **Self-recovery**: Large files are written in chunks with `write_file_chunk` by default, and oversize chunks are auto-split by the harness. If tool-call JSON breaks mid-generation, feedback is returned and generation is retried automatically (up to 3 times normally; for breakage caused by an oversized tool call, a split is forced instead of a resend, up to 5 times). Failed turns are never committed.
- **Settings UI**: The connected server's real context length (`n_ctx`) is fetched and shown automatically. In addition to context length, KV cache quantization, max output tokens, temperature, etc., you can edit and launch the llama-server configuration (model path, MemT path, mmproj, state file, …) from the GUI.
- **OpenAI-compatible proxy**: External clients can also use it with auto-commit.

## Recent fixes (2026-12-06)

- **Automatic chunked file writing**: Added the new `write_file_chunk` tool. Oversize chunks are no longer rejected — the harness auto-splits them server-side up to 12,000 chars. Recovery from oversized tool-call JSON breakage now also forces a split instead of resending the same content.
- **Step limits raised**: The main step limit `max_steps` was raised 15 → **100**, and the verification step limit `verify_max_steps` 30 → **200**, so multi-file coding tasks are far less likely to be cut off mid-work. The `max_steps` default was later raised further to **300** with its validation cap raised to **1000** (the old cap of 100 was an arbitrary validation bound, not a technical limit), so long tasks such as a Step 98 turn no longer run into the ceiling.
- **Chat scroll fix**: Auto-scroll now only engages when you are near the bottom, and a "↓ Latest" back-to-bottom button was added. The view no longer rolls back while you are reading earlier steps.
- **Automatic plan sync**: The execution plan is now kept in sync automatically by the harness (a stale-plan nudge plus one forced sync before a turn ends), instead of relying on the model to call `update_plan`.

## Requirements

| Item | Where to get it |
|---|---|
| MemT-enabled llama-server binary | The distribution zip at [HF: kabe0515/memt-Qwen4-35b-a3b](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b) (Linux x86_64 + NVIDIA GPU, CUDA 12 runtime bundled, sm_70–sm_120) |
| MemT model set (base GGUF, MemT sidecar, mmproj) | The same HF repository |
| Python 3.11+ | Your OS packages, etc. |
| [uv](https://docs.astral.sh/uv/) (recommended) | If unavailable, it automatically falls back to a python venv + pip |
| Node.js | **Not normally required** (the frontend ships prebuilt). Only needed to rebuild the frontend |

Personal settings and memory data live under `~/.memt-harness/` (config.json, state files, memory slots), kept separate from this repository.

## Quickstart

Besides GitHub, the distribution is also available as `MemT-Harness.zip` in the Hugging Face model repository [kabe0515/memt-Qwen4-35b-a3b](https://huggingface.co/kabe0515/memt-Qwen4-35b-a3b) (extract the zip and run `./start.sh`).

```bash
git clone https://github.com/kabedayo/MemT-Harness.git
cd MemT-Harness
./start.sh
```

Open `http://127.0.0.1:8787` in your browser (dependencies are installed automatically on first run only).

There are two ways to start llama-server:

- **Method A (from the GUI)**: In the sidebar, open "Model & context settings" → "Server & context launch settings", enter the paths of the binary, model, and MemT sidecar you obtained from HF plus the context length, and click "Save and start".
- **Method B (from the CLI)**: Copy `.env.example` to `.env`, set the paths etc., and run `./start-llama-server.sh`.

To use image input, also set the mmproj path (`--mmproj`).

### Default model profiles

- **Qwen4-35B-A3B MemT** (port 18085)
- **Qwen3.5-9B MemT** (port 18087)

Model paths etc. ship blank. Enter your own environment's paths in the settings modal. Profiles can be added, edited, and deleted.

## Development & tests

```bash
# Backend tests (215)
uv run pytest

# Rebuild the frontend
cd frontend && npm ci && npm run build
```

## License

Apache License 2.0 (see the `LICENSE` file). The model itself (Qwen4-35B-A3B MemT) is also Apache-2.0.
