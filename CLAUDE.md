# CLAUDE.md — MusicVision

Context file for Claude Code sessions. Read this before making changes.

## What This Is

MusicVision is an AI music video production pipeline: song → scenes → storyboard → video. It wraps HuMo (ByteDance) and LTX-Video 2 (Lightricks) for video generation and FLUX for reference image generation into an iterative, user-controlled workflow with LLM-assisted prompt generation.

## Repo Structure

```
src/musicvision/
├── cli.py              # CLI entry point (musicvision command)
├── api.py              # FastAPI REST API (musicvision serve)
├── llm.py              # Unified LLM client (Anthropic + OpenAI/vLLM)
├── models.py           # Pydantic v2 data models (ProjectConfig, Scene, SceneList, etc.)
├── engine_registry.py  # Engine constraints, frame math, sub-clip computation
├── intake/
│   ├── audio_analysis.py    # BPM detection, vocal separation
│   ├── transcription.py     # Whisper large-v3 transcription + alignment
│   └── segmentation.py      # LLM-assisted scene segmentation
├── imaging/
│   ├── prompt_generator.py  # LLM-assisted FLUX image prompts
│   ├── flux_engine.py       # FLUX inference wrapper
│   └── storyboard.py        # Storyboard management
├── video/
│   ├── prompt_generator.py  # LLM-assisted video prompts
│   ├── humo_engine.py       # HuMo TIA inference wrapper
│   ├── ltx_video_engine.py  # LTX-Video 2 inference wrapper
│   └── scene_manager.py     # Scene review/regeneration
├── upscaling/
│   ├── base.py              # UpscaleEngine ABC + dataclasses
│   ├── factory.py           # Dispatch on UpscalerType → engine
│   ├── pipeline.py          # Orchestrator: group by engine, upscale, update scenes
│   ├── realesrgan_engine.py # Real-ESRGAN frame-by-frame upscaler
│   ├── seedvr2_engine.py    # SeedVR2 subprocess bridge
│   └── ltx_spatial_engine.py # LTX Spatial Upsampler (diffusers in-process)
├── assembly/
│   ├── concatenator.py      # ffmpeg clip joining + audio sync (prefers upscaled clips)
│   ├── exporter.py          # FCPXML/EDL generation
│   └── timecode.py          # Timecode utilities
├── vendor/                  # Vendored/patched model code (Wan2.1 DiT, VAE, T5, etc.)
└── utils/
    ├── gpu.py               # Multi-GPU device maps, VRAM tiers, recommend_tier()
    ├── audio.py             # ffmpeg wrappers
    ├── video.py             # ffprobe resolution, ffmpeg scale
    └── paths.py             # Project directory management

frontend/                    # React + Vite scene review GUI
├── src/
│   ├── App.tsx              # Main app shell (state machine: no-project → loaded)
│   ├── api/client.ts        # Fetch wrapper for backend API
│   ├── api/types.ts         # TS interfaces matching Pydantic models
│   ├── components/          # ProjectOpener, ProjectHeader, Storyboard, SceneRow, PreviewPanel, AudioPlayer
│   └── hooks/               # useProject, useScenes, usePipeline
├── vite.config.ts           # Proxies /api and /files to localhost:8000
└── package.json
```

## Hardware

Two machines on the same LAN:

**Inference workstation** (where this repo runs):
- **Primary GPU**: RTX 5090 32 GB (`cuda:1` in `nvidia-smi` order), display OFF, dedicated inference — runs DiT (FLUX diffusion, HuMo/LTX-2 transformer)
- **Secondary GPU**: RTX 4080 16 GB (`cuda:0` in `nvidia-smi` order) — DRIVES THE OS DISPLAY (~1.8 GB baseline); treat usable VRAM as **~14 GB**, less if other Windows apps are holding VRAM (check `nvidia-smi` before GPU runs). Offloads T5, CLIP, VAE, Whisper, audio separator — keep the sequential load/encode/offload per component; don't assume the full encoder set fits co-resident.
- OS: Windows + Ubuntu WSL2 (reinstalled 2026-11-28 — the venv ML extras, `.env`, and model weights must be re-provisioned; see Environment Setup)

> **CUDA index note:** The two orderings disagree. In `nvidia-smi` the 4080 is GPU 0 and the 5090 is GPU 1; in PyTorch (and therefore in MusicVision logs, `torch.cuda.*`, and `DeviceMap`) the 5090 is `cuda:0` and the 4080 is `cuda:1`, because CUDA's default `CUDA_DEVICE_ORDER=FASTEST_FIRST` differs from nvidia-smi's PCI bus order. It does NOT matter for MusicVision — `gpu.py` auto-detects GPUs by VRAM and assigns the highest-VRAM GPU as primary regardless of CUDA index. Do not hardcode CUDA indices anywhere in pipeline code.

**vLLM server** (separate LAN machine, Fedora, hostname `vllm-host`):
- GPU: RTX 3090 Ti 24GB (single GPU)
- Model: `cyankiwi/Qwen3.6-27B-AWQ-INT4` (~17.7 GB, 4-bit AWQ, vision+text) via vLLM 0.27+, served as `qwen`
- Endpoint: `http://192.168.68.53:8000/v1` (OpenAI-compatible; see `OPENAI_BASE_URL` in `.env`)
- Max context 49152 tokens (`max_model_len` as of 2026-11-28); reasoning parser `qwen3`, tool-call parser `qwen3_xml`
- Image input enabled: `--limit-mm-per-prompt '{"image": 1}'`, images capped at ~1 MP. Used by the performer check (`imaging/performer_check.py`); `LLMClient.chat(images=...)` downscales to <=768 px. If the server is restarted with images disabled, the check reports `unavailable` instead of failing jobs
- Runs as a systemd user service on the host (`systemctl --user status vllm`), 24/7, no per-token cost

## Environment Setup

```bash
uv sync --extra ml --extra dev   # audio-separator[gpu] is now part of the ml extra
cp .env.example .env
# Fill in: HUGGINGFACE_TOKEN, LLM_BACKEND + related vars
```

Key env vars (see .env.example for full list):
- `LLM_BACKEND` — `anthropic` (default) or `openai` (for vLLM)
- `OPENAI_BASE_URL` — vLLM server URL: `http://192.168.68.53:8000/v1`
- `OPENAI_MODEL` — `qwen` (the --served-model-name on vLLM)
- `HUGGINGFACE_TOKEN` — required for HuMo DiT weights and FLUX.1-dev
- `ANTHROPIC_API_KEY` — only if using Claude API instead of vLLM

Weight location env vars (for team setups with shared storage):
- `MUSICVISION_WEIGHTS_DIR` — HuMo weights (default: `~/.cache/musicvision/weights`)
- `HF_HOME` — HuggingFace hub cache for FLUX/Z-Image (default: `~/.cache/huggingface`)
- `SEEDVR2_REPO_DIR` — SeedVR2 repo path (no default, must be set for SeedVR2 upscaler)
- `SEEDVR2_VENV_PYTHON` — SeedVR2 venv python (auto-derived from `SEEDVR2_REPO_DIR/.venv/bin/python`)

PyTorch: 2.13.0+cu130 (CUDA 13.0; needs an NVIDIA driver with CUDA ≥ 13.0). Do not downgrade below sm_120 (RTX 5090) support. When bumping torch, also bump torchvision, torchaudio and **torchcodec** together (torchcodec's compiled library is tied to one torch minor version and the resolver can't tell), and test a Whisper transcription — see the note in `pyproject.toml`.

## Coding Conventions

- Python 3.11+, type hints everywhere
- Pydantic v2 for all data models — no raw dicts
- `from __future__ import annotations` in every module (required — prevents circular import issues with Pydantic v2 `model_rebuild()`, not just style)
- Ruff for linting: `ruff check src/ tests/` (must pass clean; `video/vendor/` is excluded and rule exceptions live in `pyproject.toml`)
- Line length: 120 chars
- Logging via `logging.getLogger(__name__)`, not print()
- All pipeline logic in core modules (intake/, imaging/, video/, assembly/). UI and API are thin layers that call into these — never put generation logic in api.py or UI code.
- GPU-heavy and long-running API endpoints must run their sync work in a background thread via `asyncio.to_thread()` so the FastAPI event loop stays responsive for polling and other requests. Any endpoint that calls into GPU inference (intake, image generation, video generation) is a candidate for this pattern.
- Always guard `import torch` behind try/except or function scope — unit tests must not require torch
- Subprocess engines (SeedVR2) must capture and log both stdout and stderr
- Any new engine must register in `engine_registry.py` ENGINES dict — this is the single source of truth
- Model loading and unloading must be symmetric — if `load()` moves weights to GPU, `unload()` must free them completely and verifiably
- Never hardcode resolution, frame count, or FPS — always read from engine constraints

## API Conventions (agent-ready)

An LLM-agent front end (MCP tools over the API) is planned. All new API surface must be tool-friendly:
- Self-describing operation names and docstrings (each endpoint should read as a tool description).
- Structured JSON errors: {"error": {"code": <machine_readable>, "message": <human>, "detail": {...}}} — never bare strings or raw tracebacks.
- No long-running synchronous handlers in new code. Anything that could take >2s must be designed as job-shaped (return an id, poll for status) or explicitly deferred with a TODO(job-model) comment.
- Pipeline logic stays in core modules; endpoints only validate, delegate, serialize.

## Do NOT

- Put generation/inference logic in api.py or UI code
- Use raw dicts where a Pydantic model exists
- Create test projects in the repo root (use `test_output/`)
- Import torch at module top-level in non-ML modules
- Assume fixed max duration — always read from engine config
- Use seconds for duration math — use frame counts (see `engine_registry.py`)
- Modify `vendor/` without documenting the patch in `FIXLOG.md`
- Remove `from __future__ import annotations` from any module
- Hardcode GPU device indices — use `utils/gpu.py` device map

## Before Editing Any Module

1. Run `pytest tests/ -v --tb=short` — confirm green baseline
2. Read the existing tests for that module BEFORE changing code
3. If touching `engine_registry.py`, `models.py`, or `gpu.py` — these are high-fan-out modules. Grep for all importers and run `ruff check src/ tests/` after changes
4. If touching `vendor/` — these are patched upstream files. Check `FIXLOG.md` for prior patches that must be preserved
5. Never modify a Pydantic model field without checking `scenes.json` backward compatibility

## Inference Debugging Playbook

When video/image generation produces bad output (noise, black frames, artifacts):

1. **Check denoising health**: Log min/max/mean of latents after each denoising step. Exploding values (>1e3) or collapsing to zero indicate a math bug, not a prompt issue.
2. **Verify checkpoint keys**: `python scripts/dump_keys.py <weights_path>` — look for prefix mismatches, missing keys, unexpected extras
3. **Isolate the variable**: Change ONE thing at a time (tier, resolution, steps, prompt, reference image)
4. **Compare against ComfyUI when possible**: If a ComfyUI workflow produces good output with the same model/settings, diff the parameters systematically (sigma schedule, CFG values, sampler, input scaling)
5. **VRAM pressure**: OOM mid-inference can produce partial/corrupt output without raising an exception. Check `torch.cuda.memory_allocated()` after generation.
6. **Subprocess engines (SeedVR2)**: Check stderr first — the subprocess may fail silently from the caller's perspective. Parse return codes.
7. **Known gotchas** (see FIXLOG.md):
   - Timestep must be scaled ×1000 for HuMo
   - Sigma shift: 5.0 for CFG runs (draft/final, upstream default) — best identity hold; 1.0–1.5 only for distilled-LoRA runs (CFG off, ~6 steps). Values >2 with a distill LoRA look bad
   - FP8 needs dynamic per-tensor input scaling
   - Reference frame goes at LAST temporal position, not first

## Common Failure Modes

- **Silent dtype mismatch**: Model expects bf16 input but receives fp32 → runs but produces garbage. Always verify `tensor.dtype` at engine boundaries.
- **Stale model on GPU**: Previous stage's model wasn't fully unloaded → OOM on next stage. Verify with `torch.cuda.memory_allocated()` after `engine.unload()`.
- **Audio/video length mismatch in assembly**: Almost always caused by seconds-based math instead of frame-based. All duration math must go through `engine_registry.py`.
- **Subprocess engine env contamination**: SeedVR2 runs in its own venv. Don't let MusicVision's env vars (especially `CUDA_VISIBLE_DEVICES`) leak unintentionally.
- **LoRA swap without full unload**: Some engines cache LoRA weights. Call `engine.unload()` + `engine.load()` when switching LoRAs, not just swapping the path.

## Testing

Two-layer strategy. See docs/TESTING.md for full details.

### Unit tests (tests/)
```bash
python -m pytest tests/ -v --tb=short
```
No GPU, no network, fast (~6 s). Run after every code change. Currently ~417 tests (with the `ml` extra installed; torch-dependent modules skip without it).
`tests/conftest.py` keeps runs hermetic: it disables `load_dotenv()` (so your `.env` never leaks in) and clears MusicVision/LLM/HF env vars per test. Don't use sleeps to hold a job "active" in tests — use a gated handler (see `make_gated_handler` in `tests/test_jobs.py`).

Test files:
- `test_core.py` — project config, scene models, style sheet, ProjectService lifecycle
- `test_intake.py` — segmentation logic, timestamp parsing, AceStep metadata
- `test_image_engine.py` — FLUX engine config, prompt generator, batch prompt parsing
- `test_video_engine.py` — HuMo engine config, video prompt construction, sub-clip splitting
- `test_engine_registry.py` — engine constraints, frame math, sub-clip computation
- `test_ltx_video_engine.py` — LTX-Video 2 engine config, factory dispatch, scene splitting
- `test_upscaler.py` — upscaler enums, config auto-selection, factory, pipeline orchestrator, Scene/SubClip fields

### Integration tests (scripts/)
```bash
python scripts/test_vllm_prompts.py          # LLM prompts against vLLM (needs server)
python scripts/test_gpu_pipeline.py [opts]    # Full GPU pipeline (needs GPU + weights)
python scripts/test_humo_inference.py         # HuMo model forward passes (CPU, no GPU)
```

Run manually. Each has different hardware requirements — see docs/TESTING.md and docs/MUSICVISION_GPU_TEST.md.

**After LLM prompt changes:** run both `pytest tests/` and `scripts/test_vllm_prompts.py`.
**After GPU/model changes:** run `scripts/test_gpu_pipeline.py`.

## Key Constraints

- HuMo max output: 97 frames (~3.88s at 25fps). Scenes >4s are auto-split into sub-clips.
- HuMo sub-clips stay at the full 97 frames; don't balance them shorter (88/87-frame clips made every boundary jump more, #30). A short last sub-clip is sampled over the scene's last 97 frames (overlapping the previous clip) and only its tail is kept — sampled short, it comes out framed differently (boundary jump 31 vs ~6). That cut is hard by default; `tail_dissolve_frames: N` in the HuMo config cross-dissolves it over N frames instead (softer, slight ghosting).
- HuMo is conditioned on the scene's separated vocal stem (`segments_vocal/`, `use_vocal_stem`, default on), not the full mix; clips still carry the mix for preview. On the full mix, instruments read as speech and sync is worse.
- HuMo's fast/preview preset (distill LoRA, CFG off) largely ignores the audio: lips move the same on singing, instruments or silence. Only CFG presets (draft/final) keep the mouth still on instrumental passages. Judge lip sync on draft/final, never on preview.
- HuMo final renders are 544p / 50 steps (the default config and the `final` preset): 544p is the largest size that runs with the whole DiT on the 5090 (54 s/step, ~45 min per 97-frame clip). 720p needs block swap 30 and 165 s/step (~2 h 20 min per clip), so don't use it; the upscaler takes 544p to the target resolution. 50 steps beat 20 on lip sync and motion in review; 30–40 are untested (#41).
- Sub-clips all use the scene's reference image. Chaining (last frame of N → reference for N+1, `sub_clip_continuity`) is off by default: it compounds grain/speckle each hop and does not smooth boundaries, because HuMo's reference sets identity, not the first frame (#30).
- FLUX and HuMo run sequentially (different stages), never simultaneously. Models fully unloaded between stages.
- Primary GPU (5090) runs DiT/UNet. Secondary GPU (4080, ~14 GB usable — shares the display) runs encoders/VAE, sequentially offloaded per component. This split is managed by `utils/gpu.py`.
- VRAM tier system: fp16, fp8_scaled, gguf_q8, gguf_q6, gguf_q4, preview. `recommend_tier()` auto-selects based on available VRAM.
- Upscaling: per-engine strategy — LTX-2 → LTX Spatial (latent-space), HuMo → SeedVR2 (pixel-space), preview → Real-ESRGAN or NONE. Assembly prefers upscaled clips.

## Project Data Flow

```
Song audio + lyrics
  → Stage 1: Intake (BPM, vocal sep, Whisper, LLM segmentation) → scenes.json
  → Stage 2: Imaging (LLM prompts, FLUX generation) → images/
  → Stage 3: Video (LLM prompts, HuMo/LTX generation) → clips/
  → Stage 4: Upscale (per-engine upscaler selection) → clips_upscaled/
  → Stage 5: Assembly (ffmpeg concat, audio sync) → output/rough_cut.mp4 + FCPXML/EDL
```

Each stage produces artifacts on disk. Any stage can be re-run independently. User reviews and approves at each stage.

## LLM Integration

`llm.py` provides a unified `LLMClient` that routes to Anthropic or OpenAI-compatible backends. Three LLM-assisted tasks:

1. **Scene segmentation** (`intake/segmentation.py`) — lyrics + timestamps → JSON scene list
2. **Image prompt generation** (`imaging/prompt_generator.py`) — scene → FLUX prompt (single + batch)
3. **Video prompt generation** (`video/prompt_generator.py`) — scene → HuMo TIA prompt

All three degrade gracefully: LLM → interactive terminal prompt → auto-template from style sheet. User overrides in scenes.json always win.

System prompts are defined as module-level constants (`SEGMENTATION_SYSTEM_PROMPT`, `IMAGE_PROMPT_SYSTEM`, `VIDEO_PROMPT_SYSTEM`). When editing these, always re-run both unit tests and `test_vllm_prompts.py`.

## Frontend (Scene Review GUI)

```bash
cd frontend && npm install    # first time only
cd frontend && npm run dev    # starts Vite dev server on :5173
```

Requires the backend running: `musicvision serve <project-dir>`. Vite proxies `/api` and `/files` to `localhost:8000`.

No UI framework — plain CSS + React 19. Dark theme. No state management library.

## Common Tasks

**Run the full pipeline from CLI:**
All test/project output goes in `test_output/<YYYY-MM-DD_HHMM_description>/` (gitignored). Never create test projects in the repo root.
```bash
musicvision create ./test_output/2026-03-01_1400_my_test --name "My Video"
musicvision import-audio --project ./test_output/2026-03-01_1400_my_test --audio song.wav --lyrics lyrics.txt
musicvision intake --project ./test_output/2026-03-01_1400_my_test --skip-transcription
musicvision generate-images --project ./test_output/2026-03-01_1400_my_test --model z-image-turbo
musicvision generate-video --project ./test_output/2026-03-01_1400_my_test --engine humo
musicvision upscale --project ./test_output/2026-03-01_1400_my_test --resolution 1080p
musicvision assemble --project ./test_output/2026-03-01_1400_my_test
```

**Add a new CLI command:** Edit `cli.py`, add a `cmd_*` function + argparse subparser + dispatch entry.

**Add a new API endpoint:** Edit `api/app.py`. Call into the appropriate core module — do not put logic in the endpoint handler.

**Change LLM prompts:** Edit the `*_SYSTEM_PROMPT` constant in the relevant module. Run `pytest tests/` then `scripts/test_vllm_prompts.py`.

**Add a new VRAM tier:** Edit `utils/gpu.py` — add to the tier enum, update `recommend_tier()`, and add loader logic.

**Debug checkpoint loading:** Use `scripts/dump_keys.py` to inspect state_dict keys. See docs/FIXLOG.md for past key-mapping issues.

## Documentation

- `docs/PIPELINE_SPEC.md` — Full pipeline specification
- `docs/HUMO_REFERENCE.md` — HuMo model details, prompt guidelines, TIA mode
- `docs/STATUS.md` — Current implementation status
- `docs/TESTING.md` — Two-layer test strategy + end-to-end CLI test
- `docs/MUSICVISION_GPU_TEST.md` — GPU integration test guide
- `docs/FIXLOG.md` — Record of checkpoint loading fixes and architecture issues
