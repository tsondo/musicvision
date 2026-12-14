# MusicVision — Animatic-First Pipeline Spec

**Date:** 2026-12-14
**Status:** Proposal (not yet implemented). Phase 0 spikes gate everything after them.

---

## 1. Overview

Today: lyrics → text scenes → one FLUX image per scene → image-to-video. Composition, blocking,
camera and timing are only discovered after an expensive video render.

Proposed: lyrics → story → **programmatic animatic** (cheap, deterministic, rendered locally in
seconds) → user iterates until the animation is right → the approved animatic becomes the
**control signal** for video inference, which only has to supply the look (and lip sync).

```
Stage 1  Intake            (unchanged)                         → scenes.json
Stage 2  Story             LLM: concept → beats → per-scene shots   → story.json
Stage 3  Animatic          LLM writes shot specs; renderer draws them → animatic/
            ↺ review / revise (text instruction or direct edit), seconds per iteration
Stage 4  Look              stylised keyframe per scene, from the animatic frame → images/
Stage 5  Video             LTX-2 (non-lip-sync) / HuMo (lip sync), guided by the animatic → clips/
Stage 6  Upscale           (unchanged)
Stage 7  Assembly          (unchanged; falls back to animatic clips for unrendered scenes)
```

The existing storyboard flow stays as `pipeline_mode: storyboard` (default). The new flow is
`pipeline_mode: animatic`. Both share intake, upscale and assembly.

### What the animatic does and does not control

It fixes **shot size, camera move, set layout, character placement and blocking, and timing against
the song**. It does not fix faces, fine performance, texture or lighting quality — those come from
the look keyframe, the prompt and the video model. Treat it as previz, not as a rough of the final
pixels.

## 2. Key design decisions

| Decision | Choice | Why |
|---|---|---|
| How the LLM authors animation | Declarative **shot spec** (Pydantic-validated JSON), not free-form code | Reliable with the local Qwen model, diffable, editable in the GUI, no arbitrary code execution. Free-form code is a later escape hatch (§11). |
| Renderer | **Three.js in the browser**, one bundle used two ways: live in the GUI, and frame-stepped in headless Chromium (Playwright) for export | Real-time preview against the song with no render step; identical output in both paths. |
| 2D or 3D | **3D blockout** (primitive sets, mannequin characters) | Depth and pose control passes are rendered exactly from the scene instead of estimated; camera moves are real. |
| Time base | Shot specs use scene-relative time `t ∈ [0,1]`; frame counts come from `engine_registry` at render time | Animatic is fps/length independent: the same spec renders at 25 fps × 97 for HuMo and 24 fps × (8n+1) for LTX-2. No seconds math. |
| Control signal for LTX-2 | IC-LoRA (depth / pose / canny / union) + stylised first frame | Lightricks ship these for LTX-2 video-to-video control. |
| Control signal for HuMo | See §7 — HuMo has **no** video or pose input | Main risk of the whole design. |

Rejected: Blender headless (heavy dependency, no in-GUI preview, slow iteration); Python 2D
renderer (no live preview, control passes would need estimators); Remotion/Manim free-form code as
the primary path (unreliable on a 27B local model, needs sandboxing).

## 3. Stage 2 — Story development

New module `intake/story.py`. Input: lyrics, sections, scene boundaries, style sheet, assets.
Two LLM calls, both degrading to the existing fallbacks (interactive → template):

1. **Treatment** — `STORY_SYSTEM_PROMPT`: one-paragraph concept, a cast/location list mapped onto
   existing `AssetDef` ids (proposing new ones where missing), and an ordered list of story beats.
2. **Beat → scene mapping** — each existing scene gets a beat, a `treatment`
   (performance/narrative), a `lip_sync` decision and a one-line action. Scene boundaries from
   segmentation are kept; the LLM may propose merges/splits, applied only on user approval.

Output `story.json` (`Story` model: `concept`, `beats: list[StoryBeat]`, `scene_beats: dict[scene_id, SceneBeat]`).
User edits and approves before Stage 3.

## 4. Stage 3 — Animatic

### 4.1 Shot spec

One file per scene: `animatic/scene_003.json`, model `ShotSpec` in a new `animatic/models.py`
(kept out of `models.py` to limit fan-out; `Scene` only gains pointers, §8).

```json
{
  "scene_id": "scene_003",
  "set": {"template": "rooftop_night", "props": [{"id": "mic_stand", "at": [0, 0, 0.4]}]},
  "actors": [
    {"asset_id": "singer", "at": [0, 0, 0], "facing": 180,
     "actions": [{"t": 0.0, "clip": "sing_at_mic"}, {"t": 0.6, "clip": "step_forward", "dur": 0.2}]}
  ],
  "camera": {"shot": "medium_close", "angle": "eye_level", "subject": "singer",
             "moves": [{"t": 0.0, "to_t": 1.0, "type": "push_in", "amount": 0.3, "ease": "in_out"}]},
  "events": [{"anchor": "word:3", "type": "cut_to", "camera": {"shot": "wide"}}],
  "light": {"key": "moon_left", "mood": "low_key"}
}
```

- **Closed vocabularies** for `shot` (extreme_wide … extreme_close), `angle`, camera `type`
  (static, push_in, pull_out, pan, tilt, orbit, track, handheld), action `clip`, set `template`.
  Enums in Python, mirrored in TS (generated from the Pydantic JSON schema — single source of truth).
- **Anchors** let events land on music: `word:N` (Whisper word timestamps), `beat:N` (`beat_times`),
  `t:0.5`. Resolved to frames at render time.
- **Sub-clips**: a scene has one spec; sub-clips are frame windows onto it, so motion is continuous
  across sub-clip boundaries by construction.
- Actors are mannequins coloured per asset; mouth flap driven by vocal-stem envelope on vocal scenes
  (a readability aid for review, not a control signal).

### 4.2 Authoring (`animatic/author.py`)

- `ANIMATIC_SYSTEM_PROMPT` + JSON schema → `ShotSpec`. Use vLLM guided JSON where available;
  validate with Pydantic; on failure re-prompt with the validation errors (max 2 repairs), then
  fall back to a template spec from `treatment` + `type` (performance → medium_close static on singer).
- **Batch context**: each call sees the previous scene's spec and the story beat, for continuity of
  set, screen direction and shot variety.
- **Revise**: `revise(spec, instruction)` — user text ("slower push, start wider") → patched spec.
  Direct field edits from the GUI bypass the LLM.
- **Self-check (optional)**: render a keyframe contact sheet as one ≤768 px image and ask the
  vision model whether it matches the beat (the vLLM server accepts one image per prompt).
  Reports `unavailable` rather than failing, like the performer check.

### 4.3 Renderer (`animatic-renderer/`, TypeScript + Three.js)

- Pure function of `(spec, frame_index, frame_count)`. No wall-clock time, no unseeded randomness
  (handheld noise is seeded from the scene id) → deterministic and resumable.
- Entry points: `<AnimaticPlayer>` React component for the GUI (real-time, synced to `AudioPlayer`),
  and `render.html` exposing `window.mv.renderFrame(i)` for headless export.
- **Passes**, drawn into one 2×2 atlas per frame so a single capture yields all four:
  `beauty` (flat-shaded, for humans), `depth` (linear, near-white), `pose` (OpenPose-format skeleton
  on black, drawn from mannequin joints), `edges` (silhouette/crease lines).
- Python driver `animatic/renderer.py`: Playwright → per-frame capture → ffmpeg; splits the atlas
  into `animatic/scene_003.mp4` (beauty + scene audio, for review) and
  `animatic/control/scene_003_{depth,pose,edges}.mp4`. Control passes are rendered **per sub-clip at
  the target engine's fps, frame count and aspect** from `engine_registry` — re-rendered if the
  scene's engine changes.
- Playwright + Chromium go in a new `animatic` extra; the stage reports a structured
  `renderer_unavailable` error when missing.

### 4.4 Review loop

GUI: animatic player per scene row and a whole-song animatic cut; revise box; approve per scene
(`animatic_status`). Assembly uses the animatic clip for any scene without a video clip, so a
complete, song-synced cut exists from the first minute and is progressively replaced.

## 5. Stage 4 — Look

Repurposes the existing imaging stage. For each scene, take the animatic frame at a chosen `t`
(default: first frame of the scene, because LTX-2 uses it as the first-frame condition) and generate
a stylised keyframe with the same composition:

- FLUX with depth/canny control from the animatic passes, plus existing asset LoRA / IP-Adapter
  identity conditioning. Prompt from the existing image prompt generator, extended with shot-spec
  context (shot size, angle, lighting).
- This is the cheap look-approval gate: seconds per image, before any video is rendered.
- Vocal scenes also need a HuMo reference image; the same keyframe is used (clear face required —
  the existing performer check applies).

## 6. Stage 5a — LTX-2 restyle (non-lip-sync scenes)

- Inputs: stylised first frame, control video (depth by default; pose for character-led shots;
  union if it holds up), video prompt.
- `engine_registry` gains per-engine `control_modes: tuple[ControlMode, ...]` and
  `guide_latent_init: bool`. `VideoInput` gains optional `control_video: Path | None`,
  `control_mode: ControlMode | None`. Engines without the capability ignore them and log it.
- Sub-clips: control video is continuous, first frame of clip N+1 is the last frame of clip N
  (first-frame chaining, which LTX-2 honours — unlike HuMo's reference).
- **Open implementation question (Phase 0):** the current engine uses diffusers
  `LTX2ImageToVideoPipeline` with a GGUF transformer. The documented IC-LoRA paths are ComfyUI and
  Lightricks' own `ltx_pipelines.ic_lora`; no official diffusers IC-LoRA example was found. Either
  diffusers supports it by the time this is built, or the LTX engine gains a second backend on
  Lightricks' pipeline code. Also to verify: IC-LoRA on the GGUF IQ4 quant, and VRAM with the
  extra reference tokens (reference can be half resolution).

## 7. Stage 5b — HuMo (lip-sync scenes)

HuMo's only conditions are text, reference image and audio, and the reference sets identity, not
the first frame. **It cannot follow the animatic's motion as shipped.** Options, best first:

1. **Prompt + reference from the animatic (Phase 1 default).** Reference = Stage 4 keyframe;
   video prompt generated from the shot spec (shot size, angle, camera move, action). Composition
   is approximate, motion is HuMo's own. Works today with no engine change. Adequate for
   performance shots, where the animatic mostly says "singer, this framing, this set".
2. **Guide-latent init (Phase 0 spike).** We own the HuMo sampler loop: VAE-encode a guide video,
   noise it to an intermediate sigma, denoise from there with audio + reference as usual. Guide =
   the LTX-2 restyle of the same scene (not the flat animatic — at usable strengths the flat shading
   would survive). Expected trade-off: low strength keeps layout but weak lip sync, high strength the
   reverse; may not have a usable middle. Doubles render cost on vocal scenes. Must be judged on
   draft/final presets, never preview.
3. **Lip-sync post on the LTX-2 restyle** (`docs/LIP_SYNC_POST.md`: LatentSync; InfiniteTalk's
   video-dubbing mode is a newer candidate). Animatic is followed exactly; lip sync is a face-region
   repaint. Realistic faces only for LatentSync.
4. **Wan2.2 S2V with `--pose_video`** — the one model found that takes audio *and* a pose video,
   i.e. the direct fit. Deferred: no new engines until LTX-2 + HuMo are reliable end to end.

## 8. Data model changes (all optional / defaulted — `scenes.json` backward compatible)

- `ProjectConfig.pipeline_mode: PipelineMode = STORYBOARD`; `ProjectConfig.animatic: AnimaticConfig`
  (preview size, default control mode, keyframe `t`, self-check on/off).
- `Scene`: `animatic_spec: str | None`, `animatic_clip: str | None`,
  `animatic_status: ApprovalStatus = PENDING`, `control_mode: ControlMode | None`.
- `SubClip`: `control_clips: dict[str, str] | None`.
- New enums `PipelineMode`, `ControlMode` (`depth | pose | canny | union`).
- New `JobKind`s: `GENERATE_STORY`, `GENERATE_ANIMATIC`, `REVISE_ANIMATIC`, `RENDER_ANIMATIC`,
  `RENDER_CONTROL`.
- Project dirs (`utils/paths.py`): `animatic/`, `animatic/control/`, `story.json`.

## 9. API and CLI

All job-shaped, structured errors, logic in core modules (`animatic/`, `intake/story.py`):

| Endpoint | Purpose |
|---|---|
| `POST /api/story/generate` → job | Build treatment + scene beats |
| `GET/PUT /api/story` | Read / edit story |
| `POST /api/animatic/generate` → job | Author specs (all or `scene_ids`) |
| `GET/PUT /api/scenes/{id}/animatic` | Read / replace a spec (validated) |
| `POST /api/scenes/{id}/animatic/revise` → job | Text instruction → patched spec |
| `POST /api/animatic/render` → job | Render review clips and/or control passes |
| `POST /api/scenes/{id}/animatic/approve` | Set `animatic_status` |

CLI: `musicvision story`, `musicvision animatic [--scene ID] [--render-only]`,
`musicvision animatic-revise --scene ID --instruction "..."`. `generate-images` and
`generate-video` pick up animatic inputs automatically when `pipeline_mode == animatic`.

## 10. Phases

| Phase | Deliverable | Exit test |
|---|---|---|
| **0 — Spikes** | (a) LTX-2 IC-LoRA on our stack from a hand-built blockout clip: depth vs pose vs union. (b) HuMo guide-latent init at 3–4 strengths, draft preset. (c) Qwen authoring 10 shot specs from real scenes. | (a) restyle follows camera + blocking on the 5090 within budget; (c) ≥8/10 valid after repair. (b) decides §7 option 2 vs 1. **(a) failing stops the project as specced.** |
| 1 — Spec + renderer | `ShotSpec` models, renderer bundle, Python driver, CLI render, animatic fallback in assembly | Hand-written specs → synced animatic cut of a full song |
| 2 — Story + authoring | `story.py`, `author.py`, revise, self-check | Song in → reviewable animatic out, no hand editing |
| 3 — GUI | Player, revise box, approvals, spec field editor | Full review loop without touching JSON |
| 4 — Look | Control-conditioned keyframes | Keyframes match animatic composition |
| 5 — LTX-2 restyle | Control inputs, registry capabilities, sub-clip chaining | Non-vocal scenes follow the animatic |
| 6 — HuMo | §7 option 1, plus option 2 if the spike passed | Vocal scenes render from animatic-derived inputs |
| Later | S2V pose control; free-form code layer; richer rigs and set templates | — |

## 11. Risks and open questions

- **HuMo cannot be motion-controlled** (§7). Vocal scenes will follow the animatic loosely unless
  the guide-latent spike works or a pose-capable audio model is added.
- **LTX-2 IC-LoRA integration path** is unverified on the diffusers + GGUF stack (§6).
- **Mannequin → pose control domain gap**: skeletons rendered from a rig are clean, but proportions
  and hand detail differ from DWPose output the LoRAs were trained on. Depth is the safer default.
- **Animation vocabulary ceiling**: closed vocabularies make the LLM reliable but cap expressiveness.
  Escape hatch (later): a `custom` layer holding LLM-written scene code, run in a sandboxed iframe
  with no network; best with the Anthropic backend.
- **Set/asset coverage**: needs a starter library of set templates and action clips (target ~12 sets,
  ~25 clips for Phase 1); quality of the animatic is bounded by it.
- **Headless WebGL in WSL2**: software rendering is fine for primitive scenes, but must be measured
  (budget: ≤50 ms per atlas frame at preview size).
- **Stylised (non-realistic) final looks**: the LTX-2 path is style-agnostic via LoRA + keyframe;
  HuMo and LatentSync are trained on real humans and are weaker on cartoon faces.

## 12. Testing

Unit (no GPU, no network, no browser): `ShotSpec` validation and schema round-trip; anchor → frame
resolution through `engine_registry` (HuMo 97-frame tail overlap, LTX 8n+1); author parse/repair/
fallback with a stubbed LLM; `scenes.json` back-compat; job handlers via gated handlers.
Renderer: `vitest` for interpolation and determinism (same spec + frame → identical pixels);
Playwright smoke test skipped when the `animatic` extra is absent.
Integration (`scripts/`): `test_vllm_prompts.py` extended with story + animatic prompts;
`test_gpu_pipeline.py --animatic` for control-guided LTX-2.
