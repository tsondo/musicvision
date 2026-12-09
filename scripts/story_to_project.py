#!/usr/bin/env python
"""
Experiment: build a MusicVision project from a story text instead of a song.

The pipeline is timed by an audio track, so this script fakes one: the LLM
splits the story into visual beats, each beat becomes a scene whose length is a
whole number of full-length video clips, and a silent WAV of the total length
stands in for the song. Each scene's ``lyrics`` field carries its story beat,
which is what the image/video prompt generators read.

Usage:
    python scripts/story_to_project.py story.txt test_output/2026-12-09_1200_story --name "My Story"
    python scripts/story_to_project.py story.txt <dir> --no-llm     # one beat per paragraph
    python scripts/story_to_project.py story.txt <dir> --max-scenes 8

Then continue with the normal stages (generate-images, generate-video, assemble).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

from musicvision.engine_registry import frames_to_seconds, get_constraints
from musicvision.intake.pipeline import create_scenes_from_boundaries
from musicvision.llm import get_client, llm_available
from musicvision.models import (
    LtxVideoConfig,
    SceneAudioMode,
    SceneBoundary,
    SceneType,
    VideoEngineType,
    VideoType,
)
from musicvision.project import ProjectService

log = logging.getLogger("story_to_project")

STORY_BEATS_SYSTEM = """You are a film director breaking a short story into shots for a short film told purely in images
(no dialogue or narration is heard).
Choose the visual style that suits the story; do not default to an old silent-movie or black-and-white look.

Output ONLY a JSON object:
{
  "concept": "one sentence: what this film is",
  "visual_style": "one sentence: medium, look, lighting, era",
  "characters": [{"name": "...", "appearance": "age, build, face, hair, clothing — concrete and fixed"}],
  "beats": [{"section": "short label", "clips": 1, "text": "..."}]
}

Rules for beats:
- One beat = one shot: a single place, a single moment, and exactly ONE action that fits in 5-10 seconds.
  "Climbs the stairs and lights the lamp" is two beats (or drop one), never one.
- "text" says what the camera sees, present tense, 1-2 sentences. Name the characters in it.
  No dialogue, no inner thoughts, no narration — show them as visible action.
- "clips" is 1 for a brief moment, 2 for one that should linger (twice as long).
- Cover the whole story in order.
- At most {max_scenes} beats; merge or drop minor moments to fit."""


def _parse_json_object(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object in LLM response: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def beats_from_llm(story: str, max_scenes: int) -> dict:
    client = get_client()
    system = STORY_BEATS_SYSTEM.replace("{max_scenes}", str(max_scenes))
    return _parse_json_object(client.chat(system, f"Story:\n\n{story}"))


def beats_from_paragraphs(story: str, max_scenes: int) -> dict:
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", story) if p.strip()]
    return {"beats": [{"section": "", "clips": 1, "text": p} for p in paragraphs[:max_scenes]]}


def write_silence(path: Path, seconds: float) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
           "-t", f"{seconds:.3f}", str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("story", type=Path, help="Story text file")
    parser.add_argument("project", type=Path, help="Project directory to create (under test_output/)")
    parser.add_argument("--name", default=None, help="Project name (default: story file name)")
    parser.add_argument("--max-scenes", type=int, default=12, help="Upper limit on scenes (default 12)")
    parser.add_argument("--engine", default=VideoEngineType.LTX_VIDEO.value,
                        choices=[e.value for e in VideoEngineType],
                        help="Video engine (default ltx_video; use humo when a voice track must be lip-synced)")
    parser.add_argument("--no-llm", action="store_true", help="One beat per paragraph instead of LLM shot breakdown")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    story = args.story.read_text(encoding="utf-8").strip()
    if not story:
        sys.exit(f"Story file is empty: {args.story}")
    if args.project.exists() and any(args.project.iterdir()):
        sys.exit(f"Project directory already exists and is not empty: {args.project}")

    if args.no_llm:
        plan = beats_from_paragraphs(story, args.max_scenes)
    elif not llm_available():
        sys.exit("No LLM configured (see .env). Use --no-llm to split by paragraph.")
    else:
        plan = beats_from_llm(story, args.max_scenes)
    beats = [b for b in plan.get("beats", []) if str(b.get("text", "")).strip()][: args.max_scenes]
    if not beats:
        sys.exit("No story beats produced.")

    svc = ProjectService.create(args.project.resolve(), name=args.name or args.story.stem)
    config = svc.config
    config.video_engine = VideoEngineType(args.engine)
    constraints = get_constraints(config.video_engine.value)

    # Scene lengths are whole clips, so no scene ends in a short sub-clip.
    # LTX fits a lingering beat in one longer generation; HuMo needs two full clips.
    if config.video_engine == VideoEngineType.LTX_VIDEO:
        short_frames = config.ltx_video.num_frames
        long_frames = min(LtxVideoConfig.snap_frames(2 * short_frames), constraints.max_frames)
    else:
        short_frames = constraints.max_frames
        long_frames = 2 * constraints.max_frames
    boundaries: list[SceneBoundary] = []
    frame = 0
    for beat in beats:
        start = frame
        frame += long_frames if beat.get("clips") == 2 else short_frames
        boundaries.append(SceneBoundary(
            time_start=frames_to_seconds(start, constraints.fps),
            time_end=frames_to_seconds(frame, constraints.fps),
            section=str(beat.get("section", "")),
            type=SceneType.VOCAL,  # so the prompt generators read the beat text
        ))
    duration = frames_to_seconds(frame, constraints.fps)

    silence = svc.paths.input_dir / "silence.wav"
    write_silence(silence, duration)
    (svc.paths.input_dir / "story.txt").write_text(story + "\n", encoding="utf-8")

    characters = "; ".join(
        f"{c.get('name', '?')} — {c.get('appearance', '')}" for c in plan.get("characters", []) if isinstance(c, dict)
    )
    concept = (
        "A short film telling a story in images, NOT a music video: there is no song, no singer and no stage. "
        "Each scene's 'Lyrics' field is the story beat that the scene must show. "
        + str(plan.get("concept", ""))
    ).strip()
    if characters:
        concept += f" Characters (keep their appearance identical in every scene): {characters}."

    config.video_type = VideoType.STORY
    config.style_sheet.concept = concept
    config.style_sheet.visual_style = str(plan.get("visual_style", ""))
    config.song.audio_file = f"input/{silence.name}"
    config.song.duration_seconds = duration
    config.song.analyzed = True
    svc.save_config()

    assignments = [{"line": str(b["text"]).strip(), "scene_indices": [i]} for i, b in enumerate(beats)]
    scene_list, _ = create_scenes_from_boundaries(svc, boundaries, lyrics_assignments=assignments)
    for scene in scene_list.scenes:
        scene.lip_sync = False
        if config.video_engine == VideoEngineType.LTX_VIDEO:
            # The "song" is silence, so let each clip's LTX-generated sound play instead.
            scene.audio_mode = SceneAudioMode.GENERATED_ONLY
    svc.save_scenes()

    total_clips = sum(-(-(b.time_end - b.time_start) * constraints.fps // constraints.max_frames) for b in boundaries)
    print(f"\nProject: {svc.paths.root}")
    print(f"{len(scene_list.scenes)} scenes, {int(total_clips)} clips, {duration:.1f}s ({constraints.name})\n")
    if characters:
        print(f"Characters: {characters}\n")
    for scene in scene_list.scenes:
        print(f"  {scene.id}  {scene.time_start:6.2f}-{scene.time_end:6.2f}  {scene.lyrics}")


if __name__ == "__main__":
    main()
