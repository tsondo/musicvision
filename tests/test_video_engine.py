"""Tests for the HuMo video engine."""

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch", reason="torch required for video engine tests")

from musicvision.models import (
    HumoConfig,
    HumoTier,
)
from musicvision.utils.gpu import DeviceMap
from musicvision.video.factory import create_video_engine
from musicvision.video.humo_engine import (
    MAX_DURATION,
    HumoEngine,
    HumoInput,
    HumoOutput,
    _save_frames_as_mp4_ffmpeg,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cpu_device_map():
    cpu = torch.device("cpu")
    return DeviceMap(
        dit_device=cpu,
        encoder_device=cpu,
        vae_device=cpu,
        offload_device=cpu,
    )


@pytest.fixture
def default_config():
    return HumoConfig()


@pytest.fixture
def preview_config():
    return HumoConfig(
        tier=HumoTier.PREVIEW,
        resolution="480p",
        denoising_steps=30,
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Sub-clip suffixes
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# HumoInput / HumoOutput
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class TestFactory:
    def test_creates_humo_engine(self, cpu_device_map, default_config):
        engine = create_video_engine(default_config, cpu_device_map)
        assert isinstance(engine, HumoEngine)

    def test_creates_with_preview_tier(self, cpu_device_map, preview_config):
        engine = create_video_engine(preview_config, cpu_device_map)
        assert isinstance(engine, HumoEngine)
        assert engine.config.tier == HumoTier.PREVIEW
        assert engine.config.model_size == "1.7B"


# ---------------------------------------------------------------------------
# Engine lifecycle
# ---------------------------------------------------------------------------


class TestEngineLifecycle:
    def test_not_loaded_initially(self, cpu_device_map, default_config):
        engine = HumoEngine(default_config, cpu_device_map)
        assert engine._bundle is None

    def test_generate_before_load_raises(self, cpu_device_map, default_config):
        engine = HumoEngine(default_config, cpu_device_map)
        inp = HumoInput(
            text_prompt="test",
            reference_image=Path("/ref.png"),
            audio_segment=Path("/seg.wav"),
            output_path=Path("/out.mp4"),
        )
        with pytest.raises(RuntimeError, match="load"):
            engine.generate(inp)

    def test_generate_scene_before_load_raises(self, cpu_device_map, default_config):
        engine = HumoEngine(default_config, cpu_device_map)
        with pytest.raises(RuntimeError, match="load"):
            engine.generate_scene(
                text_prompt="test",
                reference_image=Path("/ref.png"),
                audio_segment=Path("/seg.wav"),
                output_dir=Path("/clips"),
                scene_id="scene_001",
                duration=3.0,
            )

    def test_unload_when_not_loaded_is_safe(self, cpu_device_map, default_config):
        engine = HumoEngine(default_config, cpu_device_map)
        engine.unload()  # should not raise


# ---------------------------------------------------------------------------
# HumoConfig
# ---------------------------------------------------------------------------


class TestHumoConfig:

    @pytest.mark.parametrize(("res", "wh"), [("720p", (1280, 720)), ("544p", (960, 544)), ("480p", (832, 480))])
    def test_resolution(self, res, wh):
        cfg = HumoConfig(resolution=res)
        assert (cfg.width, cfg.height) == wh



# ---------------------------------------------------------------------------
# Generate scene splitting
# ---------------------------------------------------------------------------


class TestGenerateScene:
    def test_short_scene_single_clip(self, tmp_path, cpu_device_map, default_config):
        """Short scene (<3.88s) → single clip, no splitting."""
        engine = HumoEngine(default_config, cpu_device_map)
        engine._bundle = MagicMock()  # pretend loaded

        mock_result = HumoOutput(
            video_path=tmp_path / "scene_001.mp4",
            frames_generated=50,
            duration_seconds=2.0,
        )

        with patch.object(engine, "generate", return_value=mock_result) as mock_gen:
            results = engine.generate_scene(
                text_prompt="test",
                reference_image=tmp_path / "ref.png",
                audio_segment=tmp_path / "seg.wav",
                output_dir=tmp_path,
                scene_id="scene_001",
                duration=2.0,
            )

        assert len(results) == 1
        assert results[0] is mock_result
        mock_gen.assert_called_once()

    def test_long_scene_splits(self, tmp_path, cpu_device_map, default_config):
        """Long scene (8s) → 3 sub-clips."""
        engine = HumoEngine(default_config, cpu_device_map)
        engine._bundle = MagicMock()  # pretend loaded

        duration = 8.0
        expected_clips = math.ceil(duration / MAX_DURATION)  # 3

        # The engine expects pre-sliced sub-clip audio files
        seg_dir = tmp_path
        for i in range(expected_clips):
            sub_audio = seg_dir / f"scene_001_sub_{i:02d}.wav"
            sub_audio.write_bytes(b"fake")

        call_count = 0
        def mock_generate(inp):
            nonlocal call_count
            call_count += 1
            return HumoOutput(
                video_path=inp.output_path,
                frames_generated=97,
                duration_seconds=MAX_DURATION,
            )

        with patch.object(engine, "generate", side_effect=mock_generate):
            results = engine.generate_scene(
                text_prompt="test",
                reference_image=tmp_path / "ref.png",
                audio_segment=tmp_path / "seg.wav",
                output_dir=tmp_path,
                scene_id="scene_001",
                duration=duration,
            )

        assert len(results) == expected_clips
        assert call_count == expected_clips

        # Check output filenames have sub-clip suffixes
        assert "scene_001_a" in results[0].video_path.name
        assert "scene_001_b" in results[1].video_path.name
        assert "scene_001_c" in results[2].video_path.name


# ---------------------------------------------------------------------------
# Save frames helper
# ---------------------------------------------------------------------------


class TestSaveFrames:
    @patch("subprocess.Popen")
    def test_save_frames_calls_ffmpeg(self, mock_popen, tmp_path):
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.stdin = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_popen.return_value = mock_proc

        frames = torch.randint(0, 255, (10, 480, 832, 3), dtype=torch.uint8)
        output = tmp_path / "test.mp4"

        _save_frames_as_mp4_ffmpeg(frames, output, fps=25)

        mock_popen.assert_called_once()
        cmd = mock_popen.call_args[0][0]
        assert "ffmpeg" in cmd[0]
        assert "-r" in cmd
        assert "25" in cmd
        assert str(output) in cmd

    @patch("subprocess.Popen")
    def test_save_frames_ffmpeg_failure_raises(self, mock_popen, tmp_path):
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.stdin = MagicMock()
        mock_proc.stderr.read.return_value = b"error message"
        mock_popen.return_value = mock_proc

        frames = torch.randint(0, 255, (10, 480, 832, 3), dtype=torch.uint8)
        output = tmp_path / "test.mp4"

        with pytest.raises(RuntimeError, match="ffmpeg failed"):
            _save_frames_as_mp4_ffmpeg(frames, output)


class TestFrameAlignment:
    """#30: the VAE decodes 4k+1 frames; clips must still come out exactly as planned."""

    @pytest.mark.parametrize(("n", "up"), [(1, 1), (49, 49), (70, 73), (71, 73), (88, 89), (96, 97), (97, 97)])
    def test_round_up_to_4k1(self, n, up):
        from musicvision.video.humo_engine import _round_up_to_4k1

        assert _round_up_to_4k1(n) == up

    @pytest.mark.parametrize(
        ("audio_seconds", "planned"),
        [(71 / 25, 71), (3.52, 88), (55 * 1920 / 48000, 55), (97 / 25, 97)],  # 55 frames: float gives 55.000...01
    )
    def test_generate_samples_4k1_and_trims_to_plan(self, monkeypatch, tmp_path, audio_seconds, planned):
        import numpy as np

        import musicvision.video.humo_engine as he

        engine = object.__new__(he.HumoEngine)
        engine._bundle = object()
        engine.config = HumoConfig(seed=1)
        seen: dict = {}

        monkeypatch.setattr(he, "_audio_duration", lambda p: audio_seconds)
        monkeypatch.setattr(he, "_mux_clip_audio", lambda *a: None)
        monkeypatch.setattr(he, "_save_mp4", lambda frames, path, fps: seen.setdefault("saved", len(frames)))
        for name in ("_offload", "_reload"):
            monkeypatch.setattr(engine, name, lambda *a: None, raising=False)
        monkeypatch.setattr(engine, "_encode_text", lambda p: None, raising=False)
        monkeypatch.setattr(engine, "_encode_image", lambda p, n: seen.setdefault("image_n", n), raising=False)
        monkeypatch.setattr(engine, "_encode_audio", lambda p, n: seen.setdefault("audio_n", n), raising=False)
        monkeypatch.setattr(engine, "_denoise", lambda n_frames, **kw: n_frames, raising=False)
        monkeypatch.setattr(engine, "_decode_latent", lambda n: np.zeros((n, 2, 2, 3), np.uint8), raising=False)

        out = engine.generate(he.HumoInput("p", tmp_path / "r.png", tmp_path / "a.wav", tmp_path / "o.mp4"))
        sampled = he._round_up_to_4k1(planned)
        assert seen["image_n"] == seen["audio_n"] == sampled  # conditioned on the 4k+1 length
        assert seen["saved"] == out.frames_generated == planned  # but saved at exactly the plan


class TestFullLengthTail:
    """#30: a short last sub-clip is sampled over a full-length window and its tail is kept."""

    def _engine(self, monkeypatch, he, seen):
        engine = object.__new__(he.HumoEngine)
        engine._bundle = object()
        engine.config = HumoConfig(seed=1)
        monkeypatch.setattr(he, "_mux_clip_audio", lambda v, a: seen.setdefault("muxed", a))
        monkeypatch.setattr(he, "_save_mp4", lambda frames, path, fps: seen.setdefault("saved", frames))
        for name in ("_offload", "_reload"):
            monkeypatch.setattr(engine, name, lambda *a: None, raising=False)
        monkeypatch.setattr(engine, "_encode_text", lambda p: None, raising=False)
        monkeypatch.setattr(engine, "_encode_image", lambda p, n: None, raising=False)
        monkeypatch.setattr(engine, "_encode_audio", lambda p, n: seen.setdefault("audio", (p, n)), raising=False)
        monkeypatch.setattr(engine, "_denoise", lambda n_frames, **kw: n_frames, raising=False)
        return engine

    @pytest.mark.parametrize(("planned", "lead"), [(49, 48), (50, 47), (96, 1)])
    def test_generate_with_context_keeps_last_frames(self, monkeypatch, tmp_path, planned, lead):
        import numpy as np

        import musicvision.video.humo_engine as he

        seen: dict = {}
        engine = self._engine(monkeypatch, he, seen)
        sub, ctx = tmp_path / "sub.wav", tmp_path / "ctx.wav"
        monkeypatch.setattr(he, "_audio_duration", lambda p: (97 if p == ctx else planned) / 25)
        monkeypatch.setattr(engine, "_decode_latent", lambda n: np.arange(n), raising=False)

        out = engine.generate(he.HumoInput("p", tmp_path / "r.png", sub, tmp_path / "o.mp4", context_audio=ctx))

        assert seen["audio"] == (ctx, 97)  # sampled at full length on the context window
        assert list(seen["saved"]) == list(range(lead, 97))  # only the tail is kept
        assert out.frames_generated == planned
        assert seen["muxed"] == sub  # preview audio is the sub-clip's own slice

    @pytest.mark.parametrize(("counts", "expect_ctx"), [([97, 97, 49], True), ([97, 97], False)])
    def test_generate_scene_gives_only_a_short_last_subclip_context(self, monkeypatch, tmp_path, counts, expect_ctx):
        import musicvision.video.humo_engine as he

        engine = object.__new__(he.HumoEngine)
        engine._bundle = object()
        engine.config = HumoConfig(seed=1)
        subs = []
        for i in range(len(counts)):
            subs.append(tmp_path / f"s_sub_{i:02d}.wav")
            subs[-1].touch()
        sliced: list = []
        monkeypatch.setattr(he, "_audio_duration", lambda p: sum(counts) / 25)
        monkeypatch.setattr(
            "musicvision.utils.audio.slice_audio", lambda src, out, start, end, **kw: sliced.append((start, end)),
        )
        inputs: list = []
        monkeypatch.setattr(
            engine, "generate", lambda inp: inputs.append(inp) or he.HumoOutput(inp.output_path, 0, 0.0), raising=False,
        )

        engine.generate_scene("p", tmp_path / "r.png", tmp_path / "s.wav", tmp_path / "out", "s", sum(counts) / 25,
                              subclip_frame_counts=counts, subclip_audio_paths=subs)

        assert all(inp.context_audio is None for inp in inputs[:-1])
        assert (inputs[-1].context_audio is not None) == expect_ctx
        if expect_ctx:  # the scene's last 97 frames
            assert sliced == [((sum(counts) - 97) / 25, sum(counts) / 25)]

    def test_dissolve_is_off_by_default(self):
        assert HumoConfig().tail_dissolve_frames == 0

    def test_generate_returns_lead_in_frames_for_dissolve(self, monkeypatch, tmp_path):
        import numpy as np

        import musicvision.video.humo_engine as he

        seen: dict = {}
        engine = self._engine(monkeypatch, he, seen)
        sub, ctx = tmp_path / "sub.wav", tmp_path / "ctx.wav"
        monkeypatch.setattr(he, "_audio_duration", lambda p: (97 if p == ctx else 49) / 25)
        monkeypatch.setattr(engine, "_decode_latent", lambda n: np.arange(n), raising=False)

        out = engine.generate(he.HumoInput(
            "p", tmp_path / "r.png", sub, tmp_path / "o.mp4", context_audio=ctx, dissolve_frames=8, keep_frames=True,
        ))
        assert list(out.lead_in) == list(range(40, 48))  # the 8 frames just before the kept tail
        assert list(out.frames) == list(range(48, 97))

    def test_dissolve_clip_end_blends_only_the_last_frames(self, monkeypatch, tmp_path):
        import numpy as np

        import musicvision.video.humo_engine as he

        saved: dict = {}
        monkeypatch.setattr(he, "_save_mp4", lambda frames, path, fps: saved.setdefault("frames", frames))
        monkeypatch.setattr(he, "_mux_clip_audio", lambda v, a: saved.setdefault("audio", a))
        prev = np.zeros((10, 1, 1, 3), np.uint8)
        lead = np.full((4, 1, 1, 3), 100, np.uint8)

        he._dissolve_clip_end(tmp_path / "d.mp4", prev, lead, tmp_path / "d.wav")

        assert saved["frames"][:, 0, 0, 0].tolist() == [0] * 6 + [20, 40, 60, 80]  # ramps toward the next take
        assert prev.max() == 0  # caller's frames untouched
        assert saved["audio"] == tmp_path / "d.wav"

    @pytest.mark.parametrize(("dissolve", "counts", "expect"), [(8, [97, 97, 49], True), (0, [97, 97, 49], False),
                                                               (8, [97, 97], False)])
    def test_generate_scene_dissolves_previous_clip_only_when_enabled(
        self, monkeypatch, tmp_path, dissolve, counts, expect,
    ):
        import musicvision.video.humo_engine as he

        engine = object.__new__(he.HumoEngine)
        engine._bundle = object()
        engine.config = HumoConfig(seed=1, tail_dissolve_frames=dissolve)
        subs = [tmp_path / f"s_sub_{i:02d}.wav" for i in range(len(counts))]
        for s in subs:
            s.touch()
        monkeypatch.setattr(he, "_audio_duration", lambda p: sum(counts) / 25)
        monkeypatch.setattr("musicvision.utils.audio.slice_audio", lambda *a, **kw: None)
        calls: list = []
        monkeypatch.setattr(he, "_dissolve_clip_end", lambda video, frames, lead, audio: calls.append((video, audio)))

        def fake_generate(inp):
            return he.HumoOutput(
                inp.output_path, 0, 0.0,
                frames="F" if inp.keep_frames else None,
                lead_in="L" if inp.dissolve_frames else None,
            )

        monkeypatch.setattr(engine, "generate", fake_generate, raising=False)
        outs = engine.generate_scene("p", tmp_path / "r.png", tmp_path / "s.wav", tmp_path / "out", "s",
                                     sum(counts) / 25, subclip_frame_counts=counts, subclip_audio_paths=subs)

        assert calls == ([(outs[-2].video_path, subs[-2])] if expect else [])
        assert all(o.frames is None and o.lead_in is None for o in outs)  # nothing held after the scene


class TestVocalStemConditioning:
    """HuMo listens to the separated vocal stem; the clip keeps the full mix."""

    def _scene_engine(self, he, **config):
        engine = object.__new__(he.HumoEngine)
        engine._bundle = object()
        engine.config = HumoConfig(seed=1, **config)
        return engine

    def test_generate_encodes_stem_but_muxes_and_sizes_from_the_mix(self, monkeypatch, tmp_path):
        import numpy as np

        import musicvision.video.humo_engine as he

        seen: dict = {}
        engine = TestFullLengthTail()._engine(monkeypatch, he, seen)
        mix, stem = tmp_path / "mix.wav", tmp_path / "stem.wav"
        monkeypatch.setattr(he, "_audio_duration", lambda p: {mix: 60 / 25, stem: 97 / 25}[p])
        monkeypatch.setattr(engine, "_decode_latent", lambda n: np.arange(n), raising=False)

        out = engine.generate(he.HumoInput("p", tmp_path / "r.png", mix, tmp_path / "o.mp4", conditioning_audio=stem))

        assert seen["audio"][0] == stem
        assert seen["muxed"] == mix
        assert out.frames_generated == 60  # length comes from audio_segment

    def _run_scene(self, monkeypatch, tmp_path, he, engine, counts, vocal, durations=None):
        subs = [tmp_path / f"s_sub_{i:02d}.wav" for i in range(len(counts))]
        for s in subs:
            s.touch()
        total = sum(counts) / 25
        monkeypatch.setattr(he, "_audio_duration", lambda p: (durations or {}).get(p, total))
        sliced: list = []
        monkeypatch.setattr(
            "musicvision.utils.audio.slice_audio",
            lambda src, out, start, end, **kw: sliced.append((src, out.name, round(start * 25), round(end * 25))),
        )
        inputs: list = []
        monkeypatch.setattr(
            engine, "generate", lambda inp: inputs.append(inp) or he.HumoOutput(inp.output_path, 0, 0.0), raising=False,
        )
        engine.generate_scene("p", tmp_path / "r.png", tmp_path / "s.wav", tmp_path / "out", "s", total,
                              subclip_frame_counts=counts, subclip_audio_paths=subs if len(counts) > 1 else None,
                              vocal_audio=vocal)
        return inputs, sliced

    def test_sub_clips_get_matching_stem_slices_and_tail_context_from_the_stem(self, monkeypatch, tmp_path):
        import musicvision.video.humo_engine as he

        stem = tmp_path / "s_vocal.wav"
        stem.touch()
        inputs, sliced = self._run_scene(monkeypatch, tmp_path, he, self._scene_engine(he), [97, 97, 49], stem)

        assert [i.conditioning_audio.name for i in inputs] == [f"s_sub_{k:02d}_vocal.wav" for k in range(3)]
        assert [i.audio_segment.name for i in inputs] == [f"s_sub_{k:02d}.wav" for k in range(3)]
        assert sliced == [
            (stem, "s_sub_00_vocal.wav", 0, 97),
            (stem, "s_sub_01_vocal.wav", 97, 194),
            (stem, "s_sub_02_vocal.wav", 194, 243),
            (stem, "s_sub_02_ctx.wav", 146, 243),  # full-length tail window, also from the stem
        ]

    def test_single_clip_scene_uses_the_stem(self, monkeypatch, tmp_path):
        import musicvision.video.humo_engine as he

        stem = tmp_path / "s_vocal.wav"
        stem.touch()
        inputs, _ = self._run_scene(monkeypatch, tmp_path, he, self._scene_engine(he), [60], stem)
        assert inputs[0].conditioning_audio == stem

    @pytest.mark.parametrize("case", ["disabled", "missing", "wrong_length", "none"])
    def test_falls_back_to_the_mix(self, monkeypatch, tmp_path, case):
        import musicvision.video.humo_engine as he

        stem = tmp_path / "s_vocal.wav"
        if case != "missing":
            stem.touch()
        engine = self._scene_engine(he, use_vocal_stem=(case != "disabled"))
        durations = {stem: 5.0} if case == "wrong_length" else None  # scene is 243 frames = 9.72 s
        inputs, sliced = self._run_scene(
            monkeypatch, tmp_path, he, engine, [97, 97, 49], None if case == "none" else stem, durations,
        )

        assert all(i.conditioning_audio is None for i in inputs)
        assert [s[0].name for s in sliced] == ["s.wav"]  # only the tail context, from the mix
