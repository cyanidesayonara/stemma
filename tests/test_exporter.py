"""Tests for the stem exporter."""

import os
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from src.exporter import (
    ExportWorker,
    StemExporter,
    _write_audio,
    audible_stems,
)
from src.separator import SAMPLE_RATE
from src.click_utils import generate_click, generate_count_in


@pytest.fixture
def stem_dir(tmp_path):
    """Create a directory with fake stem WAV files."""
    stems = tmp_path / "stems"
    stems.mkdir()

    sr = SAMPLE_RATE
    duration_frames = sr * 2  # 2 seconds

    for name, freq in (("vocals", 220), ("drums", 440), ("bass", 110), ("other", 660)):
        t = np.linspace(0, 2.0, duration_frames, dtype=np.float32)
        signal = 0.3 * np.sin(2 * np.pi * freq * t)
        stereo = np.column_stack([signal, signal])
        sf.write(str(stems / f"{name}.wav"), stereo, sr)

    return str(stems)


@pytest.fixture
def exporter(stem_dir):
    """Create a StemExporter pointed at the fake stems."""
    stem_paths = {}
    for name in ("vocals", "drums", "bass", "other"):
        stem_paths[name] = os.path.join(stem_dir, f"{name}.wav")
    return StemExporter(stem_paths)


class TestStemExporterInit:

    def test_init_stores_stem_paths(self, exporter):
        assert len(exporter.stem_paths) == 4
        assert "vocals" in exporter.stem_paths

    def test_available_stems(self, exporter):
        assert set(exporter.available_stems) == {"vocals", "drums", "bass", "other"}


class TestExportSingleStem:

    def test_export_single_stem_wav(self, exporter, tmp_path):
        out = str(tmp_path / "vocals_export.wav")
        exporter.export_stem("vocals", out)

        assert os.path.isfile(out)
        audio, sr = sf.read(out)
        assert sr == SAMPLE_RATE
        assert audio.ndim == 2
        assert audio.shape[1] == 2
        assert audio.shape[0] == SAMPLE_RATE * 2

    def test_export_stem_content_matches_source(self, exporter, tmp_path, stem_dir):
        out = str(tmp_path / "bass_export.wav")
        exporter.export_stem("bass", out)

        original, _ = sf.read(os.path.join(stem_dir, "bass.wav"), dtype="float32")
        exported, _ = sf.read(out, dtype="float32")
        assert np.allclose(original, exported, atol=1e-5)

    def test_export_nonexistent_stem_raises(self, exporter, tmp_path):
        out = str(tmp_path / "nope.wav")
        with pytest.raises(KeyError):
            exporter.export_stem("guitar", out)

    def test_export_creates_parent_directory(self, exporter, tmp_path):
        out = str(tmp_path / "nested" / "deep" / "vocals.wav")
        exporter.export_stem("vocals", out)
        assert os.path.isfile(out)


class TestExportMix:

    def test_export_mix_all_stems(self, exporter, tmp_path):
        out = str(tmp_path / "full_mix.wav")
        exporter.export_mix(out)

        assert os.path.isfile(out)
        audio, sr = sf.read(out)
        assert sr == SAMPLE_RATE
        assert audio.ndim == 2
        assert audio.shape[0] == SAMPLE_RATE * 2

    def test_export_mix_subset(self, exporter, tmp_path):
        out = str(tmp_path / "no_vocals.wav")
        exporter.export_mix(out, stem_names=["drums", "bass", "other"])

        audio, sr = sf.read(out, dtype="float32")
        assert sr == SAMPLE_RATE

        # Should not contain the vocals frequency component.
        # Just verify it has audio content.
        assert np.max(np.abs(audio)) > 0.1

    def test_export_mix_with_muted(self, exporter, tmp_path):
        out = str(tmp_path / "muted_mix.wav")
        exporter.export_mix(out, muted_stems={"vocals"})

        full_out = str(tmp_path / "full.wav")
        exporter.export_mix(full_out)

        muted, _ = sf.read(out, dtype="float32")
        full, _ = sf.read(full_out, dtype="float32")

        # Muted mix should have lower energy.
        assert np.sum(muted ** 2) < np.sum(full ** 2)

    def test_export_mix_empty_raises(self, exporter, tmp_path):
        out = str(tmp_path / "empty.wav")
        with pytest.raises(ValueError):
            exporter.export_mix(out, stem_names=[])

    def test_export_mix_clips_output(self, exporter, tmp_path):
        out = str(tmp_path / "mix.wav")
        exporter.export_mix(out)

        audio, _ = sf.read(out, dtype="float32")
        assert np.max(audio) <= 1.0
        assert np.min(audio) >= -1.0

    def test_export_mix_creates_parent_directory(self, exporter, tmp_path):
        out = str(tmp_path / "nested" / "mix.wav")
        exporter.export_mix(out)
        assert os.path.isfile(out)

    def test_export_mix_with_volumes(self, exporter, tmp_path):
        full_out = str(tmp_path / "full.wav")
        exporter.export_mix(full_out)

        half_out = str(tmp_path / "half.wav")
        volumes = {"vocals": 0.5, "drums": 0.5, "bass": 0.5, "other": 0.5}
        exporter.export_mix(half_out, volumes=volumes)

        full, _ = sf.read(full_out, dtype="float32")
        half, _ = sf.read(half_out, dtype="float32")

        # Half-volume mix should have ~25% the energy of full mix
        full_energy = np.sum(full ** 2)
        half_energy = np.sum(half ** 2)
        assert half_energy < full_energy * 0.5


def _impulse_dir(tmp_path, lengths):
    """Write stereo WAVs holding a constant 0.1 signal of given lengths."""
    d = tmp_path / "impulse"
    d.mkdir()
    paths = {}
    for name, n in lengths.items():
        data = np.full((n, 2), 0.1, dtype=np.float32)
        path = str(d / f"{name}.wav")
        sf.write(path, data, SAMPLE_RATE, subtype="FLOAT")
        paths[name] = path
    return paths


class TestAudibleStems:
    """audible_stems() mirrors the player's active-stem rule."""

    def test_no_mute_no_solo_all_audible(self):
        assert audible_stems(["a", "b"], set(), set()) == ["a", "b"]

    def test_muted_excluded(self):
        assert audible_stems(["a", "b"], {"a"}, set()) == ["b"]

    def test_solo_keeps_only_soloed(self):
        assert audible_stems(["a", "b", "c"], set(), {"b"}) == ["b"]

    def test_solo_overrides_mute_like_playback(self):
        # The player's callback uses the solo set alone when any stem is
        # soloed, so a soloed-and-muted stem is heard.
        assert audible_stems(["a", "b"], {"b"}, {"b"}) == ["b"]

    def test_zero_volume_is_not_audible(self):
        assert audible_stems(
            ["a", "b"], set(), set(), volumes={"a": 0.0}
        ) == ["b"]

    def test_all_muted_is_empty(self):
        assert audible_stems(["a", "b"], {"a", "b"}, set()) == []


class TestExportMixMatchesPlayback:
    """Export applies solo, volumes and nudge (#183)."""

    def test_solo_exports_only_soloed_stem(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"a": 1000, "b": 1000, "c": 1000})
        out = str(tmp_path / "solo.wav")
        StemExporter(paths).export_mix(out, soloed_stems={"b"})
        audio, _ = sf.read(out, dtype="float32")
        assert np.allclose(audio, 0.1, atol=1e-4)

    def test_all_muted_raises(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"a": 1000})
        with pytest.raises(ValueError):
            StemExporter(paths).export_mix(
                str(tmp_path / "x.wav"), muted_stems={"a"}
            )

    def test_stem_volumes_scale_mix(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"a": 1000, "b": 1000})
        out = str(tmp_path / "volumes.wav")
        StemExporter(paths).export_mix(out, volumes={"a": 1.0, "b": 0.5})
        audio, _ = sf.read(out, dtype="float32")
        # 0.1 * 1.0 + 0.1 * 0.5; the master volume is not applied.
        assert np.allclose(audio, 0.15, atol=1e-4)

    def test_nudge_shifts_take_later(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"take": SAMPLE_RATE})
        out = str(tmp_path / "nudged.wav")
        StemExporter(paths).export_mix(out, nudge_offsets={"take": 100.0})
        audio, _ = sf.read(out, dtype="float32")
        shift = int(0.1 * SAMPLE_RATE)
        assert audio.shape[0] == SAMPLE_RATE
        assert np.allclose(audio[:shift], 0.0)
        assert np.allclose(audio[shift:], 0.1, atol=1e-4)

    def test_negative_nudge_shifts_take_earlier(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"take": SAMPLE_RATE})
        out = str(tmp_path / "nudged.wav")
        StemExporter(paths).export_mix(out, nudge_offsets={"take": -100.0})
        audio, _ = sf.read(out, dtype="float32")
        shift = int(0.1 * SAMPLE_RATE)
        assert np.allclose(audio[:-shift], 0.1, atol=1e-4)
        assert np.allclose(audio[-shift:], 0.0)

    def test_nudge_applies_before_loop_region(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"take": SAMPLE_RATE})
        out = str(tmp_path / "region.wav")
        shift = int(0.1 * SAMPLE_RATE)
        StemExporter(paths).export_mix(
            out, nudge_offsets={"take": 100.0},
            start_frame=0, end_frame=2 * shift,
        )
        audio, _ = sf.read(out, dtype="float32")
        assert np.allclose(audio[:shift], 0.0)
        assert np.allclose(audio[shift:], 0.1, atol=1e-4)

    def test_mix_length_is_longest_stem(self, tmp_path):
        # Playback runs to the longest stem; a shorter first stem must
        # not truncate the rest of the mix.
        paths = _impulse_dir(tmp_path, {"a": 500, "b": 1000})
        out = str(tmp_path / "len.wav")
        StemExporter(paths).export_mix(out)
        audio, _ = sf.read(out, dtype="float32")
        assert audio.shape[0] == 1000
        assert np.allclose(audio[:500], 0.2, atol=1e-4)
        assert np.allclose(audio[500:], 0.1, atol=1e-4)


class TestExportWorkerForwardsState:

    def test_worker_passes_solo_and_nudge(self):
        exporter = MagicMock()
        worker = ExportWorker(
            exporter=exporter,
            output_path="out.wav",
            muted_stems={"a"},
            volumes={"b": 0.5},
            soloed_stems={"b"},
            nudge_offsets={"recording_take1": 20.0},
        )
        worker.run()
        kwargs = exporter.export_mix.call_args.kwargs
        assert kwargs["soloed_stems"] == {"b"}
        assert kwargs["muted_stems"] == {"a"}
        assert "master_volume" not in kwargs
        assert kwargs["nudge_offsets"] == {"recording_take1": 20.0}

    def test_worker_passes_pan_and_eq(self):
        exporter = MagicMock()
        worker = ExportWorker(
            exporter=exporter, output_path="out.wav", muted_stems=set(),
            volumes={}, pans={"a": 0.5}, eqs={"a": "eq"},
        )
        worker.run()
        kwargs = exporter.export_mix.call_args.kwargs
        assert kwargs["pans"] == {"a": 0.5}
        assert kwargs["eqs"] == {"a": "eq"}


class TestMP3Export:

    def test_export_stem_as_mp3(self, exporter, tmp_path):
        out = str(tmp_path / "vocals.mp3")
        exporter.export_stem("vocals", out)
        assert os.path.isfile(out)
        # MP3 files start with ID3 tag or MPEG sync word (0xff 0xfb/f3/f2).
        with open(out, "rb") as f:
            header = f.read(2)
        assert header == b"ID3" [:2] or header[0:1] == b"\xff"

    def test_export_mix_as_mp3(self, exporter, tmp_path):
        out = str(tmp_path / "mix.mp3")
        exporter.export_mix(out)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 1000  # Not trivially empty.

    def test_mp3_file_is_smaller_than_wav(self, exporter, tmp_path):
        wav_out = str(tmp_path / "mix.wav")
        mp3_out = str(tmp_path / "mix.mp3")
        exporter.export_mix(wav_out)
        exporter.export_mix(mp3_out)
        assert os.path.getsize(mp3_out) < os.path.getsize(wav_out)

    def test_write_audio_unsupported_format(self, tmp_path):
        audio = np.zeros((1000, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="Unsupported format"):
            _write_audio(str(tmp_path / "out.ogg"), audio, SAMPLE_RATE)

    def test_export_stem_mp3_creates_parent_directory(self, exporter, tmp_path):
        out = str(tmp_path / "nested" / "deep" / "vocals.mp3")
        exporter.export_stem("vocals", out)
        assert os.path.isfile(out)


class TestExportLoopRegion:
    """Tests for exporting a sub-region (A-B loop) of the mix."""

    def test_export_region_output_length(self, exporter, tmp_path):
        start = SAMPLE_RATE // 2  # 0.5s
        end = SAMPLE_RATE + SAMPLE_RATE // 2  # 1.5s
        out = str(tmp_path / "region.wav")
        exporter.export_mix(out, start_frame=start, end_frame=end)

        audio, sr = sf.read(out, dtype="float32")
        assert audio.shape[0] == end - start

    def test_export_region_start_only(self, exporter, tmp_path):
        start = SAMPLE_RATE  # 1.0s
        out = str(tmp_path / "from_1s.wav")
        exporter.export_mix(out, start_frame=start)

        audio, sr = sf.read(out, dtype="float32")
        expected_len = SAMPLE_RATE * 2 - start  # 2s total - 1s offset
        assert audio.shape[0] == expected_len

    def test_export_region_end_only(self, exporter, tmp_path):
        end = SAMPLE_RATE  # first 1.0s
        out = str(tmp_path / "first_1s.wav")
        exporter.export_mix(out, end_frame=end)

        audio, sr = sf.read(out, dtype="float32")
        assert audio.shape[0] == end

    def test_export_region_no_frames_gives_full(self, exporter, tmp_path):
        out = str(tmp_path / "full.wav")
        exporter.export_mix(out)

        audio, sr = sf.read(out, dtype="float32")
        assert audio.shape[0] == SAMPLE_RATE * 2

    def test_export_region_content_correct(self, exporter, tmp_path, stem_dir):
        full_out = str(tmp_path / "full.wav")
        exporter.export_mix(full_out)
        full, _ = sf.read(full_out, dtype="float32")

        start = SAMPLE_RATE // 4
        end = SAMPLE_RATE
        region_out = str(tmp_path / "region.wav")
        exporter.export_mix(region_out, start_frame=start, end_frame=end)
        region, _ = sf.read(region_out, dtype="float32")

        assert np.allclose(full[start:end], region, atol=1e-5)

    def test_export_region_with_muted(self, exporter, tmp_path):
        start = 0
        end = SAMPLE_RATE
        out = str(tmp_path / "muted_region.wav")
        exporter.export_mix(
            out, muted_stems={"vocals"}, start_frame=start, end_frame=end
        )

        audio, sr = sf.read(out, dtype="float32")
        assert audio.shape[0] == end - start
        assert np.max(np.abs(audio)) > 0.01

    def test_export_region_as_mp3(self, exporter, tmp_path):
        start = 0
        end = SAMPLE_RATE
        out = str(tmp_path / "region.mp3")
        exporter.export_mix(out, start_frame=start, end_frame=end)
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 100


class TestExportCountIn:
    """Tests for exporting with a count-in prepended."""

    def test_count_in_prepends_audio(self, exporter, tmp_path):
        out = str(tmp_path / "with_ci.wav")
        exporter.export_mix(
            out, count_in_beats=4, count_in_bpm=120.0, count_in_volume=0.5
        )

        audio, sr = sf.read(out, dtype="float32")
        beat_interval = int(60.0 / 120.0 * SAMPLE_RATE)
        ci_frames = 4 * beat_interval
        expected_total = SAMPLE_RATE * 2 + ci_frames
        assert audio.shape[0] == expected_total

    def test_count_in_zero_beats_no_change(self, exporter, tmp_path):
        out_no_ci = str(tmp_path / "no_ci.wav")
        exporter.export_mix(out_no_ci, count_in_beats=0)

        out_plain = str(tmp_path / "plain.wav")
        exporter.export_mix(out_plain)

        a, _ = sf.read(out_no_ci, dtype="float32")
        b, _ = sf.read(out_plain, dtype="float32")
        assert a.shape[0] == b.shape[0]
        assert np.allclose(a, b, atol=1e-6)

    def test_count_in_has_clicks(self, exporter, tmp_path):
        out = str(tmp_path / "ci.wav")
        exporter.export_mix(
            out, count_in_beats=2, count_in_bpm=120.0, count_in_volume=1.0
        )

        audio, sr = sf.read(out, dtype="float32")
        beat_interval = int(60.0 / 120.0 * SAMPLE_RATE)
        ci_region = audio[:2 * beat_interval]
        assert np.max(np.abs(ci_region)) > 0.1

    def test_count_in_combined_with_region(self, exporter, tmp_path):
        start = 0
        end = SAMPLE_RATE
        out = str(tmp_path / "ci_region.wav")
        exporter.export_mix(
            out,
            start_frame=start,
            end_frame=end,
            count_in_beats=4,
            count_in_bpm=120.0,
        )

        audio, sr = sf.read(out, dtype="float32")
        beat_interval = int(60.0 / 120.0 * SAMPLE_RATE)
        ci_frames = 4 * beat_interval
        region_frames = end - start
        assert audio.shape[0] == ci_frames + region_frames

    def test_count_in_as_mp3(self, exporter, tmp_path):
        out = str(tmp_path / "ci.mp3")
        exporter.export_mix(
            out, count_in_beats=4, count_in_bpm=120.0, count_in_volume=0.5
        )
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 100


class TestClickUtils:
    """Tests for the shared click generation utilities."""

    def test_generate_click_shape(self):
        click = generate_click(SAMPLE_RATE)
        assert click.ndim == 2
        assert click.shape[1] == 2
        expected_len = int(SAMPLE_RATE * 0.03)
        assert click.shape[0] == expected_len

    def test_generate_click_has_content(self):
        click = generate_click(SAMPLE_RATE)
        assert np.max(np.abs(click)) > 0.1

    def test_generate_count_in_length(self):
        ci = generate_count_in(4, 120.0, SAMPLE_RATE)
        beat_interval = int(60.0 / 120.0 * SAMPLE_RATE)
        assert ci.shape[0] == 4 * beat_interval

    def test_generate_count_in_has_clicks_at_beat_positions(self):
        ci = generate_count_in(4, 120.0, SAMPLE_RATE, volume=1.0)
        beat_interval = int(60.0 / 120.0 * SAMPLE_RATE)
        for beat in range(4):
            start = beat * beat_interval
            end = start + int(SAMPLE_RATE * 0.03)
            assert np.max(np.abs(ci[start:end])) > 0.1

    def test_generate_count_in_stereo(self):
        ci = generate_count_in(2, 120.0, SAMPLE_RATE)
        assert ci.ndim == 2
        assert ci.shape[1] == 2


def _broken_write(path, *args, **kwargs):
    """Stand-in writer that leaves a partial file and fails (disk full)."""
    with open(path, "wb") as fh:
        fh.write(b"partial")
    raise OSError(28, "No space left on device")


class TestAtomicExport:
    """A failed export never leaves a partial file at the destination."""

    @pytest.mark.parametrize("ext", [".wav", ".mp3"])
    def test_success_leaves_no_part_file(self, exporter, tmp_path, ext):
        out = tmp_path / "out" / f"mix{ext}"
        exporter.export_mix(str(out))
        assert out.is_file() and out.stat().st_size > 0
        assert [p.name for p in out.parent.iterdir()] == [out.name]

    @pytest.mark.parametrize("ext", [".wav", ".mp3"])
    def test_failed_write_keeps_previous_file(
        self, exporter, tmp_path, monkeypatch, ext,
    ):
        out = tmp_path / "out" / f"mix{ext}"
        out.parent.mkdir()
        out.write_bytes(b"previous export")
        monkeypatch.setattr("src.exporter._write_audio_to", _broken_write)
        with pytest.raises(OSError):
            exporter.export_mix(str(out))
        assert out.read_bytes() == b"previous export"
        assert [p.name for p in out.parent.iterdir()] == [out.name]

    def test_failed_stem_write_leaves_nothing(
        self, exporter, tmp_path, monkeypatch,
    ):
        out = tmp_path / "out" / "stem.wav"
        monkeypatch.setattr("src.exporter._write_audio_to", _broken_write)
        with pytest.raises(OSError):
            exporter.export_stem("vocals", str(out))
        assert list(out.parent.iterdir()) == []

    def test_unsupported_extension_writes_nothing(self, exporter, tmp_path):
        out = tmp_path / "out" / "mix.flac"
        with pytest.raises(ValueError):
            exporter.export_mix(str(out))
        assert not out.parent.exists() or list(out.parent.iterdir()) == []


class TestExportPanAndEq:
    """Export applies each stem's pan and EQ, as playback does (#310)."""

    def test_pan_balances_the_stem(self, tmp_path):
        paths = _impulse_dir(tmp_path, {"a": 1000, "b": 1000})
        out = str(tmp_path / "pan.wav")
        StemExporter(paths).export_mix(out, pans={"a": 1.0, "b": -0.5})
        audio, _ = sf.read(out, dtype="float32")
        # Left: a silent + b 0.1. Right: a 0.1 + b 0.05.
        assert np.allclose(audio[:, 0], 0.1, atol=1e-4)
        assert np.allclose(audio[:, 1], 0.15, atol=1e-4)

    def test_eq_shapes_the_stem_like_playback(self, tmp_path):
        from src.stem_tone import StemEq, shape_stem

        rng = np.random.default_rng(1)
        noise = (0.1 * rng.standard_normal((SAMPLE_RATE // 2, 2))).astype(
            np.float32,
        )
        path = str(tmp_path / "n.wav")
        sf.write(path, noise, SAMPLE_RATE, subtype="FLOAT")
        eq = StemEq(low=6.0, high=-6.0)
        out = str(tmp_path / "eq.wav")
        StemExporter({"n": path}).export_mix(out, eqs={"n": eq})
        audio, _ = sf.read(out, dtype="float32")
        expected = shape_stem(noise, SAMPLE_RATE, eq=eq)
        peak = max(1.0, float(np.max(np.abs(expected))))
        assert np.allclose(audio, expected / peak, atol=1e-4)
        assert not np.allclose(audio, noise, atol=1e-3)

    def test_loop_region_starts_with_the_filter_running(self, tmp_path):
        from src.stem_tone import StemEq

        paths = _impulse_dir(tmp_path, {"a": SAMPLE_RATE})
        out = str(tmp_path / "region.wav")
        StemExporter(paths).export_mix(
            out, eqs={"a": StemEq(low=-12.0)},
            start_frame=SAMPLE_RATE // 2, end_frame=SAMPLE_RATE // 2 + 100,
        )
        audio, _ = sf.read(out, dtype="float32")
        # A DC level under a -12 dB low shelf, settled: no start-up ramp.
        assert np.allclose(audio, 0.1 * 10 ** (-12 / 20), rtol=0.02)
