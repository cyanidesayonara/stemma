"""Tests for the stem separation engine."""

import json
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.separator import (
    HOP_LENGTH,
    NFFT,
    SAMPLE_RATE,
    SEGMENT_SAMPLES,
    STEMS_4,
    STEMS_6,
    SeparatorWorker,
    available_memory_bytes,
    estimate_separation_memory,
)


class TestSeparatorConstants:
    """Verify module-level constants are correctly defined."""

    def test_sample_rate(self):
        assert SAMPLE_RATE == 44100

    def test_nfft(self):
        assert NFFT == 4096

    def test_hop_length(self):
        assert HOP_LENGTH == 1024

    def test_segment_samples(self):
        assert SEGMENT_SAMPLES == 343980

    def test_stems_4(self):
        assert STEMS_4 == ("drums", "bass", "other", "vocals")

    def test_stems_6(self):
        assert STEMS_6 == ("drums", "bass", "other", "vocals", "guitar", "piano")


class TestSeparatorWorkerInit:
    """Verify SeparatorWorker initialisation and properties."""

    def test_default_is_4_stem(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        assert worker.stems == STEMS_4

    def test_6_stem_flag(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
            is_6_stem=True,
        )
        assert worker.stems == STEMS_6

    def test_cancel_sets_flag(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        assert not worker._is_cancelled
        worker.cancel()
        assert worker._is_cancelled


class TestSeparatorWorkerLoadAudio:
    """Verify audio loading logic."""

    def test_load_valid_file(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        audio, sr = worker._load_audio()
        assert sr == 44100
        assert audio.shape[0] == 2  # stereo
        assert audio.shape[1] == 44100  # 1 second
        assert audio.dtype == np.float32

    def test_load_missing_file_raises(self, tmp_dir):
        worker = SeparatorWorker(
            input_path="/nonexistent/audio.wav",
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        with pytest.raises(FileNotFoundError, match="Input audio file not found"):
            worker._load_audio()

    def test_load_mono_becomes_2d(self, tmp_dir):
        """Mono files should still produce a (channels, samples) array."""
        mono_path = os.path.join(tmp_dir, "mono.wav")
        mono = np.zeros((44100,), dtype=np.float32)
        sf.write(mono_path, mono, 44100)

        worker = SeparatorWorker(
            input_path=mono_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        audio, sr = worker._load_audio()
        assert audio.ndim == 2
        # The model is stereo-only; mono is duplicated at load time.
        assert audio.shape[0] == 2


class TestSeparatorResample:
    """Verify audio resampling logic."""

    def test_no_resample_when_same_rate(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        audio = np.random.randn(2, 44100).astype(np.float32)
        result = worker._resample(audio, 44100)
        np.testing.assert_array_equal(result, audio)

    def test_resample_from_48khz(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        # 1 second of audio at 48kHz.
        audio = np.random.randn(2, 48000).astype(np.float32)
        result = worker._resample(audio, 48000)
        assert result.shape[0] == 2
        # 48000 samples at 48kHz -> 44100 samples at 44.1kHz.
        assert result.shape[1] == 44100

    def test_resample_preserves_channels(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        audio = np.random.randn(2, 22050).astype(np.float32)
        result = worker._resample(audio, 22050)
        assert result.shape[0] == 2


class TestSegmentedOverlapAdd:
    """Exercise multi-chunk reconstruction without a real ONNX model."""

    def test_fake_session_reconstructs_across_overlapping_seams(
        self, tmp_dir, sample_audio_path, monkeypatch
    ):
        class FakeSession:
            def __init__(self):
                self.calls = 0

            def get_providers(self):
                return ["CPUExecutionProvider"]

            def run(self, _outputs, feeds):
                self.calls += 1
                segment = feeds["input"][0]
                temporal = np.repeat(
                    (segment / len(STEMS_4))[np.newaxis, np.newaxis],
                    len(STEMS_4),
                    axis=1,
                )
                spectral = np.zeros(
                    (1, len(STEMS_4), 4, 1, 1),
                    dtype=np.float32,
                )
                return [spectral, temporal.astype(np.float32)]

        monkeypatch.setattr("src.separator.SEGMENT_SAMPLES", 16)
        t = np.linspace(0.0, 3.5 * np.pi, 40, dtype=np.float32)
        mono = (0.25 + np.sin(t)).astype(np.float32)
        audio = np.stack([mono, mono * 0.5])
        assert np.all(np.abs(audio[:, 0]) > 0.1)
        assert np.all(np.abs(audio[:, -1]) > 0.1)
        session = FakeSession()
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        monkeypatch.setattr(worker, "_load_audio", lambda: (audio, SAMPLE_RATE))
        monkeypatch.setattr(worker, "_resample", lambda data, _sr: data)
        monkeypatch.setattr(worker, "_create_session", lambda: session)
        monkeypatch.setattr(
            worker,
            "_compute_stft_cac",
            lambda _segment: np.zeros((4, 1, 1), dtype=np.float32),
        )
        monkeypatch.setattr(
            worker,
            "_compute_istft_cac",
            lambda _spec, length: np.zeros((2, length), dtype=np.float32),
        )
        monkeypatch.setattr(worker, "_post_process", lambda stems: stems)

        saved = {}

        def save_stems(stems):
            saved["stems"] = stems
            return {name: f"{name}.wav" for name in STEMS_4}

        monkeypatch.setattr(worker, "_save_stems", save_stems)
        progress = []
        completed = []
        errors = []
        worker.progress.connect(lambda pct, text: progress.append((pct, text)))
        worker.finished.connect(completed.append)
        worker.error.connect(errors.append)

        worker.run()

        separated = saved["stems"]
        reconstructed = separated.sum(axis=0)
        assert session.calls > 1
        assert separated.shape == (len(STEMS_4), 2, audio.shape[1])
        assert np.all(np.isfinite(separated))
        np.testing.assert_allclose(reconstructed, audio, atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(reconstructed[:, 0], audio[:, 0], atol=1e-6)
        np.testing.assert_allclose(
            reconstructed[:, -1],
            audio[:, -1],
            atol=1e-6,
        )
        for seam in (8, 16, 24):
            np.testing.assert_allclose(
                reconstructed[:, seam - 1:seam + 1],
                audio[:, seam - 1:seam + 1],
                atol=1e-6,
                rtol=1e-6,
            )
        assert not errors
        assert progress[-1] == (100, "Done")
        assert len(completed) == 1


class TestSeparatorCreateSession:
    """Verify ONNX session creation."""

    def test_missing_model_raises(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="/nonexistent/model.onnx",
        )
        with pytest.raises(FileNotFoundError, match="ONNX model file not found"):
            worker._create_session()

    @patch("onnxruntime.get_available_providers")
    @patch("onnxruntime.InferenceSession")
    def test_tries_dml_then_falls_back_to_cpu_when_dml_fails(
        self, mock_infer, mock_providers, tmp_dir, sample_audio_path
    ):
        model_path = os.path.join(tmp_dir, "model.onnx")
        with open(model_path, "wb") as f:
            f.write(b"x")

        mock_providers.return_value = [
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        cpu_session = MagicMock()

        def side_effect(*_a, **kw):
            prov = kw.get("providers", ())
            if prov and prov[0] == "DmlExecutionProvider":
                raise RuntimeError(
                    "ONNXRuntimeError : 6 : RUNTIME_EXCEPTION : init failed"
                )
            return cpu_session

        mock_infer.side_effect = side_effect
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path=model_path,
        )
        sess = worker._create_session()
        assert sess is cpu_session
        assert mock_infer.call_count == 2
        assert mock_infer.call_args_list[0][1]["providers"] == [
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ]
        assert mock_infer.call_args_list[1][1]["providers"] == [
            "CPUExecutionProvider",
        ]

    @patch("onnxruntime.get_available_providers")
    @patch("onnxruntime.InferenceSession")
    def test_cpu_only_when_dml_not_available(
        self, mock_infer, mock_providers, tmp_dir, sample_audio_path
    ):
        model_path = os.path.join(tmp_dir, "model.onnx")
        with open(model_path, "wb") as f:
            f.write(b"x")

        mock_providers.return_value = ["CPUExecutionProvider"]
        cpu_session = MagicMock()
        mock_infer.return_value = cpu_session
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path=model_path,
        )
        sess = worker._create_session()
        assert sess is cpu_session
        mock_infer.assert_called_once()
        assert mock_infer.call_args[1]["providers"] == ["CPUExecutionProvider"]


class TestSeparatorSTFT:
    """Verify STFT complex-as-channels computation."""

    def test_stft_cac_output_shape(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        # Create a stereo signal of SEGMENT_SAMPLES length.
        audio = np.random.randn(2, SEGMENT_SAMPLES).astype(np.float32)
        result = worker._compute_stft_cac(audio)

        # Should have 4 channels: left_real, left_imag, right_real, right_imag.
        assert result.shape[0] == 4
        # Frequency bins should be NFFT // 2 = 2048.
        assert result.shape[1] == NFFT // 2
        # Time frames: for the model's fixed segment.
        assert result.shape[2] > 0
        assert result.dtype == np.float32

    def test_stft_cac_real_imag_split(self, tmp_dir, sample_audio_path):
        """Verify that the CaC channels contain real and imaginary parts."""
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        # Use a simple sine wave so we can verify non-zero values.
        t = np.linspace(0, 1, SAMPLE_RATE, dtype=np.float32)
        sine = np.sin(2 * np.pi * 440 * t)
        audio = np.stack([sine, sine])  # stereo

        # Pad to SEGMENT_SAMPLES.
        padded = np.pad(audio, ((0, 0), (0, SEGMENT_SAMPLES - SAMPLE_RATE)))
        result = worker._compute_stft_cac(padded)

        # Real and imaginary parts should not all be zero for a sine wave.
        assert np.any(result[0] != 0), "Left real should have non-zero values"
        assert np.any(result[1] != 0), "Left imag should have non-zero values"


class TestSeparatorISTFT:
    """Verify iSTFT reconstruction from CaC spectrogram."""

    def test_istft_output_shape(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        # Create a dummy CaC spectrogram with the right dimensions.
        time_frames = 336  # Matches model output shape.
        cac_spec = np.random.randn(4, NFFT // 2, time_frames).astype(np.float32)

        result = worker._compute_istft_cac(cac_spec, length=SEGMENT_SAMPLES)
        assert result.shape == (2, SEGMENT_SAMPLES)
        assert result.dtype == np.float32

    def test_stft_istft_roundtrip(self, tmp_dir, sample_audio_path):
        """Verify that STFT -> iSTFT approximately reconstructs the input."""
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        t = np.linspace(0, 1, SAMPLE_RATE, dtype=np.float32)
        sine = np.sin(2 * np.pi * 440 * t)
        audio = np.stack([sine, sine])

        # Pad to segment length.
        padded = np.pad(audio, ((0, 0), (0, SEGMENT_SAMPLES - SAMPLE_RATE)))

        # Forward STFT.
        cac = worker._compute_stft_cac(padded)

        # Inverse STFT.
        reconstructed = worker._compute_istft_cac(cac, length=SEGMENT_SAMPLES)

        # The roundtrip should be approximately equal (within floating point).
        # Only check the non-padded region for meaningful signal.
        np.testing.assert_allclose(
            reconstructed[:, :SAMPLE_RATE],
            padded[:, :SAMPLE_RATE],
            atol=1e-4,
            rtol=1e-4,
        )


class TestSeparatorSaveStems:
    """Verify stem file writing."""

    def test_saves_4_stems(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=os.path.join(tmp_dir, "output"),
            model_path="fake_model.onnx",
        )
        # Create dummy separated audio.
        separated = np.random.randn(4, 2, 44100).astype(np.float32)
        result = worker._save_stems(separated)

        assert len(result) == 4
        for stem_name in STEMS_4:
            assert stem_name in result
            assert os.path.isfile(result[stem_name])

            # Verify the file is valid audio.
            audio, sr = sf.read(result[stem_name])
            assert sr == 44100
            assert audio.shape == (44100, 2)
        marker = os.path.join(worker.output_dir, ".separation-complete.json")
        with open(marker, encoding="utf-8") as f:
            state = json.load(f)
        assert state == {
            "version": 1,
            "model": "htdemucs",
            "stems": list(STEMS_4),
        }
        assert not os.path.exists(marker + ".tmp")

    def test_saves_6_stems(self, tmp_dir, sample_audio_path):
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=os.path.join(tmp_dir, "output"),
            model_path="fake_model.onnx",
            is_6_stem=True,
        )
        separated = np.random.randn(6, 2, 44100).astype(np.float32)
        result = worker._save_stems(separated)

        assert len(result) == 6
        for stem_name in STEMS_6:
            assert stem_name in result
            assert os.path.isfile(result[stem_name])
        marker = os.path.join(worker.output_dir, ".separation-complete.json")
        with open(marker, encoding="utf-8") as f:
            state = json.load(f)
        assert state == {
            "version": 1,
            "model": "htdemucs_6s",
            "stems": list(STEMS_6),
        }

    def test_failed_stem_write_removes_stale_completion_marker(
        self, tmp_dir, sample_audio_path, monkeypatch,
    ):
        output_dir = os.path.join(tmp_dir, "output")
        os.makedirs(output_dir)
        marker = os.path.join(output_dir, ".separation-complete.json")
        with open(marker, "w", encoding="utf-8") as f:
            f.write("{}")
        worker = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=output_dir,
            model_path="fake_model.onnx",
        )
        separated = np.zeros((4, 2, 100), dtype=np.float32)
        real_write = sf.write
        calls = 0

        def fail_second_write(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("write failed")
            return real_write(*args, **kwargs)

        monkeypatch.setattr("src.separator.sf.write", fail_second_write)

        with pytest.raises(OSError, match="write failed"):
            worker._save_stems(separated)

        assert not os.path.exists(marker)


class TestMemoryEstimation:
    """Verify peak memory estimation helpers."""

    def test_6_stem_higher_than_4_stem(self):
        est4 = estimate_separation_memory(240.0, "htdemucs")
        est6 = estimate_separation_memory(240.0, "htdemucs_6s")
        assert est6 > est4

    def test_two_stem_models_need_less_than_four_stem(self):
        est4 = estimate_separation_memory(240.0, "htdemucs")
        assert estimate_separation_memory(240.0, "scnet_small") == est4
        assert estimate_separation_memory(240.0, "mdx_inst_hq3") < est4
        assert estimate_separation_memory(240.0, "roformer_vocals") < est4

    def test_counts_the_players_progressive_copy(self):
        """Four minutes of four stems: separator and player each hold all."""
        from src.separator import SAMPLE_RATE

        stem = 2 * int(SAMPLE_RATE * 240.0) * 4
        fixed = estimate_separation_memory(0.0, "htdemucs")
        assert estimate_separation_memory(240.0, "htdemucs") - fixed == (
            2 * stem + 4 * stem + 4 * stem
        )

    def test_every_model_has_a_profile_matching_its_stems(self):
        from src.separation_state import EXPECTED_STEMS
        from src.separator import _MEMORY_STEMS

        assert set(_MEMORY_STEMS) == set(EXPECTED_STEMS)
        for key, (_accumulated, outputs) in _MEMORY_STEMS.items():
            assert outputs == len(EXPECTED_STEMS[key]), key

    def test_unknown_model_is_estimated_as_the_largest(self):
        assert estimate_separation_memory(240.0, "future_model") == (
            estimate_separation_memory(240.0, "htdemucs_6s")
        )

    def test_longer_song_needs_more_memory(self):
        short = estimate_separation_memory(60.0, "htdemucs")
        long = estimate_separation_memory(600.0, "htdemucs")
        assert long > short

    def test_returns_positive_int(self):
        est = estimate_separation_memory(120.0, "htdemucs")
        assert isinstance(est, int)
        assert est > 0

    def test_available_memory_bytes_returns_int_or_none(self):
        result = available_memory_bytes()
        assert result is None or (isinstance(result, int) and result > 0)


def test_htdemucs_worker_uses_dml_sidecar_when_available(monkeypatch, tmp_path):
    """HTDemucs resolves a DirectML sidecar and asks create_onnx_session for GPU."""
    import src.separator as separator

    model_path = str(tmp_path / "htdemucs.onnx")
    sidecar_path = str(tmp_path / "htdemucs.dml.onnx")
    seen = {}

    def fake_prepare(path):
        assert path == model_path
        return sidecar_path

    def fake_create(path, use_gpu=True):
        seen["path"] = path
        seen["use_gpu"] = use_gpu
        return object()

    monkeypatch.setattr(separator, "prepare_htdemucs_dml_path", fake_prepare)
    monkeypatch.setattr(separator, "create_onnx_session", fake_create)
    worker = separator.SeparatorWorker(
        input_path=str(tmp_path / "in.wav"),
        output_dir=str(tmp_path / "out"),
        model_path=model_path,
    )
    worker._create_session()
    assert seen == {"path": sidecar_path, "use_gpu": True}


def test_htdemucs_worker_cleans_damaged_sidecar_and_retries_cpu(monkeypatch, tmp_path):
    """Corrupt .dml.onnx sidecar is deleted and retried against CPU before failing."""
    from src.import_messages import ModelDamagedError
    import src.separator as separator

    orig = tmp_path / "htdemucs.onnx"
    sidecar = tmp_path / "htdemucs.dml.onnx"
    orig.write_bytes(b"orig")
    sidecar.write_bytes(b"corrupt")

    calls = []
    cpu_session = object()

    def fake_create(path, use_gpu=True):
        calls.append((path, use_gpu))
        if path == str(sidecar):
            raise ModelDamagedError(path)
        return cpu_session

    monkeypatch.setattr(separator, "prepare_htdemucs_dml_path", lambda _p: str(sidecar))
    monkeypatch.setattr(separator, "create_onnx_session", fake_create)
    worker = separator.SeparatorWorker(
        input_path=str(tmp_path / "in.wav"),
        output_dir=str(tmp_path / "out"),
        model_path=str(orig),
    )
    assert worker._create_session() is cpu_session
    assert calls == [(str(sidecar), True), (str(orig), False)]
    assert not sidecar.exists()
    assert orig.exists()


def test_dml_pipeline_matches_cpu_and_handles_cancel(tmp_dir, sample_audio_path, monkeypatch):
    """DmlExecutionProvider overlaps post-processing bit-identically and stops cleanly on cancel."""
    import src.separator as separator

    class PipelineSession:
        def __init__(self, provider: str, cancel_on_call: int | None = None, worker=None):
            self._provider = provider
            self._cancel_on = cancel_on_call
            self._worker = worker
            self.calls = 0

        def get_providers(self):
            return [self._provider]

        def run(self, _outputs, feeds):
            self.calls += 1
            if self._cancel_on is not None and self.calls == self._cancel_on:
                self._worker.cancel()
            segment = feeds["input"][0]
            temporal = np.repeat(
                (segment / len(STEMS_4))[np.newaxis, np.newaxis],
                len(STEMS_4),
                axis=1,
            )
            spectral = np.zeros(
                (1, len(STEMS_4), 4, 1, 1),
                dtype=np.float32,
            )
            return [spectral, temporal.astype(np.float32)]

    monkeypatch.setattr(separator, "SEGMENT_SAMPLES", 16)
    t = np.linspace(0.0, 4.0 * np.pi, 48, dtype=np.float32)
    audio = np.stack([0.3 + np.sin(t), 0.2 + np.cos(t)])

    def make_worker():
        w = SeparatorWorker(
            input_path=sample_audio_path,
            output_dir=tmp_dir,
            model_path="fake_model.onnx",
        )
        monkeypatch.setattr(
            w,
            "_compute_stft_cac",
            lambda _seg: np.zeros((4, 1, 1), dtype=np.float32),
        )
        monkeypatch.setattr(
            w,
            "_compute_istft_cac",
            lambda _spec, length: np.zeros((2, length), dtype=np.float32),
        )
        return w

    cpu_worker = make_worker()
    dml_worker = make_worker()
    cpu_out = cpu_worker._run_segmented_inference(
        audio, PipelineSession("CPUExecutionProvider")
    )
    dml_sess = PipelineSession("DmlExecutionProvider")
    dml_out = dml_worker._run_segmented_inference(audio, dml_sess)
    assert dml_sess.calls > 1
    np.testing.assert_allclose(dml_out, cpu_out, atol=1e-7, rtol=1e-7)

    # Cancel mid-pipeline while a background accumulation future may be in flight.
    cancel_worker = make_worker()
    cancel_sess = PipelineSession(
        "DmlExecutionProvider", cancel_on_call=2, worker=cancel_worker
    )
    cancel_res = cancel_worker._run_segmented_inference(audio, cancel_sess)
    assert cancel_worker._is_cancelled
    assert cancel_sess.calls == 2
    assert cancel_res.shape[0] == len(STEMS_4)


def test_dml_pipeline_overlaps_postprocess_with_next_inference(
    tmp_dir, sample_audio_path, monkeypatch,
):
    """On DirectML, segment i-1 post-processing runs on a worker thread
    while segment i is in session.run; the barrier only clears if both
    are in flight at the same time."""
    import threading

    import src.separator as separator

    monkeypatch.setattr(separator, "SEGMENT_SAMPLES", 16)
    audio = np.ones((2, 48), dtype=np.float32)
    barrier = threading.Barrier(2, timeout=5.0)
    main_thread = threading.get_ident()
    post_threads = []

    class OverlapSession:
        def __init__(self):
            self.calls = 0

        def get_providers(self):
            return ["DmlExecutionProvider"]

        def run(self, _outputs, feeds):
            self.calls += 1
            if self.calls == 2:
                # Segment 1's post-processing must be running now.
                barrier.wait()
            segment = feeds["input"][0]
            temporal = np.repeat(
                (segment / len(STEMS_4))[np.newaxis, np.newaxis],
                len(STEMS_4),
                axis=1,
            ).astype(np.float32)
            spectral = np.zeros((1, len(STEMS_4), 4, 1, 1), dtype=np.float32)
            return [spectral, temporal]

    worker = SeparatorWorker(
        input_path=sample_audio_path,
        output_dir=tmp_dir,
        model_path="fake_model.onnx",
    )
    monkeypatch.setattr(
        worker,
        "_compute_stft_cac",
        lambda _seg: np.zeros((4, 1, 1), dtype=np.float32),
    )
    real_post = worker._postprocess_outputs

    def recording_post(outputs, **kwargs):
        post_threads.append(threading.get_ident())
        if len(post_threads) == 1:
            barrier.wait()
        return real_post(outputs, **kwargs)

    monkeypatch.setattr(worker, "_postprocess_outputs", recording_post)
    monkeypatch.setattr(
        worker,
        "_compute_istft_cac",
        lambda _spec, length: np.zeros((2, length), dtype=np.float32),
    )

    worker._run_segmented_inference(audio, OverlapSession())

    assert post_threads
    assert all(tid != main_thread for tid in post_threads)


def test_segmented_inference_uses_real_istft_with_stem_pool(
    tmp_dir, sample_audio_path, monkeypatch,
):
    """Without a patched _compute_istft_cac, per-stem iSTFT runs on the
    stem pool and produces finite, correctly shaped stems."""
    import src.separator as separator

    seg = 8192
    monkeypatch.setattr(separator, "SEGMENT_SAMPLES", seg)
    rng = np.random.default_rng(3)
    audio = (rng.standard_normal((2, seg * 2)) * 0.1).astype(np.float32)
    n_frames = seg // HOP_LENGTH + 1
    spec = (rng.standard_normal((1, len(STEMS_4), 4, NFFT // 2, n_frames)) * 0.01)
    spec = spec.astype(np.float32)

    class SpecSession:
        def __init__(self, provider):
            self._provider = provider

        def get_providers(self):
            return [self._provider]

        def run(self, _outputs, feeds):
            segment = feeds["input"][0]
            temporal = np.repeat(
                (segment / len(STEMS_4))[np.newaxis, np.newaxis],
                len(STEMS_4),
                axis=1,
            ).astype(np.float32)
            return [spec, temporal]

    worker = SeparatorWorker(
        input_path=sample_audio_path,
        output_dir=tmp_dir,
        model_path="fake_model.onnx",
    )
    used_pool = []
    real_post = worker._postprocess_outputs

    def spying_post(outputs, stem_pool=None, use_custom_istft=False):
        used_pool.append(stem_pool is not None and not use_custom_istft)
        return real_post(
            outputs, stem_pool=stem_pool, use_custom_istft=use_custom_istft
        )

    monkeypatch.setattr(worker, "_postprocess_outputs", spying_post)
    pooled = worker._run_segmented_inference(audio, SpecSession("CPUExecutionProvider"))
    assert used_pool and all(used_pool)
    assert np.all(np.isfinite(pooled))
    assert pooled.shape == (len(STEMS_4), 2, audio.shape[1])
