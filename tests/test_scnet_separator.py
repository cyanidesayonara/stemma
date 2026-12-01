"""Tests for the SCNet Small 4-stem separation engine and app wiring."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from src.app_settings import SEPARATION_MODELS
from src.model_manager import MODEL_FILE_SIZES, MODEL_LABELS, ModelManager
from src.scnet_separator import (
    SCNET_MODELS,
    SCNET_STEMS,
    ScnetSeparatorWorker,
    pack_chunk_spectrogram,
    separate_audio_chunks,
    unpack_stems_spectrogram,
)
from src.separation_queue import SeparationJob, SeparationQueue
from src.separation_state import EXPECTED_STEMS, separation_is_complete


def _identity_four_stems(spec_in: np.ndarray) -> np.ndarray:
    """Mock SCNet inference returning 4 identical copies of the input spectrogram."""
    return np.tile(spec_in, (1, 4, 1, 1))


def test_pack_and_unpack_spectrogram_round_trip():
    rng = np.random.default_rng(42)
    chunk_len = SCNET_MODELS["scnet_small"]["chunk_samples"]
    # Zero-padded ends avoid boundary discontinuity in short-chunk STFT.
    audio = np.zeros((2, chunk_len), dtype=np.float32)
    audio[:, 4096:-4096] = rng.standard_normal((2, chunk_len - 8192)).astype(np.float32) * 0.2

    spec_in = pack_chunk_spectrogram(audio)
    assert spec_in.shape == (1, 4, 2049, 476)
    assert spec_in.dtype == np.float32

    stems = unpack_stems_spectrogram(_identity_four_stems(spec_in), length=chunk_len)
    assert stems.shape == (4, 2, chunk_len)
    assert stems.dtype == np.float32
    for idx in range(4):
        np.testing.assert_allclose(stems[idx], audio, atol=1e-4)


def test_separate_audio_chunks_overlap_add_and_cancellation():
    rng = np.random.default_rng(7)
    total = 700_000
    audio = np.zeros((2, total), dtype=np.float32)
    audio[:, 8192:-8192] = rng.standard_normal((2, total - 16384)).astype(np.float32) * 0.15
    progress_calls = []

    stems = separate_audio_chunks(
        audio,
        _identity_four_stems,
        on_progress=lambda done, tot: progress_calls.append((done, tot)),
    )
    assert stems.shape == (4, 2, total)
    assert len(progress_calls) >= 2
    assert progress_calls[-1][0] == progress_calls[-1][1]
    for idx in range(4):
        np.testing.assert_allclose(stems[idx], audio, atol=1e-4)

    # Cancellation stops before processing all chunks.
    calls = 0

    def cancel_after_one() -> bool:
        return calls >= 1

    def count_infer(spec: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return _identity_four_stems(spec)

    separate_audio_chunks(audio, count_infer, is_cancelled=cancel_after_one)
    assert calls == 1


def test_scnet_worker_separates_and_writes_completion_marker(tmp_path):
    sr = 44100
    t = np.linspace(0, 0.5, sr // 2, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 330 * t)], axis=1)
    in_wav = tmp_path / "song.wav"
    sf.write(in_wav, stereo, sr)
    out_dir = tmp_path / "stems"
    model_path = tmp_path / "scnet_small_T476_f16w.onnx"
    model_path.write_bytes(b"fake-onnx")

    fake_input = MagicMock()
    fake_input.name = "spec"
    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [fake_input]
    fake_session.get_providers.return_value = ["CPUExecutionProvider"]
    fake_session.run.side_effect = lambda _out, feed: [_identity_four_stems(feed["spec"])]

    worker = ScnetSeparatorWorker(
        str(in_wav), str(out_dir), str(model_path), model_key="scnet_small",
    )
    results = []
    errors = []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)

    with (
        patch("src.scnet_separator.is_dml_patchable_model_path", return_value=False),
        patch("src.scnet_separator.create_onnx_session", return_value=fake_session),
    ):
        worker.run()

    assert errors == []
    assert len(results) == 1
    assert set(results[0]) == set(SCNET_STEMS)
    for stem_name, stem_path in results[0].items():
        assert os.path.isfile(stem_path), stem_name
    assert separation_is_complete(str(out_dir), "scnet_small")


def test_scnet_model_registration_and_queue_dispatch(tmp_path):
    assert EXPECTED_STEMS["scnet_small"] == ("drums", "bass", "other", "vocals")
    assert "scnet_small" in dict(SEPARATION_MODELS)
    assert "scnet_small" in MODEL_LABELS
    assert MODEL_FILE_SIZES["scnet_small_T476_f16w.onnx"] == 22_970_286

    mgr = ModelManager(str(tmp_path))
    expected_path = os.path.join(
        str(tmp_path), "models", "scnet_small_T476_f16w.onnx",
    )
    assert mgr.scnet_model_path("scnet_small") == expected_path
    assert mgr.is_scnet_model_downloaded("scnet_small") is False
    assert mgr.download_size_mb("scnet_small") == 22

    downloader = mgr.download_scnet_model("scnet_small")
    plan = downloader._plan()
    assert len(plan) == 1
    assert plan[0][0] == "scnet_small_T476_f16w.onnx"
    assert plan[0][2] == SCNET_MODELS["scnet_small"]["sha256"]

    queue = SeparationQueue()
    job = SeparationJob(
        song_id="s1",
        input_path="in.wav",
        output_dir="out",
        model_path=expected_path,
        model_key="scnet_small",
    )
    worker = queue._make_worker(job)
    assert isinstance(worker, ScnetSeparatorWorker)
