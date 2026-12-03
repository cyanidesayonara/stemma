"""Tests for the Mel-Band RoFormer 2-stem HQ separation engine and app wiring."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from src.app_settings import SEPARATION_MODELS
from src.model_manager import MODEL_FILE_SIZES, MODEL_LABELS, ModelManager
from src.roformer_separator import (
    ROFORMER_MODELS,
    ROFORMER_STEMS,
    RoformerSeparatorWorker,
    pack_chunk_spectrogram,
    separate_vocals_chunks,
    unpack_vocals_spectrogram,
)
from src.separation_queue import SeparationJob, SeparationQueue
from src.separation_state import EXPECTED_STEMS, separation_is_complete


def _identity_vocals(spec_in: np.ndarray) -> np.ndarray:
    """Mock RoFormer inference returning the input spectrogram as vocals."""
    return spec_in.copy()


def test_pack_and_unpack_vocals_round_trip():
    rng = np.random.default_rng(123)
    chunk_len = ROFORMER_MODELS["roformer_vocals"]["chunk_samples"]
    audio = np.zeros((2, chunk_len), dtype=np.float32)
    audio[:, 2048:-2048] = rng.standard_normal((2, chunk_len - 4096)).astype(np.float32) * 0.2

    spec_in = pack_chunk_spectrogram(audio)
    assert spec_in.shape == (1, 4, 1025, 801)
    assert spec_in.dtype == np.float32

    vocals = unpack_vocals_spectrogram(_identity_vocals(spec_in), length=chunk_len)
    assert vocals.shape == (2, chunk_len)
    assert vocals.dtype == np.float32
    np.testing.assert_allclose(vocals, audio, atol=1e-4)


def test_separate_vocals_chunks_overlap_add_and_cancellation():
    rng = np.random.default_rng(9)
    total = 550_000
    audio = rng.standard_normal((2, total)).astype(np.float32) * 0.15
    progress_calls = []

    vocals = separate_vocals_chunks(
        audio,
        _identity_vocals,
        on_progress=lambda done, tot: progress_calls.append((done, tot)),
    )
    assert vocals.shape == (2, total)
    assert len(progress_calls) >= 2
    assert progress_calls[-1][0] == progress_calls[-1][1]
    np.testing.assert_allclose(vocals, audio, atol=1e-4)

    calls = 0

    def cancel_after_one() -> bool:
        return calls >= 1

    def count_infer(spec: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return _identity_vocals(spec)

    separate_vocals_chunks(audio, count_infer, is_cancelled=cancel_after_one)
    assert calls == 1


def test_roformer_worker_separates_and_writes_completion_marker(tmp_path):
    sr = 44100
    t = np.linspace(0, 0.5, sr // 2, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 330 * t)], axis=1)
    in_wav = tmp_path / "song.wav"
    sf.write(in_wav, stereo, sr)
    out_dir = tmp_path / "stems"
    model_path = tmp_path / "mel-roformer.fp16.onnx"
    model_path.write_bytes(b"fake-onnx")

    fake_input = MagicMock()
    fake_input.name = "mix_spec"
    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [fake_input]
    fake_session.get_providers.return_value = ["CPUExecutionProvider"]
    # Return half of the mix as vocals so other == mix - vocals is also non-zero.
    fake_session.run.side_effect = lambda _out, feed: [feed["mix_spec"] * 0.5]

    worker = RoformerSeparatorWorker(
        str(in_wav), str(out_dir), str(model_path), model_key="roformer_vocals",
    )
    results = []
    errors = []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)

    with patch("src.roformer_separator.create_onnx_session", return_value=fake_session):
        worker.run()

    assert errors == []
    assert len(results) == 1
    assert set(results[0]) == set(ROFORMER_STEMS)
    for stem_path in results[0].values():
        assert os.path.isfile(stem_path)
    assert separation_is_complete(str(out_dir), "roformer_vocals")

    vocals_data, _ = sf.read(results[0]["vocals"], dtype="float32")
    other_data, _ = sf.read(results[0]["other"], dtype="float32")
    np.testing.assert_allclose(vocals_data + other_data, stereo, atol=1e-4)


def test_roformer_model_registration_and_queue_dispatch(tmp_path):
    assert EXPECTED_STEMS["roformer_vocals"] == ("vocals", "other")
    assert "roformer_vocals" in dict(SEPARATION_MODELS)
    assert "roformer_vocals" in MODEL_LABELS
    assert MODEL_FILE_SIZES["mel-roformer.fp16.onnx"] == 464_050_097

    mgr = ModelManager(str(tmp_path))
    expected_path = os.path.join(
        str(tmp_path), "models", "mel-roformer.fp16.onnx",
    )
    assert mgr.roformer_model_path("roformer_vocals") == expected_path
    assert mgr.is_roformer_model_downloaded("roformer_vocals") is False
    assert mgr.download_size_mb("roformer_vocals") == 464

    downloader = mgr.download_roformer_model("roformer_vocals")
    plan = downloader._plan()
    assert len(plan) == 1
    assert plan[0][0] == "mel-roformer.fp16.onnx"
    assert plan[0][2] == ROFORMER_MODELS["roformer_vocals"]["sha256"]

    queue = SeparationQueue()
    job = SeparationJob(
        song_id="s1",
        input_path="in.wav",
        output_dir="out",
        model_path=expected_path,
        model_key="roformer_vocals",
    )
    worker = queue._make_worker(job)
    assert isinstance(worker, RoformerSeparatorWorker)
