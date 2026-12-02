"""Tests for progressive playback while separation is running (issue #13)."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
import sounddevice as sd
import soundfile as sf

from src.app_settings import open_settings
from src.library import SongLibrary
from src.mdx_separator import MdxSeparatorWorker
from src.player import MultiTrackPlayer
from src.roformer_separator import separate_vocals_chunks
from src.scnet_separator import separate_audio_chunks
from src.separation_queue import SeparationJob, SeparationQueue
from src.separator import SEGMENT_SAMPLES, SeparatorWorker
from src.ui import main_window as main_window_module


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_player_progressive_buffer_seek_and_callback_buffering():
    player = MultiTrackPlayer()
    avail_events = []
    player.progressive_availability_changed.connect(
        lambda a, t: avail_events.append((a, t)),
    )

    total = 4000
    player.start_progressive_stems(("vocals", "other"), total, 44100)
    assert player.is_progressive is True
    assert player.has_stems is True
    assert player._total_frames == total
    assert player.available_frames == 0
    assert player.playable_frames == 0

    chunk_v = np.full((1000, 2), 0.25, dtype=np.float32)
    chunk_o = np.full((1000, 2), 0.5, dtype=np.float32)
    player.append_progressive_chunk(0, 1000, {"vocals": chunk_v, "other": chunk_o})
    assert player.available_frames == 1000

    # Seeking past available_frames clamps to playable_frames.
    player.seek(1.0)
    assert player._current_frame == 1000

    # Reading at available_frames < total_frames buffers silence without CallbackStop.
    player._is_playing = True
    out = np.ones((256, 2), dtype=np.float32)
    player._audio_callback(out, 256, None, None)
    assert np.all(out == 0.0)
    assert player.is_playing is True

    # Appending the next chunk lets playback resume immediately.
    player.append_progressive_chunk(
        1000, 2000, {"vocals": chunk_v, "other": chunk_o},
    )
    out2 = np.zeros((256, 2), dtype=np.float32)
    player._audio_callback(out2, 256, None, None)
    np.testing.assert_allclose(out2, 0.75, atol=1e-5)
    assert player._current_frame == 1256

    # Once finalized, reaching EOF stops playback normally.
    player.append_progressive_chunk(
        2000, 4000,
        {"vocals": np.zeros((2000, 2), dtype=np.float32),
         "other": np.zeros((2000, 2), dtype=np.float32)},
    )
    player.finish_progressive_stems()
    assert player.is_progressive is False
    assert player.playable_frames == total
    player.seek(total / 44100)
    with pytest.raises(sd.CallbackStop):
        player._audio_callback(np.zeros((256, 2), dtype=np.float32), 256, None, None)
    assert avail_events[0] == (0, total)
    assert avail_events[-1] == (total, total)


def test_scnet_and_roformer_emit_contiguous_progressive_chunks():
    rng = np.random.default_rng(1)
    total = 600_000
    audio = rng.standard_normal((2, total)).astype(np.float32) * 0.1

    scnet_ranges = []
    separate_audio_chunks(
        audio,
        lambda spec: np.tile(spec, (1, 4, 1, 1)),
        on_chunk_ready=lambda s, e, norm: scnet_ranges.append((s, e, norm.shape)),
    )
    assert len(scnet_ranges) >= 2
    assert scnet_ranges[0][0] == 0
    assert scnet_ranges[-1][1] == total
    for prev, nxt in zip(scnet_ranges, scnet_ranges[1:]):
        assert prev[1] == nxt[0]

    roformer_ranges = []
    separate_vocals_chunks(
        audio,
        lambda spec: spec.copy(),
        on_chunk_ready=lambda s, e, v: roformer_ranges.append((s, e, v.shape)),
    )
    assert len(roformer_ranges) >= 2
    assert roformer_ranges[0][0] == 0
    assert roformer_ranges[-1][1] == total
    for prev, nxt in zip(roformer_ranges, roformer_ranges[1:]):
        assert prev[1] == nxt[0]


def test_mdx_and_htdemucs_workers_emit_progressive_signals(tmp_path):
    sr = 44100
    total = sr // 2
    t = np.linspace(0, 0.5, total, dtype=np.float32)
    stereo = np.stack([np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 330 * t)], axis=1)
    in_wav = tmp_path / "song.wav"
    sf.write(in_wav, stereo, sr)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"fake")

    # MDX worker
    mdx_out = tmp_path / "mdx"
    mdx_worker = MdxSeparatorWorker(str(in_wav), str(mdx_out), str(model_path))
    mdx_ready = []
    mdx_chunks = []
    mdx_worker.progressive_ready.connect(lambda n, tot, s: mdx_ready.append((n, tot, s)))
    mdx_worker.progressive_chunk.connect(
        lambda s, e, c: mdx_chunks.append((s, e, set(c))),
    )
    fake_mdx_in = MagicMock()
    fake_mdx_in.name = "input"
    fake_mdx_sess = MagicMock()
    fake_mdx_sess.get_inputs.return_value = [fake_mdx_in]
    fake_mdx_sess.get_providers.return_value = ["CPUExecutionProvider"]
    fake_mdx_sess.run.side_effect = lambda _o, feed: [feed["input"].copy()]
    with patch("src.mdx_separator.create_onnx_session", return_value=fake_mdx_sess):
        mdx_worker.run()
    assert mdx_ready == [(("other", "vocals"), total, 44100)]
    assert mdx_chunks[0][0] == 0
    assert mdx_chunks[-1][1] == total

    # HTDemucs worker
    ht_out = tmp_path / "ht"
    ht_worker = SeparatorWorker(str(in_wav), str(ht_out), str(model_path))
    ht_ready = []
    ht_chunks = []
    ht_worker.progressive_ready.connect(lambda n, tot, s: ht_ready.append((n, tot, s)))
    ht_worker.progressive_chunk.connect(
        lambda s, e, c: ht_chunks.append((s, e, set(c))),
    )
    fake_ht_sess = MagicMock()
    fake_ht_sess.get_providers.return_value = ["CPUExecutionProvider"]
    with (
        patch("src.separator.prepare_htdemucs_dml_path", return_value=str(model_path)),
        patch("src.separator.create_onnx_session", return_value=fake_ht_sess),
        patch.object(
            ht_worker,
            "_run_model",
            return_value=[
                np.zeros((1, 4, 4, 2048, 336), dtype=np.float32),
                np.zeros((1, 4, 2, SEGMENT_SAMPLES), dtype=np.float32),
            ],
        ),
    ):
        ht_worker.run()
    assert ht_ready == [(("drums", "bass", "other", "vocals"), total, 44100)]
    assert ht_chunks[0][0] == 0
    assert ht_chunks[-1][1] == total


def test_separation_queue_forwards_progressive_signals():
    queue = SeparationQueue()
    ready_events = []
    chunk_events = []
    queue.job_progressive_ready.connect(
        lambda sid, names, tot, sr: ready_events.append((sid, names, tot, sr)),
    )
    queue.job_progressive_chunk.connect(
        lambda sid, s, e, ch: chunk_events.append((sid, s, e, set(ch))),
    )

    fake_worker = MagicMock()
    fake_worker.isRunning.return_value = False
    job = SeparationJob("s1", "in.wav", "out", "m.onnx", "htdemucs")
    with patch.object(queue, "_make_worker", return_value=fake_worker):
        queue.enqueue(job)

    # Simulate connected lambdas firing from the active worker.
    ready_cb = fake_worker.progressive_ready.connect.call_args[0][0]
    chunk_cb = fake_worker.progressive_chunk.connect.call_args[0][0]
    ready_cb(("vocals", "other"), 1000, 44100)
    chunk_cb(0, 500, {"vocals": np.zeros((500, 2)), "other": np.zeros((500, 2))})

    assert ready_events == [("s1", ("vocals", "other"), 1000, 44100)]
    assert chunk_events == [("s1", 0, 500, {"vocals", "other"})]


def test_main_window_progressive_playback_flow(qapp, tmp_path):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()

    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        song = lib.add_song("Demo", "Artist", str(src), "htdemucs")
        win._on_separation_started(song.id)
        assert win._watched_separation == song.id

        win._on_separation_progressive_ready(
            song.id, ("drums", "bass", "other", "vocals"), 44100, 44100,
        )
        chunk = {
            name: np.full((22050, 2), 0.1, dtype=np.float32)
            for name in ("drums", "bass", "other", "vocals")
        }
        with patch.object(win._player_controls, "start_detection") as detect_mock:
            win._on_separation_progressive_chunk(song.id, 0, 22050, chunk)
            assert win._progressive_song_id == song.id
            assert win._current_song_id == song.id
            assert player.is_progressive is True
            assert player.available_frames == 22050
            detect_mock.assert_not_called()

            win._on_separation_progressive_chunk(song.id, 22050, 44100, chunk)
            assert player.available_frames == 44100

            for name in ("drums", "bass", "other", "vocals"):
                sf.write(
                    os.path.join(song.stems_path, f"{name}.wav"),
                    np.zeros((44100, 2), dtype=np.float32),
                    44100,
                )
            win._on_separation_finished(song.id, "htdemucs")
            assert win._progressive_song_id is None
            assert player.is_progressive is False
            assert player.playable_frames == 44100
            detect_mock.assert_called_once()
    finally:
        win.close()


def test_progressive_midblock_underrun_stretch_and_loop_clamping():
    player = MultiTrackPlayer()
    player.start_progressive_stems(("vocals",), 4000, 44100)
    player.append_progressive_chunk(
        0, 1000, {"vocals": np.full((1000, 2), 0.5, dtype=np.float32)},
    )

    # Loop points clamp to playable_frames while progressive.
    player.set_loop_a(1.0)
    player.set_loop_b(2.0)
    assert player._loop_a_frame == 1000
    assert player._loop_b_frame == 1000
    player.clear_loop()

    # Mid-block underrun in direct _audio_callback buffers silence without CallbackStop.
    player._is_playing = True
    player._current_frame = 900
    out = np.ones((256, 2), dtype=np.float32)
    player._audio_callback(out, 256, None, None)
    assert player.is_playing is True
    np.testing.assert_allclose(out[:100], 0.5, atol=1e-5)
    assert np.all(out[100:] == 0.0)

    # Stretched playback also buffers silence without stopping on progressive underrun.
    player.set_speed(0.75)
    player.seek(900 / 44100)
    out_stretch = np.zeros((256, 2), dtype=np.float32)
    player._audio_callback(out_stretch, 256, None, None)
    assert player.is_playing is True

    # Appending another chunk lets stretched playback continue.
    player.append_progressive_chunk(
        1000, 2500, {"vocals": np.full((1500, 2), 0.5, dtype=np.float32)},
    )
    out_stretch2 = np.zeros((512, 2), dtype=np.float32)
    player._audio_callback(out_stretch2, 512, None, None)
    assert player.is_playing is True
    assert np.any(out_stretch2 != 0.0)


def test_main_window_close_song_clears_progressive_state(qapp, tmp_path):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()

    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        song = lib.add_song("Demo", "Artist", str(src), "htdemucs")
        win._on_separation_started(song.id)
        win._on_separation_progressive_ready(
            song.id, ("drums", "bass", "other", "vocals"), 44100, 44100,
        )
        chunk = {
            name: np.full((22050, 2), 0.1, dtype=np.float32)
            for name in ("drums", "bass", "other", "vocals")
        }
        win._on_separation_progressive_chunk(song.id, 0, 22050, chunk)
        assert win._progressive_song_id == song.id

        win._on_close_song()
        assert win._progressive_song_id is None
        assert win._progressive_meta is None
        assert win.windowTitle() == "stemma"

        win._on_separation_finished(song.id, "htdemucs")
        assert win.windowTitle() == "stemma"
    finally:
        win.close()
