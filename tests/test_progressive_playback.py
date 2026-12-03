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


def test_htdemucs_resends_the_post_processed_stems_over_the_whole_song(
    tmp_path,
):
    """Streamed chunks predate the Wiener filter; the last one must not."""
    sr = 44100
    total = sr // 2
    in_wav = tmp_path / "song.wav"
    sf.write(in_wav, np.zeros((total, 2), dtype=np.float32), sr)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"fake")
    worker = SeparatorWorker(str(in_wav), str(tmp_path / "ht"), str(model_path))
    chunks = []
    worker.progressive_chunk.connect(
        lambda s, e, c: chunks.append((s, e, {k: np.array(v) for k, v in c.items()})),
    )
    fake_sess = MagicMock()
    fake_sess.get_providers.return_value = ["CPUExecutionProvider"]

    def post_process(stems):
        # A marker value the filtered stems have and the raw ones do not.
        return np.full_like(stems, 0.25)

    with (
        patch("src.separator.prepare_htdemucs_dml_path", return_value=str(model_path)),
        patch("src.separator.create_onnx_session", return_value=fake_sess),
        patch.object(
            worker,
            "_run_model",
            return_value=[
                np.zeros((1, 4, 4, 2048, 336), dtype=np.float32),
                np.zeros((1, 4, 2, SEGMENT_SAMPLES), dtype=np.float32),
            ],
        ),
        patch.object(worker, "_post_process", side_effect=post_process),
    ):
        worker.run()

    start, end, final = chunks[-1]
    assert (start, end) == (0, total)
    assert set(final) == {"drums", "bass", "other", "vocals"}
    for data in final.values():
        assert data.shape == (total, 2)
        np.testing.assert_allclose(data, 0.25)
    # Earlier chunks are the unfiltered stream.
    assert all(np.allclose(c["vocals"], 0.0) for _, _, c in chunks[:-1])

    # Applied as the player applies chunks, the song ends up filtered.
    player = MultiTrackPlayer()
    player.start_progressive_stems(tuple(final), total, sr)
    for s, e, c in chunks:
        player.append_progressive_chunk(s, e, c)
    np.testing.assert_allclose(player.stems["vocals"], 0.25)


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
        # The separation goes on filling its buffer, to be opened again.
        assert win._separation_buffer is not None
        assert win.windowTitle() == "stemma"
        # Closing is not undone by the next chunk.
        win._on_separation_progressive_chunk(song.id, 22050, 44100, chunk)
        assert win._current_song_id is None
        assert win._separation_buffer.available_frames == 44100

        win._on_separation_finished(song.id, "htdemucs")
        assert win.windowTitle() == "stemma"
    finally:
        win.close()


def test_player_reports_waiting_for_separation_only_at_the_frontier():
    player = MultiTrackPlayer()
    assert player.waiting_for_separation is False
    player.start_progressive_stems(("vocals",), 4000, 44100)
    player.append_progressive_chunk(
        0, 1000, {"vocals": np.full((1000, 2), 0.5, dtype=np.float32)},
    )
    player._is_playing = True
    player._current_frame = 500
    assert player.waiting_for_separation is False

    player._audio_callback(np.zeros((1024, 2), dtype=np.float32), 1024, None, None)
    assert player._current_frame == 1000
    assert player.waiting_for_separation is True

    # Paused at the frontier is not waiting: nothing is trying to play.
    player._is_playing = False
    assert player.waiting_for_separation is False
    player._is_playing = True

    player.append_progressive_chunk(
        1000, 2000, {"vocals": np.full((1000, 2), 0.5, dtype=np.float32)},
    )
    assert player.waiting_for_separation is False

    player._current_frame = 2000
    assert player.waiting_for_separation is True
    player.finish_progressive_stems()
    assert player.waiting_for_separation is False


def test_waveform_veils_the_unseparated_part_and_clamps_seeks(qapp):
    from src.ui.waveform_stack_widget import WaveformStackWidget

    widget = WaveformStackWidget()
    widget.resize(600, 200)
    widget.set_total_seconds(100.0)
    seeks = []
    widget.seek_requested.connect(seeks.append)

    assert widget.pending_label_text() is None
    # Waiting means nothing without a pending part.
    widget.set_waiting_for_separation(True)
    assert widget.pending_label_text() is None

    widget.set_available_ratio(0.25)
    assert widget.available_ratio() == 0.25
    assert widget.pending_label_text() == "Separating..."
    assert "Separated up to 0:25" in widget.accessible_description_text()

    widget.seek_to_seconds(80.0)
    assert seeks[-1] == pytest.approx(25.0)
    widget.seek_to_seconds(10.0)
    assert seeks[-1] == pytest.approx(10.0)

    widget.set_waiting_for_separation(True)
    assert widget.pending_label_text() == "Waiting for separation..."

    # Paints in both states without raising, veil over the right side.
    image = widget.grab().toImage()
    assert not image.isNull()

    # The whole song separated: no veil, seeks reach the end again.
    widget.set_available_ratio(1.0)
    assert widget.available_ratio() is None
    assert widget.pending_label_text() is None
    assert widget.accessible_description_text() == ""
    widget.seek_to_seconds(80.0)
    assert seeks[-1] == pytest.approx(80.0)


def test_waveform_veil_dims_lanes_right_of_the_frontier(qapp):
    from src.ui.waveform_stack_widget import WaveformStackWidget

    widget = WaveformStackWidget()
    widget.resize(652, 120)
    widget.set_total_seconds(10.0)
    peaks = np.ones(600, dtype=np.float32)
    widget.set_stem_lanes(
        [("vocals", peaks, "#ff0000")], muted=set(), soloed=set(),
    )
    full = widget.grab().toImage()
    widget.set_available_ratio(0.5)
    veiled = widget.grab().toImage()

    # Left of the frontier (x ~ 52 + 150) is untouched, right of it
    # (x ~ 52 + 450) is dimmed towards the background.
    y = 60
    left_x, right_x = 52 + 150, 52 + 450
    assert veiled.pixelColor(left_x, y) == full.pixelColor(left_x, y)
    assert (
        veiled.pixelColor(right_x, y).red()
        < full.pixelColor(right_x, y).red()
    )


def _start_progressive_song(win, lib, src):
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
    return song


def test_main_window_shows_progress_and_blocks_record_and_export(qapp, tmp_path):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()

    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        with patch.object(win._player_controls, "start_detection"):
            song = _start_progressive_song(win, lib, src)
            controls = win._player_controls
            waveform = controls._waveform
            assert waveform.available_ratio() == pytest.approx(0.5)
            controls._chord_lane.set_total_seconds(1.0)
            controls._section_ruler.set_total_seconds(1.0)
            assert "separation finishes" in (
                controls._chord_lane.placeholder_text()
            )
            assert "separation finishes" in (
                controls._section_ruler.placeholder_text()
            )

            # Recording waits for the whole song.
            assert controls._record_btn.isEnabled() is False
            assert "separation finishes" in controls._record_btn.toolTip()
            controls.toggle_record()
            assert player.recording_armed is False

            # Export says why it cannot run yet instead of doing nothing.
            with (
                patch.object(
                    main_window_module.QMessageBox, "information",
                ) as info,
                patch.object(main_window_module, "ExportWorker") as worker,
            ):
                win._on_export()
            info.assert_called_once()
            assert "still separating" in info.call_args[0][2]
            worker.assert_not_called()

            for name in ("drums", "bass", "other", "vocals"):
                sf.write(
                    os.path.join(song.stems_path, f"{name}.wav"),
                    np.zeros((44100, 2), dtype=np.float32),
                    44100,
                )
            win._on_separation_finished(song.id, "htdemucs")
            assert waveform.available_ratio() is None
            assert controls._record_btn.isEnabled() is True
            assert "separation" not in controls._chord_lane.placeholder_text()
            assert "separation" not in (
                controls._section_ruler.placeholder_text()
            )
    finally:
        win.close()


def test_progressive_song_does_not_inherit_the_closed_songs_loop(
    qapp, tmp_path,
):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()

    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        controls = win._player_controls
        # The loop button is still on from the song closed before.
        controls._loop_toggle_btn.setChecked(True)
        song = _start_progressive_song(win, lib, src)
        assert controls._loop_toggle_btn.isChecked() is False
        assert player.looping is False
        assert player.loop_a is None and player.loop_b is None
        # Resetting is not a user change: nothing is stored for the song.
        assert win._stored_practice_state(song.id) is None
    finally:
        win.close()


def test_progressive_song_ignores_a_stored_loop_past_the_separated_part(
    qapp, tmp_path,
):
    """A stored loop would clamp onto the separated edge as A = B."""
    from src.practice_state import PracticeState

    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()

    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        song = lib.add_song("Demo", "Artist", str(src), "htdemucs")
        stored = PracticeState(loop_a=0.7, loop_b=0.9, looping=True)
        win._settings.setValue(f"practice/{song.id}", stored.to_json())
        win._on_separation_started(song.id)
        win._on_separation_progressive_ready(
            song.id, ("vocals", "other"), 44100, 44100,
        )
        win._on_separation_progressive_chunk(
            song.id, 0, 22050,
            {n: np.zeros((22050, 2), dtype=np.float32)
             for n in ("vocals", "other")},
        )
        assert player.loop_a is None and player.loop_b is None
        assert player.looping is False
        assert win._stored_practice_state(song.id) == stored
    finally:
        win.close()


def test_failed_progressive_separation_clears_the_veil(qapp, tmp_path):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((44100, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()

    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        song = _start_progressive_song(win, lib, src)
        assert win._player_controls._waveform.available_ratio() is not None
        box = main_window_module.QMessageBox
        with (
            patch.object(box, "warning"),
            patch.object(box, "information"),
            patch.object(box, "critical"),
        ):
            win._on_separation_failed(song.id, "Separation cancelled.")
        assert win._player_controls._waveform.available_ratio() is None
        assert player.is_progressive is False
    finally:
        win.close()


def test_progressive_peak_refresh_does_not_starve_its_timer(qapp, tmp_path):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    player = MultiTrackPlayer()
    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        controls = win._player_controls
        timer = controls._peaks_timer
        timer.stop()
        controls.refresh_progressive_peaks()
        assert timer.isActive()
        left = timer.remainingTime()
        # A second chunk soon after must not push the redraw back.
        with patch.object(timer, "start") as restart:
            controls.refresh_progressive_peaks()
        restart.assert_not_called()
        assert timer.remainingTime() <= left
    finally:
        win.close()


def test_progressive_refresh_lets_the_running_peak_pass_land(qapp, tmp_path):
    """A chunk during a slow peak pass must not make that pass stale.

    With chunks every second and a pass taking several seconds, bumping the
    generation discarded every pass, and the lanes and veil never showed
    (#293 review).
    """
    from concurrent.futures import Future

    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    player = MultiTrackPlayer()
    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    try:
        controls = win._player_controls
        generation = controls._peak_generation
        running = Future()
        controls._peak_future = running
        controls._peak_future_generation = generation

        for _ in range(5):  # Five chunks arrive during the pass.
            controls.refresh_progressive_peaks()
        assert controls._peak_generation == generation
        assert controls._peak_refresh_pending is True

        running.set_result({"vocals": np.ones(10, dtype=np.float32)})
        with (
            patch.object(controls, "_on_peaks_computed") as applied,
            patch.object(controls, "_start_peak_computation") as next_pass,
        ):
            controls._poll_peak_future()
        applied.assert_called_once()
        # One more pass covers the chunks that came meanwhile.
        next_pass.assert_called_once()
    finally:
        win.close()


def _progressive_window(tmp_path, total, names=("vocals", "other")):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((4410, 2), dtype=np.float32), 44100)
    player = MultiTrackPlayer()
    with patch.object(main_window_module.QTimer, "singleShot"):
        win = main_window_module.MainWindow(lib, player, MagicMock())
    song = lib.add_song("Demo", "Artist", str(src), "htdemucs")
    win._on_separation_started(song.id)
    win._on_separation_progressive_ready(song.id, names, total, 44100)
    win._on_separation_progressive_chunk(
        song.id, 0, 1000,
        {n: np.zeros((1000, 2), dtype=np.float32) for n in names},
    )
    return win, player, song


def test_large_final_chunk_is_applied_in_slices_before_finishing(
    qapp, tmp_path,
):
    """HTDemucs' whole-song resend must not freeze the window (#293 review)."""
    slice_frames = main_window_module.PROGRESSIVE_SLICE_FRAMES
    total = 3 * slice_frames + 5
    win, player, song = _progressive_window(tmp_path, total)
    try:
        filtered = np.full((2, total), 0.5, dtype=np.float32)
        final = {n: filtered.T for n in ("vocals", "other")}
        with patch.object(win._player_controls, "start_detection"):
            win._on_separation_progressive_chunk(song.id, 0, total, final)
            # Nothing applied synchronously: four slices wait their turn.
            assert len(win._progressive_backlog) == 4
            assert player.stems["vocals"][-1, 0] == 0.0

            win._on_separation_finished(song.id, "htdemucs")
            # Not unlocked until the filtered stems are all in.
            assert player.is_progressive is True
            assert win._progressive_finish_pending == song.id

            turns = 0
            while win._progressive_backlog:
                win._apply_progressive_backlog()
                turns += 1
            assert turns == 4
        assert player.is_progressive is False
        assert win._progressive_song_id is None
        np.testing.assert_allclose(player.stems["vocals"], 0.5)
        np.testing.assert_allclose(player.stems["other"], 0.5)
    finally:
        win.close()


def test_small_chunks_queue_behind_a_backlog_in_order(qapp, tmp_path):
    slice_frames = main_window_module.PROGRESSIVE_SLICE_FRAMES
    total = 2 * slice_frames
    win, player, song = _progressive_window(tmp_path, total)
    try:
        win._on_separation_progressive_chunk(
            song.id, 0, total,
            {n: np.full((total, 2), 0.25, dtype=np.float32)
             for n in ("vocals", "other")},
        )
        # A later small chunk must not overtake the queued slices.
        win._on_separation_progressive_chunk(
            song.id, 0, 10,
            {n: np.full((10, 2), 0.75, dtype=np.float32)
             for n in ("vocals", "other")},
        )
        while win._progressive_backlog:
            win._apply_progressive_backlog()
        np.testing.assert_allclose(player.stems["vocals"][:10], 0.75)
        np.testing.assert_allclose(player.stems["vocals"][10:], 0.25)
    finally:
        win.close()


def test_closing_or_failing_drops_the_progressive_backlog(qapp, tmp_path):
    slice_frames = main_window_module.PROGRESSIVE_SLICE_FRAMES
    total = 2 * slice_frames
    win, player, song = _progressive_window(tmp_path, total)
    try:
        win._on_separation_progressive_chunk(
            song.id, 0, total,
            {n: np.zeros((total, 2), dtype=np.float32)
             for n in ("vocals", "other")},
        )
        assert win._progressive_backlog
        box = main_window_module.QMessageBox
        with (
            patch.object(box, "warning"),
            patch.object(box, "information"),
            patch.object(box, "critical"),
        ):
            win._on_separation_failed(song.id, "Separation cancelled.")
        assert not win._progressive_backlog
        assert win._progressive_finish_pending is None
        assert not win._progressive_apply_timer.isActive()
    finally:
        win.close()


@pytest.mark.parametrize("leave", ["close", "load_other"])
def test_leaving_the_song_keeps_writing_its_buffer(qapp, tmp_path, leave):
    """Closing the song, or opening another, does not stop its separation
    being kept (#300); the slices land in the buffer, not the player."""
    slice_frames = main_window_module.PROGRESSIVE_SLICE_FRAMES
    total = 2 * slice_frames
    win, player, song = _progressive_window(tmp_path, total)
    lib = win._library
    try:
        win._on_separation_progressive_chunk(
            song.id, 0, total,
            {n: np.zeros((total, 2), dtype=np.float32)
             for n in ("vocals", "other")},
        )
        win._on_separation_finished(song.id, "htdemucs")
        assert win._progressive_backlog
        assert win._progressive_finish_pending == song.id
        if leave == "close":
            win._on_close_song()
        else:
            other = lib.add_song("Other", "Artist", str(tmp_path / "song.wav"), "htdemucs")
            sf.write(
                os.path.join(other.stems_path, "vocals.wav"),
                np.zeros((4410, 2), dtype=np.float32), 44100,
            )
            with patch.object(main_window_module, "StemLoadWorker"):
                win._on_song_selected(other.id)
        assert win._progressive_song_id is None
        assert win._progressive_backlog
        while win._progressive_backlog:
            win._apply_progressive_backlog()
        # Every slice written, then the buffer freed; nothing reopened.
        assert win._separation_buffer is None
        assert win._progressive_finish_pending is None
        assert player.is_progressive is False
        assert win._current_song_id is None
    finally:
        win.close()
