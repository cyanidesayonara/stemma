"""Opening the song being separated before it finishes (issue #300)."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src.app_settings import open_settings
from src.library import SongLibrary
from src.player import MultiTrackPlayer
from src.progressive_buffer import SeparationBuffer, write_stem_chunk
from src.ui import main_window as main_window_module

SR = 44100
NAMES = ("vocals", "other")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _chunk(frames: int, value: float) -> dict:
    return {n: np.full((frames, 2), value, dtype=np.float32) for n in NAMES}


class TestSeparationBuffer:
    def test_chunks_fill_in_and_move_the_edge_forward_only(self):
        buffer = SeparationBuffer("s1", NAMES, 1000, SR)
        assert buffer.available_frames == 0
        assert buffer.write(0, 400, _chunk(400, 0.5)) == 400
        # A rewrite of an earlier range (HTDemucs' filtered resend) does
        # not pull the edge back.
        assert buffer.write(0, 200, _chunk(200, 0.25)) == 400
        np.testing.assert_allclose(buffer.stems["vocals"][:200], 0.25)
        np.testing.assert_allclose(buffer.stems["vocals"][200:400], 0.5)
        np.testing.assert_allclose(buffer.stems["vocals"][400:], 0.0)

    def test_mono_chunks_are_spread_and_ranges_clamped(self):
        stems = {"vocals": np.zeros((100, 2), dtype=np.float32)}
        mono = {"vocals": np.full(50, 0.5, dtype=np.float32)}
        assert write_stem_chunk(stems, 100, 80, 130, mono) == 100
        np.testing.assert_allclose(stems["vocals"][80:], 0.5)
        assert write_stem_chunk(stems, 100, 120, 130, mono) == 100


class TestPlayerAdopts:
    def test_the_player_plays_the_buffers_arrays_without_a_copy(self):
        buffer = SeparationBuffer("s1", NAMES, SR, SR)
        buffer.write(0, 1000, _chunk(1000, 0.5))
        player = MultiTrackPlayer()
        events = []
        player.progressive_availability_changed.connect(
            lambda a, t: events.append((a, t))
        )
        player.adopt_progressive_stems(buffer.stems, SR, buffer.available_frames)
        assert player.is_progressive
        assert player.stems["vocals"] is buffer.stems["vocals"]
        assert (player.available_frames, player.total_frames) == (1000, SR)
        assert events[-1] == (1000, SR)

        buffer.write(1000, 3000, _chunk(2000, 0.25))
        player.extend_progressive(buffer.available_frames)
        assert player.available_frames == 3000
        player.extend_progressive(500)  # never back
        assert player.available_frames == 3000
        assert events[-1] == (3000, SR)


class _QuietMainWindow(main_window_module.MainWindow):
    def _prune_incomplete_songs(self) -> None:
        pass


@pytest.fixture
def window(qapp, tmp_path):
    open_settings().clear()
    lib = SongLibrary(str(tmp_path / "data"))
    src = tmp_path / "song.wav"
    sf.write(src, np.zeros((4410, 2), dtype=np.float32), SR)
    player = MultiTrackPlayer()
    with patch.object(main_window_module.QTimer, "singleShot"):
        win = _QuietMainWindow(lib, player, MagicMock())
    win._player_controls.start_detection = lambda *a, **k: None
    win.test_src = str(src)
    yield win
    win.close()
    open_settings().clear()


def _open_finished_song(win, title="Practised"):
    """A finished song, open in the player the way a load completes."""
    song = win._library.add_song(title, "Artist", win.test_src, "htdemucs")
    stems = {n: np.zeros((SR * 4, 2), dtype=np.float32) for n in NAMES}
    win._current_song_id = None
    win._loading_song_id = song.id
    worker = MagicMock()
    worker.generation = win._stem_load_generation
    worker.song_id = song.id
    worker.source_stem_names = NAMES
    win._stem_load_worker = worker
    with patch.object(win._player, "play"):
        win._handle_stem_load_completed(worker, stems, SR)
    win._stem_load_worker = None
    assert win._current_song_id == song.id
    return song


def _start_separation(win, total=SR * 10):
    song = win._library.add_song("Separating", "Artist", win.test_src, "htdemucs")
    win._on_separation_started(song.id)
    win._on_separation_progressive_ready(song.id, NAMES, total, SR)
    return song


class TestOpenWhileSeparating:
    def test_a_separation_fills_its_buffer_while_another_song_plays(
        self, window,
    ):
        practised = _open_finished_song(window)
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))
        # The open song is left alone.
        assert window._current_song_id == practised.id
        assert window._player.is_progressive is False
        assert window._separation_buffer.available_frames == SR

    def test_opening_it_plays_what_is_separated_so_far(self, window):
        practised = _open_finished_song(window)
        window._player.set_speed(0.75)
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))
        window._on_separation_progressive_chunk(
            song.id, SR, 2 * SR, _chunk(SR, 0.25),
        )

        window._on_song_selected(song.id)

        player = window._player
        assert window._current_song_id == song.id
        assert window._progressive_song_id == song.id
        assert player.is_progressive
        assert player.available_frames == 2 * SR
        assert player.stems["vocals"] is window._separation_buffer.stems["vocals"]
        np.testing.assert_allclose(player.stems["vocals"][SR:2 * SR], 0.25)
        assert player.speed == 1.0
        # The song left behind kept its practice state.
        assert window._practice_state(practised.id).speed == 0.75
        assert "Separating" in window.windowTitle()
        waveform = window._player_controls._waveform
        assert waveform.available_ratio() == pytest.approx(0.2)

        # Later chunks reach the open song.
        window._on_separation_progressive_chunk(
            song.id, 2 * SR, 3 * SR, _chunk(SR, 0.1),
        )
        assert player.available_frames == 3 * SR

        window._on_separation_finished(song.id, "htdemucs")
        assert player.is_progressive is False
        assert window._separation_buffer is None
        assert window._current_song_id == song.id

    def test_the_song_left_behind_keeps_its_saved_loops(self, window):
        """Its list must not carry over to the separating song (#299)."""
        practised = _open_finished_song(window)
        controls = window._player_controls
        window._player.seek(1.0)
        controls.set_loop_a()
        window._player.seek(2.0)
        controls.set_loop_b()
        saved = controls.save_current_loop("Riff")
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))

        window._on_song_selected(song.id)

        assert controls.saved_loops == ()
        assert window._practice_state(practised.id).saved_loops == (saved,)
        window._player.seek(0.2)
        controls.set_loop_a()
        window._player.seek(0.8)
        controls.set_loop_b()
        assert window._practice_state(song.id).saved_loops == ()
        assert window._practice_state(practised.id).saved_loops == (saved,)

    def test_opening_it_again_after_closing_it(self, window):
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))
        # The empty player took it over by itself.
        assert window._progressive_song_id == song.id
        window._on_close_song()
        assert window._player.has_stems is False
        window._on_separation_progressive_chunk(
            song.id, SR, 2 * SR, _chunk(SR, 0.5),
        )
        assert window._current_song_id is None  # not taken over again

        window._on_song_selected(song.id)
        assert window._progressive_song_id == song.id
        assert window._player.available_frames == 2 * SR

    def test_selecting_it_again_while_open_changes_nothing(self, window):
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))
        window._player.seek(0.5)
        window._on_song_selected(song.id)
        assert window._player.current_seconds == pytest.approx(0.5)

    def test_only_the_running_separation_can_be_opened(self, window):
        panel = window._library_panel
        song = _start_separation(window)
        queued = window._library.add_song(
            "Queued", "Artist", window.test_src, "htdemucs",
        )
        panel.set_song_separating(queued.id, "Queued")
        panel.refresh()

        def selectable(song_id):
            flags = panel._item_for_song(song_id).flags()
            return bool(flags & Qt.ItemFlag.ItemIsSelectable)

        assert selectable(song.id) is True
        assert selectable(queued.id) is False
        assert panel.is_song_openable_while_separating(queued.id) is False
        # Still not something to mark or remove.
        assert song.id not in [
            item.data(Qt.ItemDataRole.UserRole)
            for item in panel._markable_items()
        ]
        with patch.object(main_window_module, "StemLoadWorker") as load:
            window._on_song_selected(queued.id)
        load.assert_not_called()
        assert window._current_song_id is None

    def test_a_failed_separation_frees_its_buffer(self, window):
        practised = _open_finished_song(window)
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))
        box = main_window_module.QMessageBox
        with (
            patch.object(box, "warning"),
            patch.object(box, "information"),
            patch.object(box, "critical"),
        ):
            window._on_separation_failed(song.id, "Separation cancelled.")
        assert window._separation_buffer is None
        assert window._library_panel.is_song_openable_while_separating(
            song.id,
        ) is False
        assert window._current_song_id == practised.id

    def test_a_finished_song_never_opened_is_loaded_from_its_files(
        self, window,
    ):
        practised = _open_finished_song(window)
        song = _start_separation(window)
        window._on_separation_progressive_chunk(song.id, 0, SR, _chunk(SR, 0.5))
        window._on_separation_finished(song.id, "htdemucs")
        assert window._separation_buffer is None
        assert window._current_song_id == practised.id
        for name in NAMES:
            sf.write(
                os.path.join(song.stems_path, f"{name}.wav"),
                np.zeros((SR, 2), dtype=np.float32), SR,
            )
        with patch.object(main_window_module, "StemLoadWorker") as load:
            window._on_song_selected(song.id)
        load.assert_called_once()
