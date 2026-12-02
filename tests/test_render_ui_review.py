"""Tests for the UI review renderer's fixture and contact sheet."""

from pathlib import Path

import numpy as np
import pytest

from scripts.render_ui_review import (
    FIXTURE_TITLE,
    SAMPLE_RATE,
    _parse_sizes,
    prepare_library,
    synth_stems,
    write_index,
)
from src.separation_state import separation_is_complete


@pytest.mark.parametrize("count, names", [
    (2, {"vocals", "other"}),
    (4, {"vocals", "drums", "bass", "other"}),
    (6, {"vocals", "drums", "bass", "other", "guitar", "piano"}),
])
def test_synth_stems_are_deterministic_stereo(count, names):
    first = synth_stems(count, seconds=1.0)
    second = synth_stems(count, seconds=1.0)

    assert set(first) == names
    for name, data in first.items():
        assert data.shape == (SAMPLE_RATE, 2)
        assert data.dtype == np.float32
        assert np.abs(data).max() <= 1.0
        np.testing.assert_array_equal(data, second[name])


@pytest.mark.parametrize("count", [2, 4, 6])
def test_prepared_song_survives_the_startup_prune(tmp_path, count):
    """MainWindow prunes songs that do not look fully separated; the fixture
    must look exactly like a finished import or it silently vanishes."""
    library, song_id = prepare_library(str(tmp_path), count)
    song = library.get_song(song_id)

    assert [s.title for s in library.songs] == [FIXTURE_TITLE]
    assert separation_is_complete(song.stems_path, song.model_used)


def test_prepare_library_resets_to_one_song(tmp_path):
    prepare_library(str(tmp_path), 4)
    library, _ = prepare_library(str(tmp_path), 6)

    assert len(library.songs) == 1
    assert library.songs[0].model_used == "htdemucs_6s"


def test_contact_sheet_groups_by_state(tmp_path):
    records = [
        {"file": "loaded_dark_900x600.png", "state": "loaded",
         "theme": "dark", "size": "900x600"},
        {"file": "empty_dark_900x600.png", "state": "empty",
         "theme": "dark", "size": "900x600"},
    ]
    html = Path(write_index(str(tmp_path), records, "t")).read_text(encoding="utf-8")

    assert html.index("<h2>empty</h2>") < html.index("<h2>loaded</h2>")
    assert "loaded_dark_900x600.png" in html


def test_contact_sheet_lists_the_about_dialog_last(tmp_path):
    records = [
        {"file": "about_dark.png", "state": "about",
         "theme": "dark", "size": "540x280"},
        {"file": "practice_dark_900x600.png", "state": "practice",
         "theme": "dark", "size": "900x600"},
    ]
    html = Path(write_index(str(tmp_path), records, "t")).read_text(encoding="utf-8")

    assert html.index("<h2>practice</h2>") < html.index("<h2>about</h2>")
    assert "about_dark.png" in html


def test_parse_sizes():
    assert _parse_sizes("900x600,1920X1080") == ((900, 600), (1920, 1080))


def test_separating_state_parks_playback_at_the_separated_edge(tmp_path):
    """The review render shows a song playing as it separates (#13)."""
    from unittest.mock import MagicMock, patch

    from PySide6.QtWidgets import QApplication

    from scripts.render_ui_review import (
        STATES,
        end_separating,
        stage_separating,
    )
    from src.app_settings import open_settings
    from src.player import MultiTrackPlayer
    from src.ui import main_window as main_window_module

    assert STATES[-1] == "separating"
    app = QApplication.instance() or QApplication([])
    open_settings().clear()
    # Six stems: their first peaks take longer than a fixed short pump, so
    # this fails if staging stops waiting for the lanes (#293 re-review).
    library, song_id = prepare_library(str(tmp_path), 6)
    player = MultiTrackPlayer()
    with patch.object(main_window_module.QTimer, "singleShot"):
        window = main_window_module.MainWindow(library, player, MagicMock())
    try:
        with patch.object(window._player_controls, "start_detection"):
            stage_separating(app, window, song_id, 6)
        waveform = window._player_controls._waveform
        # Captured with lanes, not the loading shimmer that hides the veil.
        assert waveform._loading is False
        assert waveform.lane_count() == 6
        assert player.is_progressive
        assert waveform.available_ratio() == pytest.approx(0.4, abs=0.01)
        assert waveform.pending_label_text() == "Waiting for separation..."
        end_separating(app, window)
        assert player.is_playing is False
        assert waveform.pending_label_text() == "Separating..."
    finally:
        window.close()
