"""Tests for per-song practice state and its library row badges."""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from src import player as player_module
from src.app_settings import open_settings
from src.library import SongLibrary
from src.practice_state import (
    MAX_LOOP_NAME_LENGTH,
    MAX_SAVED_LOOPS,
    PracticeState,
    SavedLoop,
    default_loop_name,
    unique_loop_name,
)
from src.ui import main_window as main_window_module
from src.ui import player_controls as player_controls_module
from src.ui.library_panel import _PRACTICE_ROLE, _STATUS_ROLE

SAMPLE_RATE = 8000


class _Worker:
    """A finished stem load, as MainWindow's completion handler sees it."""

    def __init__(self, window, song_id):
        self.generation = window._stem_load_generation
        self.song_id = song_id
        self.source_stem_names = ("vocals",)


class _QuietMainWindow(main_window_module.MainWindow):
    """MainWindow without the startup prune."""

    def _prune_incomplete_songs(self) -> None:
        pass


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path):
    lib = SongLibrary(str(tmp_path / "data"))
    for i in range(2):
        wav = tmp_path / f"{i}.wav"
        sf.write(str(wav), np.zeros((64, 2), dtype=np.float32), SAMPLE_RATE)
        song = lib.add_song(f"Song {i}", f"Artist {i}", str(wav))
        sf.write(
            f"{song.stems_path}/vocals.wav",
            np.zeros((64, 2), dtype=np.float32),
            SAMPLE_RATE,
        )
    settings = open_settings()
    settings.clear()
    player = player_module.MultiTrackPlayer()
    with patch.object(main_window_module.QTimer, "singleShot"):
        win = _QuietMainWindow(lib, player, MagicMock())
    win._player_controls.start_detection = lambda *a, **k: None
    yield win
    win._shutdown_stem_loads()
    win._separation_queue.shutdown(0)
    win._player_controls.shutdown()
    player.shutdown(wait_ms=5000)
    win.setParent(None)
    win.deleteLater()
    qapp.processEvents()
    settings.clear()


def _open(window, song_id, *, autoplay=False):
    """Open *song_id* with ten seconds of audio, without a worker thread."""
    if window._current_song_id is not None:
        window._save_session()
    window._player.unload()
    window._invalidate_stem_load()
    window._current_song_id = None
    window._loading_song_id = song_id
    worker = _Worker(window, song_id)
    window._stem_load_worker = worker
    if autoplay:
        window._active_load_autoplay = (worker.generation, song_id)
    stems = {"vocals": np.zeros((SAMPLE_RATE * 10, 2), dtype=np.float32)}
    with patch.object(window._player, "play"):
        window._handle_stem_load_completed(worker, stems, SAMPLE_RATE)
    window._stem_load_worker = None
    assert window._current_song_id == song_id


def _relaunch(window, song_id):
    """Load *song_id* the way a restored session does, saving nothing first."""
    window._current_song_id = None
    window._session_restore_song_id = song_id
    _open(window, song_id)


def _row(window, song_id):
    return window._library_panel._item_for_song(song_id)


class TestPracticeState:
    def test_round_trip(self):
        state = PracticeState(1.5, 4.0, True, 0.75, -2)
        assert PracticeState.from_json(state.to_json()) == state

    @pytest.mark.parametrize("raw", [
        None, "", "not json", "[]", "3", json.dumps({
            "loop_a": -1, "loop_b": "x", "looping": "yes",
            "speed": 9, "pitch": 1.5,
        }), '{"loop_a": 1' + "0" * 400 + '}', '{"loop_a": NaN, "loop_b": true, "speed": true, "pitch": true}',
    ])
    def test_malformed_falls_back_to_defaults(self, raw):
        assert PracticeState.from_json(raw).is_default

    def test_pitch_is_clamped(self):
        assert PracticeState.from_json('{"pitch": 99}').pitch == 7

    def test_badge_and_description(self):
        state = PracticeState(12.0, 75.0, False, 0.75, 1)
        assert state.badge_text() == "A-B 0.75x +1"
        assert state.description_lines() == [
            "Loop 0:12 to 1:15", "Speed 0.75x", "Pitch +1 semitone",
        ]
        assert PracticeState(loop_a=3.0).badge_text() == ""


class TestSavedLoopStorage:
    def test_round_trip_keeps_saved_loops_in_order(self):
        loops = (SavedLoop("Intro riff", 0.5, 8.0), SavedLoop("Solo", 100.0, 132.5))
        state = PracticeState(saved_loops=loops)
        assert not state.is_default
        assert PracticeState.from_json(state.to_json()).saved_loops == loops

    def test_state_from_before_saved_loops_has_none(self):
        raw = json.dumps({"loop_a": 1.0, "loop_b": 2.0, "looping": True})
        assert PracticeState.from_json(raw).saved_loops == ()

    def test_unusable_saved_loops_are_dropped(self):
        raw = json.dumps({"saved_loops": [
            {"name": "Good", "a": 1.0, "b": 2.0},
            {"name": "Backwards", "a": 5.0, "b": 2.0},
            {"name": "Empty", "a": 3.0, "b": 3.0},
            {"name": "", "a": 1.0, "b": 4.0},
            {"name": 7, "a": 1.0, "b": 4.0},
            {"name": "No end", "a": 1.0},
            {"name": "Negative", "a": -1.0, "b": 4.0},
            {"name": "Bool", "a": True, "b": 4.0},
            "not a loop",
            None,
        ]})
        assert PracticeState.from_json(raw).saved_loops == (
            SavedLoop("Good", 1.0, 2.0),
        )

    @pytest.mark.parametrize("value", ["x", 3, {"a": 1}, None])
    def test_saved_loops_that_are_not_a_list_are_ignored(self, value):
        raw = json.dumps({"saved_loops": value, "speed": 0.75})
        state = PracticeState.from_json(raw)
        assert state.saved_loops == ()
        assert state.speed == 0.75

    def test_long_names_are_cut_and_the_list_is_capped(self):
        loops = [
            {"name": f"Loop {i}" + "x" * 100, "a": float(i), "b": i + 1.0}
            for i in range(MAX_SAVED_LOOPS + 5)
        ]
        state = PracticeState.from_json(json.dumps({"saved_loops": loops}))
        assert len(state.saved_loops) == MAX_SAVED_LOOPS
        assert all(
            len(loop.name) == MAX_LOOP_NAME_LENGTH for loop in state.saved_loops
        )
        assert state.saved_loops[0].a == 0.0

    def test_repeated_names_or_regions_keep_the_first(self):
        raw = json.dumps({"saved_loops": [
            {"name": "Solo", "a": 1.0, "b": 2.0},
            {"name": "solo", "a": 5.0, "b": 6.0},
            {"name": "Other", "a": 1.0, "b": 2.0},
            {"name": "Riff", "a": 3.0, "b": 4.0},
        ]})
        assert PracticeState.from_json(raw).saved_loops == (
            SavedLoop("Solo", 1.0, 2.0), SavedLoop("Riff", 3.0, 4.0),
        )

    def test_names_are_trimmed(self):
        raw = json.dumps({"saved_loops": [{"name": "  Solo \n", "a": 1, "b": 2}]})
        assert PracticeState.from_json(raw).saved_loops[0].name == "Solo"

    def test_description_counts_saved_loops(self):
        one = PracticeState(saved_loops=(SavedLoop("A", 1.0, 2.0),))
        two = PracticeState(
            saved_loops=(SavedLoop("A", 1.0, 2.0), SavedLoop("B", 3.0, 4.0)),
        )
        assert one.description_lines() == ["1 saved loop"]
        assert two.description_lines() == ["2 saved loops"]
        # The row badge stays short: the count is in the tooltip.
        assert two.badge_text() == ""


class TestSavedLoopNames:
    SECTIONS = [(0.0, 20.0, "A"), (20.0, 40.0, "B"), (40.0, 60.0, "A")]

    def test_a_loop_over_a_section_is_named_after_it(self):
        assert default_loop_name(20.0, 40.0, self.SECTIONS, ()) == "Section B"

    def test_a_loop_within_a_hundredth_of_a_section_still_matches(self):
        assert default_loop_name(
            20.004, 39.996, self.SECTIONS, (),
        ) == "Section B"

    def test_any_other_loop_is_named_by_its_times(self):
        assert default_loop_name(100.0, 180.4, self.SECTIONS, ()) == "1:40-3:00"
        assert default_loop_name(1.0, 2.0, None, ()) == "0:01-0:02"

    def test_a_taken_name_gets_a_number(self):
        taken = (SavedLoop("Section A", 0.0, 20.0),)
        assert default_loop_name(40.0, 60.0, self.SECTIONS, taken) == "Section A 2"
        taken += (SavedLoop("Section A 2", 40.0, 60.0),)
        assert unique_loop_name("Section A", taken) == "Section A 3"

    def test_names_compare_without_case_or_spaces(self):
        taken = (SavedLoop("Solo", 1.0, 2.0),)
        assert unique_loop_name(" solo ", taken) == "solo 2"


class TestSectionEdits:
    EDITS = ((2.0, 18.0, "Intro"), (18.0, 34.0, "B"))

    def test_round_trip(self):
        state = PracticeState(sections=self.EDITS)
        assert PracticeState.from_json(state.to_json()) == state
        assert not state.is_default

    def test_unedited_is_none(self):
        assert PracticeState.from_json("{}").sections is None
        assert PracticeState().is_default

    @pytest.mark.parametrize("value", [None, "x", 3, {}, [], [[1, 0, "A"]]])
    def test_unusable_edits_show_detection(self, value):
        raw = json.dumps({"sections": value})
        assert PracticeState.from_json(raw).sections is None

    def test_names_are_cleaned(self):
        raw = json.dumps({"sections": [[0, 5, "  Big   intro "], [5, 9, " "]]})
        assert PracticeState.from_json(raw).sections == (
            (0.0, 5.0, "Big intro"), (5.0, 9.0, "A"),
        )

    def test_a_loop_over_a_renamed_section_takes_its_name(self):
        sections = [(0.0, 20.0, "Verse"), (20.0, 40.0, "B")]
        assert default_loop_name(0.0, 20.0, sections, ()) == "Verse"
        assert default_loop_name(20.0, 40.0, sections, ()) == "Section B"


class TestWindow:
    def test_each_song_keeps_its_own_state(self, window):
        first, second = [s.id for s in window._library.songs]
        _open(window, first)
        window._player.seek(2.0)
        window._player_controls.set_loop_a()
        window._player.seek(5.0)
        window._player_controls.set_loop_b()
        window._player_controls.toggle_looping()
        window._player.set_speed(0.75)
        window._player.set_pitch(2)
        assert _row(window, first).data(_PRACTICE_ROLE) == "A-B 0.75x +2"

        _open(window, second)
        player, controls = window._player, window._player_controls
        assert (player.loop_a, player.loop_b, player.looping) == (
            None, None, False,
        )
        assert (player.speed, player.pitch_semitones) == (1.0, 0)
        # The loop switch no longer shows the previous song's state.
        assert not controls._loop_toggle_btn.isChecked()
        assert _row(window, second).data(_PRACTICE_ROLE) == ""

        _open(window, first)
        assert (player.loop_a, player.loop_b, player.looping) == (
            2.0, 5.0, True,
        )
        assert (player.speed, player.pitch_semitones) == (0.75, 2)
        assert player.current_seconds == 2.0
        assert controls._loop_toggle_btn.isChecked()
        assert controls._speed_combo.currentText() == "0.75x"
        assert controls._pitch_spin.value() == 2

    def test_autoplay_restores_points_but_does_not_loop(self, window):
        first, second = [s.id for s in window._library.songs]
        stored = PracticeState(2.0, 5.0, True, 0.75, 0)
        window._settings.setValue(f"practice/{first}", stored.to_json())
        _open(window, first, autoplay=True)
        assert window._player.loop_a == 2.0
        assert window._player.looping is False
        assert window._player.current_seconds == 0.0
        assert window._player.speed == 0.75
        # Passing through in a setlist does not disarm the saved loop.
        _open(window, second)
        assert window._practice_state(first) == stored

    def test_adjusting_an_autoplayed_song_keeps_its_loop_armed(self, window):
        song_id = window._library.songs[0].id
        window._settings.setValue(
            f"practice/{song_id}", PracticeState(2.0, 5.0, True).to_json(),
        )
        _open(window, song_id, autoplay=True)
        window._player.set_pitch(1)
        stored = window._practice_state(song_id)
        assert (stored.looping, stored.pitch) == (True, 1)
        # Until the user decides otherwise.
        window._player_controls.toggle_looping()
        window._player_controls.toggle_looping()
        assert window._practice_state(song_id).looping is False

    def test_restart_keeps_a_loop_autoplay_held_off(self, window):
        song_id = window._library.songs[0].id
        stored = PracticeState(2.0, 5.0, True)
        window._settings.setValue(f"practice/{song_id}", stored.to_json())
        _open(window, song_id, autoplay=True)
        window._save_session()
        _relaunch(window, song_id)
        assert window._practice_state(song_id) == stored
        assert window._player.looping is True

    def test_newer_practice_state_beats_a_stale_session(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        window._save_session()
        window._player.set_speed(0.5)
        # No clean close: the session still says 1.0x.
        _relaunch(window, song_id)
        assert window._player.speed == 0.5
        assert window._practice_state(song_id).speed == 0.5

    def test_session_from_before_practice_state_is_taken_over(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        window._player.set_speed(0.5)
        window._save_session()
        window._settings.remove(f"practice/{song_id}")
        _relaunch(window, song_id)
        assert window._player.speed == 0.5
        assert window._practice_state(song_id).speed == 0.5

    def test_pending_speed_change_survives_leaving_the_song(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        window._player_controls.cycle_speed(-1)
        window._on_close_song()
        assert window._practice_state(song_id).speed == 0.85

        _open(window, song_id)
        window._player_controls.cycle_speed(-1)
        with patch.object(main_window_module, "StemLoadWorker"):
            window._on_song_selected(window._library.songs[1].id)
        assert window._practice_state(song_id).speed == 0.75

    def test_loop_switch_matches_player_for_equal_consecutive_songs(
        self, window,
    ):
        for song in window._library.songs:
            window._settings.setValue(
                f"practice/{song.id}",
                PracticeState(1.0, 3.0, True).to_json(),
            )
        for song in window._library.songs:
            _open(window, song.id)
            assert window._player.looping is True

    def test_resetting_to_defaults_is_remembered(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        window._player.set_speed(0.5)
        window._player.set_speed(1.0)
        stored = window._stored_practice_state(song_id)
        assert stored is not None and stored.is_default
        assert _row(window, song_id).data(_PRACTICE_ROLE) == ""

    def test_closing_a_song_keeps_its_state(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        window._player.set_pitch(-3)
        window._on_close_song()
        assert window._practice_state(song_id).pitch == -3

    def test_removing_a_song_forgets_its_state(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        window._player.set_pitch(-3)
        window._on_song_removal_requested(song_id)
        window._library.remove_song(song_id)
        window._on_song_removed(song_id)
        assert not window._settings.contains(f"practice/{song_id}")

    def test_status_badge_and_spoken_details(self, window):
        song_id = window._library.songs[0].id
        window._library.update_song(
            song_id, practice_status="learning", tags=["gig"],
        )
        window._settings.setValue(
            f"practice/{song_id}", PracticeState(speed=0.75).to_json(),
        )
        window._library_panel.refresh()
        item = _row(window, song_id)
        assert item.data(_STATUS_ROLE) == "Learning"
        details = "Status: Learning, Tags: gig, Speed 0.75x"
        assert (
            item.data(Qt.ItemDataRole.AccessibleDescriptionRole) == details
        )
        assert item.toolTip().splitlines()[1:] == details.split(", ")


def _set_loop(window, a, b):
    """Set A and B the way the buttons do, at *a* and *b* seconds."""
    controls = window._player_controls
    window._player.seek(a)
    controls.set_loop_a()
    window._player.seek(b)
    controls.set_loop_b()


class TestSavedLoopsInWindow:
    def test_saved_loops_are_kept_per_song_and_come_back(self, window):
        first, second = [s.id for s in window._library.songs]
        _open(window, first)
        _set_loop(window, 1.0, 3.0)
        saved = window._player_controls.save_current_loop("Riff")
        assert saved == SavedLoop("Riff", 1.0, 3.0)
        assert window._practice_state(first).saved_loops == (saved,)

        _open(window, second)
        assert window._player_controls.saved_loops == ()

        _open(window, first)
        assert window._player_controls.saved_loops == (saved,)

    def test_a_restored_session_keeps_the_saved_loops(self, window):
        """The session path stores practice state at once: it must not
        write the saved loops away."""
        song_id = window._library.songs[0].id
        stored = PracticeState(saved_loops=(SavedLoop("Solo", 2.0, 4.0),))
        window._settings.setValue(f"practice/{song_id}", stored.to_json())
        _relaunch(window, song_id)
        assert window._player_controls.saved_loops == stored.saved_loops
        assert window._practice_state(song_id).saved_loops == stored.saved_loops

    def test_closing_the_song_clears_the_list_but_keeps_the_store(self, window):
        song_id = window._library.songs[0].id
        _open(window, song_id)
        _set_loop(window, 1.0, 3.0)
        window._player_controls.save_current_loop("Riff")
        window._on_close_song()
        assert window._player_controls.saved_loops == ()
        assert len(window._practice_state(song_id).saved_loops) == 1

    def test_default_name_is_the_section_or_the_times(self, window):
        controls = window._player_controls
        _open(window, window._library.songs[0].id)
        window._player.set_sections([(0.0, 5.0, "A"), (5.0, 9.0, "B")])
        _set_loop(window, 5.0, 9.0)
        assert controls.default_loop_name() == "Section B"
        assert controls.save_current_loop().name == "Section B"
        _set_loop(window, 1.0, 3.0)
        assert controls.save_current_loop(" ").name == "0:01-0:03"

    def test_save_asks_for_a_name_with_the_default_filled_in(self, window):
        controls = window._player_controls
        _open(window, window._library.songs[0].id)
        _set_loop(window, 1.0, 3.0)
        with patch.object(
            player_controls_module.QInputDialog, "getText",
            return_value=("Chorus", True),
        ) as ask:
            controls.request_save_loop()
        assert ask.call_args.kwargs["text"] == "0:01-0:03"
        assert controls.saved_loops[0].name == "Chorus"
        with patch.object(
            player_controls_module.QInputDialog, "getText",
            return_value=("", False),
        ):
            _set_loop(window, 4.0, 6.0)
            controls.request_save_loop()
        assert len(controls.saved_loops) == 1

    def test_the_same_loop_is_not_saved_twice(self, window):
        controls = window._player_controls
        _open(window, window._library.songs[0].id)
        _set_loop(window, 1.0, 3.0)
        assert controls.save_current_loop("Riff") is not None
        assert controls.can_save_loop() is False
        assert controls.save_current_loop("Again") is None

    def test_nothing_to_save_without_a_whole_region(self, window):
        controls = window._player_controls
        assert controls.can_save_loop() is False  # no song
        _open(window, window._library.songs[0].id)
        assert controls.can_save_loop() is False
        window._player.seek(2.0)
        controls.set_loop_a()
        assert controls.can_save_loop() is False

    def test_a_song_keeps_at_most_the_cap(self, window):
        controls = window._player_controls
        _open(window, window._library.songs[0].id)
        controls.set_saved_loops(
            SavedLoop(f"L{i}", i * 0.1, i * 0.1 + 0.05)
            for i in range(MAX_SAVED_LOOPS)
        )
        _set_loop(window, 8.0, 9.0)
        assert controls.can_save_loop() is False

    def test_applying_a_saved_loop_loops_it_from_its_start(self, window):
        controls, player = window._player_controls, window._player
        _open(window, window._library.songs[0].id)
        controls.set_saved_loops([SavedLoop("Riff", 2.0, 4.0)])
        player.seek(8.0)
        controls.apply_saved_loop(0)
        assert (player.loop_a, player.loop_b, player.looping) == (2.0, 4.0, True)
        assert player.current_seconds == 2.0
        assert controls._loop_toggle_btn.isChecked()
        # Stored as the song's loop, like any loop change.
        stored = window._practice_state(window._current_song_id)
        assert (stored.loop_a, stored.loop_b, stored.looping) == (2.0, 4.0, True)

    def test_stepping_goes_through_the_saved_loops_and_wraps(self, window):
        controls, player = window._player_controls, window._player
        _open(window, window._library.songs[0].id)
        controls.set_saved_loops([
            SavedLoop("Three", 6.0, 7.0),
            SavedLoop("One", 1.0, 2.0),
            SavedLoop("Two", 3.0, 4.0),
        ])
        assert [loop.name for loop in controls.saved_loops] == [
            "One", "Two", "Three",
        ]
        player.seek(2.5)
        controls.step_saved_loop(1)  # from the playhead: the next to start
        assert player.loop_a == 3.0
        controls.step_saved_loop(1)
        assert player.loop_a == 6.0
        controls.step_saved_loop(1)  # wraps
        assert player.loop_a == 1.0
        controls.step_saved_loop(-1)  # wraps back
        assert player.loop_a == 6.0

    def test_stepping_back_from_the_playhead(self, window):
        controls, player = window._player_controls, window._player
        _open(window, window._library.songs[0].id)
        controls.set_saved_loops([
            SavedLoop("One", 1.0, 2.0), SavedLoop("Two", 3.0, 4.0),
        ])
        player.seek(5.0)
        controls.step_saved_loop(-1)
        assert player.loop_a == 3.0

    def test_rename_and_delete(self, window):
        controls = window._player_controls
        song_id = window._library.songs[0].id
        _open(window, song_id)
        controls.set_saved_loops([
            SavedLoop("One", 1.0, 2.0), SavedLoop("Two", 3.0, 4.0),
        ])
        controls.rename_saved_loop(1, "one")  # taken, case aside
        assert controls.saved_loops[1].name == "one 2"
        controls.rename_saved_loop(0, "   ")  # blank: unchanged
        assert controls.saved_loops[0].name == "One"
        _set_loop(window, 1.0, 2.0)
        controls.delete_saved_loop(0)
        assert [loop.name for loop in controls.saved_loops] == ["one 2"]
        # Deleting keeps the A-B region itself.
        assert (window._player.loop_a, window._player.loop_b) == (1.0, 2.0)
        assert window._practice_state(song_id).saved_loops == (
            SavedLoop("one 2", 3.0, 4.0),
        )

    def test_menu_lists_loops_and_its_actions_work(self, window):
        controls = window._player_controls
        menu = controls._practice_rack.loops_menu
        _open(window, window._library.songs[0].id)
        controls.populate_loops_menu()
        texts = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert texts[0] == "No saved loops"
        save = next(a for a in menu.actions() if a.text().startswith("Save"))
        assert save.isEnabled() is False

        controls.set_saved_loops([
            SavedLoop("R&B", 1.0, 2.0), SavedLoop("Solo", 3.0, 4.0),
        ])
        _set_loop(window, 3.0, 4.0)
        controls.populate_loops_menu()
        loops = [a for a in menu.actions() if a.isCheckable()]
        assert [a.text() for a in loops] == [
            "R&&B (0:01-0:02)", "Solo (0:03-0:04)",
        ]
        assert [a.isChecked() for a in loops] == [False, True]
        save = next(a for a in menu.actions() if a.text().startswith("Saved"))
        assert save.text() == "Saved as Solo" and not save.isEnabled()
        loops[0].trigger()
        assert (window._player.loop_a, window._player.loop_b) == (1.0, 2.0)

        submenus = {a.text(): a.menu() for a in menu.actions() if a.menu()}
        submenus["Delete"].actions()[1].trigger()
        assert [loop.name for loop in controls.saved_loops] == ["R&B"]

    def test_a_separating_song_cannot_loop_past_what_it_has(self, window):
        controls, player = window._player_controls, window._player
        player.start_progressive_stems(("vocals",), SAMPLE_RATE * 10, SAMPLE_RATE)
        player.append_progressive_chunk(
            0, SAMPLE_RATE * 3,
            {"vocals": np.zeros((SAMPLE_RATE * 3, 2), dtype=np.float32)},
        )
        early, late = SavedLoop("Early", 1.0, 2.0), SavedLoop("Late", 5.0, 6.0)
        controls.set_saved_loops([early, late])
        assert controls.saved_loop_is_playable(early) is True
        assert controls.saved_loop_is_playable(late) is False
        controls.apply_saved_loop(1)
        assert player.loop_a is None
        controls.populate_loops_menu()
        loops = [
            a for a in controls._practice_rack.loops_menu.actions()
            if a.isCheckable()
        ]
        assert [a.isEnabled() for a in loops] == [True, False]

    def test_stepping_skips_loops_a_separating_song_lacks(self, window):
        """Shift+N stuck on a loop not separated yet (#302 review)."""
        controls, player = window._player_controls, window._player
        player.start_progressive_stems(("vocals",), SAMPLE_RATE * 10, SAMPLE_RATE)
        player.append_progressive_chunk(
            0, SAMPLE_RATE * 5,
            {"vocals": np.zeros((SAMPLE_RATE * 5, 2), dtype=np.float32)},
        )
        controls.set_saved_loops([
            SavedLoop("Early", 1.0, 2.0),
            SavedLoop("Late", 6.0, 7.0),
            SavedLoop("Middle", 3.0, 4.0),
        ])
        controls.apply_saved_loop(0)  # Early
        controls.step_saved_loop(1)
        assert player.loop_a == 3.0  # Middle; Late is not there yet
        controls.step_saved_loop(1)
        assert player.loop_a == 1.0  # wraps past Late
        controls.step_saved_loop(-1)
        assert player.loop_a == 3.0

    def test_nothing_playable_leaves_the_loop_alone(self, window):
        controls, player = window._player_controls, window._player
        player.start_progressive_stems(("vocals",), SAMPLE_RATE * 10, SAMPLE_RATE)
        player.append_progressive_chunk(
            0, SAMPLE_RATE,
            {"vocals": np.zeros((SAMPLE_RATE, 2), dtype=np.float32)},
        )
        controls.set_saved_loops([SavedLoop("Late", 6.0, 7.0)])
        controls.step_saved_loop(1)
        assert player.loop_a is None

    def test_a_loop_past_the_songs_end_is_not_playable(self, window):
        controls = window._player_controls
        _open(window, window._library.songs[0].id)  # ten seconds
        beyond = SavedLoop("Beyond", 12.0, 14.0)
        controls.set_saved_loops([beyond])
        assert controls.saved_loop_is_playable(beyond) is False
        controls.apply_saved_loop(0)
        assert window._player.loop_a is None

    def test_shortcuts_are_registered_and_listed(self, window):
        keys = {
            s.key().toString()
            for s in window.findChildren(main_window_module.QShortcut)
        }
        assert {"Shift+S", "Shift+N", "Shift+P"} <= keys
        listed = {
            key
            for column in window._SHORTCUT_COLUMNS
            for _title, rows in column
            for key, _text in rows
        }
        assert {"Shift+S", "Shift+N / Shift+P"} <= listed

    def test_row_tooltip_counts_saved_loops(self, window):
        song_id = window._library.songs[0].id
        window._settings.setValue(
            f"practice/{song_id}",
            PracticeState(saved_loops=(
                SavedLoop("A", 1.0, 2.0), SavedLoop("B", 3.0, 4.0),
            )).to_json(),
        )
        window._library_panel.refresh()
        assert "2 saved loops" in _row(window, song_id).toolTip()


class TestSectionEditsInWindow:
    SECTIONS = [(0.0, 4.0, "A"), (4.0, 7.0, "B"), (7.0, 10.0, "A")]

    def test_edits_are_kept_per_song_and_come_back(self, window):
        first, second = [s.id for s in window._library.songs]
        controls = window._player_controls
        _open(window, first)
        controls.restore_sections(self.SECTIONS)
        controls.rename_section(1, "Chorus")
        edited = window._practice_state(first).sections
        assert edited == ((0.0, 4.0, "A"), (4.0, 7.0, "Chorus"), (7.0, 10.0, "A"))

        _open(window, second)
        assert controls.section_edits is None

        _open(window, first)
        assert controls.section_edits == edited
        assert controls.waveform_panel.section_ruler.sections() == list(edited)

    def test_a_restored_session_keeps_the_edits(self, window):
        song_id = window._library.songs[0].id
        stored = PracticeState(sections=((0.0, 10.0, "Whole song"),))
        window._settings.setValue(f"practice/{song_id}", stored.to_json())
        _relaunch(window, song_id)
        assert window._player_controls.section_edits == stored.sections
        assert window._practice_state(song_id).sections == stored.sections

    def test_reset_forgets_the_edits(self, window):
        song_id = window._library.songs[0].id
        controls = window._player_controls
        _open(window, song_id)
        controls.restore_sections(self.SECTIONS)
        controls.merge_section_with_next(0)
        assert window._practice_state(song_id).sections is not None
        controls.reset_sections()
        assert window._practice_state(song_id).sections is None
        assert controls.waveform_panel.section_ruler.sections() == self.SECTIONS

    def test_saving_a_loop_over_a_renamed_section_uses_its_name(self, window):
        controls = window._player_controls
        _open(window, window._library.songs[0].id)
        controls.restore_sections(self.SECTIONS)
        controls.rename_section(1, "Solo")
        controls.loop_section_at(5.0)
        assert controls.save_current_loop().name == "Solo"


class TestStemTone:
    """Each stem's pan and EQ, stored per song (#310)."""

    def test_round_trip(self):
        state = PracticeState(
            stem_pans={"bass": -0.5}, stem_eqs={"vocals": (3.0, 0.0, -2.0)},
        )
        assert PracticeState.from_json(state.to_json()) == state
        assert state.stem_eq("vocals").as_list() == [3.0, 0.0, -2.0]
        assert state.stem_eq("drums").is_flat

    def test_unusable_or_neutral_values_are_dropped(self):
        raw = json.dumps({
            "stem_pans": {"a": 0, "b": True, "c": "x", "d": 9, "e": -0.25},
            "stem_eqs": {
                "a": [0, 0, 0], "b": [1, 2], "c": [True, 0, 0],
                "d": "loud", "e": [30, -30, 1],
            },
        })
        state = PracticeState.from_json(raw)
        assert state.stem_pans == {"d": 1.0, "e": -0.25}
        assert state.stem_eqs == {"e": (12.0, -12.0, 1.0)}

    @pytest.mark.parametrize("value", [None, [], "x", 3])
    def test_not_a_dict_is_neutral(self, value):
        raw = json.dumps({"stem_pans": value, "stem_eqs": value})
        state = PracticeState.from_json(raw)
        assert state.stem_pans == {} and state.stem_eqs == {}


class TestStemToneInWindow:
    def test_tone_is_kept_per_song_and_comes_back(self, window):
        from src.stem_tone import StemEq

        first, second = [s.id for s in window._library.songs]
        _open(window, first)
        row = window._player_controls._stem_mixer.stem_rows["vocals"]
        row.tone_popup()._pan.setValue(-60)
        row.tone_popup()._bands[1].setValue(4)
        stored = window._practice_state(first)
        assert stored.stem_pans == {"vocals": -0.6}
        assert stored.stem_eqs == {"vocals": (0.0, 4.0, 0.0)}

        _open(window, second)
        assert window._player.get_pan("vocals") == 0.0
        assert window._player.get_eq("vocals").is_flat

        _open(window, first)
        assert window._player.get_pan("vocals") == -0.6
        assert window._player.get_eq("vocals") == StemEq(mid=4.0)
        assert window._player_controls._stem_mixer.stem_rows[
            "vocals"
        ]._tone_btn.isChecked()

    def test_a_restored_session_keeps_the_tone(self, window):
        song_id = window._library.songs[0].id
        stored = PracticeState(stem_pans={"vocals": 0.4})
        window._settings.setValue(f"practice/{song_id}", stored.to_json())
        _relaunch(window, song_id)
        assert window._player.get_pan("vocals") == 0.4
        assert window._practice_state(song_id).stem_pans == {"vocals": 0.4}
