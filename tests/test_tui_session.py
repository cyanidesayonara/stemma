"""Tests for the terminal UI's session (src/tui/session.py) and screen.

The session runs against a real library and player (no audio device is
opened: nothing presses play) and a fake separation queue. The Textual
screen is driven headless with Textual's pilot.
"""

import asyncio
import os
import re
import time

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QCoreApplication, QObject, Signal

pytest.importorskip("textual")

from src.library import SongLibrary  # noqa: E402
from src.player import MultiTrackPlayer  # noqa: E402
from src.tui.session import TuiSession  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QCoreApplication.instance() or QCoreApplication([])


class _FakeQueue(QObject):
    job_queued = Signal(str)
    job_progress = Signal(str, int, str)
    job_finished = Signal(str, str)
    job_failed = Signal(str, str)

    def __init__(self):
        super().__init__()
        self.jobs = []
        self.active_song_id = None
        self.cancelled = []

    def enqueue(self, job):
        self.jobs.append(job)
        self.active_song_id = job.song_id
        self.job_queued.emit(job.song_id)

    def is_song_pending(self, song_id):
        return any(j.song_id == song_id for j in self.jobs)

    def cancel_song(self, song_id):
        self.cancelled.append(song_id)

    def finish(self, job, stems=("vocals", "other")):
        for name in stems:
            _write_stem(os.path.join(job.output_dir, f"{name}.wav"))
        self.jobs.remove(job)
        self.active_song_id = None
        self.job_finished.emit(job.song_id, job.model_key)

    def fail(self, job, message="boom"):
        self.jobs.remove(job)
        self.active_song_id = None
        self.job_failed.emit(job.song_id, message)

    stops = True

    def shutdown(self, *_args):
        return self.stops


class _FakeModels:
    def __init__(self, downloaded=True):
        self.downloaded = downloaded

    def is_separation_model_downloaded(self, _key):
        return self.downloaded

    def download_size_mb(self, _key):
        return 23

    def separation_model_path(self, key):
        return f"/models/{key}.onnx"


def _write_stem(path, seconds=1.0, level=0.5):
    frames = int(44100 * seconds)
    data = np.full((frames, 2), level, dtype=np.float32)
    sf.write(path, data, 44100)


def _add_separated_song(library, source, title, stems=("vocals", "drums")):
    song = library.add_song(title=title, artist="Band", original_path=source)
    for name in stems:
        _write_stem(os.path.join(song.stems_path, f"{name}.wav"))
    library.update_song(song.id, model_used="htdemucs")
    return song


def _pump_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        QCoreApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture
def session(app, tmp_path, sample_audio_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    player = MultiTrackPlayer()
    session = TuiSession(library, player, _FakeModels(), _FakeQueue())
    session.messages = []
    session.message.connect(session.messages.append)
    session.source = sample_audio_path
    yield session
    session.shutdown()


def test_songs_filter_by_title_or_artist_sorted(session):
    lib = session.library
    _add_separated_song(lib, session.source, "Zebra")
    _add_separated_song(lib, session.source, "apple")
    assert [s.title for s in session.songs()] == ["apple", "Zebra"]
    assert [s.title for s in session.songs("ZEB")] == ["Zebra"]
    assert len(session.songs("band")) == 2
    assert session.songs("nothing") == []


def test_open_song_loads_stems_in_display_order(session):
    song = _add_separated_song(
        session.library, session.source, "Song", stems=("drums", "vocals"),
    )
    assert session.open_song(song.id)
    assert session.loading_song_id == song.id
    _pump_until(lambda: session.current_song_id == song.id)
    assert session.loading_song_id is None
    assert session.stem_names() == ["vocals", "drums"]
    assert session.player.total_seconds == pytest.approx(1.0, abs=0.01)
    assert session.song_status(song) == "open"


def test_song_without_stems_does_not_open(session):
    song = session.library.add_song(
        title="Empty", artist="", original_path=session.source,
    )
    assert not session.open_song(song.id)
    assert session.song_status(song) == "no stems"
    assert "no stems" in session.messages[-1]


def _open(session, **kwargs):
    song = _add_separated_song(session.library, session.source, "S", **kwargs)
    session.open_song(song.id)
    _pump_until(lambda: session.current_song_id == song.id)
    return song


def test_mute_solo_and_volume(session):
    _open(session, stems=("vocals", "drums", "bass"))
    player = session.player
    session.toggle_mute(1)
    assert player.muted_stems == {"drums"}
    assert not session.stem_audible("drums")
    session.toggle_mute(1)
    assert player.muted_stems == set()

    session.select_stem(1)
    session.select_stem(1)
    assert session.selected_stem == 2
    session.toggle_solo()
    assert player.soloed_stems == {"bass"}
    assert not session.stem_audible("vocals")
    session.select_stem(1)  # wraps
    assert session.selected_stem == 0

    session.nudge_stem_volume(-0.25)
    assert player.get_volume("vocals") == pytest.approx(0.75)
    for _ in range(50):
        session.nudge_stem_volume(0.25)
    assert player.get_volume("vocals") == pytest.approx(2.0)
    session.toggle_mute(9)  # no such stem: ignored


def test_speed_steps_through_presets_and_pitch_clamps(session):
    _open(session)
    player = session.player
    session.step_speed(1)
    assert player.speed == pytest.approx(1.25)
    session.step_speed(-1)
    session.step_speed(-1)
    assert player.speed == pytest.approx(0.85)
    for _ in range(10):
        session.step_speed(-1)
    assert player.speed == pytest.approx(0.5)
    for _ in range(10):
        session.step_pitch(1)
    assert player.pitch_semitones == 7


def test_loop_points_and_toggle(session):
    _open(session)
    session.toggle_looping()
    assert "A and B" in session.messages[-1]
    session.seek_to(0.2)
    session.set_loop_a()
    session.seek_to(0.6)
    session.set_loop_b()
    assert session.player.loop_a == pytest.approx(0.2, abs=0.01)
    assert session.player.loop_b == pytest.approx(0.6, abs=0.01)
    session.toggle_looping()
    assert session.player.looping
    session.clear_loop()
    assert session.player.loop_a is None


def test_seek_is_clamped(session):
    _open(session)
    session.seek_by(-10)
    assert session.player.current_seconds == 0.0
    session.seek_by(100)
    assert session.player.current_seconds == pytest.approx(1.0, abs=0.01)


def test_overview_follows_the_mix(session):
    _open(session, stems=("vocals", "drums"))
    first = session.overview()
    assert first is not None and first.max() > 0
    assert session.overview() is first  # cached
    session.toggle_mute(0)
    second = session.overview()
    assert second is not first


def test_import_queues_separation_and_finishing_marks_the_row(session):
    queue = session.queue
    assert session.import_file(f'"{session.source}"', "scnet_small")
    [job] = queue.jobs
    assert job.model_path == "/models/scnet_small.onnx"
    [song] = session.library.songs
    assert session.song_status(song) == "0%"
    queue.job_progress.emit(song.id, 40, "Separating")
    assert session.song_status(song) == "40%"
    assert not session.open_song(song.id)  # still separating
    queue.finish(job)
    song = session.library.get_song(song.id)
    assert song.model_used == "scnet_small"
    assert session.song_status(song) == ""
    assert session.open_song(song.id)


def test_failed_separation_removes_the_row(session):
    session.import_file(session.source, "htdemucs")
    [job] = session.queue.jobs
    session.queue.fail(job)
    assert session.library.songs == []


def test_import_of_a_missing_file_is_refused(session, tmp_path):
    assert not session.import_file(str(tmp_path / "nope.wav"), "htdemucs")
    assert session.library.songs == []
    assert "No such file" in session.messages[-1]


def test_stem_presence_is_cached_until_a_separation_ends(
    session, monkeypatch,
):
    import src.tui.session as session_module

    song = _add_separated_song(session.library, session.source, "Song")
    calls = []
    real = session_module.song_stem_paths

    def counting(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(session_module, "song_stem_paths", counting)
    for _ in range(5):
        session.song_status(song)
    assert len(calls) == 1
    # A player change does not ask for a list rebuild.
    rebuilds = []
    session.library_changed.connect(lambda: rebuilds.append(1))
    _open(session)
    rebuilds.clear()
    session.toggle_mute(0)
    session.step_pitch(1)
    assert rebuilds == []


def test_finished_separation_refreshes_the_cached_state(session):
    session.import_file(session.source, "htdemucs")
    [job] = session.queue.jobs
    [song] = session.library.songs
    session._has_stems[song.id] = False  # cached before the stems exist
    session.queue.finish(job)
    assert session.song_status(session.library.get_song(song.id)) == ""


def test_shutdown_reports_a_separation_that_did_not_stop(session):
    session.queue.stops = False
    assert session.shutdown() is False
    session.queue.stops = True


def test_model_needs_download(session):
    assert session.model_needs_download("htdemucs") == 0
    session.model_manager.downloaded = False
    assert session.model_needs_download("htdemucs") == 23


# ----------------------------------------------------------------------
# Screen
# ----------------------------------------------------------------------


def _run_app(session, script):
    from src.tui.app import StemmaTui

    async def main():
        tui = StemmaTui(session)
        async with tui.run_test(size=(120, 36)) as pilot:
            await pilot.pause()
            await script(tui, pilot)

    asyncio.run(main())


def test_screen_fits_an_80_by_24_terminal(session):
    from src.tui.app import StemmaTui

    song = _add_separated_song(
        session.library, session.source,
        "A rather long song title that wraps in narrow terminals",
        stems=("vocals", "drums", "bass", "other", "guitar", "piano"),
    )

    async def main():
        tui = StemmaTui(session)
        async with tui.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            session.open_song(song.id)
            for _ in range(100):
                await pilot.pause(0.05)
                if session.current_song_id == song.id:
                    break
            await pilot.pause(0.2)
            screen = "\n".join(
                strip.text for strip in tui.screen._compositor.render_strips()
            )
            assert "Speed 1.00x" in screen
            assert "Loop" in screen
            for name in ("vocals", "drums", "bass", "other", "guitar",
                         "piano"):
                assert name in screen, screen
            # Each mixer row stays on one line.
            assert all(len(line) <= 80 for line in screen.splitlines())
            mixer_lines = [
                line for line in screen.splitlines()
                if re.search(r"[1-6] (vocals|drums|bass|other|guitar|piano) .*100%",
                             line)
            ]
            assert len(mixer_lines) == 6, screen

    asyncio.run(main())


def test_screen_lists_opens_and_mutes(session):
    lib = session.library
    _add_separated_song(lib, session.source, "Alpha")
    beta = _add_separated_song(
        lib, session.source, "Beta", stems=("vocals", "drums"),
    )

    async def script(tui, pilot):
        from textual.widgets import OptionList

        songs = tui.query_one("#songs", OptionList)
        assert songs.option_count == 2
        await pilot.press("down", "enter")
        for _ in range(100):
            await pilot.pause(0.05)
            if session.current_song_id == beta.id:
                break
        assert session.current_song_id == beta.id
        await pilot.press("2")
        assert session.player.muted_stems == {"drums"}
        await pilot.press("right_square_bracket", "o")
        assert session.player.soloed_stems == {"drums"}
        await pilot.pause(0.1)
        mixer = str(tui.query_one("#mixer").render())
        assert "drums" in mixer and "solo" in mixer
        now = str(tui.query_one("#now").render())
        assert "Beta" in now

    _run_app(session, script)


def test_screen_search_filters_the_list(session):
    _add_separated_song(session.library, session.source, "Alpha")
    _add_separated_song(session.library, session.source, "Beta")

    async def script(tui, pilot):
        from textual.widgets import OptionList

        await pilot.press("slash", "b", "e")
        await pilot.pause()
        assert tui.query_one("#songs", OptionList).option_count == 1
        await pilot.press("escape")
        assert tui.focused is tui.query_one("#songs", OptionList)

    _run_app(session, script)


def test_screen_import_dialog_queues_a_song(session):
    async def script(tui, pilot):
        await pilot.press("i")
        await pilot.pause()
        await pilot.click("#import-path")
        for char in session.source:
            await pilot.press(char if char != " " else "space")
        await pilot.press("enter")
        await pilot.pause()
        assert len(session.queue.jobs) == 1
        assert session.queue.jobs[0].model_key == "htdemucs"

    _run_app(session, script)


def test_opening_second_song_retains_first_worker_until_finished(
    session, monkeypatch,
):
    from PySide6.QtCore import QObject, Signal

    class _FakeWorker(QObject):
        completed = Signal(dict, int)
        error = Signal(str)
        finished = Signal()

        def __init__(self, paths, *, generation, song_id):
            super().__init__()
            self.paths = paths
            self.generation = generation
            self.song_id = song_id
            self.waited = False

        def start(self):
            pass

        def wait(self, _ms=0):
            self.waited = True
            return True

    created = []

    def make_worker(paths, *, generation, song_id):
        worker = _FakeWorker(paths, generation=generation, song_id=song_id)
        created.append(worker)
        return worker

    monkeypatch.setattr("src.tui.session.StemLoadWorker", make_worker)
    alpha = _add_separated_song(session.library, session.source, "Alpha")
    beta = _add_separated_song(session.library, session.source, "Beta")

    assert session.open_song(alpha.id) is True
    assert session.open_song(beta.id) is True
    assert len(created) == 2
    assert created[0] in session._active_workers
    assert created[1] in session._active_workers

    # Finishing an earlier worker releases it without clearing the latest one.
    created[0].finished.emit()
    assert created[0] not in session._active_workers
    assert created[1] in session._active_workers
    assert session._load_worker is created[1]

    # Opening a third song retains both remaining workers and shutdown drains
    # all of them, not only the latest one.
    assert session.open_song(alpha.id) is True
    assert len(created) == 3
    assert created[1] in session._active_workers
    assert created[2] in session._active_workers
    session.shutdown()
    assert created[1].waited is True
    assert created[2].waited is True
    assert session._active_workers == []
