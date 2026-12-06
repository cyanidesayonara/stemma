"""Tests for the headless ``separate`` command and CLI dispatch (src/cli.py).

The queue and model downloads are replaced with fakes that emit like the
real ones on the next turn of the Qt event loop, so the command's own
flow (consent, download, import, rollback) is tested without models.
"""

import io
import os
import sys

import pytest
from PySide6.QtCore import QCoreApplication, QObject, QTimer, Signal

from src import cli
from src.library import SongLibrary


@pytest.fixture(scope="module")
def app():
    return QCoreApplication.instance() or QCoreApplication([])


class _FakeQueue(QObject):
    job_queued = Signal(str)
    job_progress = Signal(str, int, str)
    job_finished = Signal(str, str)
    job_failed = Signal(str, str)

    def __init__(self, outcome="success"):
        super().__init__()
        self.outcome = outcome
        self.jobs = []
        self.cancelled = []

    def enqueue(self, job):
        self.jobs.append(job)
        self.job_queued.emit(job.song_id)
        QTimer.singleShot(0, lambda: self._run(job))

    def _run(self, job):
        self.job_progress.emit(job.song_id, 50, "Separating")
        if self.outcome == "success":
            self.job_finished.emit(job.song_id, job.model_key)
        elif self.outcome == "error":
            self.job_failed.emit(job.song_id, "boom")

    def cancel_song(self, song_id):
        self.cancelled.append(song_id)
        self.job_failed.emit(song_id, "Separation cancelled.")


class _FakeDownloader(QObject):
    progress = Signal(int, str)
    download_complete = Signal(str)
    error = Signal(str)

    def __init__(self, manager, fail):
        super().__init__()
        self._manager = manager
        self._fail = fail

    def start(self):
        QTimer.singleShot(0, self._run)

    def _run(self):
        self.progress.emit(100, "done")
        if self._fail:
            self.error.emit("Download failed: network")
        else:
            self._manager.downloaded = True
            self.download_complete.emit("model.onnx")

    def cancel(self):
        pass

    def wait(self, *_args):
        return True


class _FakeModels:
    def __init__(self, downloaded=True, fail_download=False):
        self.downloaded = downloaded
        self.fail_download = fail_download
        self.download_calls = 0

    def is_separation_model_downloaded(self, _key):
        return self.downloaded

    def download_size_mb(self, _key):
        return 180

    def download_separation_model(self, _key):
        self.download_calls += 1
        return _FakeDownloader(self, self.fail_download)

    def separation_model_path(self, key):
        return f"/models/{key}.onnx"


def _args(path, *extra):
    return cli.build_separate_parser().parse_args([str(path), *extra])


def _run(args, library, models, queue, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run_separate(
        args, library, models, queue,
        stdin=stdin or io.StringIO(""), out=out, err=err,
    )
    return code, out.getvalue(), err.getvalue()


def test_gui_startup_does_not_load_the_cli():
    """main.py runs before the splash; the CLI's audio imports must wait."""
    import subprocess

    code = (
        "import sys, main; "
        "print('src.cli' in sys.modules, 'sounddevice' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "False"]


def test_dispatch_detection():
    assert cli.separate_requested(["main.py", "separate", "x.wav"])
    assert not cli.separate_requested(["main.py", "x.wav", "separate"])
    assert cli.tui_requested(["main.py", "--tui"])
    assert not cli.tui_requested(["main.py"])


def test_parser_defaults_and_model_choices(tmp_path):
    args = _args(tmp_path / "a.wav")
    assert args.model is None
    assert args.artist == "Unknown Artist"
    assert set(cli.MODEL_KEYS) >= {"htdemucs", "mdx_inst_hq3", "scnet_small"}
    with pytest.raises(SystemExit):
        cli.build_separate_parser().parse_args(["a.wav", "--model", "nope"])


def test_separates_into_the_library(app, tmp_path, sample_audio_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    queue = _FakeQueue()
    code, out, err = _run(
        _args(sample_audio_path, "--model", "scnet_small", "--title", "Song"),
        library, _FakeModels(), queue,
    )
    assert code == 0, err
    [song] = library.songs
    assert song.title == "Song"
    assert song.model_used == "scnet_small"
    [job] = queue.jobs
    assert job.model_path == "/models/scnet_small.onnx"
    assert job.input_path == song.original_path
    assert "50%" in err
    assert song.stems_path in out


def test_title_defaults_to_the_file_name(app, tmp_path, sample_audio_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    code, _out, _err = _run(
        _args(sample_audio_path), library, _FakeModels(), _FakeQueue(),
    )
    assert code == 0
    assert library.songs[0].title == "test_audio"


def test_failed_separation_rolls_the_row_back(app, tmp_path, sample_audio_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    code, _out, err = _run(
        _args(sample_audio_path), library, _FakeModels(),
        _FakeQueue(outcome="error"),
    )
    assert code == 1
    assert library.songs == []
    assert err.strip()


def test_missing_file_is_an_error(app, tmp_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    code, _out, err = _run(
        _args(tmp_path / "nope.wav"), library, _FakeModels(), _FakeQueue(),
    )
    assert code == 2
    assert "No such file" in err
    assert library.songs == []


def test_missing_model_without_consent_stops(app, tmp_path, sample_audio_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    models = _FakeModels(downloaded=False)
    # Not a terminal, no --yes: nobody can agree to the download.
    code, _out, err = _run(_args(sample_audio_path), library, models,
                           _FakeQueue())
    assert code == 2
    assert "--yes" in err
    assert models.download_calls == 0
    assert library.songs == []


def test_yes_downloads_the_model_then_separates(
    app, tmp_path, sample_audio_path,
):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    models = _FakeModels(downloaded=False)
    code, _out, err = _run(_args(sample_audio_path, "--yes"), library, models,
                           _FakeQueue())
    assert code == 0, err
    assert models.download_calls == 1
    assert len(library.songs) == 1


def test_terminal_answer_agrees_to_the_download(
    app, tmp_path, sample_audio_path,
):
    class _Tty(io.StringIO):
        def isatty(self):
            return True

    library = SongLibrary(data_dir=str(tmp_path / "data"))
    models = _FakeModels(downloaded=False)
    code, _out, err = _run(_args(sample_audio_path), library, models,
                           _FakeQueue(), stdin=_Tty("y\n"))
    assert code == 0, err
    assert "about 180 MB" in err


def test_failed_download_adds_nothing(app, tmp_path, sample_audio_path):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    models = _FakeModels(downloaded=False, fail_download=True)
    code, _out, err = _run(_args(sample_audio_path, "--yes"), library, models,
                           _FakeQueue())
    assert code == 1
    assert library.songs == []
    assert "Download failed" in err or err.strip()


def test_instance_lock_refuses_a_second_holder(app):
    first = cli.acquire_instance_lock(io.StringIO())
    if first is None:
        pytest.skip("another stemma holds the lock on this machine")
    out = io.StringIO()
    try:
        assert cli.acquire_instance_lock(out) is None
        assert "already running" in out.getvalue()
    finally:
        first.detach()


def test_tui_without_textual_explains(monkeypatch, capsys):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "textual":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert cli.tui_main(["main.py", "--tui"]) == 1
    assert "pip install" in capsys.readouterr().err


def test_main_dispatches_before_the_gui(monkeypatch):
    import main

    calls = []
    monkeypatch.setattr(cli, "separate_main", lambda argv: calls.append(
        ("separate", argv)) or 0)
    monkeypatch.setattr(cli, "tui_main", lambda argv: calls.append(
        ("tui", argv)) or 0)
    monkeypatch.setattr(main, "main", lambda: calls.append(("gui",)) or 0)
    for argv in (["main.py", "separate", "a.wav"], ["main.py", "--tui"],
                 ["main.py"]):
        monkeypatch.setattr(main.sys, "argv", argv)
        assert main._run() == 0
    assert [c[0] for c in calls] == ["separate", "tui", "gui"]


def _family_path(manager, key):
    if key.startswith("mdx_"):
        return manager.mdx_model_path(key)
    if key.startswith("scnet_"):
        return manager.scnet_model_path(key)
    if key.startswith("roformer_"):
        return manager.roformer_model_path(key)
    return manager.model_path(is_6_stem=key == "htdemucs_6s")


def test_separation_model_helpers_match_each_family(tmp_path):
    from src.model_manager import ModelManager

    manager = ModelManager(data_dir=str(tmp_path))
    for key in cli.MODEL_KEYS:
        assert manager.separation_model_path(key) == _family_path(manager, key)
        assert manager.is_separation_model_downloaded(key) is False
        assert manager.download_size_mb(key) > 0
        downloader = manager.download_separation_model(key)
        # The downloader fetches this key's own files into models_dir.
        assert downloader.model_name == key
        assert downloader.models_dir == manager.models_dir
        if downloader._file_name:  # single-file families name their file
            assert downloader._file_name == os.path.basename(
                _family_path(manager, key)
            )
    assert os.path.basename(manager.separation_model_path("htdemucs_6s")) == (
        "htdemucs_6s.onnx"
    )


def test_no_console_means_no_cli(monkeypatch):
    # The windowed exe has no standard streams (PyInstaller sets None).
    monkeypatch.setattr(cli.sys, "stdout", None)
    assert cli.separate_main(["stemma", "separate", "a.wav"]) == 2
    assert cli.tui_main(["stemma", "--tui"]) == 2


def test_no_model_given_falls_back_to_the_default(
    app, tmp_path, sample_audio_path,
):
    library = SongLibrary(data_dir=str(tmp_path / "data"))
    queue = _FakeQueue()
    args = _args(sample_audio_path)
    assert args.model is None  # separate_main fills in the saved default
    code, _out, _err = _run(args, library, _FakeModels(), queue)
    assert code == 0
    assert queue.jobs[0].model_key == cli.DEFAULT_MODEL


def test_importing_main_and_cli_stays_headless():
    """Importing main.py must not pull in QtGui/QtWidgets, and src.cli must
    not pull in sounddevice (PortAudio) at import time."""
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import sys; import main, src.cli; "
        "assert 'PySide6.QtWidgets' not in sys.modules; "
        "assert 'PySide6.QtGui' not in sys.modules; "
        "assert 'sounddevice' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_tui_without_portaudio_explains(monkeypatch, capsys):
    import builtins
    import sys

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "src.tui.app":
            raise OSError("PortAudio library not found")
        return real_import(name, *args, **kwargs)

    # Windows release builds do not install textual; stub it so this test
    # reaches the PortAudio import path in any environment.
    monkeypatch.setitem(sys.modules, "textual", object())
    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert cli.tui_main(["main.py", "--tui"]) == 1
    err = capsys.readouterr().err
    assert "PortAudio" in err
    assert "libportaudio2" in err
