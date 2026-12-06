"""Command-line entry points that run without a window.

``python main.py separate FILE`` adds a file to the library and separates
it, printing progress, with the same library, model downloads, and
separation queue as the GUI. ``python main.py --tui`` starts the terminal
UI (``src/tui``), which needs the optional ``textual`` package.

Both take the GUI's single-instance lock: the library index has one writer
at a time.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
from typing import TextIO

from PySide6.QtCore import QCoreApplication, QEventLoop, QSharedMemory, QTimer

from src.app_settings import SEPARATION_MODELS, read_default_import_model
from src.import_messages import describe_error, format_import_error
from src.model_manager import ModelManager, model_label

# The GUI's lock (main.py). Any process that writes the library holds it.
SINGLE_INSTANCE_KEY = "stemma_single_instance_v1"
DEFAULT_MODEL = "htdemucs"
MODEL_KEYS = tuple(key for key, _label in SEPARATION_MODELS)
TEXTUAL_MISSING = (
    "The terminal UI needs the textual package. Install it with:\n"
    "    python -m pip install \"textual>=8.2,<9\""
)


def separate_requested(argv: list[str]) -> bool:
    """True when *argv* asks for the headless ``separate`` command."""
    return len(argv) > 1 and argv[1] == "separate"


def tui_requested(argv: list[str]) -> bool:
    """True when *argv* asks for the terminal UI."""
    return "--tui" in argv[1:]


def build_separate_parser() -> argparse.ArgumentParser:
    """Return the argument parser for ``separate``."""
    models = "; ".join(f"{key}: {label}" for key, label in SEPARATION_MODELS)
    parser = argparse.ArgumentParser(
        prog="stemma separate",
        description=(
            "Add an audio file to the stemma library and separate it into "
            "stems."
        ),
    )
    parser.add_argument("file", help="audio file to import")
    parser.add_argument(
        "--model", choices=MODEL_KEYS, default=None,
        help=(
            "separation model (default: the import default saved in "
            f"Preferences, else {DEFAULT_MODEL}). {models}"
        ),
    )
    parser.add_argument("--title", help="song title (default: file name)")
    parser.add_argument(
        "--artist", default="Unknown Artist", help="song artist",
    )
    parser.add_argument(
        "--yes", "-y", action="store_true",
        help="download the model without asking when it is missing",
    )
    return parser


def acquire_instance_lock(out: TextIO) -> QSharedMemory | None:
    """Take the single-instance lock, or explain and return None."""
    lock = QSharedMemory(SINGLE_INSTANCE_KEY)
    if lock.create(1):
        return lock
    print(
        "stemma is already running. Close it first: only one stemma can "
        "use the library at a time.",
        file=out,
    )
    return None


def _ask_yes_no(question: str, stdin: TextIO, out: TextIO) -> bool:
    """Ask *question* on a terminal; False when nobody can answer."""
    if not stdin.isatty():
        return False
    print(f"{question} [Y/n] ", end="", file=out, flush=True)
    try:
        answer = stdin.readline()
    except (KeyboardInterrupt, EOFError):
        return False
    return answer.strip().lower() in ("", "y", "yes")


class _Progress:
    """One rewriting progress line on a terminal, plain lines otherwise."""

    def __init__(self, out: TextIO) -> None:
        self._out = out
        self._tty = out.isatty()
        self._last = ""

    def update(self, percent: int, message: str) -> None:
        line = f"{max(0, min(100, int(percent))):3d}%  {message}".rstrip()
        if line == self._last:
            return
        self._last = line
        if self._tty:
            print(f"\r\x1b[2K{line}", end="", file=self._out, flush=True)
        else:
            print(line, file=self._out, flush=True)

    def done(self) -> None:
        if self._tty and self._last:
            print(file=self._out, flush=True)
        self._last = ""


def _run_until(loop: QEventLoop) -> None:
    """Run *loop*, letting Python's Ctrl+C handler run every 200 ms."""
    # Qt's loop never returns to Python on its own, so a pending SIGINT
    # would wait for the next Qt event; the timer gives it one.
    tick = QTimer()
    tick.timeout.connect(lambda: None)
    tick.start(200)
    try:
        loop.exec()
    finally:
        tick.stop()


def _download_model(model_manager, model_key: str, out: TextIO) -> str | None:
    """Download *model_key*; return an error message, or None on success."""
    downloader = model_manager.download_separation_model(model_key)
    progress = _Progress(out)
    loop = QEventLoop()
    result: dict[str, str | None] = {"error": None}

    def on_error(message: str) -> None:
        result["error"] = message
        loop.quit()

    downloader.progress.connect(progress.update)
    downloader.download_complete.connect(lambda _path: loop.quit())
    downloader.error.connect(on_error)
    previous = signal.signal(
        signal.SIGINT, lambda *_args: downloader.cancel(),
    )
    try:
        downloader.start()
        _run_until(loop)
        downloader.wait()
    finally:
        signal.signal(signal.SIGINT, previous)
        progress.done()
    return result["error"]


def run_separate(
    args: argparse.Namespace,
    library,
    model_manager,
    queue,
    *,
    stdin: TextIO = sys.stdin,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    """Import ``args.file`` into *library* and separate it through *queue*.

    Returns the process exit code. A failed or cancelled separation rolls
    the library row back, as the GUI does.
    """
    # Deferred: separation_queue pulls in onnxruntime and every separator.
    from src.separation_queue import SeparationJob  # noqa: PLC0415

    path = os.path.abspath(args.file)
    if not os.path.isfile(path):
        print(f"No such file: {args.file}", file=err)
        return 2
    model_key = args.model or DEFAULT_MODEL
    if not model_manager.is_separation_model_downloaded(model_key):
        size_mb = model_manager.download_size_mb(model_key)
        question = (
            f"stemma needs to download the {model_label(model_key)} "
            f"(about {size_mb} MB) once. Download it now?"
        )
        if not (args.yes or _ask_yes_no(question, stdin, err)):
            print(
                f"The {model_label(model_key)} is not downloaded. Run again "
                "with --yes to download it.",
                file=err,
            )
            return 2
        print(f"Downloading the {model_label(model_key)}...", file=err)
        error = _download_model(model_manager, model_key, err)
        if error is not None:
            print(format_import_error(error), file=err)
            return 1

    title = args.title or os.path.splitext(os.path.basename(path))[0]
    try:
        song = library.add_song(
            title=title or "Untitled", artist=args.artist,
            original_path=path,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the user
        print(describe_error(exc, "Import failed"), file=err)
        return 1

    progress = _Progress(err)
    loop = QEventLoop()
    outcome: dict[str, str | None] = {"error": None}

    def on_progress(song_id: str, percent: int, message: str) -> None:
        if song_id == song.id:
            progress.update(percent, message)

    def on_finished(song_id: str, finished_key: str) -> None:
        if song_id != song.id:
            return
        try:
            library.update_song(song.id, model_used=finished_key)
        except KeyError:
            pass
        loop.quit()

    def on_failed(song_id: str, message: str) -> None:
        if song_id != song.id:
            return
        outcome["error"] = message
        loop.quit()

    queue.job_progress.connect(on_progress)
    queue.job_finished.connect(on_finished)
    queue.job_failed.connect(on_failed)
    previous = signal.signal(
        signal.SIGINT, lambda *_args: queue.cancel_song(song.id),
    )
    try:
        queue.enqueue(SeparationJob(
            song_id=song.id,
            input_path=song.original_path,
            output_dir=song.stems_path,
            model_path=model_manager.separation_model_path(model_key),
            model_key=model_key,
        ))
        _run_until(loop)
    finally:
        signal.signal(signal.SIGINT, previous)
        progress.done()

    if outcome["error"] is not None:
        try:
            library.remove_song(song.id)
        except KeyError:
            pass
        except (OSError, ValueError):
            pass  # Still marked pending, so the next startup prunes it.
        print(format_import_error(outcome["error"]), file=err)
        return 1
    print(f"Separated \"{song.title}\" into {song.stems_path}", file=out)
    return 0


def has_console() -> bool:
    """True when this process has standard streams to talk through.

    The windowed (frozen) Windows build has none: PyInstaller sets them to
    None, so the command-line entry points have nobody to report to.
    """
    return all(
        stream is not None for stream in (sys.stdin, sys.stdout, sys.stderr)
    )


def separate_main(argv: list[str]) -> int:
    """Run ``stemma separate`` with *argv* (``argv[1] == "separate"``)."""
    if not has_console():
        return 2
    args = build_separate_parser().parse_args(argv[2:])
    app = QCoreApplication.instance() or QCoreApplication(argv[:1])
    app.setApplicationName("stemma")
    lock = acquire_instance_lock(sys.stderr)
    if lock is None:
        return 1
    # Deferred: the audio and inference stack loads only once the lock is
    # held and the arguments are valid.
    from src.data_paths import resolve_data_dir  # noqa: PLC0415
    from src.library import SongLibrary  # noqa: PLC0415
    from src.paths import app_root  # noqa: PLC0415
    from src.separation_queue import SeparationQueue  # noqa: PLC0415
    from src.settings_store import open_settings  # noqa: PLC0415

    settings = open_settings()
    if args.model is None:
        args.model = read_default_import_model(settings)
    try:
        data_dir = resolve_data_dir(app_root(), settings)
        library = SongLibrary(data_dir=data_dir)
    except OSError as exc:
        print(describe_error(exc, "Could not open the library"),
              file=sys.stderr)
        return 1
    queue = SeparationQueue()
    try:
        return run_separate(
            args, library, ModelManager(data_dir=data_dir), queue,
        )
    finally:
        queue.shutdown()
        _ = lock  # held until the work is done


def tui_main(argv: list[str]) -> int:
    """Start the terminal UI, or explain how to install what it needs."""
    if not has_console():
        return 2
    try:
        import textual  # noqa: F401, PLC0415 - optional dependency probe
    except ImportError:
        print(TEXTUAL_MISSING, file=sys.stderr)
        return 1
    from src.tui.app import run  # noqa: PLC0415 - needs textual

    return run(argv)
