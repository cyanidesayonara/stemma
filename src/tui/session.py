"""What the terminal UI does to the library, player, and separation queue.

The TUI's screen code only reads this object and calls its methods, so the
behavior is testable without a terminal. It is a QObject: the player, model
downloads, and separation run on Qt threads, and the TUI pumps the Qt event
loop so their signals arrive here.
"""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QObject, Signal

from src.import_messages import describe_error, format_import_error
from src.library import Song
from src.player import (
    PITCH_MAX_SEMITONES,
    PITCH_MIN_SEMITONES,
    SPEED_PRESETS,
    StemLoadWorker,
)
from src.separation_queue import SeparationJob
from src.song_files import ALL_STEM_NAMES, song_stem_paths
from src.waveform import compute_peaks

# Columns the waveform overview is computed at; the screen resamples it.
OVERVIEW_BINS = 2000
VOLUME_STEP = 0.05
MAX_VOLUME = 2.0
SEEK_STEP_S = 5.0


class TuiSession(QObject):
    """State and actions behind the terminal UI.

    Signals:
        changed(): something the player panel shows changed; redraw it.
        library_changed(): a song row's text may have changed (songs added
            or removed, separation progress, which song is open or
            playing); rebuild the list.
        message(str): a short status line for the user.
    """

    changed = Signal()
    library_changed = Signal()
    message = Signal(str)

    def __init__(self, library, player, model_manager, queue) -> None:
        super().__init__()
        self.library = library
        self.player = player
        self.model_manager = model_manager
        self.queue = queue
        self.current_song_id: str | None = None
        self.loading_song_id: str | None = None
        self.selected_stem = 0
        self._progress: dict[str, tuple[int, str]] = {}
        self._load_worker: StemLoadWorker | None = None
        self._load_generation = 0
        self._downloader = None
        # Running QThreads (load workers and downloaders) kept alive until
        # their ``finished`` signal fires, so opening another song never
        # drops the last reference to a still-running thread.
        self._active_workers: list = []
        self._overview: np.ndarray | None = None
        self._overview_key: tuple | None = None
        # Whether a song folder holds stems, by song id. Checking the disk
        # for every row on every redraw stalled large libraries; only a
        # separation ending or a failed open changes the answer.
        self._has_stems: dict[str, bool] = {}
        # What the import dialog starts on: the GUI's saved default.
        self.default_model = "htdemucs"

        queue.job_queued.connect(self._on_job_queued)
        queue.job_progress.connect(self._on_job_progress)
        queue.job_finished.connect(self._on_job_finished)
        queue.job_failed.connect(self._on_job_failed)
        player.playback_failed.connect(self.message.emit)
        player.state_changed.connect(self._on_play_state)

    # ------------------------------------------------------------------
    # Library
    # ------------------------------------------------------------------

    def songs(self, query: str = "") -> list[Song]:
        """Library songs matching *query* (title or artist), by title."""
        needle = query.strip().casefold()
        found = [
            song for song in self.library.songs
            if not needle
            or needle in song.title.casefold()
            or needle in song.artist.casefold()
        ]
        return sorted(found, key=lambda s: (s.title.casefold(), s.id))

    def song_status(self, song: Song) -> str:
        """A short state for *song*'s row: separating, queued, or ''."""
        if song.id in self._progress:
            percent, _message = self._progress[song.id]
            if self.queue.active_song_id == song.id:
                return f"{percent}%"
            return "queued"
        if song.id == self.current_song_id:
            return "playing" if self.player.is_playing else "open"
        if not self.has_stems(song):
            return "no stems"
        return ""

    def has_stems(self, song: Song) -> bool:
        """Whether *song* has separated stems, cached per song."""
        known = self._has_stems.get(song.id)
        if known is None:
            known = bool(song_stem_paths(song.stems_path))
            self._has_stems[song.id] = known
        return known

    def _on_play_state(self, _playing: bool) -> None:
        self.changed.emit()
        self.library_changed.emit()

    @property
    def current_song(self) -> Song | None:
        if self.current_song_id is None:
            return None
        return self.library.get_song(self.current_song_id)

    # ------------------------------------------------------------------
    # Opening a song
    # ------------------------------------------------------------------

    def open_song(self, song_id: str) -> bool:
        """Start loading *song_id*; False when it cannot be opened yet."""
        song = self.library.get_song(song_id)
        if song is None:
            return False
        if self.queue.is_song_pending(song_id):
            self.message.emit(
                f"\"{song.title}\" is still separating. It opens here once "
                "it is done."
            )
            return False
        paths = song_stem_paths(song.stems_path)
        self._has_stems[song.id] = bool(paths)
        if not paths:
            self.library_changed.emit()
            self.message.emit(f"\"{song.title}\" has no stems to play.")
            return False
        self.player.stop()
        self.player.unload()
        self.current_song_id = None
        self.loading_song_id = song_id
        self._overview = None
        self._load_generation += 1
        worker = StemLoadWorker(
            paths, generation=self._load_generation, song_id=song_id,
        )
        worker.completed.connect(
            lambda stems, rate, w=worker: self._on_loaded(w, stems, rate)
        )
        worker.error.connect(
            lambda text, w=worker: self._on_load_error(w, text)
        )
        self._load_worker = worker
        self._retain_worker(worker)
        worker.start()
        self.message.emit(f"Loading \"{song.title}\"...")
        self.changed.emit()
        self.library_changed.emit()
        return True

    def _on_loaded(self, worker, stems: dict, sample_rate: int) -> None:
        if worker.generation != self._load_generation:
            return
        self.player.apply_loaded_stems(stems, sample_rate)
        self.current_song_id = worker.song_id
        self.loading_song_id = None
        self.selected_stem = 0
        song = self.current_song
        if song is not None:
            self.message.emit(f"Opened \"{song.title}\".")
        self.changed.emit()
        self.library_changed.emit()

    def _on_load_error(self, worker, text: str) -> None:
        if worker.generation != self._load_generation:
            return
        self.loading_song_id = None
        self.message.emit(text)
        self.changed.emit()

    # ------------------------------------------------------------------
    # Transport
    # ------------------------------------------------------------------

    def toggle_play(self) -> None:
        if not self.player.has_stems:
            return
        if self.player.is_playing:
            self.player.pause()
        else:
            self.player.play()
        self.changed.emit()

    def stop(self) -> None:
        self.player.stop()
        self.changed.emit()

    def seek_by(self, seconds: float) -> None:
        if not self.player.has_stems:
            return
        target = self.player.current_seconds + seconds
        self.player.seek(min(max(target, 0.0), self.player.total_seconds))
        self.changed.emit()

    def seek_to(self, seconds: float) -> None:
        if not self.player.has_stems:
            return
        self.player.seek(min(max(seconds, 0.0), self.player.total_seconds))
        self.changed.emit()

    def nudge_master(self, delta: float) -> None:
        volume = self.player.master_volume + delta
        self.player.set_master_volume(min(max(volume, 0.0), MAX_VOLUME))
        self.changed.emit()

    def step_speed(self, direction: int) -> None:
        """Move to the next faster (+1) or slower (-1) speed preset."""
        speed = self.player.speed
        if direction > 0:
            options = [p for p in SPEED_PRESETS if p > speed + 1e-6]
            target = options[0] if options else SPEED_PRESETS[-1]
        else:
            options = [p for p in SPEED_PRESETS if p < speed - 1e-6]
            target = options[-1] if options else SPEED_PRESETS[0]
        self.player.set_speed(target)
        self.changed.emit()

    def step_pitch(self, semitones: int) -> None:
        target = self.player.pitch_semitones + semitones
        self.player.set_pitch(
            min(max(target, PITCH_MIN_SEMITONES), PITCH_MAX_SEMITONES)
        )
        self.changed.emit()

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------

    def set_loop_a(self) -> None:
        if self.player.has_stems:
            self.player.set_loop_a(self.player.current_seconds)
            self.changed.emit()

    def set_loop_b(self) -> None:
        if self.player.has_stems:
            self.player.set_loop_b(self.player.current_seconds)
            self.changed.emit()

    def toggle_looping(self) -> None:
        if self.player.loop_a is None or self.player.loop_b is None:
            self.message.emit("Set loop points with A and B first.")
            return
        self.player.set_looping(not self.player.looping)
        self.changed.emit()

    def clear_loop(self) -> None:
        self.player.clear_loop()
        self.changed.emit()

    # ------------------------------------------------------------------
    # Stems
    # ------------------------------------------------------------------

    def stem_names(self) -> list[str]:
        """Loaded stems in display order, then recording takes."""
        stems = self.player.stems
        ordered = [name for name in ALL_STEM_NAMES if name in stems]
        return ordered + [name for name in stems if name not in ordered]

    def _stem(self, index: int | None) -> str | None:
        names = self.stem_names()
        if index is None:
            index = self.selected_stem
        if 0 <= index < len(names):
            return names[index]
        return None

    def select_stem(self, step: int) -> None:
        names = self.stem_names()
        if names:
            self.selected_stem = (self.selected_stem + step) % len(names)
            self.changed.emit()

    def toggle_mute(self, index: int | None = None) -> None:
        name = self._stem(index)
        if name is not None:
            self.player.set_mute(name, name not in self.player.muted_stems)
            self.changed.emit()

    def toggle_solo(self, index: int | None = None) -> None:
        name = self._stem(index)
        if name is not None:
            self.player.set_solo(name, name not in self.player.soloed_stems)
            self.changed.emit()

    def nudge_stem_volume(self, delta: float, index: int | None = None) -> None:
        name = self._stem(index)
        if name is not None:
            volume = self.player.get_volume(name) + delta
            self.player.set_volume(name, min(max(volume, 0.0), MAX_VOLUME))
            self.changed.emit()

    def stem_audible(self, name: str) -> bool:
        soloed = self.player.soloed_stems
        if soloed:
            return name in soloed
        return name not in self.player.muted_stems

    def overview(self) -> np.ndarray | None:
        """Peaks of what is heard, recomputed only when the mix changes."""
        if not self.player.has_stems:
            return None
        key = (
            self.current_song_id,
            frozenset(self.player.muted_stems),
            frozenset(self.player.soloed_stems),
            tuple(sorted(self.player.volumes.items())),
        )
        if key != self._overview_key or self._overview is None:
            self._overview = compute_peaks(
                self.player.stems,
                self.player.muted_stems,
                self.player.soloed_stems,
                self.player.volumes,
                OVERVIEW_BINS,
            )
            self._overview_key = key
        return self._overview

    # ------------------------------------------------------------------
    # Import and separation
    # ------------------------------------------------------------------

    def model_needs_download(self, model_key: str) -> int:
        """Megabytes to download before *model_key* can run (0 if none)."""
        if self.model_manager.is_separation_model_downloaded(model_key):
            return 0
        return max(1, self.model_manager.download_size_mb(model_key))

    def import_file(self, path: str, model_key: str) -> bool:
        """Add *path* to the library and queue its separation.

        Downloads the model first when it is missing; the screen asks the
        user before calling this for a model that needs a download.
        """
        path = os.path.abspath(os.path.expanduser(path.strip().strip('"')))
        if not os.path.isfile(path):
            self.message.emit(f"No such file: {path}")
            return False
        if self._downloader is not None:
            self.message.emit("A model is still downloading.")
            return False
        if not self.model_manager.is_separation_model_downloaded(model_key):
            downloader = self.model_manager.download_separation_model(
                model_key
            )
            self._downloader = downloader
            downloader.progress.connect(
                lambda percent, text: self.message.emit(
                    f"Downloading model: {percent}% {text}".rstrip()
                )
            )
            downloader.download_complete.connect(
                lambda _p: self._after_download(path, model_key)
            )
            downloader.error.connect(self._on_download_error)
            self._retain_worker(downloader)
            downloader.start()
            self.message.emit("Downloading the model...")
            return True
        return self._enqueue(path, model_key)

    def _after_download(self, path: str, model_key: str) -> None:
        self._downloader = None
        self._enqueue(path, model_key)

    def _on_download_error(self, text: str) -> None:
        self._downloader = None
        self.message.emit(format_import_error(text))

    def _enqueue(self, path: str, model_key: str) -> bool:
        title = os.path.splitext(os.path.basename(path))[0] or "Untitled"
        try:
            song = self.library.add_song(
                title=title, artist="Unknown Artist", original_path=path,
            )
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.message.emit(describe_error(exc, "Import failed"))
            return False
        self.queue.enqueue(SeparationJob(
            song_id=song.id,
            input_path=song.original_path,
            output_dir=song.stems_path,
            model_path=self.model_manager.separation_model_path(model_key),
            model_key=model_key,
        ))
        self.message.emit(f"Separating \"{song.title}\"...")
        self.library_changed.emit()
        return True

    def cancel_separation(self, song_id: str) -> None:
        if self.queue.is_song_pending(song_id):
            self.queue.cancel_song(song_id)

    def _on_job_queued(self, song_id: str) -> None:
        self._progress[song_id] = (0, "")
        self.library_changed.emit()

    def _on_job_progress(self, song_id: str, percent: int, text: str) -> None:
        self._progress[song_id] = (int(percent), text)
        self.library_changed.emit()

    def _on_job_finished(self, song_id: str, model_key: str) -> None:
        self._progress.pop(song_id, None)
        self._has_stems.pop(song_id, None)
        self.library_changed.emit()
        try:
            song = self.library.update_song(song_id, model_used=model_key)
        except KeyError:
            return
        self.message.emit(f"\"{song.title}\" is separated. Enter opens it.")

    def _on_job_failed(self, song_id: str, text: str) -> None:
        self._progress.pop(song_id, None)
        self._has_stems.pop(song_id, None)
        if self.library.get_song(song_id) is not None:
            try:
                self.library.remove_song(song_id)
            except (KeyError, OSError, ValueError):
                pass  # Still marked pending, so the next startup prunes it.
        self.message.emit(format_import_error(text))
        self.library_changed.emit()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _retain_worker(self, worker) -> None:
        """Keep *worker* alive until its ``finished`` signal fires."""
        self._active_workers.append(worker)
        finished = getattr(worker, "finished", None)
        if finished is not None:
            finished.connect(lambda w=worker: self._release_worker(w))

    def _release_worker(self, worker) -> None:
        try:
            self._active_workers.remove(worker)
        except ValueError:
            pass
        if self._load_worker is worker:
            self._load_worker = None

    def shutdown(self) -> bool:
        """Stop playback and background work before the process exits.

        Returns False when the separation did not stop (a stage that
        cannot be interrupted); the caller should then end the process,
        as the GUI does.
        """
        self._load_generation += 1
        if self._downloader is not None:
            self._downloader.cancel()
        workers = list(self._active_workers)
        for extra in (self._downloader, self._load_worker):
            if extra is not None and extra not in workers:
                workers.append(extra)
        for worker in workers:
            worker.wait(5000)
        self._active_workers.clear()
        self._downloader = None
        self._load_worker = None
        stopped = self.queue.shutdown()
        self.player.shutdown()
        return stopped is not False
