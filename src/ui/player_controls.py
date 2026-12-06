"""Player transport controls and per-stem mute/solo mixer.

PlayerControls remains the composition facade over TransportBar,
StemMixer, PracticeRack, and SongInfoBar. The transport bar hosts a
~280px stacked stem waveform view (``WaveformStackWidget``); peak jobs
route stem lanes here and per-stem mini waveforms were removed from the
mixer. Further practice-cockpit visual recomposition is deferred to later
v3.0 slices; this module preserves the shipped layout and public
integration points.
"""

from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import replace
import time

import numpy as np

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.beat_detector import (
    DetectionResult,
    DetectionWorker,
    transpose_chord,
    transpose_key,
)
from src.metronome import tap_tempo
from src.model_manager import model_label
from src.player import (
    RECORDING_STEM_PREFIX,
    SPEED_PRESETS,
    MultiTrackPlayer,
)
from src.practice_state import (
    MAX_SAVED_LOOPS,
    SavedLoop,
    default_loop_name,
    unique_loop_name,
)
from src.qt_signal_utils import safe_disconnect
from src.ui.animated_logo import AnimatedLogoWidget
from src.ui.control_primitives import format_time as _format_time
from src.ui.control_primitives import show_preset_value
from src.ui.practice_rack import CARD_TITLES, PracticeRack
from src.ui.separation_view import SeparationView
from src.ui.song_info_bar import SONG_INFO_TITLE, SongInfoBar
from src.ui.stem_mixer import RecordingStemRow, StemMixer, StemRow
from src.ui.styles import (
    STEM_COLORS_DARK,
    STEM_COLORS_LIGHT,
    badge_html,
    recording_color,
)
from src.ui.transport_bar import TransportBar
from src.song_sections import (
    merge_with_next,
    move_boundary,
    rename_section,
    section_index_at,
    split_section,
)
from src.ui.chord_lane import splice_chords
from src.ui.waveform_panel import WaveformPanel
from src.waveform import compute_stem_peaks

_PEAK_DEBOUNCE_MS = 80


def _compute_peaks_bg(stems, stem_bins=2000):
    """Compute per-stem peaks on a background thread.

    Mute/solo/volume are not applied here: the stacked lanes show each stem
    at full scale and express mix state as paint opacity, so peaks stay valid
    across mix changes and only need recomputing when the audio itself does.

    ``stem_bins`` matches the resolution the old single composite waveform
    used. Bin count is nearly free: the cost is the O(frames) pass over the
    audio, not the reduction into bins.
    """
    return {
        name: compute_stem_peaks(data, num_bins=stem_bins)
        for name, data in stems.items()
    }


_peak_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="peak")

# How long _cleanup_peak_thread waits for an in-flight peak computation
# before moving on to the detection drain. It does not cap how long closing
# takes: shutdown_peak_pool joins the pool thread afterwards, and the
# computation always finishes on its own. The result is discarded.
_PEAK_DRAIN_TIMEOUT_S = 2.0


def _get_peak_pool() -> ThreadPoolExecutor:
    """Return the module's peak-computation pool, recreating it if needed.

    ``closeEvent`` calls ``shutdown_peak_pool`` to let the interpreter
    exit promptly instead of blocking in atexit on an in-flight peak
    computation.  In test runs several ``MainWindow`` instances are
    constructed and closed sequentially; once the shared pool is shut
    down, later tests still expect it to accept submits.  Rather than
    plumb a per-window pool through every call site, we detect the
    shutdown state and lazily spin up a fresh pool.
    """
    global _peak_pool
    if getattr(_peak_pool, "_shutdown", False):
        _peak_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="peak",
        )
    return _peak_pool


def shutdown_peak_pool() -> None:
    """Shut down the module-level peak computation pool.

    Called from the main window's ``closeEvent`` so the interpreter
    doesn't block in ``atexit`` waiting for an in-flight waveform peak
    computation to finish.
    """
    _peak_pool.shutdown(wait=True, cancel_futures=True)


# The panels View can hide, top to bottom, with their menu names.
PANEL_TITLES = {"song_info": SONG_INFO_TITLE, **CARD_TITLES}


class PlayerControls(QWidget):
    """Transport controls and stem mixer panel."""

    # The A-B points or the loop switch changed.
    loop_changed = Signal()
    # A loop was saved, renamed, or deleted (#299).
    saved_loops_changed = Signal()
    # A section was renamed, moved, split, or merged, or the edits reset
    # (#309).
    sections_edited = Signal()
    # A stem's pan or EQ changed (#310).
    stem_tone_changed = Signal()
    # A panel's right-click Hide: a key from PANEL_TITLES.
    panel_hide_requested = Signal(str)
    # The practice cards were laid out again; see cards_shortfall.
    cards_reflowed = Signal()

    def __init__(self, player: MultiTrackPlayer,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._player = player
        self._stem_rows: dict[str, StemRow] = {}
        self._recording_rows: dict[str, RecordingStemRow] = {}
        self._theme = "dark"

        self._peaks_timer = QTimer(self)
        self._peaks_timer.setSingleShot(True)
        self._peaks_timer.setInterval(_PEAK_DEBOUNCE_MS)
        self._peaks_timer.timeout.connect(self._start_peak_computation)

        self._peak_future: Future | None = None
        self._peak_future_generation: int | None = None
        self._peak_generation = 0
        self._peak_refresh_pending = False
        self._cached_stem_peaks: dict[str, np.ndarray] | None = None
        self._peak_poll_timer = QTimer(self)
        self._peak_poll_timer.setInterval(16)  # ~60fps poll
        self._peak_poll_timer.timeout.connect(self._poll_peak_future)

        self._detection_worker: DetectionWorker | None = None
        # Keep Python refs to old workers until their OS threads finish;
        # prevents "QThread: Destroyed while thread is still running".
        self._orphaned_workers: list[DetectionWorker] = []
        # The newest detection request that arrived while a worker was still
        # running, as (start_sec, end_sec, generation). Only one detection
        # runs at a time; requests in between are dropped (see _run_detection).
        self._queued_detection: tuple | None = None
        # A loop detection asked for before the whole song was analysed;
        # it runs once the whole-song analysis finishes (#246 review).
        self._follow_up_region: tuple[float, float] | None = None
        self._model_manager = None  # set via set_model_manager()
        self._beat_model_path: str | None = None
        self._beat_model_downloader = None
        # Once the user says No to the beat model, or its download fails
        # (offline), detection uses the librosa fallback for the rest of
        # the session instead of asking or retrying on every song (#205,
        # #188).
        self._beat_model_unavailable = False
        self._beat_model_asking = False
        self._pending_detect_args: tuple | None = None
        self._pending_detect_generation: int | None = None
        self._detection_generation = 0
        self._closing = False
        # The open song's saved loops, kept in start-time order (#299).
        self._saved_loops: tuple[SavedLoop, ...] = ()
        # The open song's sections as the user edited them, or None to show
        # the detected ones (#309).
        self._section_edits: list[tuple[float, float, str]] | None = None
        self._key_conf: str = ""
        self._bpm_conf: str = ""
        self._detected_key_raw: str = ""
        self._detected_bpm_raw: str = ""
        # Chord display polling timer (~4 Hz).
        self._chord_timer = QTimer(self)
        self._chord_timer.setInterval(250)
        self._chord_timer.timeout.connect(self._update_chord_label)

        self._setup_ui()
        self._connect_signals()

    def _cleanup_peak_thread(self) -> None:
        """Wait for any pending peak computation before destruction."""
        self._peak_generation += 1
        self._peak_refresh_pending = False
        self._peaks_timer.stop()
        self._peak_poll_timer.stop()
        if self._peak_future is not None:
            # wait(), not result(): a slow or failed computation must not
            # raise out of closeEvent and skip the detection drain below.
            wait([self._peak_future], timeout=_PEAK_DRAIN_TIMEOUT_S)
        self._peak_future = None
        self._peak_future_generation = None
        if self._detection_worker is not None:
            safe_disconnect(self._detection_worker.completed)
            safe_disconnect(self._detection_worker.error)
            safe_disconnect(self._detection_worker.finished)
            self._detection_worker.wait()
            self._detection_worker = None

    def shutdown(self) -> None:
        """Drain all background workers before the app tears down.

        Called from MainWindow.closeEvent. Detection runs on every song
        load and takes seconds (ONNX beat tracking over the full mix);
        closing the app shortly after selecting a song used to leave a
        running parentless QThread to be reaped at interpreter exit,
        crashing with 'QThread: Destroyed while thread is still running'.
        """
        self._closing = True
        self._detection_generation += 1
        self._pending_detect_args = None
        self._pending_detect_generation = None
        downloader = self._beat_model_downloader
        self._beat_model_downloader = None
        if downloader is not None:
            safe_disconnect(downloader.progress)
            safe_disconnect(downloader.download_complete)
            safe_disconnect(downloader.error)
            downloader.cancel()
            if downloader.isRunning():
                downloader.wait()

        self._pitch_debounce.stop()
        self._speed_debounce.stop()
        self._cleanup_peak_thread()
        # Join any orphaned detection workers still finishing up.
        for worker in list(self._orphaned_workers):
            worker.wait()
        self._orphaned_workers.clear()

    @property
    def transport_bar(self) -> TransportBar:
        """Return the core transport component."""
        return self._transport_bar

    @property
    def waveform_panel(self) -> WaveformPanel:
        """Return the framed stem-lane waveform component."""
        return self._waveform_panel

    @property
    def stem_mixer(self) -> StemMixer:
        """Return the stem and recording mixer component."""
        return self._stem_mixer

    @property
    def practice_rack(self) -> PracticeRack:
        """Return the practice-control component."""
        return self._practice_rack

    @property
    def song_info_bar(self) -> SongInfoBar:
        """Return the song detection readout component."""
        return self._song_info_bar

    def _setup_component_ui(self) -> None:
        """Compose the shipped layout from cohesive child widgets."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)

        self._empty_widget = QWidget()
        empty_layout = QVBoxLayout(self._empty_widget)
        empty_layout.addStretch(1)
        self._empty_logo = AnimatedLogoWidget(self._theme)
        empty_layout.addWidget(
            self._empty_logo,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        self._hint_label = QLabel("Drop an audio file or use File > Import")
        self._hint_label.setObjectName("subtle-label")
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(
            self._hint_label,
            alignment=Qt.AlignmentFlag.AlignHCenter,
        )
        # Takes the hint's place while an import separates (#159).
        self._separation_view = SeparationView()
        self._separation_view.setVisible(False)
        empty_layout.addWidget(self._separation_view)
        empty_layout.addStretch(1)
        layout.addWidget(self._empty_widget, 1)

        self._controls_widget = QWidget()
        controls_layout = QVBoxLayout(self._controls_widget)
        controls_layout.setContentsMargins(0, 0, 0, 0)

        self._waveform_panel = WaveformPanel(self)
        self._song_info_bar = SongInfoBar(self)
        self._song_info_visible = True
        self._practice_rack = PracticeRack(self._song_info_bar, self)
        self._stem_mixer = StemMixer(self._player, self)

        # The waveform takes a tall window's spare height up to its cap.
        # Whatever is left opens between the practice cards and the mixer,
        # so the mixer stays on the anchored transport below it: those are
        # the controls a player reaches for between takes.
        controls_layout.addWidget(self._waveform_panel, 1)
        controls_layout.addWidget(self._practice_rack)
        controls_layout.addStretch()
        controls_layout.addWidget(self._stem_mixer)

        # The window may be as short as 600px. Waveform, practice cards, and
        # mixer together ask for more than that, and a squeezed QVBoxLayout
        # compresses its children past their minimums until they overlap.
        # Scrolling keeps every control reachable instead; at normal window
        # sizes the content fits and no scrollbar appears.
        self._controls_scroll = QScrollArea()
        self._controls_scroll.setWidget(self._controls_widget)
        self._controls_scroll.setWidgetResizable(True)
        self._controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        # It still scrolls to the focused child; as a Tab stop of its own it
        # was an invisible, unnamed stop (#186).
        self._controls_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._controls_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._controls_scroll.setVisible(False)
        layout.addWidget(self._controls_scroll, 1)

        # Anchored below the scroll area rather than inside it: play, stop,
        # record, and the master volume stay put no matter how far the
        # practice content is scrolled, and they sit closest to the mixer a
        # player reaches for between takes. Constructed after the scroll area
        # so Tab order follows the top-to-bottom layout rather than jumping
        # to the transport before the cards (#188).
        self._transport_bar = TransportBar(self)
        self._transport_bar.setVisible(False)
        layout.addWidget(self._transport_bar)

        # The small arpeggio logo sits at the transport's right end. Its fixed
        # width is part of the transport row's minimum, so it is what stops
        # the library splitter from squeezing the player side any narrower.
        self._arpeggio_label = self._transport_bar.logo

        self._bind_component_aliases()
        self._connect_component_signals()
        self._sync_tab_order()

        self._pitch_debounce = QTimer(self)
        self._pitch_debounce.setSingleShot(True)
        self._pitch_debounce.setInterval(100)
        self._pitch_debounce.timeout.connect(self._flush_pending_pitch)
        self._pending_pitch: int | None = None

        self._speed_debounce = QTimer(self)
        self._speed_debounce.setSingleShot(True)
        self._speed_debounce.setInterval(100)
        self._speed_debounce.timeout.connect(self._flush_pending_speed)
        self._pending_speed: float | None = None

        self._trainer_enabled = False
        self._trainer_start_speed = 0.75
        self._tap_times: list[float] = []

    def _bind_component_aliases(self) -> None:
        """Retain private names used by existing callers during extraction."""
        transport = self._transport_bar
        self._play_btn = transport.play_button
        self._stop_btn = transport.stop_button
        self._record_btn = transport.record_button
        self._time_label = transport.time_label
        self._master_vol_label_prefix = transport.master_volume_prefix
        self._master_volume_slider = transport.master_volume_slider
        self._master_volume_combo = transport.master_volume_combo
        self._waveform_frame = self._waveform_panel.frame
        self._waveform = self._waveform_panel.waveform
        self._chord_lane = self._waveform_panel.chord_lane
        self._section_ruler = self._waveform_panel.section_ruler
        self._play_icon = transport.play_icon
        self._pause_icon = transport.pause_icon
        self._stop_icon = transport.stop_icon
        self._record_icon = transport.record_icon

        practice = self._practice_rack
        self._count_in_label = practice._count_in_label
        self._ci_label = practice._count_in_prefix
        self._count_in_toggle = practice._count_in_toggle
        self._count_in_beats_spin = practice._count_in_beats_spin
        self._count_in_repeats_cb = practice._count_in_repeats
        self._loop_a_btn = practice._loop_a_button
        self._loop_b_btn = practice._loop_b_button
        self._loop_toggle_btn = practice._loop_toggle_button
        self._loop_clear_btn = practice._loop_clear_button
        self._loop_label = practice._loop_label
        self._speed_label = practice._speed_label
        self._speed_combo = practice._speed_combo
        self._pitch_label = practice._pitch_label
        self._pitch_spin = practice._pitch_spin
        self._trainer_check = practice._trainer_check
        self._trainer_start_combo = practice._trainer_start_combo
        self._trainer_status = practice._trainer_status
        self._metro_label = practice._metronome_label
        self._metronome_toggle = practice._metronome_toggle
        self._bpm_spin = practice._bpm_spin
        self._tap_btn = practice._tap_button
        self._beat_sync_btn = practice._beat_sync_button
        self._beat_nudge_spin = practice._beat_nudge_spin
        self._metronome_vol_slider = practice._metronome_volume_slider
        self._metronome_vol_combo = practice._metronome_volume_combo

        song_info = self._song_info_bar
        self._key_label = song_info.key_label
        self._chord_label = song_info.chord_label
        self._detected_bpm_label = song_info.detected_bpm_label

        mixer = self._stem_mixer
        self._stem_rows = mixer.stem_rows
        self._recording_rows = mixer.recording_rows
        self._mixer_label = mixer._mixer_label
        self._stems_frame = mixer._stems_frame
        self._stem_container = mixer._stem_container
        self._recordings_label = mixer._recordings_label
        self._recordings_frame = mixer._recordings_frame
        self._recordings_container = mixer._recordings_container

    def _connect_component_signals(self) -> None:
        """Route narrow component intents through facade coordination."""
        transport = self._transport_bar
        transport.play_pause_requested.connect(self._on_play_pause)
        transport.stop_requested.connect(self._on_stop)
        transport.record_toggled.connect(self._on_record_toggled)
        transport.master_volume_changed.connect(
            self._on_master_volume_requested
        )
        self._waveform_panel.seek_requested.connect(self._on_waveform_seek)
        self._song_info_bar.hide_requested.connect(
            lambda: self.panel_hide_requested.emit("song_info")
        )
        self._practice_rack.card_hide_requested.connect(
            self.panel_hide_requested
        )
        self._practice_rack.cards_reflowed.connect(self.cards_reflowed)
        self._section_ruler.loop_requested.connect(self.loop_section)
        ruler = self._section_ruler
        ruler.rename_requested.connect(self.request_rename_section)
        ruler.boundary_moved.connect(self.move_section_boundary)
        ruler.split_requested.connect(self.split_section_at)
        ruler.merge_requested.connect(self.merge_section_with_next)
        ruler.reset_requested.connect(self.reset_sections)

        practice = self._practice_rack
        practice.loop_a_requested.connect(self.set_loop_a)
        practice.loop_b_requested.connect(self.set_loop_b)
        practice.loop_toggled.connect(self._on_loop_toggled)
        practice.loop_clear_requested.connect(self._on_clear_loop)
        practice.loops_menu.aboutToShow.connect(self.populate_loops_menu)
        practice.speed_changed.connect(
            lambda _speed: self._on_speed_changed(
                self._speed_combo.currentIndex()
            )
        )
        practice.pitch_changed.connect(self._on_pitch_changed)
        practice.trainer_toggled.connect(self._on_trainer_toggled)
        practice.trainer_start_changed.connect(
            lambda _speed: self._on_trainer_start_changed(
                self._trainer_start_combo.currentIndex()
            )
        )
        practice.metronome_toggled.connect(self._on_metronome_toggled)
        practice.bpm_changed.connect(self._on_bpm_changed)
        practice.tap_requested.connect(self._on_tap)
        practice.beat_sync_toggled.connect(self._on_beat_sync_toggled)
        practice.beat_nudge_changed.connect(self._on_beat_nudge_changed)
        practice.metronome_volume_changed.connect(
            self._on_metronome_volume_requested
        )
        practice.count_in_toggled.connect(self._on_count_in_toggled)
        practice.count_in_beats_changed.connect(
            self._on_count_in_beats_changed
        )
        practice.count_in_repeats_toggled.connect(
            self._on_count_in_repeats_toggled
        )

        self._song_info_bar.key_redetect_requested.connect(
            self._request_key_redetection
        )
        self._song_info_bar.bpm_redetect_requested.connect(
            self._request_bpm_redetection
        )
        self._stem_mixer.mix_changed.connect(self._on_mixer_mix_changed)
        self._stem_mixer.tone_changed.connect(self.stem_tone_changed.emit)
        self._stem_mixer.rows_changed.connect(self._sync_tab_order)

    def _sync_tab_order(self) -> None:
        """Keep the anchored transport after the practice cards and mixer."""
        anchor = (
            self._stem_mixer.last_tab_widget()
            or self._practice_rack.last_tab_widget()
        )
        for widget in self._transport_bar.tab_order_widgets():
            QWidget.setTabOrder(anchor, widget)
            anchor = widget

    def _request_key_redetection(self) -> None:
        if self._player.stems:
            self._redetect_key_only()

    def _request_bpm_redetection(self) -> None:
        if self._player.stems:
            self._redetect_bpm_only()

    def _on_master_volume_requested(self, volume: float) -> None:
        self._player.set_master_volume(volume)

    def _on_metronome_volume_requested(self, volume: float) -> None:
        self._player.set_metronome_volume(volume)

    def _setup_ui(self) -> None:
        self._setup_component_ui()

    def apply_theme(self, theme: str, colors: dict[str, str]) -> None:
        """Switch all theme-dependent visuals to *theme*."""
        self._theme = theme
        self._transport_bar.apply_theme(colors, self._player.is_playing)
        self._waveform_panel.apply_theme(colors)
        self._play_icon = self._transport_bar.play_icon
        self._pause_icon = self._transport_bar.pause_icon
        self._stop_icon = self._transport_bar.stop_icon
        self._practice_rack.apply_theme(colors)

        frame = int(
            self._player.current_seconds * self._player.sample_rate
        )
        pitch = int(self._player.pitch_semitones)
        # Paused, the badge reads "--" (see _on_state_changed); only a
        # playing session shows the chord at the playhead.
        chord = (
            transpose_chord(self._player.chord_at(frame), pitch)
            if self._player.chord_sequence and self._player.is_playing
            else None
        )
        effective = None
        if self._detected_key_raw and pitch:
            effective = transpose_key(self._detected_key_raw, pitch)
        self._song_info_bar.apply_theme(
            theme,
            effective_key=effective,
            pitch=pitch,
            chord=chord,
            has_chords=bool(self._player.chord_sequence),
        )

        self._empty_logo.set_theme(theme)
        self._arpeggio_label.set_theme(theme)
        self._stem_mixer.apply_theme(theme)
        if self._cached_stem_peaks is not None:
            self._apply_stem_lanes_to_waveform(self._cached_stem_peaks)

    @property
    def separation_view(self) -> SeparationView:
        return self._separation_view

    def show_separation(self, title: str, artist: str) -> None:
        """Show a separating import in the empty player."""
        self._separation_view.start(title, artist)
        self._separation_view.setVisible(True)
        self._hint_label.setVisible(False)

    def update_separation(self, percent: int) -> None:
        """Pass a separation progress report to the empty player's view."""
        self._separation_view.update_progress(percent)

    def hide_separation(self) -> None:
        """Return the empty player to its drop hint."""
        self._separation_view.setVisible(False)
        self._hint_label.setVisible(True)

    def play_intro_animation(self, with_sound: bool = False) -> None:
        """Trigger the main logo's intro animation (notes + waves)."""
        self._empty_logo.play_intro(with_sound=with_sound)

    def _connect_signals(self) -> None:
        self._player.position_changed.connect(self._on_position_changed)
        self._player.state_changed.connect(self._on_state_changed)
        self._player.play_finished.connect(self._on_play_finished)
        self._player.speed_changed.connect(self._on_speed_applied)
        self._player.pitch_changed.connect(self._on_pitch_applied)
        self._player.loop_wrapped.connect(self._on_loop_wrapped)
        self._player.progressive_availability_changed.connect(
            self._on_progressive_availability_changed
        )

    def _on_progressive_availability_changed(
        self, available: int, total: int,
    ) -> None:
        """Show how much of a separating song can be played (#13)."""
        self.sync_separation_state(available, total)
        # Recording unlocks when the whole song is there.
        self.update_record_button_state()

    def sync_separation_state(
        self, available: int | None = None, total: int | None = None,
    ) -> None:
        """Mark the not-yet-separated part on the waveform and lanes.

        Called with the player's latest report, or with nothing to read the
        player again: the window calls it after ``set_stem_names``, which
        clears the lanes after that report has already arrived.
        """
        if available is None or total is None:
            available = self._player.available_frames
            total = self._player.total_frames
        separating = (
            self._player.is_progressive and total > 0 and available < total
        )
        if separating:
            self._waveform.set_available_ratio(available / total)
            self._waveform.set_waiting_for_separation(
                self._player.waiting_for_separation
            )
        else:
            self._waveform.set_available_ratio(None)
        self._chord_lane.set_awaiting_separation(separating)
        self._section_ruler.set_awaiting_separation(separating)

    def refresh_progressive_peaks(self) -> None:
        """Redraw the lanes as separated chunks arrive, without starving.

        Chunks can come about once a second on a fast GPU, while one peak
        pass over a long six-stem song takes several seconds. Bumping the
        generation would mark every pass stale before it landed, so the
        lanes (and the not-yet-separated veil over them) would never show.
        A pass over a partly filled buffer is still worth showing: let the
        one in flight land and queue a single pass behind it. Nor restart
        a running debounce timer: it would not fire until chunks stop.
        """
        future = self._peak_future
        if future is not None and not future.done():
            self._peak_refresh_pending = True
            return
        if not self._peaks_timer.isActive():
            self._peaks_timer.start()

    def refresh_peaks(self) -> None:
        """Recompute the lane peaks now, for example after the stems changed."""
        self._do_recompute_peaks()

    def set_stem_names(self, stem_names: list[str]) -> None:
        """Populate the stem mixer with rows for each stem."""
        self._invalidate_detection()
        self._cached_stem_peaks = None
        has_stems = bool(stem_names)
        self._empty_widget.setVisible(not has_stems)
        self._controls_scroll.setVisible(has_stems)
        self._transport_bar.setVisible(has_stems)
        self._stem_mixer.set_stem_names(stem_names)
        self._sync_waveform_lane_capacity()

        self._speed_combo.blockSignals(True)
        self._speed_combo.setCurrentText("1.0x")
        self._speed_combo.blockSignals(False)

        # Kill any in-flight debounce from the previous song so a pending
        # scroll doesn't fire set_pitch / set_speed against the freshly
        # loaded stems.
        self._pitch_debounce.stop()
        self._pending_pitch = None
        self._speed_debounce.stop()
        self._pending_speed = None

        self._pitch_spin.blockSignals(True)
        self._pitch_spin.setValue(0)
        self._pitch_spin.blockSignals(False)

        # Reset the trainer for the new song (speed was reset to 1.0x
        # above); leave the chosen start-speed preset as the user set it.
        self._trainer_check.blockSignals(True)
        self._trainer_check.setChecked(False)
        self._trainer_check.blockSignals(False)
        self._trainer_enabled = False
        self._update_trainer_status()

        self._record_btn.blockSignals(True)
        self._record_btn.setChecked(False)
        self._record_btn.blockSignals(False)
        self.update_record_button_state()

        # Auto-detect if no beat grid has been loaded yet.
        # Old sessions are handled by the det_ver gate in main_window: beat
        # times saved before DETECTION_VERSION are not restored, so this
        # fires.
        self._sync_chord_lane_from_player()
        if (
            has_stems
            and not self._player.beat_times
            and not self._player.is_progressive
        ):
            self.start_detection()

        if stem_names:
            self._waveform.set_loading(True)
            self._do_recompute_peaks()
        else:
            self._do_recompute_peaks()

    def clear_song(self) -> None:
        """Return to the empty logo state."""
        self._detach_detection_worker()
        self.set_saved_loops(())
        self._section_edits = None
        self.set_stem_names([])
        self._hint_label.setText("Drop an audio file or use File > Import")
        self._cached_stem_peaks = None
        self._waveform.set_loading(False)
        self._waveform.set_stem_lanes([], muted=set(), soloed=set())
        self._waveform.set_position(0.0)
        self._waveform.set_available_ratio(None)
        self._chord_lane.clear()
        self._section_ruler.clear()
        self._time_label.setText("0:00 / 0:00")
        self._song_info_bar.clear()
        self._key_conf = ""
        self._chord_timer.stop()
        self._detected_key_raw = ""
        self._detected_bpm_raw = ""
        self._bpm_conf = ""
        self._beat_sync_btn.blockSignals(True)
        self._beat_sync_btn.setChecked(False)
        self._beat_sync_btn.setEnabled(False)
        self._beat_sync_btn.blockSignals(False)

        self._beat_nudge_spin.blockSignals(True)
        self._beat_nudge_spin.setValue(0)
        self._beat_nudge_spin.blockSignals(False)

    def show_loading(self, title: str) -> None:
        """Show an intentional empty-state message while stems load."""
        self.clear_song()
        self._hint_label.setText(f"Loading {title}...")

    def restore_stem_state(
        self,
        muted: set[str],
        soloed: set[str],
        volumes: dict[str, float],
    ) -> None:
        """Restore per-stem mute/solo/volume state from a saved session.

        Setting the UI widgets triggers the connected player methods, so
        this also updates the player state.
        """
        self._stem_mixer.restore_stem_state(muted, soloed, volumes)
        self._do_recompute_peaks()

    def restore_stem_tone(self, pans: dict, eqs: dict) -> None:
        """Apply the open song's stored pans and EQs (stores nothing)."""
        self._stem_mixer.restore_tone(pans, eqs)

    def restore_loop_state(
        self,
        loop_a: float | None,
        loop_b: float | None,
        looping: bool,
    ) -> None:
        """Restore A-B loop state from a saved session."""
        if loop_a is not None:
            self._player.set_loop_a(loop_a)
        if loop_b is not None:
            self._player.set_loop_b(loop_b)
        self._loop_toggle_btn.setChecked(looping)
        # The button may already match while the player does not: loading a
        # song resets the player's loop but leaves the button alone.
        self._player.set_looping(looping)
        self._update_loop_label()
        self._update_waveform_loop_markers()

    def toggle_stem_mute(self, stem_name: str) -> None:
        """Toggle the mute state of a stem and update the UI button."""
        row = self._stem_rows.get(stem_name)
        if row is not None:
            is_muted = stem_name in self._player.muted_stems
            row.set_muted(not is_muted)

    # -- Transport slots --

    def _on_play_pause(self) -> None:
        if self._player.is_playing:
            self._player.pause()
        else:
            self._player.play()

    def _on_stop(self) -> None:
        self._player.stop()

    def set_master_volume(self, volume: float) -> None:
        """Set master volume from any entry point (shortcut, session load).

        Keeps the slider, percent label, and player in sync so callers
        don't need to update each surface separately.
        """
        value = max(0, min(200, int(round(float(volume) * 100))))
        if self._master_volume_slider.value() != value:
            self._master_volume_slider.blockSignals(True)
            self._master_volume_slider.setValue(value)
            self._master_volume_slider.blockSignals(False)
        show_preset_value(self._master_volume_combo, value)
        self._player.set_master_volume(value / 100.0)

    def _on_waveform_seek(self, seconds: float) -> None:
        self._player.seek(seconds)

    def _on_position_changed(self, pos_s: float) -> None:
        total = self._player.total_seconds
        self._time_label.setText(
            f"{_format_time(pos_s)} / {_format_time(total)}"
        )
        if total > 0:
            self._waveform.set_position(pos_s / total)
        self._waveform.set_waiting_for_separation(
            self._player.waiting_for_separation
        )
        self._chord_lane.set_position(pos_s)
        self._section_ruler.set_position(pos_s)
        self.update_count_in_display()
        self._refresh_synced_bpm(pos_s)

    def _refresh_synced_bpm(self, pos_s: float | None = None) -> None:
        """Show the live BPM at *pos_s* (default: the playhead) when synced.

        The live BPM is the local tempo times the playback speed, so a
        speed change or turning sync on refreshes it too, not only a
        position change: while paused the position does not move.
        """
        if not self._beat_sync_btn.isChecked():
            return
        if pos_s is None:
            pos_s = self._player.current_seconds
        frame = int(pos_s * self._player.sample_rate)
        ibpm = self._player.instantaneous_bpm_at(frame)
        if ibpm > 0:
            self._bpm_spin.blockSignals(True)
            self._bpm_spin.setValue(max(20, min(300, round(ibpm))))
            self._bpm_spin.blockSignals(False)

    def _update_chord_label(self) -> None:
        """Poll the player for the current chord and update the label."""
        if not self._player.is_playing:
            return
        frame = int(self._player.current_seconds * self._player.sample_rate)
        # Transposed like the key badge, so the two agree at any pitch.
        chord = transpose_chord(
            self._player.chord_at(frame), int(self._player.pitch_semitones)
        )
        self._chord_label.setText(
            self._badge_html("Chord:", chord if chord else "--")
        )

    def _on_state_changed(self, playing: bool) -> None:
        self._play_btn.setIcon(self._pause_icon if playing else self._play_icon)
        self._play_btn.setAccessibleName("Pause" if playing else "Play")
        self._waveform.set_waiting_for_separation(
            self._player.waiting_for_separation
        )
        if not playing:
            self._count_in_label.setText("")
            self._chord_timer.stop()
            # Show placeholder instead of the last detected chord.
            if self._player.chord_sequence:
                self._chord_label.setText(self._badge_html("Chord:", "--"))
            if not self._player.recording_armed:
                self._record_btn.blockSignals(True)
                self._record_btn.setChecked(False)
                self._record_btn.blockSignals(False)
        elif self._player.chord_sequence:
            self._chord_timer.start()

    def _on_play_finished(self) -> None:
        self._play_btn.setIcon(self._play_icon)
        self._play_btn.setAccessibleName("Play")
        self._chord_timer.stop()
        if self._player.chord_sequence:
            self._chord_label.setText(self._badge_html("Chord:", "--"))
        total = self._player.total_seconds
        if total > 0:
            self._waveform.set_position(
                self._player.current_seconds / total
            )
        else:
            self._waveform.set_position(0.0)
        self._chord_lane.set_position(self._player.current_seconds)
        self._section_ruler.set_position(self._player.current_seconds)

    def _build_stem_lanes(
        self, stem_peaks: dict[str, np.ndarray],
    ) -> list[tuple[str, np.ndarray, str]]:
        palette = (
            STEM_COLORS_DARK if self._theme == "dark" else STEM_COLORS_LIGHT
        )
        lanes: list[tuple[str, np.ndarray, str]] = []
        for name in self._stem_mixer.stem_names():
            peaks = stem_peaks.get(name)
            if peaks is None:
                continue
            if name in self._stem_mixer.recording_rows:
                color = recording_color(self._theme)
            else:
                color = palette.get(name, "#95a5a6")
            lanes.append((name, peaks, color))
        return lanes

    def _apply_stem_lanes_to_waveform(
        self, stem_peaks: dict[str, np.ndarray],
    ) -> None:
        try:
            _ = self._waveform
        except RuntimeError:
            return
        self._waveform.set_stem_lanes(
            self._build_stem_lanes(stem_peaks),
            muted=self._player.muted_stems,
            soloed=self._player.soloed_stems,
        )

    def _refresh_waveform_lane_mix(self) -> None:
        try:
            _ = self._waveform
        except RuntimeError:
            return
        if self._cached_stem_peaks is None:
            return
        self._waveform.update_lane_mix(
            muted=self._player.muted_stems,
            soloed=self._player.soloed_stems,
        )

    def _on_mixer_mix_changed(self) -> None:
        if self._cached_stem_peaks is not None:
            self._refresh_waveform_lane_mix()
            return
        self._recompute_peaks()

    def _recompute_peaks(self) -> None:
        """Schedule a debounced waveform peak recomputation.

        Rapid calls (e.g. dragging a volume slider) are batched so that
        only the final state triggers the expensive numpy computation.
        """
        self._peak_generation += 1
        self._peaks_timer.start()

    def _do_recompute_peaks(self) -> None:
        """Invalidate peak work and dispatch an immediate recomputation."""
        self._peak_generation += 1
        self._start_peak_computation()

    def _start_peak_computation(self) -> None:
        """Dispatch peak computation for the current generation."""
        self._peaks_timer.stop()

        if self._peak_future is not None and not self._peak_future.done():
            self._peak_refresh_pending = True
            return

        stems = self._player.stems
        if not stems:
            self._peak_refresh_pending = False
            self._cached_stem_peaks = None
            try:
                self._waveform.set_stem_lanes([], muted=set(), soloed=set())
            except RuntimeError:
                pass
            return

        self._peak_refresh_pending = False
        self._peak_future_generation = self._peak_generation
        self._peak_future = _get_peak_pool().submit(
            _compute_peaks_bg,
            stems=stems,
        )
        self._peak_poll_timer.start()

    def _poll_peak_future(self) -> None:
        """Check if the background peak computation has finished."""
        if self._peak_future is None or not self._peak_future.done():
            return
        self._peak_poll_timer.stop()
        future = self._peak_future
        future_generation = self._peak_future_generation
        self._peak_future = None
        self._peak_future_generation = None
        stale = future_generation != self._peak_generation
        failed = future.cancelled() or future.exception() is not None
        if not stale and not failed:
            try:
                stem_peaks = future.result()
            except Exception:
                failed = True
            else:
                self._on_peaks_computed(stem_peaks)

        refresh = stale or self._peak_refresh_pending
        self._peak_refresh_pending = False
        if refresh:
            self._start_peak_computation()

    def _on_peaks_computed(self, stem_peaks: dict) -> None:
        """Apply peak results from the background thread."""
        self._cached_stem_peaks = stem_peaks
        self._apply_stem_lanes_to_waveform(stem_peaks)
        try:
            _ = self._waveform
        except RuntimeError:
            return  # Widget was destroyed
        self._waveform.set_total_seconds(self._player.total_seconds)
        self._chord_lane.set_total_seconds(self._player.total_seconds)
        self._section_ruler.set_total_seconds(self._player.total_seconds)

    def _update_waveform_loop_markers(self) -> None:
        """Update loop marker positions on the waveform and section ruler."""
        total = self._player.total_seconds
        a = self._player.loop_a
        b = self._player.loop_b
        self._section_ruler.set_loop(a, b)
        if total > 0:
            a_ratio = a / total if a is not None else None
            b_ratio = b / total if b is not None else None
        else:
            a_ratio = None
            b_ratio = None
        self._waveform.set_loop_markers(a_ratio, b_ratio)

    # -- A-B loop slots --

    def set_loop_a(self) -> None:
        """Set loop A to the current playback position."""
        self._player.set_loop_a(self._player.current_seconds)
        self._update_loop_label()
        self._update_waveform_loop_markers()
        self._maybe_redetect_for_loop()
        self._update_trainer_status()

    def set_loop_b(self) -> None:
        """Set loop B to the current playback position."""
        self._player.set_loop_b(self._player.current_seconds)
        self._update_loop_label()
        self._update_waveform_loop_markers()
        self._maybe_redetect_for_loop()
        self._update_trainer_status()

    def _maybe_redetect_for_loop(self) -> None:
        """Re-run detection for the A-B region when both points are set."""
        a = self._player.loop_a
        b = self._player.loop_b
        if a is not None and b is not None and b > a:
            self.start_detection(start_sec=a, end_sec=b)

    def _on_loop_toggled(self, checked: bool) -> None:
        """Enable or disable A-B looping."""
        self._player.set_looping(checked)
        self.loop_changed.emit()

    def _on_clear_loop(self) -> None:
        """Clear loop points and disable looping."""
        self._player.clear_loop()
        self._loop_toggle_btn.setChecked(False)
        self._update_loop_label()
        self._update_waveform_loop_markers()
        self._update_trainer_status()
        # Re-detect for the full song after clearing A-B region.
        if self._player.stems:
            self.start_detection()

    def toggle_looping(self) -> None:
        """Toggle the loop button state (e.g. from keyboard shortcut)."""
        self._loop_toggle_btn.setChecked(not self._loop_toggle_btn.isChecked())

    # -- Song sections (experimental, #133) --------------------------------

    def loop_section(self, start: float, end: float) -> None:
        """Loop A-B over one section, on its bar lines, and turn looping on.

        From outside the section, playback jumps to its start so the loop
        is heard at once; from inside, it carries on where it is.
        """
        if end <= start:
            return
        self._player.clear_loop()
        self._player.set_loop_a(start)
        self._player.set_loop_b(end)
        if not self._loop_toggle_btn.isChecked():
            self._loop_toggle_btn.setChecked(True)
        else:
            self._player.set_looping(True)
        position = self._player.current_seconds
        if not start <= position < end:
            self._player.seek(start)
        self._update_loop_label()
        self._update_waveform_loop_markers()
        self._maybe_redetect_for_loop()
        self._update_trainer_status()

    def loop_section_at(self, seconds: float) -> None:
        """Loop the section playing at *seconds*, if there is one."""
        sections = self.sections
        index = section_index_at(sections, seconds)
        if index is not None:
            start, end, _ = sections[index]
            self.loop_section(start, end)

    def loop_current_section(self) -> None:
        """Loop the section under the playhead (keyboard shortcut)."""
        self.loop_section_at(self._player.current_seconds)

    # -- Saved loops (#299) --------------------------------------------------

    @property
    def saved_loops(self) -> tuple[SavedLoop, ...]:
        """The open song's saved loops, in start-time order."""
        return self._saved_loops

    def set_saved_loops(self, loops) -> None:
        """Show the saved loops of the song just opened (stores nothing)."""
        self._saved_loops = tuple(
            sorted(loops, key=lambda loop: (loop.a, loop.b))
        )[:MAX_SAVED_LOOPS]

    def _change_saved_loops(self, loops) -> None:
        self.set_saved_loops(loops)
        self.saved_loops_changed.emit()

    def _current_loop(self) -> tuple[float, float] | None:
        """The A-B region that is set, or None."""
        a, b = self._player.loop_a, self._player.loop_b
        if a is None or b is None or b <= a:
            return None
        return a, b

    def saved_index_of_current_loop(self) -> int | None:
        """The index of the saved loop the A-B region matches, if any."""
        region = self._current_loop()
        if region is None:
            return None
        a, b = region
        for index, loop in enumerate(self._saved_loops):
            if abs(loop.a - a) <= 0.01 and abs(loop.b - b) <= 0.01:
                return index
        return None

    def can_save_loop(self) -> bool:
        """True when the A-B region is set, new, and there is room."""
        return (
            self._player.has_stems
            and self._current_loop() is not None
            and self.saved_index_of_current_loop() is None
            and len(self._saved_loops) < MAX_SAVED_LOOPS
        )

    def default_loop_name(self) -> str:
        """The name a new loop is offered (its section, else its times)."""
        region = self._current_loop()
        if region is None:
            return ""
        return default_loop_name(
            region[0], region[1], self.sections, self._saved_loops,
        )

    def save_current_loop(self, name: str | None = None) -> SavedLoop | None:
        """Save the A-B region as *name* (or its default name).

        Returns the saved loop, or None when there is nothing to save.
        """
        if not self.can_save_loop():
            return None
        a, b = self._current_loop()
        if not name or not name.strip():
            name = self.default_loop_name()
        loop = SavedLoop(unique_loop_name(name, self._saved_loops), a, b)
        self._change_saved_loops((*self._saved_loops, loop))
        return loop

    def request_save_loop(self) -> None:
        """Ask for a name and save the A-B region (menu and Shift+S)."""
        if not self.can_save_loop():
            return
        name, ok = QInputDialog.getText(
            self, "Save Loop", "Name:", text=self.default_loop_name(),
        )
        if ok:
            self.save_current_loop(name)

    def saved_loop_is_playable(self, loop: SavedLoop) -> bool:
        """False for a loop past what a separating song has so far, or
        past the song's end (a hand-edited store could hold one)."""
        return (
            self._player.has_stems
            and loop.b <= self._player.total_seconds
            and (
                not self._player.is_progressive
                or loop.b <= self._player.available_seconds
            )
        )

    def apply_saved_loop(self, index: int) -> None:
        """Loop saved loop *index*, as a section loop does."""
        if not 0 <= index < len(self._saved_loops):
            return
        loop = self._saved_loops[index]
        if self.saved_loop_is_playable(loop):
            self.loop_section(loop.a, loop.b)

    def step_saved_loop(self, delta: int) -> None:
        """Loop the next (+1) or previous (-1) saved loop, wrapping round.

        From a saved loop, steps from it; otherwise from the playhead, so
        "next" is the first saved loop that starts after it. Loops that
        cannot play yet (past what a separating song has) are stepped over,
        so the step does not stick on one.
        """
        loops = self._saved_loops
        if not loops:
            return
        step = 1 if delta > 0 else -1
        current = self.saved_index_of_current_loop()
        if current is not None:
            index = (current + step) % len(loops)
        else:
            position = self._player.current_seconds
            if step > 0:
                later = [i for i, loop in enumerate(loops) if loop.a > position]
                index = later[0] if later else 0
            else:
                earlier = [
                    i for i, loop in enumerate(loops) if loop.a < position
                ]
                index = earlier[-1] if earlier else len(loops) - 1
        for _ in range(len(loops)):
            if self.saved_loop_is_playable(loops[index]):
                self.apply_saved_loop(index)
                return
            index = (index + step) % len(loops)

    def rename_saved_loop(self, index: int, name: str) -> None:
        """Rename saved loop *index*; a blank name changes nothing."""
        if not 0 <= index < len(self._saved_loops) or not name.strip():
            return
        others = self._saved_loops[:index] + self._saved_loops[index + 1:]
        loops = list(self._saved_loops)
        loops[index] = replace(loops[index], name=unique_loop_name(name, others))
        self._change_saved_loops(loops)

    def request_rename_saved_loop(self, index: int) -> None:
        """Ask for a new name for saved loop *index*."""
        if not 0 <= index < len(self._saved_loops):
            return
        name, ok = QInputDialog.getText(
            self, "Rename Loop", "Name:", text=self._saved_loops[index].name,
        )
        if ok:
            self.rename_saved_loop(index, name)

    def delete_saved_loop(self, index: int) -> None:
        """Forget saved loop *index*; the A-B region itself stays."""
        if not 0 <= index < len(self._saved_loops):
            return
        self._change_saved_loops(
            self._saved_loops[:index] + self._saved_loops[index + 1:]
        )

    def populate_loops_menu(self) -> None:
        """Fill the saved-loops menu for the song as it is now.

        Built each time the menu opens, so the Save entry and which loops
        can be played (a separating song has only part of itself) are
        always current.
        """
        menu = self._practice_rack.loops_menu
        menu.clear()
        # clear() leaves submenus alive: drop the last opening's.
        for old in menu.findChildren(QMenu):
            old.deleteLater()
        current = self.saved_index_of_current_loop()
        if not self._saved_loops:
            empty = menu.addAction("No saved loops")
            empty.setEnabled(False)
        for index, loop in enumerate(self._saved_loops):
            # "&" would be read as a mnemonic marker.
            action = menu.addAction(loop.label().replace("&", "&&"))
            action.setCheckable(True)
            action.setChecked(index == current)
            action.setEnabled(self.saved_loop_is_playable(loop))
            action.triggered.connect(
                lambda _checked=False, i=index: self.apply_saved_loop(i)
            )
        menu.addSeparator()
        # The key is shown after a tab, not set: setShortcut would register
        # a second Shift+S beside the window's own and make both ambiguous.
        save = menu.addAction("Save Loop...\tShift+S")
        save.setEnabled(self.can_save_loop())
        if current is not None:
            name = self._saved_loops[current].name.replace("&", "&&")
            save.setText(f"Saved as {name}")
        elif len(self._saved_loops) >= MAX_SAVED_LOOPS:
            save.setText(f"Save Loop (at most {MAX_SAVED_LOOPS} per song)")
        save.triggered.connect(lambda _checked=False: self.request_save_loop())
        if self._saved_loops:
            # Parented to the menu: a QMenu PySide made from addMenu(title)
            # was collected with its Python name, actions and all.
            rename = QMenu("Rename", menu)
            delete = QMenu("Delete", menu)
            menu.addMenu(rename)
            menu.addMenu(delete)
            for index, loop in enumerate(self._saved_loops):
                rename.addAction(loop.name.replace("&", "&&")).triggered.connect(
                    lambda _checked=False, i=index:
                        self.request_rename_saved_loop(i)
                )
                delete.addAction(loop.name.replace("&", "&&")).triggered.connect(
                    lambda _checked=False, i=index: self.delete_saved_loop(i)
                )

    def restore_sections(
        self, sections: list[tuple[float, float, str]],
    ) -> None:
        """Restore previously detected sections from QSettings."""
        self._player.set_sections(sections)
        self._show_sections()

    # -- Editing sections (#309) ---------------------------------------------

    @property
    def sections(self) -> list[tuple[float, float, str]]:
        """The sections shown: the user's edits, else the detected ones."""
        if self._section_edits is not None:
            return list(self._section_edits)
        return list(self._player.sections or [])

    @property
    def section_edits(self) -> tuple[tuple[float, float, str], ...] | None:
        """The open song's edited sections, or None when unedited."""
        if self._section_edits is None:
            return None
        return tuple(self._section_edits)

    def set_section_edits(self, sections) -> None:
        """Show the edits of the song just opened (stores nothing)."""
        self._section_edits = (
            None if sections is None
            else [(float(s), float(e), str(label)) for s, e, label in sections]
        )
        self._show_sections()

    def _show_sections(self) -> None:
        self._section_ruler.set_sections(self.sections)
        self._section_ruler.set_edited(self._section_edits is not None)

    def _change_sections(self, sections) -> None:
        if sections is None:
            return
        self.set_section_edits(sections)
        self.sections_edited.emit()

    def rename_section(self, index: int, name: str) -> None:
        """Rename section *index*; a blank name changes nothing."""
        self._change_sections(rename_section(self.sections, index, name))

    def request_rename_section(self, index: int) -> None:
        """Ask for a new name for section *index*."""
        sections = self.sections
        if not 0 <= index < len(sections):
            return
        # The label itself ("B", or "Chorus"), not "Section B": that is
        # what a new name replaces.
        name, ok = QInputDialog.getText(
            self, "Rename Section", "Name:", text=sections[index][2],
        )
        if ok:
            self.rename_section(index, name)

    def move_section_boundary(self, index: int, seconds: float) -> None:
        """Move section *index*'s start (and the previous one's end)."""
        self._change_sections(move_boundary(
            self.sections, index, seconds, self._section_ruler.bar_lines(),
        ))

    def split_section_at(self, seconds: float) -> None:
        """Cut the section at *seconds* in two, on the nearest bar line."""
        self._change_sections(split_section(
            self.sections, seconds, self._section_ruler.bar_lines(),
        ))

    def merge_section_with_next(self, index: int) -> None:
        """Join section *index* and the one after it."""
        self._change_sections(merge_with_next(self.sections, index))

    def reset_sections(self) -> None:
        """Forget the edits and show the detected sections again."""
        if self._section_edits is None:
            return
        self.set_section_edits(None)
        self.sections_edited.emit()

    def set_section_ruler_visible(self, visible: bool) -> None:
        """Show or hide the section ruler above the stem lanes (View menu)."""
        self._section_ruler.setVisible(visible)

    # -- Loop Trainer -----------------------------------------------------

    @property
    def trainer_enabled(self) -> bool:
        """Whether the loop trainer is currently on."""
        return self._trainer_enabled

    @property
    def trainer_start_speed(self) -> float:
        """The trainer's configured start-speed preset."""
        return self._trainer_start_speed

    def restore_trainer_state(
        self, enabled: bool, start_speed: float,
    ) -> None:
        """Restore trainer settings from a saved session.

        Sets the start-speed combo and enabled checkbox without letting
        the toggle immediately re-drop playback speed -- session restore
        drives speed separately.
        """
        idx = self._trainer_start_combo.findText(f"{start_speed}x")
        if idx >= 0:
            self._trainer_start_combo.blockSignals(True)
            self._trainer_start_combo.setCurrentIndex(idx)
            self._trainer_start_combo.blockSignals(False)
            self._trainer_start_speed = float(start_speed)
        self._trainer_check.blockSignals(True)
        self._trainer_check.setChecked(bool(enabled))
        self._trainer_check.blockSignals(False)
        self._trainer_enabled = bool(enabled)
        self._update_trainer_status()

    def _loop_region_valid(self) -> bool:
        """True when a usable A-B region (B > A) is set."""
        a = self._player.loop_a
        b = self._player.loop_b
        return a is not None and b is not None and b > a

    def _next_speed_up(self, speed: float) -> float | None:
        """Smallest speed preset greater than *speed*, capped at 1.0x.

        Returns None once the ramp has reached 1.0x (nothing above it
        that the trainer should step to).
        """
        for preset in SPEED_PRESETS:  # ascending
            if preset > speed + 1e-6 and preset <= 1.0 + 1e-6:
                return preset
        return None

    def _set_speed_preset(self, speed: float) -> None:
        """Drive the speed combo to *speed* (fires the normal render)."""
        idx = self._speed_combo.findText(f"{speed}x")
        if idx >= 0:
            self._speed_combo.setCurrentIndex(idx)

    def _on_trainer_toggled(self, checked: bool) -> None:
        """Enable/disable the trainer.

        Enabling with a valid loop region drops playback to the start
        speed; the ramp then advances one preset per loop repeat.
        """
        self._trainer_enabled = checked
        if checked and self._loop_region_valid():
            if self._player.speed != self._trainer_start_speed:
                self._set_speed_preset(self._trainer_start_speed)
        self._update_trainer_status()

    def _on_trainer_start_changed(self, _index: int) -> None:
        speed = self._trainer_start_combo.currentData()
        if speed is None:
            return
        self._trainer_start_speed = float(speed)
        # If the ramp is already above the new start, re-arm from it.
        if (self._trainer_enabled and self._loop_region_valid()
                and self._player.speed > self._trainer_start_speed):
            self._set_speed_preset(self._trainer_start_speed)
        self._update_trainer_status()

    def _on_loop_wrapped(self) -> None:
        """A-B loop repeated: step the trainer ramp up one preset."""
        if not self._trainer_enabled:
            return
        nxt = self._next_speed_up(self._player.speed)
        if nxt is not None:
            self._set_speed_preset(nxt)
        self._update_trainer_status()

    def _update_trainer_status(self) -> None:
        """Refresh the trainer readout next to the start combo."""
        if not self._trainer_enabled:
            self._trainer_status.setText("")
            return
        if not self._loop_region_valid():
            self._trainer_status.setText("(set an A-B loop)")
            return
        cur = self._player.speed
        if cur >= 1.0:
            self._trainer_status.setText("at 1.0x")
        else:
            self._trainer_status.setText(f"now {cur:g}x")

    def _update_loop_label(self) -> None:
        """Update the loop info label with current A/B points."""
        a = self._player.loop_a
        b = self._player.loop_b
        parts = []
        if a is not None:
            parts.append(f"A: {_format_time(a)}")
        if b is not None:
            parts.append(f"B: {_format_time(b)}")
        text = "  ".join(parts)
        self._loop_label.setText(text)
        # The times are drawn on the waveform; say them where assistive tech
        # and tooltips look for them too.
        base_tip = "Toggle A-B loop (L)"
        self._loop_toggle_btn.setToolTip(f"{base_tip}\n{text}" if text else base_tip)
        self._loop_toggle_btn.setAccessibleDescription(text)
        self.loop_changed.emit()

    # -- Speed control slots --

    def _on_speed_changed(self, index: int) -> None:
        """User selected a speed preset from the combo box.

        Briefly debounced so Shift+Up/Down cycling lands on the last
        preset; the player applies it live.
        """
        speed = self._speed_combo.currentData()
        if speed is None:
            return
        self._pending_speed = float(speed)
        self._speed_debounce.start()

    def _flush_pending_speed(self) -> None:
        """Apply the latest speed value after the debounce window expires."""
        if self._pending_speed is None:
            return
        speed = self._pending_speed
        self._pending_speed = None
        self._player.set_speed(speed)

    def flush_pending_changes(self) -> None:
        """Apply a speed or pitch change still waiting on its debounce."""
        self._speed_debounce.stop()
        self._flush_pending_speed()
        self._pitch_debounce.stop()
        self._flush_pending_pitch()

    def _on_speed_applied(self, speed: float) -> None:
        """Player finished stretching; update UI."""
        self._speed_combo.blockSignals(True)
        label = f"{speed}x"
        idx = self._speed_combo.findText(label)
        if idx >= 0:
            self._speed_combo.setCurrentIndex(idx)
        self._speed_combo.blockSignals(False)
        self._refresh_after_render()

    def _refresh_after_render(self) -> None:
        """Refresh everything that depends on the speed or pitch.

        The waveform stays as it is: positions are in song time at any
        speed, so the stems and their peaks never change.
        """
        self._refresh_key_label()
        self._chord_lane.set_pitch(int(self._player.pitch_semitones))
        self.update_record_button_state()
        self._update_trainer_status()
        self._refresh_synced_bpm()

    def cycle_speed(self, direction: int) -> None:
        """Cycle to the next/previous speed preset.

        Args:
            direction: +1 for faster, -1 for slower.
        """
        idx = self._speed_combo.currentIndex() + direction
        idx = max(0, min(idx, self._speed_combo.count() - 1))
        self._speed_combo.setCurrentIndex(idx)

    # -- Pitch control slots --

    def _on_pitch_changed(self, semitones: int) -> None:
        """User adjusted the pitch spinbox.

        Briefly debounced so a fast scroll lands on the last value; the
        player applies it live.
        """
        self._pending_pitch = int(semitones)
        self._pitch_debounce.start()

    def _flush_pending_pitch(self) -> None:
        """Apply the latest pitch value after the debounce window expires."""
        if self._pending_pitch is None:
            return
        pitch = self._pending_pitch
        self._pending_pitch = None
        self._player.set_pitch(pitch)

    def _on_pitch_applied(self, semitones: int) -> None:
        """Player finished pitch-shifting; update UI."""
        self._pitch_spin.blockSignals(True)
        self._pitch_spin.setValue(int(semitones))
        self._pitch_spin.blockSignals(False)
        self._refresh_after_render()

    def bump_pitch(self, direction: int) -> None:
        """Nudge the pitch spinbox by one semitone.

        Args:
            direction: +1 for up, -1 for down. Clamped by the spinbox range.
        """
        self._pitch_spin.setValue(self._pitch_spin.value() + direction)

    def _on_bpm_changed(self, value: int) -> None:
        """User changed the BPM spinbox."""
        self._player.set_metronome_bpm(float(value))

    def _on_tap(self) -> None:
        """Record a tap timestamp and update BPM."""
        now = time.monotonic()
        # Discard stale taps (> 2 seconds since last tap).
        if self._tap_times and (now - self._tap_times[-1]) > 2.0:
            self._tap_times.clear()
        self._tap_times.append(now)
        bpm = tap_tempo(self._tap_times)
        if bpm > 0:
            clamped = max(20, min(300, round(bpm)))
            self._bpm_spin.setValue(clamped)

    # -- Detection handlers --------------------------------------------------

    def eventFilter(self, obj, event):  # noqa: N802
        """Handle double-click on detection labels to re-detect."""
        if event.type() == QEvent.Type.MouseButtonDblClick:
            if obj is self._key_label and self._player.stems:
                self._redetect_key_only()
                return True
            if obj is self._detected_bpm_label and self._player.stems:
                self._redetect_bpm_only()
                return True
        return super().eventFilter(obj, event)

    def set_model_manager(self, manager) -> None:
        """Store the ModelManager and derive the beat model path."""
        self._model_manager = manager
        self._beat_model_path = manager.beat_model_path()

    def _analysis_stems(self) -> dict[str, np.ndarray]:
        """The song's own stems for detection, without recording takes.

        A take is the player's playing over the song, not the song: mixing
        it in shifted the detected key, beats, chords, and sections.
        """
        return {
            name: audio for name, audio in self._player.stems.items()
            if not name.startswith(RECORDING_STEM_PREFIX)
        }

    def start_detection(
        self,
        start_sec: float | None = None,
        end_sec: float | None = None,
        *,
        _model_ready: bool = False,
    ) -> None:
        """Start background BPM/key detection.

        Called automatically when stems load and when A-B loop points
        change.  Results are shown as suggestions only — the metronome
        BPM spinbox is *not* modified.

        If the beat_this ONNX model has not been downloaded yet, the user
        is asked first; it is then fetched and detection resumes on
        completion. A No or a failed download falls back to librosa for
        the rest of the session.
        """
        if self._closing or not self._player.stems:
            return
        is_region = start_sec is not None and end_sec is not None
        if is_region and self._player.sections is None:
            # The whole song has not been analysed yet (a fresh or stale
            # song): a loop run must not supersede that analysis, or the
            # song is left without sections, beats, and whole-song chords
            # (#246 review). Finish the song, then run the loop.
            self._follow_up_region = (float(start_sec), float(end_sec))
            if self._whole_song_detection_pending():
                return
            start_sec = end_sec = None
        elif not is_region and not _model_ready:
            # A new whole-song request (not the resume after the beat-model
            # prompt) replaces any loop that was waiting on the old one.
            self._follow_up_region = None
        self._detection_generation += 1
        generation = self._detection_generation
        self._pending_detect_args = None
        self._pending_detect_generation = None
        self._detach_detection_worker()
        # Before the beat-model check: its prompt and download come first,
        # and the lane must not read "No chords detected" meanwhile.
        self._chord_lane.set_detecting(True)
        if start_sec is None or end_sec is None:
            # Only whole-song detection finds sections.
            self._section_ruler.set_detecting(True)

        # Ensure beat_this model is available.
        if (not _model_ready
                and self._model_manager
                and not self._model_manager.is_beat_model_downloaded()):
            if self._beat_model_unavailable:
                self._beat_model_path = None
            else:
                self._pending_detect_args = (start_sec, end_sec)
                self._pending_detect_generation = generation
                self._request_beat_model()
                return

        self._run_detection(
            start_sec, end_sec, generation=generation,
        )

    def _invalidate_detection(self) -> None:
        """Invalidate pending and active detection work for old stems."""
        self._detection_generation += 1
        self._pending_detect_args = None
        self._pending_detect_generation = None
        self._queued_detection = None
        self._follow_up_region = None
        self._detach_detection_worker()

    def _whole_song_detection_pending(self) -> bool:
        """True while the current request is a whole-song analysis: running,
        queued behind a superseded worker, or waiting on the beat model."""
        generation = self._detection_generation
        worker = self._detection_worker
        if (
            worker is not None and worker.isRunning()
            and getattr(worker, "region", None) is None
            and getattr(worker, "_detection_generation", None) == generation
        ):
            return True
        queued = self._queued_detection
        if queued is not None and queued[2] == generation:
            return queued[0] is None or queued[1] is None
        if self._pending_detect_generation == generation:
            args = self._pending_detect_args or (None, None)
            return args[0] is None or args[1] is None
        return False

    def _run_follow_up_region(self) -> None:
        """Run the loop detection that waited for the whole song, if any."""
        region, self._follow_up_region = self._follow_up_region, None
        if region is not None:
            self.start_detection(*region)

    def _detection_running(self) -> bool:
        """True while any detection worker, current or superseded, runs."""
        current = self._detection_worker
        if current is not None and current.isRunning():
            return True
        return any(worker.isRunning() for worker in self._orphaned_workers)

    def _start_queued_detection(self) -> None:
        """Run the newest request that waited for a worker to finish."""
        if self._queued_detection is None or self._detection_running():
            return
        start_sec, end_sec, generation = self._queued_detection
        self._queued_detection = None
        self._run_detection(start_sec, end_sec, generation=generation)

    def _detach_detection_worker(self) -> None:
        """Disconnect and orphan the current detection worker, if any."""
        if self._detection_worker is None:
            return
        old = self._detection_worker
        safe_disconnect(old.completed)
        safe_disconnect(old.error)
        safe_disconnect(old.finished)
        if old.isRunning():
            self._orphaned_workers.append(old)
            old.finished.connect(
                self._on_orphaned_detection_finished,
                Qt.ConnectionType.QueuedConnection,
            )
            if not old.isRunning():
                self._reap_orphaned_detection_worker(old)
        else:
            old.setParent(None)
            old.deleteLater()
        self._detection_worker = None

    def _on_orphaned_detection_finished(self) -> None:
        worker = self.sender()
        self._reap_orphaned_detection_worker(worker)
        self._start_queued_detection()

    def _reap_orphaned_detection_worker(self, worker) -> None:
        """Release a stopped detection worker retained across replacement."""
        if worker in self._orphaned_workers:
            self._orphaned_workers.remove(worker)
            worker.setParent(None)
            worker.deleteLater()

    def _request_beat_model(self) -> None:
        """Ask for the beat model once, then download it or fall back.

        The prompt opens on the next event-loop turn, so the song-load
        handler that started detection finishes first (title, recordings,
        waveform peaks) instead of waiting behind the modal prompt.
        """
        if self._beat_model_downloader is not None or self._beat_model_asking:
            return  # already asking or downloading; pending args updated
        self._beat_model_asking = True
        QTimer.singleShot(0, self._ask_for_beat_model)

    def _ask_for_beat_model(self) -> None:
        """Show the deferred beat-model prompt and act on the answer."""
        if (
            self._closing
            or self._pending_detect_generation != self._detection_generation
            or not self._player.stems
        ):
            # Closed or superseded before the prompt opened: ask on the
            # next detection instead.
            self._beat_model_asking = False
            self._end_chord_lane_detecting_if_idle()
            return
        try:
            accepted = self._ask_beat_model_download()
        finally:
            self._beat_model_asking = False
        if self._closing:
            return
        if accepted:
            self._start_beat_model_download()
            return
        self._beat_model_unavailable = True
        self._beat_model_path = None
        self._resume_pending_detection()

    def _ask_beat_model_download(self) -> bool:
        """Ask before the first beat-model download; True to download.

        Worded like the import dialog's model prompt (#200), plus the
        host and what the model adds over the fallback.
        """
        manager = self._model_manager
        size_mb = manager.download_size_mb("beat_this")
        host = manager.beat_model_host()
        reply = QMessageBox.question(
            self,
            "Download model",
            f"stemma needs to download the {model_label('beat_this')} "
            f"(about {size_mb} MB, from {host}) once. It finds the beats "
            "and the first beat of each bar (downbeats) for the beat grid. "
            "It stays on this PC for later songs.\n\n"
            "Without it, tempo and key still work, but there are no "
            "downbeats.\n\nDownload it now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _start_beat_model_download(self) -> None:
        """Download beat_this.onnx, then resume detection."""
        if self._beat_model_downloader is not None:
            return  # already downloading
        self._song_info_bar.show_detection_status("downloading model...")

        dl = self._model_manager.download_beat_model()
        dl.progress.connect(self._on_beat_model_progress)
        dl.download_complete.connect(self._on_beat_model_ready)
        dl.error.connect(self._on_beat_model_error)
        self._beat_model_downloader = dl
        dl.start()

    def _on_beat_model_progress(self, percent: int, _message: str) -> None:
        """Show the download's progress in the detection readouts."""
        downloader = self.sender()
        if self._closing or downloader is not self._beat_model_downloader:
            return
        self._song_info_bar.show_detection_status(
            "downloading model...", f"{percent}%",
        )

    def _on_beat_model_ready(self, path: str) -> None:
        downloader = self.sender()
        if self._closing or downloader is not self._beat_model_downloader:
            return
        self._beat_model_downloader = None
        self._beat_model_path = path
        self._resume_pending_detection()

    def _on_beat_model_error(self, msg: str) -> None:
        downloader = self.sender()
        if self._closing or downloader is not self._beat_model_downloader:
            return
        self._beat_model_downloader = None
        # Fall through without the model (librosa fallback), and do not
        # retry this session: offline, each try costs a 30 s timeout.
        self._beat_model_unavailable = True
        self._beat_model_path = None
        self._resume_pending_detection()

    def _resume_pending_detection(self) -> None:
        """Run the detection that waited for the beat model, if current."""
        args = self._pending_detect_args or (None, None)
        generation = self._pending_detect_generation
        self._pending_detect_args = None
        self._pending_detect_generation = None
        if (
            generation != self._detection_generation
            or not self._player.stems
        ):
            self._end_chord_lane_detecting_if_idle()
            return
        self.start_detection(*args, _model_ready=True)

    def _end_chord_lane_detecting_if_idle(self) -> None:
        """Drop the lane's "Finding chords..." when no detection will run.

        Called where a request waiting on the beat model turned out stale
        or songless; a newer request would have taken over its slot.
        """
        if not self._detection_running():
            self._chord_lane.set_detecting(False)
            self._section_ruler.set_detecting(False)

    def _run_detection(
        self,
        start_sec: float | None = None,
        end_sec: float | None = None,
        *,
        generation: int | None = None,
    ) -> None:
        """Launch the DetectionWorker with the current model path."""
        if generation is None:
            generation = self._detection_generation
        if (
            self._closing
            or generation != self._detection_generation
            or not self._player.stems
        ):
            return
        self._song_info_bar.show_detection_status(
            "Key: detecting...", "Tempo: detecting...",
        )
        self._chord_lane.set_detecting(True)
        if start_sec is None or end_sec is None:
            self._section_ruler.set_detecting(True)

        # One detection at a time. A superseded worker keeps running after it
        # is detached, and rapid A-B loop clicks used to stack six or more
        # concurrent workers (ONNX, librosa, scipy) until the process crashed
        # (#168). Keep only the newest request and run it when the running
        # worker finishes.
        if self._detection_running():
            self._queued_detection = (start_sec, end_sec, generation)
            return

        worker = DetectionWorker(
            stems=self._analysis_stems(),
            sample_rate=self._player.sample_rate,
            model_path=self._beat_model_path,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        worker.completed.connect(self._on_detect_completed)
        worker.error.connect(self._on_detect_error)
        worker.finished.connect(self._on_detect_finished)
        worker._detection_generation = generation
        self._detection_worker = worker
        worker.start()

    def _badge_html(
        self, label: str, value: str, confidence: str = "",
    ) -> str:
        """Rich text for a detection badge (see styles.badge_html)."""
        return badge_html(self._theme, label, value, confidence)

    def _refresh_key_label(self) -> None:
        """Re-render the key badge, showing ``detected → effective`` when pitch != 0."""
        if not self._detected_key_raw:
            return
        pitch = int(self._player.pitch_semitones)
        # Through the info bar, which keeps the state a theme switch redraws
        # from; styling the label here left it in the old theme (#159).
        self._song_info_bar.set_key(
            self._detected_key_raw,
            self._key_conf,
            effective_key=(
                transpose_key(self._detected_key_raw, pitch) if pitch else None
            ),
            pitch=pitch,
        )

    def _update_sync_btn_state(self, has_beats: bool) -> None:
        """Update beat-sync button enabled state."""
        self._beat_sync_btn.setEnabled(has_beats)
        if not has_beats and self._beat_sync_btn.isChecked():
            self._beat_sync_btn.setChecked(False)
        # New beats change the live tempo even while paused.
        self._refresh_synced_bpm()

    def restore_beat_times(self, beat_times: list[float], downbeat_times: list[float]) -> None:
        """Restore beat times from a saved session and update UI."""
        self._player.set_beat_times(beat_times, downbeat_times)
        self._chord_lane.set_downbeats(downbeat_times)
        self._section_ruler.set_bar_lines(downbeat_times)
        self._update_sync_btn_state(len(beat_times) >= 2)

    def _on_detect_completed(self, result: DetectionResult) -> None:
        if not self._is_active_detection_sender():
            return
        # Store beat grid on the player.
        self._player.set_beat_times(result.beat_times, result.downbeat_times)

        # Enable/disable sync button based on whether beats were found.
        has_beats = len(result.beat_times) >= 2
        self._update_sync_btn_state(has_beats)

        # Update detected BPM label (suggestion only — does NOT set spinbox).
        if result.bpm > 0:
            self._bpm_conf = result.bpm_confidence
            self._detected_bpm_raw = f"~{round(result.bpm)} BPM"
            self._song_info_bar.set_bpm(
                self._detected_bpm_raw, result.bpm_confidence,
                precise=result.bpm,
            )
        else:
            self._song_info_bar.set_bpm("")
            self._bpm_conf = ""
            self._detected_bpm_raw = ""

        # Update key label.
        if result.key:
            self._key_conf = result.key_confidence
            self._detected_key_raw = result.key
            self._refresh_key_label()
        else:
            self._song_info_bar.set_key("")
            self._key_conf = ""
            self._detected_key_raw = ""

        # Store chord sequence and start polling timer. The player's
        # sequence is the one source of truth for the badge, the lane, and
        # the saved session, and it always covers the whole song: a loop
        # re-detection covers only the loop, so its chords are spliced in.
        region = self._detection_region()
        chords = list(result.chord_sequence)
        if region is not None:
            chords = splice_chords(
                list(self._player.chord_sequence), chords, *region,
            )
        if chords:
            self._player.set_chord_sequence(chords)
            self._song_info_bar.set_chord("--")
            if self._player.is_playing:
                self._chord_timer.start()
        else:
            self._player.set_chord_sequence([])
            self._song_info_bar.clear_chord()
            self._chord_timer.stop()
        self._chord_lane.set_chords(chords)
        if region is None:
            # Bar lines keep the whole song's downbeats.
            self._chord_lane.set_downbeats(result.downbeat_times)
            self._section_ruler.set_bar_lines(result.downbeat_times)
            # Sections describe the whole song: a loop re-detection, which
            # finds none, leaves them as they are.
            self._player.set_sections(result.sections)
            self._show_sections()
        self._chord_lane.set_detecting(False)
        self._section_ruler.set_detecting(False)
        if region is None:
            self._run_follow_up_region()

    def _detection_region(self) -> tuple[float, float] | None:
        """The A-B region the finished detection analysed, if any."""
        region = getattr(self.sender(), "region", None)
        return region if isinstance(region, tuple) else None

    def _on_detect_error(self, msg: str) -> None:
        if not self._is_active_detection_sender():
            return
        # Through the info bar, so its "detecting..." status is cleared
        # too: styling the labels here left that status stored, and the
        # next theme switch brought it back (#212 review).
        self._song_info_bar.clear()
        self._chord_timer.stop()
        if self._detection_region() is None:
            self._player.set_chord_sequence([])
            self._chord_lane.set_detection_failed()
            self._player.set_sections([])
            if self._section_edits is None:
                self._section_ruler.set_detection_failed()
            else:
                self._section_ruler.set_detecting(False)
        else:
            # A failed loop re-detection leaves the song's chords as they
            # were, in the player, the badge, and the lane alike.
            self._chord_lane.set_detecting(False)
            self._section_ruler.set_detecting(False)
            if self._player.chord_sequence:
                self._song_info_bar.set_chord("--")
                if self._player.is_playing:
                    self._chord_timer.start()
        self._detected_key_raw = ""
        self._detected_bpm_raw = ""
        self._key_conf = ""
        self._bpm_conf = ""
        if self._detection_region() is None:
            self._run_follow_up_region()

    def _on_detect_finished(self) -> None:
        if self._is_active_detection_sender():
            self._detection_worker = None
        self._start_queued_detection()

    def _is_active_detection_sender(self) -> bool:
        worker = self.sender()
        return (
            worker is self._detection_worker
            and getattr(worker, "_detection_generation", None)
            == self._detection_generation
        )

    def _redetect_key_only(self) -> None:
        """Re-run detection but only update the key label."""
        if self._detection_running():
            return  # Already running.
        self._detection_generation += 1
        generation = self._detection_generation
        self._song_info_bar.show_key_status("Key: detecting...")

        worker = DetectionWorker(
            stems=self._analysis_stems(),
            sample_rate=self._player.sample_rate,
            model_path=self._beat_model_path,
        )
        worker.completed.connect(self._on_key_only_completed)
        worker.error.connect(self._on_key_only_error)
        worker.finished.connect(self._on_detect_finished)
        worker._detection_generation = generation
        self._detection_worker = worker
        worker.start()

    def _on_key_only_error(self, msg: str) -> None:
        """Clear the key badge if re-detection fails (was stuck on
        'detecting...' because no error handler was connected)."""
        if not self._is_active_detection_sender():
            return
        self._song_info_bar.set_key("")

    def _on_key_only_completed(self, result: DetectionResult) -> None:
        """Update only the key label from a re-detection."""
        if not self._is_active_detection_sender():
            return
        if result.key:
            self._key_conf = result.key_confidence
            self._detected_key_raw = result.key
            self._refresh_key_label()
        else:
            self._song_info_bar.set_key("")
            self._key_conf = ""
            self._detected_key_raw = ""

    def _redetect_bpm_only(self) -> None:
        """Re-run detection but only update the BPM label."""
        if self._detection_running():
            return  # Already running.
        self._detection_generation += 1
        generation = self._detection_generation
        self._song_info_bar.show_bpm_status("Tempo: detecting...")

        worker = DetectionWorker(
            stems=self._analysis_stems(),
            sample_rate=self._player.sample_rate,
            model_path=self._beat_model_path,
        )
        worker.completed.connect(self._on_bpm_only_completed)
        worker.error.connect(self._on_bpm_only_error)
        worker.finished.connect(self._on_detect_finished)
        worker._detection_generation = generation
        self._detection_worker = worker
        worker.start()

    def _on_bpm_only_error(self, msg: str) -> None:
        """Clear the tempo badge if re-detection fails (was stuck on
        'detecting...' because no error handler was connected)."""
        if not self._is_active_detection_sender():
            return
        self._song_info_bar.set_bpm("")

    def _on_bpm_only_completed(self, result: DetectionResult) -> None:
        """Update only the BPM label from a re-detection."""
        if not self._is_active_detection_sender():
            return
        self._player.set_beat_times(result.beat_times, result.downbeat_times)
        self._chord_lane.set_downbeats(result.downbeat_times)
        self._section_ruler.set_bar_lines(result.downbeat_times)
        self._update_sync_btn_state(len(result.beat_times) >= 2)
        if result.bpm > 0:
            self._bpm_conf = result.bpm_confidence
            self._detected_bpm_raw = f"~{round(result.bpm)} BPM"
            self._song_info_bar.set_bpm(
                self._detected_bpm_raw, result.bpm_confidence,
                precise=result.bpm,
            )
        else:
            self._song_info_bar.set_bpm("")
            self._bpm_conf = ""
            self._detected_bpm_raw = ""

    @property
    def detected_key(self) -> str:
        """Return the raw detected key (e.g. "A minor"), or empty string."""
        return self._detected_key_raw

    @property
    def detected_bpm_text(self) -> str:
        """Return the raw detected BPM text (e.g. '~120 BPM'), or empty."""
        return self._detected_bpm_raw

    @property
    def key_confidence(self) -> str:
        """Return the last key confidence level, or empty string."""
        return self._key_conf

    @property
    def bpm_confidence(self) -> str:
        """Return the last BPM confidence level, or empty string."""
        return self._bpm_conf

    def restore_chord_sequence(
        self, chords: list[tuple[float, str]],
    ) -> None:
        """Restore a previously detected chord sequence from QSettings."""
        self._player.set_chord_sequence(chords)
        self._chord_lane.set_chords(chords)
        if chords:
            # Always apply badge style so the outline is visible even
            # before playback starts (fixes missing badge on app launch).
            self._song_info_bar.set_chord("--")
            if self._player.is_playing:
                self._chord_timer.start()

    def set_detected_key(self, key: str, confidence: str = "") -> None:
        """Restore a previously detected key label with colour and tooltip."""
        self._detected_key_raw = key
        if key:
            self._key_conf = confidence
            self._refresh_key_label()
        else:
            self._song_info_bar.set_key("")
            self._key_conf = ""

    def set_detected_bpm_text(
        self, text: str, confidence: str = "",
    ) -> None:
        """Restore a previously detected BPM suggestion label with colour and tooltip."""
        if text:
            # Strip old "Detected tempo: " prefix from legacy sessions.
            for prefix in ("Detected tempo: ~", "Detected tempo: "):
                if text.startswith(prefix):
                    text = text[len(prefix):]
                    break
            if not text.startswith("~"):
                text = f"~{text}"
            self._detected_bpm_raw = text
            self._bpm_conf = confidence
            self._song_info_bar.set_bpm(text, confidence)
        else:
            self._song_info_bar.set_bpm("")
            self._bpm_conf = ""
            self._detected_bpm_raw = ""

    # -- Metronome handlers --

    def _on_metronome_toggled(self, checked: bool) -> None:
        """User toggled the metronome on/off."""
        self._player.set_metronome_enabled(checked)

    def _on_beat_sync_toggled(self, checked: bool) -> None:
        """User toggled beat-sync mode for the metronome."""
        self._player.set_beat_sync_enabled(checked)
        if checked:
            # Make BPM spinbox read-only and show instantaneous BPM.
            self._bpm_spin.setReadOnly(True)
            self._bpm_spin.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            self._bpm_spin.setToolTip(
                "Metronome synced to detected beats (showing live BPM)"
            )
            self._tap_btn.setEnabled(False)
            self._refresh_synced_bpm()
        else:
            # Back to the manual tempo the metronome keeps, not the last
            # live value, so the box and the clicks agree.
            self._bpm_spin.blockSignals(True)
            self._bpm_spin.setValue(round(self._player.metronome_bpm))
            self._bpm_spin.blockSignals(False)
            self._bpm_spin.setReadOnly(False)
            self._bpm_spin.setButtonSymbols(
                QSpinBox.ButtonSymbols.UpDownArrows
            )
            self._bpm_spin.setToolTip("Metronome tempo")
            self._tap_btn.setEnabled(True)

    def _on_beat_nudge_changed(self, value: int) -> None:
        self._player.set_beat_sync_nudge_ms(float(value))

    @property
    def beat_sync_nudge_ms(self) -> float:
        """Return the user-selected sync nudge offset in ms."""
        return float(self._beat_nudge_spin.value())

    def set_beat_sync_nudge(self, offset_ms: float) -> None:
        """Restore the beat sync nudge offset from saved session."""
        self._beat_nudge_spin.setValue(int(offset_ms))

    @property
    def beat_sync_enabled(self) -> bool:
        """Return whether beat-sync mode is active."""
        return self._beat_sync_btn.isChecked()

    def set_beat_sync(self, enabled: bool) -> None:
        """Restore beat-sync state from a saved session."""
        self._beat_sync_btn.setChecked(enabled)

    def toggle_metronome(self) -> None:
        """Toggle metronome on/off (for keyboard shortcut)."""
        self._metronome_toggle.setChecked(
            not self._metronome_toggle.isChecked()
        )

    def restore_metronome_state(
        self, bpm: int, enabled: bool, volume: float
    ) -> None:
        """Restore metronome UI state from saved session."""
        self._bpm_spin.blockSignals(True)
        self._bpm_spin.setValue(bpm)
        self._bpm_spin.blockSignals(False)
        self._player.set_metronome_bpm(float(bpm))

        self._metronome_vol_slider.blockSignals(True)
        self._metronome_vol_slider.setValue(round(volume * 100))
        self._metronome_vol_slider.blockSignals(False)
        show_preset_value(self._metronome_vol_combo, round(volume * 100))
        self._player.set_metronome_volume(volume)

        self._metronome_toggle.blockSignals(True)
        self._metronome_toggle.setChecked(enabled)
        self._metronome_toggle.blockSignals(False)
        self._player.set_metronome_enabled(enabled)

    # -- Count-in handlers --

    def _on_count_in_toggled(self, checked: bool) -> None:
        """User toggled the count-in on/off."""
        self._player.set_count_in_enabled(checked)

    def _on_count_in_beats_changed(self, value: int) -> None:
        """User changed the count-in beat count."""
        self._player.set_count_in_beats(value)

    def _on_count_in_repeats_toggled(self, checked: bool) -> None:
        """User toggled count-in on loop repeats."""
        self._player.set_count_in_on_repeats(checked)

    def toggle_count_in(self) -> None:
        """Toggle count-in on/off (for keyboard shortcut)."""
        self._count_in_toggle.setChecked(
            not self._count_in_toggle.isChecked()
        )

    def update_count_in_display(self) -> None:
        """Update the count-in beat indicator from current player state."""
        if self._player.counting_in:
            beat = self._player.count_in_current_beat
            total = self._player.count_in_beats
            self._count_in_label.setText(f"{beat}/{total}")
        else:
            self._count_in_label.setText("")

    def restore_count_in_state(
        self, enabled: bool, beats: int, on_repeats: bool
    ) -> None:
        """Restore count-in UI state from a saved session."""
        self._count_in_beats_spin.blockSignals(True)
        self._count_in_beats_spin.setValue(beats)
        self._count_in_beats_spin.blockSignals(False)
        self._player.set_count_in_beats(beats)

        self._count_in_repeats_cb.blockSignals(True)
        self._count_in_repeats_cb.setChecked(on_repeats)
        self._count_in_repeats_cb.blockSignals(False)
        self._player.set_count_in_on_repeats(on_repeats)

        self._count_in_toggle.blockSignals(True)
        self._count_in_toggle.setChecked(enabled)
        self._count_in_toggle.blockSignals(False)
        self._player.set_count_in_enabled(enabled)

    # -- Recording handlers --

    def _on_record_toggled(self, checked: bool) -> None:
        """User toggled the record arm button."""
        self._player.arm_recording(checked)
        if checked and not self._player.recording_armed:
            self._record_btn.blockSignals(True)
            self._record_btn.setChecked(False)
            self._record_btn.blockSignals(False)

    def toggle_record(self) -> None:
        """Toggle recording arm (for keyboard shortcut).

        setChecked works even on a disabled button, so the shortcut
        must respect the disabled state itself -- otherwise R bypasses
        the take-limit and speed/pitch guards that disable the button.
        """
        if not self._record_btn.isEnabled():
            return
        self._record_btn.setChecked(not self._record_btn.isChecked())

    def add_recording_row(
        self, stem_name: str, display_name: str
    ) -> RecordingStemRow:
        """Add a recording take row to the recordings section."""
        row = self._stem_mixer.add_recording_row(stem_name, display_name)
        self._sync_waveform_lane_capacity()
        return row

    def remove_recording_row(self, stem_name: str) -> None:
        """Remove a recording take row by stem name."""
        self._stem_mixer.remove_recording_row(stem_name)
        self._sync_waveform_lane_capacity()

    def clear_recording_rows(self) -> None:
        """Remove all recording rows."""
        self._stem_mixer.clear_recording_rows()
        self._sync_waveform_lane_capacity()

    def set_chord_lane_visible(self, visible: bool) -> None:
        """Show or hide the chord lane under the stem lanes (View menu)."""
        self._chord_lane.setVisible(visible)

    def set_panel_visible(self, key: str, visible: bool) -> None:
        """Show or hide a panel from PANEL_TITLES (View menu)."""
        if key == "song_info":
            self._song_info_visible = visible
            self._song_info_bar.setVisible(visible)
        else:
            self._practice_rack.set_card_visible(key, visible)

    @property
    def cards_shortfall(self) -> int:
        """Pixels more width the practice cards need to share one row
        (negative: to spare); 0 while no song is shown."""
        if not self._controls_scroll.isVisible():
            return 0
        return self._practice_rack.side_by_side_shortfall

    def panel_visible(self, key: str) -> bool:
        """Whether the panel *key* is shown (it may still be off screen)."""
        if key == "song_info":
            return self._song_info_visible
        return self._practice_rack.card_visible(key)

    def _sync_chord_lane_from_player(self) -> None:
        """Start the chord lane and section ruler from the player's state.

        MainWindow restores saved chords, downbeats, and sections before
        the stems are named, so the player already holds them (or nothing).
        """
        lane = self._chord_lane
        lane.clear()
        lane.set_total_seconds(self._player.total_seconds)
        lane.set_chords(self._player.chord_sequence)
        lane.set_downbeats(self._player.downbeat_times)
        lane.set_pitch(int(self._player.pitch_semitones))

        ruler = self._section_ruler
        ruler.clear()
        ruler.set_total_seconds(self._player.total_seconds)
        ruler.set_bar_lines(self._player.downbeat_times)
        self._show_sections()
        ruler.set_loop(self._player.loop_a, self._player.loop_b)

    def _sync_waveform_lane_capacity(self) -> None:
        """Size the waveform's height cap to one lane per mixer row."""
        self._waveform.set_lane_capacity(
            len(self._stem_mixer.stem_names()),
            readable_lanes=len(self._stem_mixer.source_stem_names()),
        )

    @property
    def recording_count(self) -> int:
        """Return the number of recording take rows currently shown."""
        return self._stem_mixer.recording_count

    @property
    def max_recordings_reached(self) -> bool:
        """Return True if the maximum number of recording takes is reached."""
        return self._stem_mixer.max_recordings_reached

    def update_record_button_state(self) -> None:
        """Sync Record button enabled state with speed, pitch, and separation.

        A song that is still separating cannot record: playback pauses
        whenever it catches up with the separation while the microphone
        keeps going, so the take would drift out of time, and a cancelled
        separation removes the song folder the take is saved in.
        """
        at_identity = (
            self._player.speed == 1.0
            and self._player.pitch_semitones == 0
        )
        separating = self._player.is_progressive
        allowed = at_identity and not separating
        self._record_btn.setEnabled(allowed and self._player.has_stems)
        if not allowed:
            if separating:
                tip = "Recording is available once separation finishes"
            else:
                reasons = []
                if self._player.speed != 1.0:
                    reasons.append("1.0x speed")
                if self._player.pitch_semitones != 0:
                    reasons.append("0 st pitch")
                tip = "Recording requires " + " and ".join(reasons)
            self._record_btn.setToolTip(tip)
            if self._record_btn.isChecked():
                self._record_btn.blockSignals(True)
                self._record_btn.setChecked(False)
                self._record_btn.blockSignals(False)
                self._player.arm_recording(False)
        else:
            self._record_btn.setToolTip("Arm recording (R)")
