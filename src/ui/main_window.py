"""Main application window layout.

Left panel: song library list.
Center: player controls and stem mixer.
Menu bar: File / Edit / Help; theme toggle in the menu bar corner.
"""

import glob
import json
import logging
import math
import os
import random
from collections import deque

import soundfile as sf
from PySide6.QtCore import (
    QByteArray,
    QEvent,
    QPointF,
    QRect,
    QSize,
    Qt,
    QTimer,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QKeyEvent,
    QKeySequence,
    QPainter,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.app_settings import (
    open_settings,
    normalize_input_device_setting,
    normalize_output_device_setting,
    output_device_indices_with_output,
    read_default_export_format,
    read_default_mp3_bitrate,
    read_latency_offset_ms,
    read_sync_recording_pitch,
)
from src.beat_detector import DETECTION_VERSION
from src.data_paths import consume_data_dir_reset_notice
from src.batch_export import BatchExportItem, BatchExportWorker
from src.exporter import ExportWorker, StemExporter, audible_stems
from src.import_messages import MSG_MODEL_DAMAGED, format_import_error
from src.launch_modes import NO_STARTUP_DIALOGS_ENV
from src.library import LibraryRecovery, Setlist, SongLibrary
from src.play_queue import PlayQueue
from src.separation_queue import SeparationQueue
from src.model_manager import ModelManager
from src.player import (
    PITCH_MAX_SEMITONES,
    PITCH_MIN_SEMITONES,
    MultiTrackPlayer,
    StemLoadWorker,
)
from src.practice_state import PracticeState
from src.progressive_buffer import SeparationBuffer
from src.qt_signal_utils import safe_disconnect
from src.separation_state import is_interrupted_import
from src.song_files import ALL_STEM_NAMES
from src.song_sections import parse_sections
from src.ui.batch_export_dialog import BatchExportDialog
from src.ui.animated_logo import AnimatedLogoWidget
from src.ui.library_panel import REPEAT_ALL, REPEAT_OFF, REPEAT_ONE, LibraryPanel
from src.ui.player_controls import (
    PANEL_TITLES,
    PlayerControls,
    _format_time,
    shutdown_peak_pool,
)
from src.ui.styles import (
    apply_tooltip_palette,
    get_colors,
    get_stylesheet,
    scaled_font_size,
    scaled_px,
)
from src.ui.waveform_stack_widget import lane_label
from src.version import __version__

logger = logging.getLogger("stemma")

# First-run client size, picked from renders of a six-stem song. 820 tall
# shows the waveform at its height cap, the practice cards, and all six stem
# rows with no scrolling. 1360 wide leaves the player about 1070 px beside a
# library of about 290: below about 1030 the three practice cards wrap to two
# rows, which costs the waveform about 100 px.
_FIRST_RUN_SIZE = QSize(1360, 820)
# Room left around a first-run window that the target does not fit: the
# width goes almost edge to edge so the cards stay on one row; the height
# keeps clear of the title bar and taskbar.
_FIRST_RUN_SIDE_MARGIN = 16
_FIRST_RUN_HEIGHT_SHARE = 0.92
# The library may give up to this much width to put the practice cards on
# one row (about 100 px of height on a 768 px screen), unless the user has
# dragged the divider. It gets it back when the cards no longer need it.
_LIBRARY_ROOM_CAP = 40
# The smallest window the layout is designed for, and the room a minimum
# leaves for the title bar on a screen shorter than that (#188).
_MINIMUM_SIZE = QSize(900, 600)
_MINIMUM_TITLE_BAR_ALLOWANCE = 40
# Frames of a large progressive chunk applied per event-loop turn: ten
# seconds of six stems copy in tens of milliseconds, the whole song in
# about 1.5 s (#293 review).
PROGRESSIVE_SLICE_FRAMES = 441_000


def minimum_window_size(area: QRect) -> QSize:
    """The window minimum for a screen whose available area is *area*.

    900 x 600 is larger than a 1080p screen at 200 % scale (960 x 516
    available), which left the window unable to fit; on such a screen the
    minimum shrinks to fit, and the content scrolls.
    """
    return QSize(
        min(_MINIMUM_SIZE.width(), area.width()),
        min(
            _MINIMUM_SIZE.height(),
            area.height() - _MINIMUM_TITLE_BAR_ALLOWANCE,
        ),
    )


def loop_export_frames(
    loop_a: float, loop_b: float, sample_rate: int,
) -> tuple[int, int]:
    """Frames of the exported loop region.

    Loop points are in song time at any speed, like the stems the exporter
    reads (they were once rescaled with rendered stems).
    """
    return int(loop_a * sample_rate), int(loop_b * sample_rate)


_AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".flac"})


def _skip_modal_startup_dialogs() -> bool:
    """True when a modal QMessageBox would block with no user to dismiss it."""
    return (
        os.environ.get("CI") == "true"
        or os.environ.get(NO_STARTUP_DIALOGS_ENV) == "1"
    )


def _is_audio_path(path: str) -> bool:
    """Return True if *path* has an audio file extension."""
    _, ext = os.path.splitext(path)
    return ext.lower() in _AUDIO_EXTENSIONS


_THEME_TOGGLE_ICON_PX = 18
# View > Chord Lane, on by default (#133).
_CHORD_LANE_SETTING = "view/chord_lane"
# View > Song Sections (Experimental), on by default (#133).
_SECTION_RULER_SETTING = "view/section_ruler"
# View > each panel in PANEL_TITLES, shown by default; stored per panel.
_PANEL_SETTING = "view/panel_{}"
# Menu text, with its accelerator, for each panel View can hide.
_PANEL_MENU_TEXT = {
    "song_info": "&Key, Chord and Tempo",
    "loop": "&Loop and Trainer",
    "speed": "Speed and &Pitch",
    "metronome": "&Metronome and Count-in",
}

# Keys a focused control uses for itself, ahead of the window shortcuts.
_NAVIGATION_KEYS = frozenset({
    Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
    Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_PageUp, Qt.Key.Key_PageDown,
})
# Controls that own the navigation keys while focused. An editable combo
# is covered by QComboBox: it keeps focus itself, not its line edit.
_NAVIGATION_KEY_WIDGETS = (
    QAbstractSlider,
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
)


def _moon_icon(color: QColor) -> QIcon:
    """Crisp crescent moon for the theme button (avoids weak font glyphs on Windows)."""
    s = _THEME_TOGGLE_ICON_PX
    pix = QPixmap(s, s)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    cx = s * 0.5
    cy = s * 0.5
    r_outer = s * 0.42
    p.drawEllipse(QPointF(cx, cy), r_outer, r_outer)
    p.setCompositionMode(
        QPainter.CompositionMode.CompositionMode_DestinationOut
    )
    p.drawEllipse(QPointF(cx + s * 0.20, cy), r_outer * 0.90, r_outer * 0.90)
    p.end()
    return QIcon(pix)


class MainWindow(QMainWindow):
    """Top-level application window for stemma."""

    def __init__(
        self,
        library: SongLibrary,
        player: MultiTrackPlayer,
        model_manager: ModelManager,
    ) -> None:
        super().__init__()
        self.setWindowTitle("stemma")
        self.setMinimumSize(_MINIMUM_SIZE)
        self._screen_hooked = False

        self._library = library
        self._player = player
        self._model_manager = model_manager
        self._current_song_id: str | None = None
        # The import whose separation the empty player is showing.
        self._watched_separation: str | None = None
        # The song open while it separates (its player stems are the
        # buffer's arrays), or None.
        self._progressive_song_id: str | None = None
        # The stems of the song being separated, filled from its first
        # chunk whether or not it is open, so it can be opened at any point
        # of its separation (#300).
        self._separation_buffer: SeparationBuffer | None = None
        # Large progressive chunks (HTDemucs resends the whole filtered song
        # at the end) are applied in slices across event-loop turns, so the
        # window does not freeze for the second or more one copy would take.
        self._progressive_backlog: deque[
            tuple[str, int, int, dict]
        ] = deque()
        # A finished separation whose backlog is still being applied.
        self._progressive_finish_pending: str | None = None
        self._progressive_apply_timer = QTimer(self)
        self._progressive_apply_timer.setSingleShot(True)
        self._progressive_apply_timer.setInterval(0)
        self._progressive_apply_timer.timeout.connect(
            self._apply_progressive_backlog
        )
        # The latest (song id, percent) report of the running separation.
        self._separation_percent: tuple[str | None, int] = (None, 0)
        self._export_worker: ExportWorker | BatchExportWorker | None = None
        self._export_progress: QProgressDialog | None = None
        self._play_queue = PlayQueue()
        self._navigating_from_queue = False
        self._shuffle_queue: list[str] = []
        self._volume_toast: QLabel | None = None
        self._volume_toast_timer: QTimer | None = None
        self._separation_queue = SeparationQueue(self)
        self._stem_load_generation = 0
        self._stem_load_worker: StemLoadWorker | None = None
        self._orphaned_stem_load_workers: list[StemLoadWorker] = []
        self._loading_song_id: str | None = None
        self._pending_autoplay_song_id: str | None = None
        self._active_load_autoplay: tuple[int, str] | None = None
        self._session_restore_song_id: str | None = None
        self._pending_restore_callbacks: list[tuple[object, object]] = []
        self._suppress_recording_reload = False
        # True while a loading song's controls are being filled in, so the
        # half-restored values are not stored as its practice state.
        self._restoring_practice = False
        # True while an autoplayed song's saved loop is held off; the stored
        # state keeps it armed until the user changes the loop.
        self._loop_held_off = False
        # Set once the user confirms quitting: no modal box may open then.
        self._quitting = False
        # Queued jobs all fail once the damaged model is deleted; offer the
        # fresh import once, not once per song.
        self._damaged_prompt_open = False

        self._settings = open_settings()
        self._theme = self._settings.value("theme", "dark")
        if self._theme not in ("dark", "light"):
            self._theme = "dark"

        # Remove library rows whose separation never finished (the app
        # was closed or crashed mid-job): their dirs hold no stems, so
        # the rows would be unplayable ghosts. Mirrors the import
        # dialog's failure rollback, across process restarts.
        self._prune_incomplete_songs()

        self._setup_ui()
        self._setup_menu()
        # The button the user last tabbed to, if it still has focus. Space and
        # Enter press only that one: buttons also take focus on a mouse
        # click, and Qt restores focus when the window reactivates or a
        # dialog closes, and re-pressing such a button on Space broke
        # clicking a control, then Space to play. focusNextPrevChild records
        # Tab navigation; focusChanged forgets the button when focus leaves.
        self._keyboard_focus_button: QAbstractButton | None = None
        QApplication.instance().focusChanged.connect(self._on_focus_changed)
        self._setup_shortcuts()
        self._connect_signals()
        self._restore_state()
        self.setAcceptDrops(True)

        self._player.set_input_device(
            normalize_input_device_setting(self._settings)
        )
        self._player.set_latency_offset_ms(
            read_latency_offset_ms(self._settings)
        )
        self._player.set_sync_recording_pitch(
            read_sync_recording_pitch(self._settings)
        )
        self._intro_pending = True
        QTimer.singleShot(0, self._maybe_show_data_dir_reset_notice)
        QTimer.singleShot(0, self._maybe_show_library_recovery_notice)
        QTimer.singleShot(0, self._maybe_warn_no_audio_output)
        QTimer.singleShot(0, self._restore_session)

    @property
    def player_controls(self) -> PlayerControls:
        """Public access for the player controls panel."""
        return self._player_controls

    @property
    def play_queue(self) -> PlayQueue:
        """Playback queue and active setlist coordinator."""
        return self._play_queue

    # ------------------------------------------------------------------
    # UI Setup
    # ------------------------------------------------------------------

    def _maybe_show_data_dir_reset_notice(self) -> None:
        """Tell the user if startup fell back from an invalid custom data path."""
        if _skip_modal_startup_dialogs():
            return
        msg = consume_data_dir_reset_notice(self._settings)
        if msg:
            QMessageBox.information(self, "Data folder", msg)

    def _maybe_show_library_recovery_notice(self) -> None:
        """Tell the user once if startup had to recover the library index."""
        if _skip_modal_startup_dialogs():
            return
        recovery = getattr(self._library, "recovery", None)
        if isinstance(recovery, LibraryRecovery):
            QMessageBox.warning(self, "Library", recovery.message)

    def _maybe_warn_no_audio_output(self) -> None:
        """Warn once at startup if PortAudio reports no output devices."""
        # Headless CI and test machines often have no output devices; a
        # modal dialog would block the process until dismissed and hangs
        # tests, including a later one when a test leaves its window behind.
        if _skip_modal_startup_dialogs():
            return
        valid = output_device_indices_with_output()
        if valid is not None and len(valid) == 0:
            QMessageBox.warning(
                self,
                "Audio output",
                "No audio output devices were found. Playback will not work "
                "until you connect speakers or headphones, or install an audio "
                "driver.\n\n"
                "You can still import and separate songs.",
            )

    def _on_playback_failed(self, message: str) -> None:
        """Show a dialog when the player cannot open an output stream."""
        QMessageBox.warning(self, "Playback", message)

    def _on_recording_unavailable(self, message: str) -> None:
        """Recording could not start; the player disarmed it and played on."""
        record_btn = self._player_controls._record_btn
        record_btn.blockSignals(True)
        record_btn.setChecked(False)
        record_btn.blockSignals(False)
        QMessageBox.warning(self, "Recording", message)

    def _on_recording_save_failed(self, message: str) -> None:
        """A take could not be written; the player kept it in memory."""
        QMessageBox.warning(self, "Recording", message)

    def _on_recording_silent(self, message: str) -> None:
        """A saved take holds only silence: point to the input settings.

        Deferred to the event loop, so a take saved while switching songs
        is reported once the switch is done rather than from inside it.
        Skipped while quitting, when no modal box may open.
        """
        if self._quitting:
            return
        QTimer.singleShot(
            0, lambda: self._show_silent_take_warning(message),
        )

    def _show_silent_take_warning(self, message: str) -> None:
        """Show the deferred silent-take warning unless quitting by now."""
        if self._quitting:
            return
        QMessageBox.warning(self, "Recording", message)

    def _setup_ui(self) -> None:
        """Build the main window layout."""
        self._library_panel = LibraryPanel(self._library)
        self._player_controls = PlayerControls(self._player)
        self._player_controls.set_model_manager(self._model_manager)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._library_panel)
        splitter.addWidget(self._player_controls)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 3)
        # Dragging the handle right stops at the player's minimum width,
        # set by the transport row that the arpeggio logo closes. As a
        # collapsible child the whole player could vanish behind the
        # library instead.
        splitter.setCollapsible(1, False)
        self._splitter = splitter
        # splitterMoved fires only for the user's own drags.
        self._splitter_dragged = False
        # Width the library has lent the player for the cards.
        self._room_lent = 0
        splitter.splitterMoved.connect(self._on_splitter_dragged)
        self._room_timer = QTimer(self)
        self._room_timer.setSingleShot(True)
        self._room_timer.setInterval(0)
        self._room_timer.timeout.connect(self._make_room_for_cards)
        self._player_controls.cards_reflowed.connect(self._room_timer.start)

        self.setCentralWidget(splitter)
        self.setStatusBar(None)  # No global status bar

    def _setup_menu(self) -> None:
        """Create the menu bar."""
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("&File")

        # Qt's standard Preferences and Quit keys have no Ctrl binding on
        # Windows (only the Settings and Exit hardware keys), so those
        # accelerators are spelled out; Ctrl+O is the standard Open.
        import_action = file_menu.addAction("&Import Song…")
        import_action.setShortcut(QKeySequence.StandardKey.Open)
        import_action.triggered.connect(self._on_import)

        export_action = file_menu.addAction("&Export Mix…")
        export_action.triggered.connect(self._on_export)

        close_song_action = file_menu.addAction("&Close Song")
        close_song_action.triggered.connect(self._on_close_song)

        file_menu.addSeparator()

        quit_action = file_menu.addAction("&Quit")
        quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        quit_action.triggered.connect(self.close)

        edit_menu = menu_bar.addMenu("&Edit")
        prefs_action = edit_menu.addAction("&Preferences…")
        prefs_action.setShortcut(QKeySequence("Ctrl+,"))
        prefs_action.triggered.connect(self._on_preferences)

        # The corner theme button takes no focus, so the keyboard reaches
        # the theme here (#186).
        view_menu = menu_bar.addMenu("&View")
        theme_action = view_menu.addAction("Switch &Theme")
        theme_action.triggered.connect(self._toggle_theme)
        view_menu.addSeparator()
        self._chord_lane_action = view_menu.addAction("&Chord Lane")
        self._chord_lane_action.setCheckable(True)
        self._chord_lane_action.setChecked(
            self._settings.value(_CHORD_LANE_SETTING, True, type=bool)
        )
        self._chord_lane_action.toggled.connect(self._on_chord_lane_toggled)
        self._player_controls.set_chord_lane_visible(
            self._chord_lane_action.isChecked()
        )
        self._section_ruler_action = view_menu.addAction(
            "Song &Sections (Experimental)"
        )
        self._section_ruler_action.setCheckable(True)
        self._section_ruler_action.setChecked(
            self._settings.value(_SECTION_RULER_SETTING, True, type=bool)
        )
        self._section_ruler_action.toggled.connect(
            self._on_section_ruler_toggled
        )
        self._player_controls.set_section_ruler_visible(
            self._section_ruler_action.isChecked()
        )
        # Panels a player may not need, so the rest fits without scrolling.
        # Each also hides from a right-click on its title.
        view_menu.addSeparator()
        self._panel_actions = {}
        for key in PANEL_TITLES:
            action = view_menu.addAction(_PANEL_MENU_TEXT[key])
            action.setCheckable(True)
            action.setChecked(self._settings.value(
                _PANEL_SETTING.format(key), True, type=bool,
            ))
            action.toggled.connect(
                lambda visible, key=key: self._on_panel_toggled(key, visible)
            )
            self._player_controls.set_panel_visible(key, action.isChecked())
            self._panel_actions[key] = action
        self._player_controls.panel_hide_requested.connect(
            lambda key: self._panel_actions[key].setChecked(False)
        )
        show_all_action = view_menu.addAction("Show &All")
        show_all_action.triggered.connect(self._show_all_panels)
        view_menu.addSeparator()
        self._play_queue_action = view_menu.addAction("Play &Queue")
        self._play_queue_action.setCheckable(True)
        self._play_queue_action.setChecked(False)
        self._play_queue_action.triggered.connect(
            self._library_panel.set_queue_visible
        )

        help_menu = menu_bar.addMenu("&Help")

        self._theme_btn = QPushButton()
        self._theme_btn.setObjectName("theme-toggle")
        self._theme_btn.setAccessibleName("Toggle theme")
        self._theme_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._theme_btn.setIconSize(
            QSize(_THEME_TOGGLE_ICON_PX, _THEME_TOGGLE_ICON_PX)
        )
        self._theme_btn.setFixedSize(30, 26)
        self._theme_btn.clicked.connect(self._toggle_theme)

        self._theme_corner = QWidget(menu_bar)
        corner_l = QHBoxLayout(self._theme_corner)
        corner_l.setContentsMargins(0, 4, 10, 0)
        corner_l.setSpacing(0)
        corner_l.addWidget(self._theme_btn)
        self._update_theme_btn()
        menu_bar.setCornerWidget(self._theme_corner)

        shortcuts_action = help_menu.addAction("&Keyboard Shortcuts")
        shortcuts_action.triggered.connect(self._on_keyboard_shortcuts)

        about_action = help_menu.addAction("&About stemma")
        about_action.triggered.connect(self._on_about)

    def _on_chord_lane_toggled(self, checked: bool) -> None:
        """Show or hide the chord lane and remember the choice."""
        self._player_controls.set_chord_lane_visible(checked)
        self._settings.setValue(_CHORD_LANE_SETTING, checked)

    def _on_section_ruler_toggled(self, checked: bool) -> None:
        """Show or hide the section ruler and remember the choice."""
        self._player_controls.set_section_ruler_visible(checked)
        self._settings.setValue(_SECTION_RULER_SETTING, checked)

    def _on_splitter_dragged(self, _pos: int, _index: int) -> None:
        # The user's divider is theirs: nothing more is lent or taken back.
        self._splitter_dragged = True

    def _make_room_for_cards(self) -> None:
        """Lend the player a little library width to put the cards on one row.

        Wrapped, the cards take about 100 px more height, which is what
        made a 1366 x 768 window scroll; at 1360 px wide they missed one row
        by a few pixels. The loan is measured from the library's own width
        (its current width plus what it has lent), so it is at most
        _LIBRARY_ROOM_CAP, never takes the library below its minimum, and
        is repaid as soon as the cards fit without it, or would wrap anyway.
        """
        if self._splitter_dragged:
            return
        lent = self._room_lent
        library = self._library_panel.width() + lent
        player = self._player_controls.width() - lent
        if library <= 0 or player <= 0:
            return
        wanted = max(0, lent + self._player_controls.cards_shortfall)
        floor = self._library_panel.minimumSizeHint().width()
        if wanted > _LIBRARY_ROOM_CAP or library - wanted < floor:
            wanted = 0
        if wanted == lent:
            return
        self._room_lent = wanted
        self._splitter.setSizes([library - wanted, player + wanted])

    def _on_panel_toggled(self, key: str, checked: bool) -> None:
        """Show or hide a View menu panel and remember the choice."""
        self._player_controls.set_panel_visible(key, checked)
        self._settings.setValue(_PANEL_SETTING.format(key), checked)

    def _show_all_panels(self) -> None:
        """View > Show All: every panel, lane, and ruler View can hide."""
        for action in (
            self._chord_lane_action,
            self._section_ruler_action,
            *self._panel_actions.values(),
        ):
            action.setChecked(True)

    def _setup_shortcuts(self) -> None:
        """Register global keyboard shortcuts (layout-independent).

        All shortcuts use letters, numbers, arrows, modifiers, or F-keys
        only — no symbol keys that vary across keyboard layouts.

        Shortcuts are guarded: they don't fire when the user is typing
        into a text field, spinbox, or editable combobox. Modifier
        combos (Ctrl+1-6, Shift+Up/Down) and F-keys bypass the guard
        since they can't collide with normal text entry. Arrows, Home, and
        End go to a focused slider, list, spinbox, combo, or text field
        instead (see event()).
        """
        g = self._guarded_shortcut  # Guarded: skipped when text input focused.
        u = self._unguarded_shortcut  # Unguarded: always fires.

        # -- Playback --
        # No auto-repeat: holding Space flipped a focused toggle about 30
        # times a second, and made play/pause flutter.
        g(Qt.Key.Key_Space, self._on_space_shortcut).setAutoRepeat(False)
        g(Qt.Key.Key_S, self._player.stop)

        # -- Navigation --
        g(Qt.Key.Key_Left, lambda: self._seek_by(-5.0))
        g(Qt.Key.Key_Right, lambda: self._seek_by(5.0))
        g(Qt.Key.Key_Home, lambda: self._player.seek(0.0))
        g(Qt.Key.Key_End, lambda: self._player.seek(self._player.total_seconds))

        # 0-9: Jump to percentage position (YouTube-style).
        for digit, key in enumerate([
            Qt.Key.Key_0, Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3,
            Qt.Key.Key_4, Qt.Key.Key_5, Qt.Key.Key_6, Qt.Key.Key_7,
            Qt.Key.Key_8, Qt.Key.Key_9,
        ]):
            g(key, self._make_position_jumper(digit / 10.0))

        # -- Volume --
        g(Qt.Key.Key_Up, lambda: self._adjust_master_volume(0.05))
        g(Qt.Key.Key_Down, lambda: self._adjust_master_volume(-0.05))

        # -- Speed (Shift+Up/Down) -- unguarded: modifier combos can't
        # collide with text entry.
        u(Qt.Modifier.SHIFT | Qt.Key.Key_Up,
          lambda: self._player_controls.cycle_speed(1))
        u(Qt.Modifier.SHIFT | Qt.Key.Key_Down,
          lambda: self._player_controls.cycle_speed(-1))

        # -- Pitch (Shift+Left/Right) -- unguarded; one semitone per press.
        u(Qt.Modifier.SHIFT | Qt.Key.Key_Right,
          lambda: self._player_controls.bump_pitch(1))
        u(Qt.Modifier.SHIFT | Qt.Key.Key_Left,
          lambda: self._player_controls.bump_pitch(-1))

        # -- Loop --
        g(Qt.Key.Key_A, self._player_controls.set_loop_a)
        g(Qt.Key.Key_B, self._player_controls.set_loop_b)
        g(Qt.Key.Key_L, self._player_controls.toggle_looping)
        g(Qt.Modifier.SHIFT | Qt.Key.Key_L,
          self._player_controls.loop_current_section)
        # Saved loops (#299): Shift with the S, N, and P they sit beside.
        g(Qt.Modifier.SHIFT | Qt.Key.Key_S,
          self._player_controls.request_save_loop)
        g(Qt.Modifier.SHIFT | Qt.Key.Key_N,
          lambda: self._player_controls.step_saved_loop(1))
        g(Qt.Modifier.SHIFT | Qt.Key.Key_P,
          lambda: self._player_controls.step_saved_loop(-1))

        # -- Metronome / Count-in / Recording --
        g(Qt.Key.Key_M, self._player_controls.toggle_metronome)
        g(Qt.Key.Key_C, self._player_controls.toggle_count_in)
        g(Qt.Key.Key_R, self._player_controls.toggle_record)

        # -- Stems (Ctrl+1-6) -- unguarded: Ctrl+digit isn't normal typing.
        stem_order = list(ALL_STEM_NAMES)
        for i, key in enumerate([
            Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3,
            Qt.Key.Key_4, Qt.Key.Key_5, Qt.Key.Key_6,
        ]):
            stem_name = stem_order[i]
            u(Qt.Modifier.CTRL | key, self._make_mute_toggler(stem_name))

        # -- Library navigation --
        g(Qt.Key.Key_N, lambda: self._advance_song(1))
        g(Qt.Key.Key_P, lambda: self._advance_song(-1))
        g(Qt.Key.Key_Q, self._library_panel.toggle_queue_visible)

        # -- Help -- unguarded: F-keys don't collide with text entry.
        u(Qt.Key.Key_F1, self._on_keyboard_shortcuts)

    def _guarded_shortcut(self, key, handler) -> QShortcut:
        """Register *handler* for *key*, skipped when a text input is focused.

        Prevents single-letter/digit shortcuts from stealing keystrokes
        meant for the library search box, spinboxes, or editable combos.
        """
        def wrapped():
            if self._text_input_has_focus():
                return
            handler()
        shortcut = QShortcut(QKeySequence(key), self)
        shortcut.activated.connect(wrapped)
        return shortcut

    def _unguarded_shortcut(self, key, handler) -> None:
        """Register *handler* for *key*. Fires regardless of focus."""
        QShortcut(QKeySequence(key), self).activated.connect(handler)

    def _text_input_has_focus(self) -> bool:
        """True when focus is on a widget that should absorb key input."""
        w = QApplication.focusWidget()
        if w is None:
            return False
        # The volume preset combos are editable only to show values between
        # presets; their line edit is read-only and takes no typing, so
        # Space and the letter shortcuts keep working after a pick.
        if isinstance(w, QLineEdit):
            return not w.isReadOnly()
        if isinstance(w, QComboBox):
            return w.isEditable() and not w.lineEdit().isReadOnly()
        return isinstance(w, QAbstractSpinBox)

    def _make_mute_toggler(self, stem_name: str):
        """Return a callable that toggles mute for a stem and updates the UI."""
        def toggle():
            self._player_controls.toggle_stem_mute(stem_name)
        return toggle

    def _make_position_jumper(self, fraction: float):
        """Return a callable that seeks to *fraction* (0.0–0.9) of the song."""
        def jump():
            self._player.seek(self._player.total_seconds * fraction)
        return jump

    def _adjust_master_volume(self, delta: float) -> None:
        """Adjust master volume by *delta* (clamped 0.0–2.0)."""
        new_vol = max(0.0, min(2.0, self._player.master_volume + delta))
        # Route through PlayerControls so the slider + percent label in
        # the transport row stay in sync with the player.
        self._player_controls.set_master_volume(new_vol)
        self._show_volume_toast(new_vol)

    def _show_volume_toast(self, volume: float) -> None:
        """Show a transient overlay with the current master volume."""
        if self._volume_toast is None:
            toast = QLabel(self)
            toast.setObjectName("volume-toast")
            toast.setAlignment(Qt.AlignmentFlag.AlignCenter)
            toast.setAttribute(
                Qt.WidgetAttribute.WA_TransparentForMouseEvents, True
            )
            # Catppuccin mocha crust with bright text — readable on both
            # themes without extra theme plumbing.
            toast.setStyleSheet(
                "background-color: rgba(17, 17, 27, 220);"
                "color: #cdd6f4;"
                "padding: 6px 14px;"
                "border-radius: 6px;"
                f"font-size: {scaled_font_size(11)};"
            )
            self._volume_toast = toast

            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(1500)
            timer.timeout.connect(self._volume_toast.hide)
            self._volume_toast_timer = timer

        pct = int(round(volume * 100))
        self._volume_toast.setText(f"Volume: {pct}%")
        self._volume_toast.adjustSize()
        # Top-center of the main window.
        x = (self.width() - self._volume_toast.width()) // 2
        y = 24
        self._volume_toast.move(x, y)
        self._volume_toast.show()
        self._volume_toast.raise_()
        self._volume_toast_timer.start()

    def _on_space_shortcut(self) -> None:
        """Press the focused button, or toggle play/pause if none has focus.

        Window shortcuts fire before the focused widget sees the key, so
        without this a keyboard user could tab to a button but never press
        it: Space always played or paused instead.
        """
        # An immediate click: animateClick would leave the button down, and
        # the Space key release that follows would click it a second time.
        if not self._press_focused_button(animate=False):
            self._on_shortcut_play_pause()

    def focusNextPrevChild(self, next: bool) -> bool:  # noqa: A002, N802
        """Record the button the user tabs to.

        Tab and Shift+Tab bubble up to the window through
        QWidget.focusNextPrevChild, so this sees keyboard navigation only:
        not mouse clicks, window reactivation, or focus restored after a
        dialog closes.
        """
        moved = super().focusNextPrevChild(next)
        widget = QApplication.focusWidget()
        if isinstance(widget, QAbstractButton) and self.isAncestorOf(widget):
            self._keyboard_focus_button = widget
        return moved

    def _on_focus_changed(self, _old, new) -> None:
        """Forget the tabbed-to button once focus is anywhere else."""
        if new is not self._keyboard_focus_button:
            self._keyboard_focus_button = None

    def _press_focused_button(self, *, animate: bool = True) -> bool:
        """Click the keyboard-focused enabled button, if there is one.

        Only keyboard focus counts: a clicked button keeps focus, but Space
        should still play or pause afterwards.
        """
        widget = QApplication.focusWidget()
        if (
            widget is self._keyboard_focus_button
            and isinstance(widget, QAbstractButton)
            and widget.isEnabled()
            and widget.isVisible()
            and self.isAncestorOf(widget)
        ):
            if animate:
                widget.animateClick()
            else:
                widget.click()
            return True
        return False

    def event(self, event: QEvent) -> bool:
        """Hand navigation keys to the focused control that uses them.

        Qt sends ShortcutOverride to the focus widget and then up its
        parents before any window shortcut fires; accepting it delivers
        the key as a normal key press instead. Without this, Left, Right,
        Home, End, Up, and Down always seeked or changed the master volume,
        so no slider, list, spinbox, or combo could be used without a mouse.
        """
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and self._focus_widget_takes_key(event)
        ):
            event.accept()
            return True
        return super().event(event)

    def _focus_widget_takes_key(self, event: QKeyEvent) -> bool:
        """True when *event* is a navigation key the focused control uses."""
        if event.key() not in _NAVIGATION_KEYS:
            return False
        # Shift+arrows (speed, pitch) and other combos stay global.
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers != Qt.KeyboardModifier.NoModifier:
            return False
        widget = QApplication.focusWidget()
        return (
            isinstance(widget, _NAVIGATION_KEY_WIDGETS)
            and self.isAncestorOf(widget)
        )

    def _seek_by(self, seconds: float) -> None:
        self._player.seek(max(0.0, self._player.current_seconds + seconds))

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        """Let Enter press the focused button, and unused arrows seek.

        Buttons outside dialogs ignore Enter, so it bubbles up to here. So
        do Left and Right from a focused control that has no use for them
        (the song list, a closed combo): the shortcut override handed the
        key to that control, and it should still seek, as before.
        """
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and (
            self._press_focused_button()
        ):
            event.accept()
            return
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if (event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
                and modifiers == Qt.KeyboardModifier.NoModifier):
            self._seek_by(-5.0 if event.key() == Qt.Key.Key_Left else 5.0)
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_shortcut_play_pause(self) -> None:
        """Toggle play/pause via keyboard shortcut."""
        if self._player.is_playing:
            self._player.pause()
        else:
            self._player.play()

    def _on_preferences(self) -> None:
        """Open preferences; apply audio device without restart."""
        from src.ui.preferences_dialog import PreferencesDialog  # noqa: PLC0415

        dlg = PreferencesDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._player.set_output_device(
                normalize_output_device_setting(self._settings)
            )
            self._player.set_input_device(
                normalize_input_device_setting(self._settings)
            )
            self._player.set_latency_offset_ms(
                read_latency_offset_ms(self._settings)
            )
            self._player.set_sync_recording_pitch(
                read_sync_recording_pitch(self._settings)
            )

    def apply_theme(self, theme: str, colors: dict[str, str]) -> None:
        """Apply a theme to all child widgets that need explicit updates."""
        self._player_controls.apply_theme(theme, colors)
        self._library_panel.apply_theme(theme, colors)

    def _update_theme_btn(self) -> None:
        """Update the corner toggle (sun glyph in dark mode, drawn moon in light)."""
        if self._theme == "dark":
            self._theme_btn.setIcon(QIcon())
            self._theme_btn.setText("\u2600")
            self._theme_btn.setToolTip("Switch to light theme")
        else:
            self._theme_btn.setText("")
            ink = QColor(get_colors(self._theme)["text"])
            self._theme_btn.setIcon(_moon_icon(ink))
            self._theme_btn.setToolTip("Switch to dark theme")

    def _toggle_theme(self) -> None:
        """Switch between light and dark themes."""
        self._theme = "light" if self._theme == "dark" else "dark"
        self._settings.setValue("theme", self._theme)

        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(get_stylesheet(self._theme))
        # Palette-based tooltip colors survive child widget stylesheet
        # scopes; the QSS rule alone isn't reliable on toggle.
        apply_tooltip_palette(self._theme)

        colors = get_colors(self._theme)
        self.apply_theme(self._theme, colors)
        self._update_theme_btn()

    # (section, [(key, description), ...]) per column of the shortcuts
    # dialog. Two columns: in one the dialog was about 880 px tall, which
    # put OK off-screen on a 768 px laptop display (#186).
    _SHORTCUT_COLUMNS = (
        (
            ("Playback", (
                ("Space", "Play / Pause (presses a focused button)"),
                ("Enter", "Press the focused button"),
                ("Tab", "Move keyboard focus between controls"),
                ("S", "Stop"),
            )),
            ("Navigation", (
                ("0-9", "Jump to 0%\u201390% position"),
                ("Left / Right", "Seek \u22125s / +5s"),
                ("Home / End", "Jump to start / end"),
            )),
            ("Volume, Speed & Pitch", (
                ("Up / Down", "Master volume"),
                ("Shift+Up / Down", "Speed up / down"),
                ("Shift+Left / Right", "Transpose \u2212 / + 1 semitone"),
            )),
            ("Stems", (
                ("Ctrl+1-6", "Mute/unmute vocals, drums, bass,\n"
                             "other, guitar, piano"),
            )),
            ("Metronome & Recording", (
                ("M", "Toggle metronome"),
                ("C", "Toggle count-in"),
                ("R", "Arm/disarm recording"),
            )),
        ),
        (
            ("Loop", (
                ("A", "Set loop point A"),
                ("B", "Set loop point B"),
                ("L", "Toggle A-B loop"),
                ("Shift+L", "Loop the song section playing\n"
                            "(experimental)"),
                ("Shift+S", "Save the loop"),
                ("Shift+N / Shift+P", "Next / previous saved loop"),
            )),
            ("Library", (
                ("N", "Next song"),
                ("P", "Previous song"),
                ("Q", "Toggle play queue"),
                ("Ctrl+Click, Shift+Click", "Select several songs"),
                ("Ctrl+A / Esc", "Select all / none (song list)"),
                ("Ctrl+Space", "Select / deselect song (song list)"),
            )),
            ("App", (
                ("Ctrl+O", "Import a song"),
                ("Ctrl+,", "Preferences"),
                ("Ctrl+Q", "Quit"),
                ("F1", "This dialog"),
            )),
        ),
    )

    def _on_keyboard_shortcuts(self) -> None:
        """Show a dialog listing all keyboard shortcuts."""
        self._build_shortcuts_dialog().exec()

    def _build_shortcuts_dialog(self) -> QDialog:
        """Build the keyboard shortcuts dialog without running it."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard Shortcuts")

        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(20, 20, 20, 20)
        accent = get_colors(self._theme)["accent"]

        # Plain widgets rather than an HTML table: a rich-text table's size
        # hint is narrower than its text, so its columns clipped.
        columns = QHBoxLayout()
        columns.setSpacing(32)
        for sections in self._SHORTCUT_COLUMNS:
            grid = QGridLayout()
            grid.setHorizontalSpacing(16)
            grid.setVerticalSpacing(3)
            row = 0
            for index, (title, rows) in enumerate(sections):
                heading = QLabel(title)
                heading.setStyleSheet(f"color: {accent}; font-weight: 600;")
                if index:
                    heading.setContentsMargins(0, 10, 0, 0)
                grid.addWidget(heading, row, 0, 1, 2)
                row += 1
                for key, desc in rows:
                    key_label = QLabel(key)
                    key_label.setStyleSheet("font-weight: bold;")
                    grid.addWidget(key_label, row, 0, Qt.AlignmentFlag.AlignTop)
                    grid.addWidget(QLabel(desc), row, 1)
                    row += 1
            grid.setRowStretch(row, 1)
            columns.addLayout(grid)
        layout.addLayout(columns)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(dlg.accept)
        layout.addWidget(buttons, alignment=Qt.AlignmentFlag.AlignRight)
        return dlg

    def _on_about(self) -> None:
        """Show the About dialog with an interactive animated logo."""
        dlg = self._build_about_dialog()
        dlg.logo.play_intro(with_sound=False)
        dlg.exec()

    def _build_about_dialog(self) -> QDialog:
        """Build the About dialog; ``dlg.logo`` is its clickable logo.

        The author credit lives here, as on the website's footer, rather
        than as a line along the bottom of the main window.
        """
        dlg = QDialog(self)
        dlg.setWindowTitle("About stemma")

        outer = QHBoxLayout(dlg)
        outer.setContentsMargins(20, 20, 20, 20)

        logo = AnimatedLogoWidget(self._theme)
        outer.addWidget(logo, alignment=Qt.AlignmentFlag.AlignTop)

        right = QVBoxLayout()
        right.setSpacing(6)

        # The link was the default blue (1.9:1 on dark) and wrapped mid
        # path; accent-coloured, short text reads in both themes (#186).
        accent = get_colors(self._theme)["accent"]
        info = QLabel(
            f"<h2 style='margin:0'>stemma</h2>"
            f"<p>Version {__version__}</p>"
            f"<p>A practice player with AI stem separation.</p>"
            f'<p><a style="color:{accent};" '
            f'href="https://github.com/cyanidesayonara/stemma">'
            f"Source code on GitHub</a><br>"
            f'<a style="color:{accent};" '
            f'href="https://ko-fi.com/santtunykanen">'
            f"Leave a tip on Ko-fi</a></p>"
            f"<p>MIT License<br>Made by Santtu&nbsp;Nykänen</p>"
        )
        info.setOpenExternalLinks(True)
        info.setWordWrap(True)
        right.addWidget(info)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(dlg.accept)
        right.addWidget(buttons, alignment=Qt.AlignmentFlag.AlignRight)

        outer.addLayout(right)
        # Fixed at 540 x 280 for 100 % text; at a larger text size the
        # width grows with the text and the height fits the wrapped info.
        width = scaled_px(540)
        height = max(280, outer.totalHeightForWidth(width))
        dlg.setFixedSize(width, height)
        dlg.logo = logo
        dlg.info_label = info
        return dlg

    def _apply_first_run_size(self) -> None:
        """Open at _FIRST_RUN_SIZE on first run, or as much as fits.

        Qt's size hint opened a window whose lower mixer rows were hidden
        until it was enlarged (#159). On a screen the target does not fit
        (1366 x 768, or 1920 x 1080 at 125 %) the window takes nearly the
        full width, so the practice cards stay on one row, and 92 % of the
        height. The minimum stays at 900 x 600 for small screens, unless the
        screen is smaller still (see minimum_window_size).
        """
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        minimum = minimum_window_size(area)
        width = max(minimum.width(), min(
            _FIRST_RUN_SIZE.width(), area.width() - _FIRST_RUN_SIDE_MARGIN,
        ))
        height = max(minimum.height(), min(
            _FIRST_RUN_SIZE.height(),
            int(area.height() * _FIRST_RUN_HEIGHT_SHARE),
        ))
        self.resize(width, height)
        # Centre the frame, not just the client area, and never put the
        # title bar above the screen (a short, scaled screen can be less
        # than the 600 px minimum tall).
        frame_extra = self.frameGeometry().height() - self.geometry().height()
        x = area.x() + max(0, (area.width() - width) // 2)
        y = area.y() + max(0, (area.height() - height - frame_extra) // 2)
        self.move(x, y)

    def _fit_minimum_to_screen(self) -> None:
        """Shrink the window minimum on a screen smaller than it."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            self.setMinimumSize(minimum_window_size(screen.availableGeometry()))

    def _restore_state(self) -> None:
        """Restore saved window geometry and state."""
        self._fit_minimum_to_screen()
        # A value of the wrong type (a hand-edited or damaged setting) made
        # restoreGeometry raise and hung startup on the splash (#182).
        geometry = self._settings.value("window/geometry")
        if isinstance(geometry, (QByteArray, bytes, bytearray)):
            self.restoreGeometry(QByteArray(geometry))
        else:
            self._apply_first_run_size()
        state = self._settings.value("window/state")
        if isinstance(state, (QByteArray, bytes, bytearray)):
            self.restoreState(QByteArray(state))

    def _session_json(self, key: str, expected: type, default):
        """Read a JSON session value, or *default* if it is not *expected*."""
        try:
            value = json.loads(self._settings.value(key, json.dumps(default)))
        except (json.JSONDecodeError, TypeError, ValueError):
            return default
        return value if isinstance(value, expected) else default

    def _session_names(self, key: str) -> set[str]:
        return {
            name for name in self._session_json(key, list, [])
            if isinstance(name, str)
        }

    def _session_numbers(self, key: str) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in self._session_json(key, dict, {}).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value)
        }

    def _save_session(self) -> None:
        """Persist current player state so it can be restored on next launch."""
        if self._loading_song_id is not None and self._current_song_id is None:
            # The outgoing song was saved before its arrays were unloaded.
            # Do not replace that valid session with an incomplete selection.
            self._settings.setValue(
                "session/repeat_mode", self._library_panel.repeat_mode
            )
            self._settings.setValue(
                "session/shuffle_enabled",
                self._library_panel.shuffle_enabled,
            )
            self._save_play_queue_session()
            return
        self._settings.setValue(
            "session/song_id", self._current_song_id or ""
        )
        self._settings.setValue(
            "session/position", self._player.current_seconds
        )
        self._settings.setValue(
            "session/muted_stems",
            json.dumps(sorted(self._player.muted_stems)),
        )
        self._settings.setValue(
            "session/soloed_stems",
            json.dumps(sorted(self._player.soloed_stems)),
        )
        self._settings.setValue(
            "session/volumes", json.dumps(self._player.volumes)
        )
        self._settings.setValue(
            "session/master_volume", self._player.master_volume
        )
        self._settings.setValue(
            "session/nudge_offsets",
            json.dumps(self._player.nudge_offsets),
        )
        loop_a = self._player.loop_a
        loop_b = self._player.loop_b
        self._settings.setValue("session/loop_a", loop_a if loop_a is not None else -1)
        self._settings.setValue("session/loop_b", loop_b if loop_b is not None else -1)
        self._settings.setValue("session/looping", self._player.looping)
        self._settings.setValue("session/speed", self._player.speed)
        self._settings.setValue(
            "session/pitch_semitones", self._player.pitch_semitones
        )
        self._settings.setValue(
            "session/metronome_bpm", self._player.metronome_bpm
        )
        self._settings.setValue(
            "session/metronome_enabled", self._player.metronome_enabled
        )
        self._settings.setValue(
            "session/metronome_volume", self._player.metronome_volume
        )
        self._settings.setValue(
            "session/beat_sync_enabled",
            self._player_controls.beat_sync_enabled,
        )
        self._settings.setValue(
            "session/count_in_enabled", self._player.count_in_enabled
        )
        self._settings.setValue(
            "session/count_in_beats", self._player.count_in_beats
        )
        self._settings.setValue(
            "session/count_in_on_repeats", self._player.count_in_on_repeats
        )
        self._settings.setValue(
            "session/trainer_enabled", self._player_controls.trainer_enabled
        )
        self._settings.setValue(
            "session/trainer_start_speed",
            self._player_controls.trainer_start_speed,
        )
        # Per-song detected key & BPM (keyed by song_id).
        if self._current_song_id:
            prefix = f"detection/{self._current_song_id}"
            self._settings.setValue(
                f"{prefix}/key", self._player_controls.detected_key
            )
            self._settings.setValue(
                f"{prefix}/key_conf",
                self._player_controls.key_confidence,
            )
            self._settings.setValue(
                f"{prefix}/bpm_text",
                self._player_controls.detected_bpm_text,
            )
            self._settings.setValue(
                f"{prefix}/bpm_conf",
                self._player_controls.bpm_confidence,
            )
            self._settings.setValue(
                f"{prefix}/beat_times",
                json.dumps(self._player.beat_times),
            )
            self._settings.setValue(
                f"{prefix}/downbeat_times",
                json.dumps(self._player.downbeat_times),
            )
            self._settings.setValue(
                f"{prefix}/beat_nudge_ms",
                self._player_controls.beat_sync_nudge_ms,
            )
            self._settings.setValue(
                f"{prefix}/chord_sequence",
                json.dumps(self._player.chord_sequence),
            )
            sections = self._player.sections
            self._settings.setValue(
                f"{prefix}/sections", json.dumps(sections or []),
            )
            # Sections never analysed (a whole-song run that did not finish)
            # are not "none found": mark the analysis stale so the next
            # open runs it again instead of restoring a false empty ruler.
            self._settings.setValue(
                f"{prefix}/det_ver",
                DETECTION_VERSION if sections is not None else 0,
            )
        # Library playback mode and play queue.
        self._settings.setValue(
            "session/repeat_mode", self._library_panel.repeat_mode
        )
        self._settings.setValue(
            "session/shuffle_enabled", self._library_panel.shuffle_enabled
        )
        self._save_play_queue_session()

    def _save_play_queue_session(self) -> None:
        """Persist play queue and active setlist context into QSettings."""
        queue = self.__dict__.get("_play_queue")
        if queue is not None:
            self._settings.setValue(
                "session/play_queue", json.dumps(queue.to_dict()),
            )

    def _restore_session(self) -> None:
        """Reload the last song and player state from QSettings."""
        # Library playback mode.
        repeat = str(self._settings.value("session/repeat_mode", REPEAT_OFF) or REPEAT_OFF)
        self._library_panel.set_repeat_mode(repeat)
        shuffle = self._settings.value("session/shuffle_enabled", False)
        if isinstance(shuffle, str):
            shuffle = shuffle.lower() == "true"
        self._library_panel.set_shuffle_enabled(bool(shuffle))

        song_id = self._settings.value("session/song_id", "")

        queue = self.__dict__.get("_play_queue")
        if queue is not None:
            raw_queue = self._settings.value("session/play_queue", "")
            if raw_queue:
                try:
                    loaded_queue = PlayQueue.from_dict(json.loads(str(raw_queue)))
                except (json.JSONDecodeError, TypeError, ValueError):
                    loaded_queue = PlayQueue()
                valid_ids = [s.id for s in self._library.songs]
                loaded_queue.prune(valid_ids)
                if loaded_queue.is_setlist_active:
                    get_sl = getattr(self._library, "get_setlist", None)
                    sl = (
                        get_sl(loaded_queue.context_id)
                        if callable(get_sl)
                        else None
                    )
                    if isinstance(sl, Setlist) and sl.song_ids:
                        loaded_queue.sync_setlist(
                            sl.id,
                            sl.song_ids,
                            name=sl.name,
                            current_song_id=str(song_id) if song_id else None,
                        )
                    else:
                        loaded_queue.clear_setlist()
                self._play_queue = loaded_queue
            self._refresh_queue_ui()

        if not song_id:
            return

        song = self._library.get_song(song_id)
        if song is None:
            return

        song_id = str(song_id)
        self._session_restore_song_id = song_id
        if not self._library_panel.select_song(song_id):
            self._session_restore_song_id = None
            return

    def _apply_session_restore(
        self,
        song_id: str,
        generation: int,
    ) -> None:
        """Apply saved controls after the matching song arrays are live."""
        if not self._is_current_song_generation(generation, song_id):
            return

        # Stem mute/solo/volume
        muted = self._session_names("session/muted_stems")
        soloed = self._session_names("session/soloed_stems")
        volumes = self._session_numbers("session/volumes")

        self._player_controls.restore_stem_state(muted, soloed, volumes)

        # Master volume
        try:
            master_vol = float(
                self._settings.value("session/master_volume", 1.0)
            )
        except (TypeError, ValueError):
            master_vol = 1.0
        self._player_controls.set_master_volume(master_vol)

        # Loop points
        try:
            loop_a = float(self._settings.value("session/loop_a", -1))
        except (TypeError, ValueError):
            loop_a = -1
        try:
            loop_b = float(self._settings.value("session/loop_b", -1))
        except (TypeError, ValueError):
            loop_b = -1
        looping = self._settings.value("session/looping", False)
        if isinstance(looping, str):
            looping = looping.lower() == "true"
        # The song's own practice state is written at once, the session only
        # when the song is left, so it wins. Without one (a session saved
        # before practice state existed) the session's values stand.
        practice = self._stored_practice_state(song_id)
        if practice is not None:
            loop_a = -1 if practice.loop_a is None else practice.loop_a
            loop_b = -1 if practice.loop_b is None else practice.loop_b
            looping = practice.looping

        self._player_controls.restore_loop_state(
            loop_a if loop_a >= 0 else None,
            loop_b if loop_b >= 0 else None,
            bool(looping),
        )

        # Speed and pitch apply at once (they are live in the player), so
        # the saved position can be sought straight after.
        try:
            speed = float(self._settings.value("session/speed", 1.0))
        except (TypeError, ValueError):
            speed = 1.0

        try:
            pitch_semi = int(self._settings.value(
                "session/pitch_semitones", 0,
            ))
        except (TypeError, ValueError):
            pitch_semi = 0
        pitch_semi = max(
            PITCH_MIN_SEMITONES, min(PITCH_MAX_SEMITONES, pitch_semi),
        )

        try:
            position = float(self._settings.value("session/position", 0.0))
        except (TypeError, ValueError):
            position = 0.0

        if practice is not None:
            speed = practice.speed
            pitch_semi = practice.pitch

        # Sync the spinbox display without re-triggering set_pitch.
        self._player_controls._pitch_spin.blockSignals(True)
        self._player_controls._pitch_spin.setValue(pitch_semi)
        self._player_controls._pitch_spin.blockSignals(False)

        if pitch_semi:
            self._player.set_pitch(pitch_semi)
        if speed != 1.0:
            self._player_controls._speed_combo.blockSignals(True)
            idx = self._player_controls._speed_combo.findText(f"{speed}x")
            if idx >= 0:
                self._player_controls._speed_combo.setCurrentIndex(idx)
            self._player_controls._speed_combo.blockSignals(False)
            self._player.set_speed(speed)
        self._player.seek(position)
        self._player_controls._refresh_key_label()

        # Metronome state
        try:
            met_bpm = int(
                float(self._settings.value("session/metronome_bpm", 120))
            )
        except (TypeError, ValueError):
            met_bpm = 120
        met_enabled = self._settings.value("session/metronome_enabled", False)
        if isinstance(met_enabled, str):
            met_enabled = met_enabled.lower() == "true"
        try:
            met_vol = float(
                self._settings.value("session/metronome_volume", 0.5)
            )
        except (TypeError, ValueError):
            met_vol = 0.5
        self._player_controls.restore_metronome_state(
            met_bpm, bool(met_enabled), met_vol
        )

        # Beat-sync state
        beat_sync = self._settings.value(
            "session/beat_sync_enabled", False
        )
        if isinstance(beat_sync, str):
            beat_sync = beat_sync.lower() == "true"
        if beat_sync:
            self._player_controls.set_beat_sync(True)

        # Count-in state
        ci_enabled = self._settings.value(
            "session/count_in_enabled", False
        )
        if isinstance(ci_enabled, str):
            ci_enabled = ci_enabled.lower() == "true"
        try:
            ci_beats = int(
                float(self._settings.value("session/count_in_beats", 4))
            )
        except (TypeError, ValueError):
            ci_beats = 4
        ci_repeats = self._settings.value(
            "session/count_in_on_repeats", False
        )
        if isinstance(ci_repeats, str):
            ci_repeats = ci_repeats.lower() == "true"
        self._player_controls.restore_count_in_state(
            bool(ci_enabled), ci_beats, bool(ci_repeats)
        )

        # Loop trainer state
        tr_enabled = self._settings.value("session/trainer_enabled", False)
        if isinstance(tr_enabled, str):
            tr_enabled = tr_enabled.lower() == "true"
        try:
            tr_start = float(
                self._settings.value("session/trainer_start_speed", 0.75)
            )
        except (TypeError, ValueError):
            tr_start = 0.75
        self._player_controls.restore_trainer_state(bool(tr_enabled), tr_start)

        # Per-song detected key & BPM.
        if self._current_song_id:
            prefix = f"detection/{self._current_song_id}"
            detected_key = self._settings.value(f"{prefix}/key", "")
            key_conf = str(
                self._settings.value(f"{prefix}/key_conf", "") or ""
            )
            if detected_key:
                self._player_controls.set_detected_key(
                    str(detected_key), key_conf,
                )
            detected_bpm = self._settings.value(f"{prefix}/bpm_text", "")
            bpm_conf = str(
                self._settings.value(f"{prefix}/bpm_conf", "") or ""
            )
            if detected_bpm:
                self._player_controls.set_detected_bpm_text(
                    str(detected_bpm), bpm_conf,
                )
            # Skip restoring beat/chord data saved by an older detector so
            # the auto-detect trigger fires once with the current one.
            det_ver = int(
                self._settings.value(f"{prefix}/det_ver", 0) or 0
            )
            if det_ver >= DETECTION_VERSION:
                try:
                    cs_str = self._settings.value(
                        f"{prefix}/chord_sequence", "[]",
                    )
                    chords = json.loads(str(cs_str)) if cs_str else []
                    chords = [(float(t), str(c)) for t, c in chords]
                    if chords:
                        self._player_controls.restore_chord_sequence(chords)
                except (json.JSONDecodeError, TypeError, ValueError):
                    pass
            # Sections come back with the song's stems, in
            # _restore_song_detection, which every load runs.

    def _is_current_song_generation(
        self,
        generation: int,
        song_id: str,
    ) -> bool:
        return (
            generation == self._stem_load_generation
            and song_id == self._current_song_id
            and self._loading_song_id is None
        )

    def _disconnect_pending_restore_callbacks(self) -> None:
        """Disconnect one-shot render callbacks from superseded restores."""
        callbacks = self._pending_restore_callbacks
        self._pending_restore_callbacks = []
        for signal, callback in callbacks:
            try:
                signal.disconnect(callback)
            except (TypeError, RuntimeError):
                pass

    def showEvent(self, event) -> None:  # noqa: N802
        """Play the main logo intro animation on first show."""
        super().showEvent(event)
        # The window now has its real screen (restored geometry may put it
        # on another monitor); follow it there when it moves.
        self._fit_minimum_to_screen()
        handle = self.windowHandle()
        if handle is not None and not self._screen_hooked:
            self._screen_hooked = True
            handle.screenChanged.connect(
                lambda _screen: self._fit_minimum_to_screen()
            )
        if self._intro_pending:
            self._intro_pending = False
            QTimer.singleShot(300, self._player_controls.play_intro_animation)

    def _confirm_quit(self) -> bool:
        """Ask before quitting discards a separation; True to quit."""
        pending = self._separation_queue.pending_count
        if pending == 0:
            return True
        if pending == 1:
            text = "A song is still separating. Quit and discard it?"
        else:
            text = (
                f"{pending} songs are still separating or waiting. "
                "Quit and discard them?"
            )
        reply = QMessageBox.question(
            self,
            "Quit stemma",
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _stop_player_for_quit(self) -> bool:
        """Stop playback and save any take before quitting; True to quit.

        A take that cannot be saved is not dropped silently: the user can
        try again, quit without it, or cancel the quit (the take stays in
        memory, and Stop saves it once the problem is fixed).
        """
        player = self._player
        self._quitting = True
        # The usual "press Stop again" warning does not fit a quit; the
        # question below replaces it.
        player.recording_save_failed.disconnect(
            self._on_recording_save_failed,
        )
        try:
            while True:
                self._suppress_recording_reload = True
                try:
                    player.stop()
                except Exception:
                    # A vanished audio device or a failed write must not
                    # skip the worker drains in closeEvent (exit crash on
                    # live QThreads).
                    logger.exception("Stopping the player on quit failed.")
                finally:
                    self._suppress_recording_reload = False
                # "is True": a mocked player (tests) answers with a truthy
                # mock, and a modal box would hang the run.
                if player.has_unsaved_take is not True:
                    return True
                reason = player.take_save_error or "The take was not saved."
                answer = QMessageBox.warning(
                    self,
                    "Quit stemma",
                    f"{reason}\n\nTry saving it again, quit without it, or "
                    "cancel to keep stemma open with the take kept.",
                    QMessageBox.StandardButton.Retry
                    | QMessageBox.StandardButton.Discard
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Retry,
                )
                if answer == QMessageBox.StandardButton.Retry:
                    continue
                if answer == QMessageBox.StandardButton.Discard:
                    logger.warning("Quit without an unsaved take: %s", reason)
                    player.discard_unsaved_take()
                    return True
                self._quitting = False
                return False
        finally:
            player.recording_save_failed.connect(
                self._on_recording_save_failed,
            )

    def closeEvent(self, event) -> None:
        """Save window geometry/state, session, and clean up background threads."""
        if not self._confirm_quit():
            event.ignore()
            return
        try:
            self._player_controls.flush_pending_changes()
            self._save_session()
        except Exception:
            # Never prevent the window from closing, but leave a trace.
            logger.exception("Saving the session on quit failed.")
        # Stop (saving any take) while the window is still visible, so a
        # take that fails to save can be retried or the quit cancelled.
        if not self._stop_player_for_quit():
            event.ignore()
            return
        self._settings.setValue("window/geometry", self.saveGeometry())
        self._settings.setValue("window/state", self.saveState())
        # Close visibly now: the waits below can take a while when a
        # separation stage is slow to notice the cancel.
        self.hide()

        if self._export_worker is not None and self._export_worker.isRunning():
            # Stops a batch after the file it is writing; a single mix
            # ignores it and finishes.
            if self._export_progress is not None:
                # It would outlive the hidden window, unresponsive.
                self._export_progress.hide()
            self._export_worker.requestInterruption()
            self._export_worker.wait(30000)

        # Abort any background separation; interrupted songs are pruned
        # from the library on the next launch (no stems on disk).
        if not self._separation_queue.shutdown():
            # A stage that cannot be interrupted (for example a stuck
            # DirectML call) would otherwise leave a hidden process running
            # forever. Settings and the session are already saved.
            logger.warning("Separation did not stop on close; ending stemma.")
            self._settings.sync()
            logging.shutdown()
            os._exit(0)
        self._shutdown_stem_loads()

        # Stop the player's timer and release its stretch streams before
        # Qt tears down.
        self._player.shutdown()
        # Drain detection/peak QThreads owned by the controls too, so
        # closing during a fresh song's beat detection doesn't crash on
        # exit with a still-running QThread.
        self._player_controls.shutdown()
        shutdown_peak_pool()

        super().closeEvent(event)

    def _connect_signals(self) -> None:
        """Wire up signals between panels."""
        self._library_panel.song_selected.connect(self._on_song_selected)
        self._library_panel.song_edited.connect(
            lambda _sid: self._refresh_queue_ui()
        )
        self._library_panel.song_removal_requested.connect(
            self._on_song_removal_requested
        )
        self._library_panel.song_removed.connect(self._on_song_removed)
        self._library_panel.set_practice_provider(self._practice_state)
        self._player_controls.loop_changed.connect(self._on_loop_changed)
        self._player_controls.saved_loops_changed.connect(
            self._store_practice_state
        )
        self._player_controls.sections_edited.connect(
            self._store_practice_state
        )
        self._player_controls.stem_tone_changed.connect(
            self._store_practice_state
        )
        self._player.speed_changed.connect(
            lambda _speed: self._store_practice_state()
        )
        self._player.pitch_changed.connect(
            lambda _pitch: self._store_practice_state()
        )
        self._library_panel.cancel_separation_requested.connect(
            self._separation_queue.cancel_song
        )
        self._separation_queue.job_queued.connect(
            self._on_separation_queued
        )
        self._separation_queue.job_started.connect(
            self._on_separation_started
        )
        self._separation_queue.job_progress.connect(
            self._on_separation_progress
        )
        self._separation_queue.job_progressive_ready.connect(
            self._on_separation_progressive_ready
        )
        self._separation_queue.job_progressive_chunk.connect(
            self._on_separation_progressive_chunk
        )
        self._separation_queue.job_finished.connect(
            self._on_separation_finished
        )
        self._separation_queue.job_failed.connect(self._on_separation_failed)
        self._library_panel.previous_requested.connect(
            lambda: self._advance_song(-1)
        )
        self._library_panel.next_requested.connect(
            lambda: self._advance_song(1)
        )
        self._library_panel.shuffle_toggled.connect(self._on_shuffle_toggled)
        self._library_panel.play_next_requested.connect(self.play_next)
        self._library_panel.add_to_queue_requested.connect(self.add_to_queue)
        self._library_panel.play_next_many_requested.connect(
            self.play_next_many
        )
        self._library_panel.add_many_to_queue_requested.connect(
            self.add_many_to_queue
        )
        self._library_panel.export_songs_requested.connect(
            self._on_export_songs
        )
        self._library_panel.play_setlist_requested.connect(self.play_setlist)
        self._library_panel.setlist_changed.connect(self._on_setlist_changed)
        self._library_panel.queue_toggled.connect(
            self._on_library_queue_toggled
        )
        qw = self._library_panel.queue_widget
        qw.play_queued_index_requested.connect(self._on_queue_play_index)
        qw.move_item_requested.connect(self._on_queue_move_item)
        qw.remove_item_requested.connect(self._on_queue_remove_item)
        qw.clear_queue_requested.connect(self._on_queue_clear)
        qw.stop_setlist_requested.connect(self._on_queue_stop_setlist)
        qw.play_context_song_requested.connect(self._on_queue_play_context_song)
        self._player.play_finished.connect(self._on_play_finished)
        self._player.playback_failed.connect(self._on_playback_failed)
        self._player.recording_unavailable.connect(
            self._on_recording_unavailable
        )
        self._player.recording_saved.connect(self._on_recording_saved)
        self._player.recording_save_failed.connect(
            self._on_recording_save_failed
        )
        self._player.recording_silent.connect(self._on_recording_silent)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_song_selected(self, song_id: str) -> None:
        """Start loading the selected song without blocking the GUI thread."""
        song = self._library.get_song(song_id)
        if song is None:
            return
        buffer = self._separation_buffer
        if buffer is not None and buffer.song_id == song_id:
            # Still separating: play what is there so far (#300).
            self._open_separating_song(song_id)
            return

        stem_names = ALL_STEM_NAMES
        stem_paths = {}
        for name in stem_names:
            path = os.path.join(song.stems_path, f"{name}.wav")
            if os.path.isfile(path):
                stem_paths[name] = path

        if not stem_paths:
            return
        source_stem_names = tuple(stem_paths)
        for take_path in sorted(glob.glob(
            os.path.join(song.stems_path, "recording_take*.wav")
        )):
            stem_name = os.path.basename(take_path).replace(".wav", "")
            stem_paths[stem_name] = take_path

        if self._current_song_id is not None:
            self._player_controls.flush_pending_changes()
            self._save_session()

        autoplay = self._pending_autoplay_song_id == song_id
        self._pending_autoplay_song_id = None
        if (
            self._session_restore_song_id is not None
            and self._session_restore_song_id != song_id
        ):
            self._session_restore_song_id = None

        queue = self.__dict__.get("_play_queue")
        if (
            queue is not None
            and not self._navigating_from_queue
            and self._session_restore_song_id != song_id
        ):
            queue.record_history(self._current_song_id)
            if queue.is_setlist_active:
                queue.clear_setlist()
            self._refresh_queue_ui()

        self._suppress_recording_reload = True
        try:
            self._player.stop()
            self._invalidate_stem_load()
            self._player.unload()
        finally:
            self._suppress_recording_reload = False
        self._current_song_id = None
        self._loading_song_id = song_id
        # A separating song that was open keeps filling its buffer, so it
        # can be opened again.
        self._progressive_song_id = None
        # The load owns the empty player now; a separation that finishes
        # meanwhile stays in the library.
        self._watch_separation(None)
        self._library_panel.set_playing_song(None)
        self._player_controls.show_loading(song.title)
        self.setWindowTitle(f"Loading {song.title} \u2014 stemma")

        generation = self._stem_load_generation
        if autoplay:
            self._active_load_autoplay = (generation, song_id)

        worker = StemLoadWorker(stem_paths)
        worker.generation = generation
        worker.song_id = song_id
        worker.source_stem_names = source_stem_names
        worker.completed.connect(self._on_stem_load_completed)
        worker.error.connect(self._on_stem_load_error)
        worker.finished.connect(self._on_stem_load_finished)
        self._stem_load_worker = worker
        worker.start()

    @Slot(dict, int)
    def _on_stem_load_completed(
        self,
        stems: dict,
        sample_rate: int,
    ) -> None:
        """Receive a worker result on the MainWindow thread."""
        worker = self.sender()
        if worker is None or not hasattr(worker, "generation"):
            return
        self._handle_stem_load_completed(worker, stems, sample_rate)

    def _handle_stem_load_completed(
        self,
        worker: StemLoadWorker,
        stems: dict,
        sample_rate: int,
    ) -> None:
        """Apply arrays only when their worker is still the active load."""
        generation = worker.generation
        song_id = worker.song_id
        if (
            generation != self._stem_load_generation
            or song_id != self._loading_song_id
            or worker is not self._stem_load_worker
        ):
            return
        song = self._library.get_song(song_id)
        if song is None:
            self._clear_missing_stem_load(generation, song_id)
            return

        self._player.apply_loaded_stems(stems, sample_rate)
        self._current_song_id = song_id
        self._loading_song_id = None
        self._loop_held_off = False
        self._library_panel.set_playing_song(song_id)
        self._restore_song_detection(song_id)
        self._player_controls.set_stem_names(
            list(worker.source_stem_names)
        )
        self._player.set_recording_song_dir(song.stems_path)
        self.setWindowTitle(f"{song.artist} \u2014 {song.title} \u2014 stemma")
        self._load_existing_recordings(song.stems_path)
        # Before either restore below: both end in a store of the practice
        # state, which would otherwise write the song's saved loops and
        # section edits away.
        practice = self._practice_state(song_id)
        self._player_controls.set_saved_loops(practice.saved_loops)
        self._player_controls.set_section_edits(practice.sections)
        self._restore_stem_tone(practice)

        if self._session_restore_song_id == song_id:
            self._session_restore_song_id = None
            self._restoring_practice = True
            try:
                self._apply_session_restore(song_id, generation)
            finally:
                self._restoring_practice = False
            self._store_practice_state()
        else:
            self._restore_practice_state(
                song_id,
                autoplay=self._active_load_autoplay == (generation, song_id),
            )

        if self._active_load_autoplay == (generation, song_id):
            self._active_load_autoplay = None
            self._player.play()

    def _restore_stem_tone(self, practice: PracticeState) -> None:
        """Give the open song's stems their stored pan and EQ (#310)."""
        self._player_controls.restore_stem_tone(
            practice.stem_pans,
            {name: practice.stem_eq(name) for name in practice.stem_eqs},
        )

    def _stored_practice_state(self, song_id: str) -> PracticeState | None:
        """Return *song_id*'s stored practice state, or None if never set."""
        raw = self._settings.value(f"practice/{song_id}", "")
        if not isinstance(raw, str) or not raw:
            return None
        return PracticeState.from_json(raw)

    def _practice_state(self, song_id: str) -> PracticeState:
        """Return the practice state to use for *song_id*."""
        return self._stored_practice_state(song_id) or PracticeState()

    def _on_loop_changed(self) -> None:
        """Store a loop change; a held-off loop is the user's to set now."""
        if not self._restoring_practice:
            self._loop_held_off = False
        self._store_practice_state()

    def _store_practice_state(self) -> None:
        """Remember the open song's loop, speed, pitch, saved loops, and
        section edits."""
        song_id = self._current_song_id
        if song_id is None or self._restoring_practice:
            return
        state = PracticeState(
            loop_a=self._player.loop_a,
            loop_b=self._player.loop_b,
            looping=self._player.looping or self._loop_held_off,
            speed=self._player.speed,
            pitch=self._player.pitch_semitones,
            saved_loops=self._player_controls.saved_loops,
            sections=self._player_controls.section_edits,
            stem_pans=self._player.pans,
            stem_eqs={
                name: tuple(eq.as_list())
                for name, eq in self._player.eqs.items()
            },
        )
        # Defaults are stored too: a reset song must not look like one whose
        # values are still in an old session.
        self._settings.setValue(f"practice/{song_id}", state.to_json())
        self._library_panel.update_song_practice(song_id)

    def _restore_practice_state(
        self, song_id: str, *, autoplay: bool,
    ) -> None:
        """Bring back a song's loop, speed, and pitch after it loads.

        An autoplayed song gets its loop points back but not the loop
        itself: looping forever, it would stop a queue or setlist from
        moving on.
        """
        state = self._practice_state(song_id)
        looping = state.looping and not autoplay
        self._restoring_practice = True
        try:
            self._player_controls.restore_loop_state(
                state.loop_a, state.loop_b, looping,
            )
            self._loop_held_off = state.looping and not looping
            # The player's change signals update the controls.
            self._player.set_pitch(state.pitch)
            self._player.set_speed(state.speed)
            if looping and state.has_region:
                self._player.seek(self._player.loop_a)
        finally:
            self._restoring_practice = False

    def _hold_off_loop_for_autoplay(self) -> None:
        """Disable active looping on an already-open song started via autoplay.

        Mirrors ``_restore_practice_state(..., autoplay=True)`` so a setlist or
        queue can advance past the current song without forgetting its saved
        loop preference.
        """
        if not self._player.looping:
            return
        self._restoring_practice = True
        try:
            self._player_controls.restore_loop_state(
                self._player.loop_a,
                self._player.loop_b,
                False,
            )
            self._loop_held_off = True
        finally:
            self._restoring_practice = False

    def _restore_song_detection(self, song_id: str) -> None:
        """Restore cached beat, key, tempo, and chord data for a song."""
        prefix = f"detection/{song_id}"
        saved_key = str(self._settings.value(f"{prefix}/key", "") or "")
        saved_key_conf = str(
            self._settings.value(f"{prefix}/key_conf", "") or ""
        )
        saved_bpm = str(
            self._settings.value(f"{prefix}/bpm_text", "") or ""
        )
        saved_bpm_conf = str(
            self._settings.value(f"{prefix}/bpm_conf", "") or ""
        )
        self._player_controls.set_detected_key(saved_key, saved_key_conf)
        self._player_controls.set_detected_bpm_text(saved_bpm, saved_bpm_conf)
        det_ver = int(self._settings.value(f"{prefix}/det_ver", 0) or 0)
        try:
            nudge_str = self._settings.value(f"{prefix}/beat_nudge_ms", 0.0)
            nudge = float(nudge_str) if nudge_str else 0.0
            self._player_controls.set_beat_sync_nudge(nudge)
            if det_ver >= DETECTION_VERSION:
                bt_str = self._settings.value(f"{prefix}/beat_times", "[]")
                dt_str = self._settings.value(
                    f"{prefix}/downbeat_times", "[]",
                )
                beat_times = json.loads(str(bt_str)) if bt_str else []
                downbeat_times = json.loads(str(dt_str)) if dt_str else []
                if beat_times:
                    self._player_controls.restore_beat_times(
                        beat_times, downbeat_times,
                    )
                cs_str = self._settings.value(
                    f"{prefix}/chord_sequence", "[]",
                )
                chords = json.loads(str(cs_str)) if cs_str else []
                self._player_controls.restore_chord_sequence(
                    [(float(time), str(chord)) for time, chord in chords]
                )
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        if det_ver >= DETECTION_VERSION:
            self._restore_sections(prefix)

    def _restore_sections(self, prefix: str) -> None:
        """Restore a song's saved sections; bad data restores none."""
        raw = self._settings.value(f"{prefix}/sections", "[]")
        try:
            sections = parse_sections(json.loads(str(raw)) if raw else [])
        except (json.JSONDecodeError, TypeError, ValueError):
            sections = []
        self._player_controls.restore_sections(sections)

    @Slot(str)
    def _on_stem_load_error(self, message: str) -> None:
        """Receive a worker error on the MainWindow thread."""
        worker = self.sender()
        if worker is None or not hasattr(worker, "generation"):
            return
        self._handle_stem_load_error(worker, message)

    def _handle_stem_load_error(
        self,
        worker: StemLoadWorker,
        message: str,
    ) -> None:
        """Apply an error only for the current worker generation."""
        generation = worker.generation
        song_id = worker.song_id
        if (
            generation != self._stem_load_generation
            or song_id != self._loading_song_id
            or worker is not self._stem_load_worker
        ):
            return
        self._loading_song_id = None
        self._active_load_autoplay = None
        if self._session_restore_song_id == song_id:
            self._session_restore_song_id = None
        self._player.unload()
        self._current_song_id = None
        self._player_controls.clear_song()
        self._watch_separation(self._separation_queue.active_song_id)
        self._library_panel.set_playing_song(None)
        self._library_panel.clear_selection()
        self.setWindowTitle("stemma")
        QMessageBox.warning(
            self,
            "Load Song",
            f"Could not load this song:\n{format_import_error(message)}",
        )

    @Slot()
    def _on_stem_load_finished(self) -> None:
        """Release a completed worker on the MainWindow thread."""
        worker = self.sender()
        if worker is None or not hasattr(worker, "generation"):
            return
        if worker is self._stem_load_worker:
            self._stem_load_worker = None
        if worker in self._orphaned_stem_load_workers:
            self._orphaned_stem_load_workers.remove(worker)
        worker.setParent(None)
        worker.deleteLater()

    def _invalidate_stem_load(self) -> None:
        """Supersede the active load without waiting for its disk reads."""
        self._disconnect_pending_restore_callbacks()
        self._stem_load_generation += 1
        self._loading_song_id = None
        self._active_load_autoplay = None
        worker = self._stem_load_worker
        self._stem_load_worker = None
        if worker is None:
            return
        safe_disconnect(worker.completed)
        safe_disconnect(worker.error)
        if worker.isRunning():
            self._orphaned_stem_load_workers.append(worker)
        else:
            worker.setParent(None)
            worker.deleteLater()

    def _shutdown_stem_loads(self) -> None:
        """Invalidate and drain all stem readers before Qt teardown."""
        self._invalidate_stem_load()
        workers = list(self._orphaned_stem_load_workers)
        for worker in workers:
            if worker.isRunning():
                worker.wait()
            worker.setParent(None)
            worker.deleteLater()
        self._orphaned_stem_load_workers.clear()

    def _drain_stem_loads_for_song(self, song_id: str) -> None:
        """Drain readers for *song_id* before its directory is deleted."""
        active = self._stem_load_worker
        if active is not None and active.song_id == song_id:
            self._invalidate_stem_load()
        for worker in list(self._orphaned_stem_load_workers):
            if worker.song_id != song_id:
                continue
            safe_disconnect(worker.completed)
            safe_disconnect(worker.error)
            safe_disconnect(worker.finished)
            if worker.isRunning():
                worker.wait()
            self._orphaned_stem_load_workers.remove(worker)
            worker.setParent(None)
            worker.deleteLater()

    def _clear_missing_stem_load(
        self,
        generation: int,
        song_id: str,
    ) -> None:
        """Restore an empty usable UI if a loaded library row disappeared."""
        if (
            generation != self._stem_load_generation
            or song_id != self._loading_song_id
        ):
            return
        self._loading_song_id = None
        self._active_load_autoplay = None
        self._player.unload()
        self._current_song_id = None
        self._player_controls.clear_song()
        self._watch_separation(self._separation_queue.active_song_id)
        self._library_panel.set_playing_song(None)
        self._library_panel.clear_selection()
        self.setWindowTitle("stemma")

    def _load_existing_recordings(self, song_dir: str) -> None:
        """Build mixer rows for recording takes already loaded by the worker.

        Afterward, restores any saved mute/solo/volume/nudge state for
        the recording stems from QSettings.
        """
        takes = sorted(glob.glob(
            os.path.join(song_dir, "recording_take*.wav")
        ))
        if not takes:
            return
        for take_path in takes:
            base = os.path.basename(take_path)
            stem_name = base.replace(".wav", "")
            try:
                num = int(
                    stem_name.replace("recording_take", "")
                )
                display = f"Take {num}"
            except ValueError:
                display = stem_name
            if stem_name not in self._player.stems:
                continue
            row = self._player_controls.add_recording_row(
                stem_name, display,
            )
            row.delete_requested.connect(self._on_delete_recording)

        # A song opened with the maximum number of takes must start with
        # the record button disabled (previously only recording/deleting
        # within the session refreshed this).
        self._update_record_button_for_take_limit()

        # Restore saved state for recording stems.
        muted = self._session_names("session/muted_stems")
        soloed = self._session_names("session/soloed_stems")
        volumes = self._session_numbers("session/volumes")
        nudges = self._session_numbers("session/nudge_offsets")
        for row in self._player_controls._recording_rows.values():
            name = row._stem_name
            row.set_muted(name in muted)
            row.set_soloed(name in soloed)
            if name in volumes:
                row.set_volume_slider(int(volumes[name] * 100))
            if name in nudges:
                row._nudge_spin.setValue(int(nudges[name]))

    # ------------------------------------------------------------------
    # Autoplay / Next / Previous / Play Queue
    # ------------------------------------------------------------------

    def _is_song_playable(self, song_id: str) -> bool:
        """True when *song_id* exists in the library and is ready to play."""
        return (
            self._library.get_song(song_id) is not None
            and not self._library_panel.is_song_separating(song_id)
        )

    def _refresh_queue_ui(self) -> None:
        """Update the sidebar queue widget and badge from the queue model."""
        queue = self.__dict__.get("_play_queue")
        if queue is not None:
            self._library_panel.update_queue_display(queue)

    def _on_library_queue_toggled(self, visible: bool) -> None:
        self._play_queue_action.blockSignals(True)
        self._play_queue_action.setChecked(visible)
        self._play_queue_action.blockSignals(False)

    def play_next(self, song_id: str) -> None:
        """Insert *song_id* at the front of the Up Next queue."""
        if not self._is_song_playable(song_id):
            return
        self._play_queue.play_next(song_id)
        self._refresh_queue_ui()

    def add_to_queue(self, song_id: str) -> None:
        """Append *song_id* to the end of the Up Next queue."""
        if not self._is_song_playable(song_id):
            return
        self._play_queue.enqueue(song_id)
        self._refresh_queue_ui()

    def play_next_many(self, song_ids: list[str]) -> None:
        """Insert *song_ids*, in order, at the front of the queue."""
        self._play_queue.play_next_many(
            [sid for sid in song_ids if self._is_song_playable(sid)]
        )
        self._refresh_queue_ui()

    def add_many_to_queue(self, song_ids: list[str]) -> None:
        """Append *song_ids*, in order, to the queue."""
        self._play_queue.enqueue_many(
            [sid for sid in song_ids if self._is_song_playable(sid)]
        )
        self._refresh_queue_ui()

    def play_setlist(
        self,
        setlist_id: str,
        start_song_id: str | None = None,
    ) -> bool:
        """Activate *setlist_id* and start playback from *start_song_id*."""
        setlist = self._library.get_setlist(setlist_id)
        if setlist is None or not setlist.song_ids:
            return False
        if start_song_id is not None:
            if (
                start_song_id not in setlist.song_ids
                or not self._is_song_playable(start_song_id)
            ):
                return False
            start_index = setlist.song_ids.index(start_song_id)
        else:
            start_index = next(
                (
                    idx
                    for idx, sid in enumerate(setlist.song_ids)
                    if self._is_song_playable(sid)
                ),
                -1,
            )
            if start_index < 0:
                return False
        target = self._play_queue.start_setlist(
            setlist.id,
            setlist.song_ids,
            name=setlist.name,
            start_index=start_index,
        )
        self._refresh_queue_ui()
        if target is None:
            return False
        return self._load_and_autoplay_song(target, from_auto_finish=False)

    def _on_queue_play_index(self, index: int) -> None:
        """Remove queued entry at *index* and start playing it immediately."""
        try:
            song_id = self._play_queue.remove_at(index)
        except IndexError:
            return
        if not self._is_song_playable(song_id):
            self._refresh_queue_ui()
            return
        self._play_queue.record_history(
            self.__dict__.get("_loading_song_id") or self._current_song_id
        )
        self._refresh_queue_ui()
        self._load_and_autoplay_song(song_id, from_auto_finish=False)

    def _on_queue_move_item(self, from_index: int, to_index: int) -> None:
        try:
            self._play_queue.move(from_index, to_index)
        except IndexError:
            return
        self._refresh_queue_ui()

    def _on_queue_remove_item(self, index: int) -> None:
        try:
            self._play_queue.remove_at(index)
        except IndexError:
            return
        self._refresh_queue_ui()

    def _on_queue_clear(self) -> None:
        self._play_queue.clear_up_next()
        self._refresh_queue_ui()

    def _on_queue_stop_setlist(self) -> None:
        self._play_queue.clear_setlist()
        self._refresh_queue_ui()

    def _on_queue_play_context_song(self, song_id: str) -> None:
        if (
            not self._play_queue.is_setlist_active
            or self._play_queue.context_id is None
        ):
            return
        self.play_setlist(self._play_queue.context_id, start_song_id=song_id)

    def _on_setlist_changed(self, setlist_id: str) -> None:
        """Keep the active play queue synced with setlist edits or deletions."""
        queue = self.__dict__.get("_play_queue")
        if (
            queue is None
            or not queue.is_setlist_active
            or queue.context_id != setlist_id
        ):
            return
        get_sl = getattr(self._library, "get_setlist", None)
        sl = get_sl(setlist_id) if callable(get_sl) else None
        if isinstance(sl, Setlist) and sl.song_ids:
            queue.sync_setlist(
                sl.id,
                sl.song_ids,
                name=sl.name,
                current_song_id=self._current_song_id,
            )
        else:
            queue.clear_setlist()
        self._refresh_queue_ui()

    def _on_play_finished(self) -> None:
        """Handle end-of-song: advance based on repeat mode or queue."""
        mode = self._library_panel.repeat_mode
        if mode == REPEAT_ONE:
            self._player.seek(0)
            self._player.play()
            return
        queue = self.__dict__.get("_play_queue")
        if mode == REPEAT_OFF:
            if queue is not None and (
                queue.has_up_next or queue.is_setlist_active
            ):
                self._advance_song(1, from_auto_finish=True)
            return
        # REPEAT_ALL → advance to the next song.
        self._advance_song(1)

    def _advance_song(
        self,
        direction: int = 1,
        *,
        from_auto_finish: bool = False,
    ) -> None:
        """Move to the next or previous song and play it.

        *direction*: +1 for next, -1 for previous.

        Playback starts from the matching asynchronous load callback.
        """
        if from_auto_finish:
            next_id = self._get_next_song_id(
                direction, from_auto_finish=True,
            )
        else:
            next_id = self._get_next_song_id(direction)
        if next_id is None:
            self._refresh_queue_ui()
            return
        started = self._load_and_autoplay_song(
            next_id, from_auto_finish=from_auto_finish,
        )
        if not started:
            self._pending_autoplay_song_id = None
        self._refresh_queue_ui()

    def _load_and_autoplay_song(
        self,
        next_id: str,
        *,
        from_auto_finish: bool = False,
    ) -> bool:
        """Select *next_id* and start playback when ready."""
        self._navigating_from_queue = True
        try:
            self._pending_autoplay_song_id = next_id
            in_view = self._library_panel.select_song(next_id)
            if not in_view:
                if not self._is_song_playable(next_id):
                    self._pending_autoplay_song_id = None
                    return False
                if (
                    self._loading_song_id == next_id
                    and self._stem_load_worker is not None
                ):
                    self._pending_autoplay_song_id = None
                    self._active_load_autoplay = (
                        self._stem_load_generation,
                        next_id,
                    )
                    return True
                if self._current_song_id == next_id:
                    self._pending_autoplay_song_id = None
                    self._hold_off_loop_for_autoplay()
                    if from_auto_finish:
                        self._player.seek(0)
                    self._player.play()
                    return True
                # Queued or active-setlist song may sit outside the currently
                # filtered tag/setlist view; load directly without altering
                # the user's library filter.
                self._library_panel.clear_selection()
                self._on_song_selected(next_id)
                # A song with no stems on disk does not start loading.
                self._pending_autoplay_song_id = None
                return self._loading_song_id == next_id
        finally:
            self._navigating_from_queue = False

        if self._pending_autoplay_song_id == next_id:
            # Selecting the already-current row emits no selection signal.
            self._pending_autoplay_song_id = None
            if (
                self._loading_song_id == next_id
                and self._stem_load_worker is not None
            ):
                self._active_load_autoplay = (
                    self._stem_load_generation,
                    next_id,
                )
            elif self._current_song_id == next_id:
                self._hold_off_loop_for_autoplay()
                if from_auto_finish:
                    self._player.seek(0)
                self._player.play()
        return True

    def _get_next_song_id(
        self,
        direction: int = 1,
        *,
        from_auto_finish: bool = False,
    ) -> str | None:
        """Resolve the next song ID using the queue, setlist, shuffle, and repeat.

        Shuffle only affects *forward* navigation (direction == 1).
        Pressing Previous during shuffle pops play history first, then falls
        through to sequential context order — matching YouTube / Spotify
        semantics where "back" means "the song I was just on".
        """
        songs = self._library_panel.song_ids_in_order()
        queue = self.__dict__.get("_play_queue")
        if queue is not None:
            current_song_id = (
                self.__dict__.get("_loading_song_id") or self._current_song_id
            )
            repeat_mode = self._library_panel.repeat_mode
            if direction >= 0:
                return queue.advance_next(
                    current_song_id,
                    songs,
                    repeat_mode=repeat_mode,
                    shuffle_enabled=self._library_panel.shuffle_enabled,
                    from_auto_finish=from_auto_finish,
                    is_playable=self._is_song_playable,
                )
            return queue.advance_previous(
                current_song_id,
                songs,
                repeat_mode=repeat_mode,
                is_playable=self._is_song_playable,
            )

        if not songs:
            return None

        # Shuffle: return from the shuffled queue (forward only).
        if self._library_panel.shuffle_enabled and direction == 1:
            return self._pop_shuffle_queue(songs)

        # Sequential: find current index and step.
        current_song_id = (
            self.__dict__.get("_loading_song_id") or self._current_song_id
        )
        if current_song_id not in songs:
            return songs[0] if songs else None
        idx = songs.index(current_song_id)
        next_idx = idx + direction
        if self._library_panel.repeat_mode == REPEAT_ALL:
            next_idx = next_idx % len(songs)
        if 0 <= next_idx < len(songs):
            return songs[next_idx]
        return None

    def _pop_shuffle_queue(self, songs: list[str]) -> str | None:
        """Pop the next song from the shuffle queue, regenerating if needed."""
        # Filter out stale IDs and the current song.
        song_set = set(songs)
        current_song_id = (
            self.__dict__.get("_loading_song_id") or self._current_song_id
        )
        self._shuffle_queue = [
            sid for sid in self._shuffle_queue
            if sid in song_set and sid != current_song_id
        ]
        if not self._shuffle_queue:
            candidates = [sid for sid in songs if sid != current_song_id]
            if not candidates:
                return None
            random.shuffle(candidates)
            self._shuffle_queue = candidates
        return self._shuffle_queue.pop(0)

    def _on_shuffle_toggled(self, enabled: bool) -> None:
        """Reset the shuffle queue when shuffle is toggled."""
        if not enabled:
            self._shuffle_queue.clear()
        queue = self.__dict__.get("_play_queue")
        if queue is not None:
            queue.reset_shuffle()

    def _on_recording_saved(self, path: str) -> None:
        """Handle a newly saved recording: load it and add a UI row."""
        if self._suppress_recording_reload:
            return
        base = os.path.basename(path)
        stem_name = base.replace(".wav", "")
        try:
            num = int(stem_name.replace("recording_take", ""))
            display = f"Take {num}"
        except ValueError:
            display = stem_name
        self._add_recording_stem(stem_name, path, display)
        self._player_controls._record_btn.blockSignals(True)
        self._player_controls._record_btn.setChecked(
            self._player.recording_armed
        )
        self._player_controls._record_btn.blockSignals(False)
        self._player_controls._do_recompute_peaks()
        self._update_record_button_for_take_limit()

    def _add_recording_stem(
        self, stem_name: str, path: str, display: str
    ) -> None:
        """Load a recording WAV into the player and add a mixer row."""
        data, sr = sf.read(path, always_2d=True, dtype="float32")
        if sr != self._player.sample_rate:
            return
        self._player.add_recording_stem(stem_name, data)
        row = self._player_controls.add_recording_row(
            stem_name, display
        )
        row.delete_requested.connect(self._on_delete_recording)

    def _update_record_button_for_take_limit(self) -> None:
        """Disable the record button when the max recording limit is reached."""
        if self._player_controls.max_recordings_reached:
            self._player.arm_recording(False)
            self._player_controls._record_btn.blockSignals(True)
            self._player_controls._record_btn.setChecked(False)
            self._player_controls._record_btn.setEnabled(False)
            self._player_controls._record_btn.setToolTip(
                "Maximum of 2 recording takes reached"
            )
            self._player_controls._record_btn.blockSignals(False)
        else:
            self._player_controls.update_record_button_state()

    def _on_delete_recording(self, stem_name: str) -> None:
        """Delete a recording take from disk and player."""
        if self._current_song_id is None:
            return
        song = self._library.get_song(self._current_song_id)
        if song is None:
            return

        path = os.path.join(song.stems_path, f"{stem_name}.wav")
        reply = QMessageBox.question(
            self,
            "Delete Recording",
            # "Take 1", as the mixer row and lane name it, not the file stem.
            f"Delete {lane_label(stem_name)}? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        if os.path.isfile(path):
            os.remove(path)

        self._player.remove_recording_stem(stem_name)
        self._player_controls.remove_recording_row(stem_name)
        self._player_controls._do_recompute_peaks()
        self._update_record_button_for_take_limit()

    def _on_close_song(self) -> None:
        """Unload the song and return to the empty logo state."""
        self._player_controls.flush_pending_changes()
        self._invalidate_stem_load()
        self._pending_autoplay_song_id = None
        self._session_restore_song_id = None
        self._suppress_recording_reload = True
        try:
            self._player.unload()
        finally:
            self._suppress_recording_reload = False
        self._player.set_recording_song_dir(None)
        self._player_controls.clear_song()
        # The buffer keeps filling; the song can be opened again from the
        # library, and the empty player does not take it over by itself.
        self._progressive_song_id = None
        self._watch_separation(self._separation_queue.active_song_id)
        self._library_panel.set_playing_song(None)
        self._library_panel.clear_selection()
        self._current_song_id = None
        self.setWindowTitle("stemma")

    def _on_song_removal_requested(self, song_id: str) -> None:
        """Stop and drain a song before its files are removed."""
        if song_id in (self._current_song_id, self._loading_song_id):
            self._on_close_song()
        self._drain_stem_loads_for_song(song_id)

    def _on_song_removed(self, song_id: str) -> None:
        """Unload the player if the removed song is the one loaded."""
        if song_id in (self._current_song_id, self._loading_song_id):
            self._on_close_song()
        self._play_queue.remove_song(song_id)
        self._refresh_queue_ui()
        self._settings.remove(f"practice/{song_id}")

    def _on_import(self) -> None:
        """Open the import dialog."""
        self._open_import_dialog()

    def _open_import_dialog(
        self, file_path: str = "", file_paths: list[str] | None = None,
    ) -> None:
        """Open the import dialog, optionally pre-filled with files."""
        # Deferred import: ImportDialog pulls in yt_dlp (~0.4s) and the
        # separator chain which are not needed until the user actually
        # imports a song.  Keeping this out of the top-level imports
        # shaves ~0.4s off application startup.
        from src.ui.import_dialog import ImportDialog  # noqa: PLC0415

        dialog = ImportDialog(
            library=self._library,
            model_manager=self._model_manager,
            parent=self,
            file_path=file_path,
            file_paths=file_paths,
            separation_queue=self._separation_queue,
        )
        if dialog.exec():
            # The new row appears immediately; while its job runs it
            # shows queue-driven progress and stays unselectable. A setlist
            # or tag view would not list it.
            self._library_panel.set_collection_filter("all")

    # ------------------------------------------------------------------
    # Background separation queue
    # ------------------------------------------------------------------

    def _prune_incomplete_songs(self) -> None:
        """Remove imports that were interrupted before they finished.

        Closing the app mid-separation (or a crash) leaves a library row
        with no stems. Only rows whose folder carries the import's pending
        marker and no completion marker are removed: removal deletes the
        folder, and user audio is never deleted on a guess (#181).

        A folder another program holds (antivirus, a sync client) is
        logged and left for the next launch; it must not stop startup.
        Nothing is pruned while the library index is read-only.
        """
        library = self._library
        if not getattr(library, "writable", True):
            return
        for song in list(library.songs):
            if not is_interrupted_import(song.stems_path):
                continue
            try:
                library.remove_song(song.id)
            except KeyError:
                pass
            except (OSError, ValueError) as exc:
                logger.warning(
                    "Could not prune interrupted import %s: %s", song.id, exc,
                )
        try:
            library.discard_staged_removals()
        except OSError as exc:
            logger.warning("Could not clean up removed songs: %s", exc)

    def _on_separation_queued(self, song_id: str) -> None:
        self._library_panel.set_song_separating(song_id, "Queued...")
        self._refresh_separation_queued()

    def _on_separation_started(self, song_id: str) -> None:
        self._library_panel.set_song_separating(song_id, "Separating...")
        self._separation_percent = (song_id, 0)
        self._watch_separation(song_id)

    def _watch_separation(self, song_id: str | None) -> None:
        """Show *song_id*'s separation in the player, if nothing is loaded.

        With a song open or loading, the library row carries the progress
        alone; the player is not taken away from what the user chose.
        Passing None stops watching.
        """
        song = self._library.get_song(song_id) if song_id else None
        if (song is None or self._player.has_stems
                or self._loading_song_id is not None):
            self._watched_separation = None
            self._player_controls.hide_separation()
            return
        self._watched_separation = song_id
        self._player_controls.show_separation(song.title, song.artist)
        # Re-watching a running job (a song was closed mid-job): pick up
        # where it is rather than restarting at 0 %.
        last_id, percent = self._separation_percent
        if last_id == song_id and percent > 0:
            self._player_controls.update_separation(percent)
        self._refresh_separation_queued()

    def _refresh_separation_queued(self) -> None:
        """Update the watched view's count of imports still waiting."""
        if self._watched_separation is None:
            return
        self._player_controls.separation_view.set_queued(
            max(0, self._separation_queue.pending_count - 1)
        )

    def _on_separation_progress(
        self, song_id: str, percent: int, _message: str,
    ) -> None:
        self._library_panel.set_song_separating(
            song_id, f"Separating... {percent}%"
        )
        self._separation_percent = (song_id, percent)
        if song_id == self._watched_separation:
            self._player_controls.update_separation(percent)

    def _on_separation_progressive_ready(
        self,
        song_id: str,
        stem_names: tuple[str, ...],
        total_frames: int,
        sample_rate: int,
    ) -> None:
        """A separation starts streaming: keep its stems from now on."""
        # The previous job's last slices (HTDemucs' filtered resend) go in
        # first: releasing its buffer would drop them, and leave a song open
        # from it unfiltered and locked as separating (#303 review).
        self._flush_progressive_backlog()
        self._release_separation_buffer()
        self._separation_buffer = SeparationBuffer(
            song_id, stem_names, total_frames, sample_rate,
        )
        self._library_panel.set_song_openable(song_id, True)

    def _on_separation_progressive_chunk(
        self,
        song_id: str,
        start_frame: int,
        end_frame: int,
        stems_chunk: dict,
    ) -> None:
        buffer = self._separation_buffer
        if buffer is None or buffer.song_id != song_id:
            return
        if (
            self._progressive_backlog
            or end_frame - start_frame > PROGRESSIVE_SLICE_FRAMES
        ):
            # Behind a backlog too, so chunks are written in order.
            self._queue_progressive_chunk(
                song_id, start_frame, end_frame, stems_chunk,
            )
            return
        self._write_separated_chunk(buffer, start_frame, end_frame, stems_chunk)
        self._maybe_take_over(buffer)

    def _maybe_take_over(self, buffer: SeparationBuffer) -> None:
        """Open the separating song in the empty player that shows it.

        As soon as there is something to play, once: after the user closes
        it, it stays closed. Checked after every written chunk, queued ones
        included, so a first chunk too large to write at once still opens it.
        """
        if (
            buffer.song_id == self._watched_separation
            and not buffer.opened
            and buffer.available_frames > 0
            and self._current_song_id is None
            and self._loading_song_id is None
        ):
            self._open_separating_song(buffer.song_id, from_library=False)

    def _write_separated_chunk(
        self,
        buffer: SeparationBuffer,
        start_frame: int,
        end_frame: int,
        stems_chunk: dict,
    ) -> None:
        """Write a chunk to the buffer, and to the player if it is open."""
        available = buffer.write(start_frame, end_frame, stems_chunk)
        if buffer.song_id == self._progressive_song_id:
            # The player's stems are the buffer's arrays: only the
            # separated edge moves.
            self._player.extend_progressive(available)
            self._player_controls.refresh_progressive_peaks()

    def _open_separating_song(
        self, song_id: str, *, from_library: bool = True,
    ) -> None:
        """Open the song being separated and play what is there so far.

        From the library, while another song may be open (#300), or by the
        empty player that shows the separation (*from_library* False). The
        player takes the buffer's arrays as they are; the separation keeps
        writing into them.
        """
        buffer = self._separation_buffer
        song = self._library.get_song(song_id)
        if buffer is None or buffer.song_id != song_id or song is None:
            return
        if self._progressive_song_id == song_id:
            return  # Already open.
        if self._current_song_id is not None:
            self._player_controls.flush_pending_changes()
            self._save_session()
        self._pending_autoplay_song_id = None
        self._session_restore_song_id = None
        queue = self.__dict__.get("_play_queue")
        if (
            from_library
            and queue is not None
            and not self._navigating_from_queue
        ):
            # As opening any song from the library does: Previous goes back
            # to the song left, and a setlist does not resume after this one.
            queue.record_history(self._current_song_id)
            if queue.is_setlist_active:
                queue.clear_setlist()
            self._refresh_queue_ui()
        self._suppress_recording_reload = True
        try:
            self._player.stop()
            self._invalidate_stem_load()
            self._player.unload()
        finally:
            self._suppress_recording_reload = False
        self._loading_song_id = None
        # The song left behind is closed first, as a load closes it: its key,
        # tempo, chords, and saved loops must not show on this one. With no
        # current song, nothing clearing does is stored over its state.
        self._current_song_id = None
        self._player_controls.clear_song()
        self._player.adopt_progressive_stems(
            buffer.stems, buffer.sample_rate, buffer.available_frames,
        )
        buffer.opened = True
        self._progressive_song_id = song_id
        self._current_song_id = song_id
        self._watched_separation = None
        self._player_controls.hide_separation()
        self._library_panel.set_playing_song(song_id)
        self._player_controls.set_stem_names(list(buffer.stem_names))
        self._player_controls.sync_separation_state()
        # The loop button and markers of the song closed before must not
        # carry over. Reset rather than restore: loop points clamp to the
        # separated part, so a stored loop would collapse onto its edge.
        self._loop_held_off = False
        self._restoring_practice = True
        try:
            self._player_controls.restore_loop_state(None, None, False)
            # The song's own saved loops (none for a new import), never the
            # list of the song open before (#299).
            practice = self._practice_state(song_id)
            self._player_controls.set_saved_loops(practice.saved_loops)
            self._player_controls.set_section_edits(practice.sections)
            self._restore_stem_tone(practice)
        finally:
            self._restoring_practice = False
        self._player.set_recording_song_dir(song.stems_path)
        self.setWindowTitle(
            f"{song.artist} \u2014 {song.title} (Separating...) \u2014 stemma",
        )

    def _queue_progressive_chunk(
        self,
        song_id: str,
        start_frame: int,
        end_frame: int,
        stems_chunk: dict,
    ) -> None:
        """Split a chunk into slices written one per event-loop turn."""
        step = PROGRESSIVE_SLICE_FRAMES
        for start in range(start_frame, end_frame, step):
            end = min(end_frame, start + step)
            lo, hi = start - start_frame, end - start_frame
            self._progressive_backlog.append((
                song_id, start, end,
                {n: a[lo:hi] for n, a in stems_chunk.items()},
            ))
        if not self._progressive_apply_timer.isActive():
            self._progressive_apply_timer.start()

    def _apply_progressive_backlog(self) -> None:
        """Write one queued slice; complete the separation after the last."""
        if not self._progressive_backlog:
            return
        self._write_queued_slice()
        if self._progressive_backlog:
            self._progressive_apply_timer.start()
            return
        self._complete_pending_finish()

    def _write_queued_slice(self) -> None:
        """Write the oldest queued slice to its song's buffer, if it has one."""
        song_id, start, end, chunk = self._progressive_backlog.popleft()
        buffer = self._separation_buffer
        if buffer is not None and buffer.song_id == song_id:
            self._write_separated_chunk(buffer, start, end, chunk)
            self._maybe_take_over(buffer)

    def _complete_pending_finish(self) -> None:
        pending = self._progressive_finish_pending
        if pending is not None:
            self._progressive_finish_pending = None
            self._complete_separation_buffer(pending)

    def _flush_progressive_backlog(self) -> None:
        """Write every queued slice now, and finish a job waiting on them."""
        self._progressive_apply_timer.stop()
        while self._progressive_backlog:
            self._write_queued_slice()
        self._complete_pending_finish()

    def _drop_progressive_backlog(self, song_id: str) -> None:
        """Forget *song_id*'s queued slices: its separation failed or was
        cancelled. Another song's slices, and its pending finish, stay."""
        self._progressive_backlog = deque(
            entry for entry in self._progressive_backlog
            if entry[0] != song_id
        )
        if self._progressive_finish_pending == song_id:
            self._progressive_finish_pending = None
        if not self._progressive_backlog:
            self._progressive_apply_timer.stop()

    def _release_separation_buffer(self) -> None:
        """Free the buffer; a song open from it keeps the arrays it has."""
        buffer = self._separation_buffer
        if buffer is None:
            return
        self._separation_buffer = None
        self._library_panel.set_song_openable(buffer.song_id, False)

    def _complete_separation_buffer(self, song_id: str) -> None:
        """Every chunk of a finished separation is written: unlock it."""
        if song_id == self._progressive_song_id:
            self._finish_progressive_song(song_id)
        buffer = self._separation_buffer
        if buffer is not None and buffer.song_id == song_id:
            self._release_separation_buffer()

    def _finish_progressive_song(self, song_id: str) -> None:
        """The separation of the song being played finished: unlock it."""
        self._progressive_song_id = None
        self._player.finish_progressive_stems()
        self._player_controls.refresh_peaks()
        song = self._library.get_song(song_id)
        if song is not None:
            self.setWindowTitle(
                f"{song.artist} \u2014 {song.title} \u2014 stemma",
            )
        self._library_panel.set_playing_song(song_id)
        if not self._player.beat_times:
            self._player_controls.start_detection()

    def _on_separation_finished(self, song_id: str, model_key: str) -> None:
        """Job done: record the model and make the row selectable.

        A song whose separation the player was showing opens right away,
        unless a song is open or loading by then.
        """
        try:
            self._library.update_song(song_id, model_used=model_key)
        except KeyError:
            pass  # Row removed while the job was finishing.
        self._library_panel.clear_song_separating(song_id)
        self._library_panel.refresh()
        was_open = song_id == self._progressive_song_id
        buffer = self._separation_buffer
        if buffer is not None and buffer.song_id == song_id:
            if self._progressive_backlog:
                # The filtered stems are still being written; unlock the
                # song once they all are.
                self._progressive_finish_pending = song_id
            else:
                self._complete_separation_buffer(song_id)
        elif was_open:
            self._finish_progressive_song(song_id)
        if was_open:
            return
        if song_id == self._watched_separation:
            self._watched_separation = None
            self._player_controls.hide_separation()
            if (self._current_song_id is None
                    and self._loading_song_id is None):
                if not self._library_panel.select_song(song_id):
                    # Outside the setlist or tag being browsed.
                    self._on_song_selected(song_id)

    def _on_separation_failed(self, song_id: str, message: str) -> None:
        """Job failed or was cancelled: roll the library row back."""
        self._library_panel.clear_song_separating(song_id)
        buffer = self._separation_buffer
        if buffer is not None and buffer.song_id == song_id:
            self._drop_progressive_backlog(song_id)
            self._release_separation_buffer()
        if song_id == self._progressive_song_id:
            self._progressive_song_id = None
            self._player.stop()
            self._player.unload()
            self._current_song_id = None
            self._player_controls.clear_song()
            self.setWindowTitle("stemma")
        if song_id == self._watched_separation:
            self._watched_separation = None
            self._player_controls.hide_separation()
        else:
            # A queued job was cancelled: one fewer waits.
            self._refresh_separation_queued()
        if self._library.get_song(song_id) is not None:
            try:
                self._library.remove_song(song_id)
            except KeyError:
                pass
            except (OSError, ValueError) as exc:
                # Still marked pending, so the next startup prune retries.
                logger.warning(
                    "Could not roll back failed import %s: %s", song_id, exc,
                )
        self._library_panel.refresh()
        self._play_queue.remove_song(song_id)
        self._refresh_queue_ui()
        # A damaged model was deleted by the worker; offer a fresh import,
        # which asks to download it again.
        if format_import_error(message) == MSG_MODEL_DAMAGED:
            if self._damaged_prompt_open:
                return
            self._damaged_prompt_open = True
            try:
                reply = QMessageBox.question(
                    self,
                    "Import failed",
                    f"{MSG_MODEL_DAMAGED}\n\nImport a song now?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self._on_import()
            finally:
                self._damaged_prompt_open = False
            return
        # User-initiated cancellations need no dialog; real failures do.
        if "cancelled" not in message.lower():
            QMessageBox.warning(
                self,
                "Import failed",
                "Stem separation did not complete:\n"
                f"{format_import_error(message)}",
            )

    # ------------------------------------------------------------------
    # Drag-and-drop import
    # ------------------------------------------------------------------

    def _is_audio_drop(self, event) -> bool:
        """Return True if the drag event contains at least one audio file."""
        mime = event.mimeData()
        return mime.hasUrls() and any(
            _is_audio_path(url.toLocalFile()) for url in mime.urls()
        )

    def dragEnterEvent(self, event) -> None:
        """Accept drag if any dropped URL is an audio file."""
        if self._is_audio_drop(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        """Keep the drop cursor active while dragging over the window."""
        if self._is_audio_drop(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        """Open one ImportDialog for the dropped audio files."""
        mime = event.mimeData()
        if not mime.hasUrls():
            return
        event.acceptProposedAction()
        paths = [url.toLocalFile() for url in mime.urls()]
        paths = [path for path in paths if _is_audio_path(path)]
        if len(paths) == 1:
            self._open_import_dialog(file_path=paths[0])
        elif paths:
            self._open_import_dialog(file_paths=paths)

    def _export_is_running(self) -> bool:
        """Say so and return True while another export runs."""
        # Refuse a second export while one is running: ExportWorker is
        # parentless, so reassigning self._export_worker would drop the
        # last reference to the live QThread and crash Qt with
        # "QThread: Destroyed while thread is still running".
        if self._export_worker is not None and self._export_worker.isRunning():
            QMessageBox.information(
                self, "Export",
                "An export is already in progress. Please wait for it "
                "to finish.",
            )
            return True
        return False

    def _on_export(self) -> None:
        """Export the current mix as WAV or MP3."""
        if not self._player.has_stems:
            QMessageBox.information(
                self, "Export", "No stems loaded. Import and separate a song first."
            )
            return

        if self._player.is_progressive:
            # Export reads the stem files, which are written only when the
            # separation finishes; without this it silently did nothing.
            QMessageBox.information(
                self,
                "Export",
                "This song is still separating. Export it once separation "
                "finishes.",
            )
            return

        if self._export_is_running():
            return

        song = self._library.get_song(self._current_song_id) if self._current_song_id else None
        if song is None:
            return

        stem_paths = {}
        for name in ALL_STEM_NAMES:
            path = os.path.join(song.stems_path, f"{name}.wav")
            if os.path.isfile(path):
                stem_paths[name] = path

        for take_file in sorted(glob.glob(
            os.path.join(song.stems_path, "recording_take*.wav")
        )):
            take_name = os.path.basename(take_file).replace(".wav", "")
            stem_paths[take_name] = take_file

        # Export only what playback has loaded: a take file on disk that
        # the player skipped is not part of what the user hears.
        loaded = self._player.stems
        stem_paths = {n: p for n, p in stem_paths.items() if n in loaded}

        if not stem_paths:
            return

        # Snapshot the mix the user hears. Say so now if it is silent,
        # rather than after the save dialog with an export error.
        muted = self._player.muted_stems
        soloed = self._player.soloed_stems
        volumes = {
            name: self._player.get_volume(name)
            for name in stem_paths
        }
        nudge_offsets = {
            name: ms for name, ms in self._player.nudge_offsets.items()
            if name in stem_paths
        }
        pans = {
            name: pan for name, pan in self._player.pans.items()
            if name in stem_paths
        }
        eqs = {
            name: eq for name, eq in self._player.eqs.items()
            if name in stem_paths
        }
        # Master volume is the listening level (saved per session, with its
        # own shortcuts), so it is not part of the exported mix.
        if not audible_stems(list(stem_paths), muted, soloed, volumes):
            QMessageBox.information(
                self, "Export",
                "Nothing to export: every stem is muted, silenced by "
                "solo, or turned all the way down. Unmute or turn up "
                "a stem first.",
            )
            return

        loop_a = self._player.loop_a
        loop_b = self._player.loop_b
        has_loop = loop_a is not None and loop_b is not None and loop_b > loop_a
        # Only offer the count-in export option when count-in is actually
        # enabled -- metronome_bpm is always > 0 (clamped 20-300), so the
        # old check surfaced the dialog on every single export.
        has_bpm = self._player.count_in_enabled

        start_frame: int | None = None
        end_frame: int | None = None
        count_in_beats = 0
        count_in_bpm = self._player.metronome_bpm
        count_in_volume = self._player.metronome_volume

        if has_loop or has_bpm:
            opts = self._show_export_options_dialog(
                has_loop, loop_a, loop_b, has_bpm, count_in_bpm
            )
            if opts is None:
                return
            if opts.get("loop_region") and has_loop:
                start_frame, end_frame = loop_export_frames(
                    loop_a, loop_b, self._player.sample_rate,
                )
            if opts.get("count_in"):
                count_in_beats = self._player.count_in_beats

        fmt = read_default_export_format(self._settings)
        if fmt == "mp3":
            filters = "MP3 Files (*.mp3);;WAV Files (*.wav)"
        else:
            filters = "WAV Files (*.wav);;MP3 Files (*.mp3)"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Mix", "", filters
        )
        if path:
            exporter = StemExporter(stem_paths)
            bitrate = read_default_mp3_bitrate(self._settings)
            self._export_worker = ExportWorker(
                exporter=exporter,
                output_path=path,
                muted_stems=muted,
                soloed_stems=soloed,
                volumes=volumes,
                nudge_offsets=nudge_offsets,
                pans=pans,
                eqs=eqs,
                mp3_bitrate=bitrate,
                start_frame=start_frame,
                end_frame=end_frame,
                count_in_beats=count_in_beats,
                count_in_bpm=count_in_bpm,
                count_in_volume=count_in_volume,
            )
            self._export_worker.finished.connect(self._on_export_finished)
            self._export_worker.error.connect(self._on_export_error)

            self._export_worker.start()

    def _on_export_songs(self, song_ids: list[str]) -> None:
        """Export several library songs to a folder."""
        if self._export_is_running():
            return
        items: list[BatchExportItem] = []
        found: set[str] = set()
        for song_id in song_ids:
            song = self._library.get_song(song_id)
            if song is None:
                continue
            paths = {
                name: os.path.join(song.stems_path, f"{name}.wav")
                for name in ALL_STEM_NAMES
            }
            paths = {n: p for n, p in paths.items() if os.path.isfile(p)}
            found |= paths.keys()
            items.append(
                BatchExportItem(f"{song.artist} - {song.title}", paths)
            )
        if not found:
            QMessageBox.information(
                self, "Export Songs", "There are no stems to export.",
            )
            return
        dialog = BatchExportDialog(
            len(items),
            [n for n in ALL_STEM_NAMES if n in found],
            read_default_export_format(self._settings),
            parent=self,
        )
        if not dialog.exec():
            return
        folder = QFileDialog.getExistingDirectory(self, "Export Songs To")
        if not folder:
            return
        worker = BatchExportWorker(
            items,
            folder,
            dialog.stems,
            ext=dialog.extension,
            separate_files=dialog.separate_files,
            mp3_bitrate=read_default_mp3_bitrate(self._settings),
        )
        progress = QProgressDialog(
            "Exporting songs...", "Cancel", 0, len(items), self,
        )
        progress.setWindowTitle("Export Songs")
        progress.setMinimumDuration(0)
        # Closed by the worker's result, not by reaching the last song.
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.canceled.connect(worker.requestInterruption)
        self._export_worker = worker
        self._export_progress = progress
        worker.progress.connect(self._on_batch_export_progress)
        worker.completed.connect(self._on_batch_export_completed)
        progress.setValue(0)
        worker.start()

    def _on_batch_export_progress(self, done: int, name: str) -> None:
        progress = self._export_progress
        if progress is not None and not progress.wasCanceled():
            progress.setValue(done)
            progress.setLabelText(f"Exporting {name}")

    def _on_batch_export_completed(
        self, exported: int, failures: list[str],
    ) -> None:
        cancelled = False
        if self._export_progress is not None:
            # Cancelling during the last song comes too late to matter.
            cancelled = (
                self._export_progress.wasCanceled()
                and exported + len(failures) < self._export_progress.maximum()
            )
            self._export_progress.close()
            self._export_progress.deleteLater()
            self._export_progress = None
        if self._quitting:
            return
        noun = "song" if exported == 1 else "songs"
        text = f"Exported {exported} {noun}."
        if cancelled:
            text = f"Export cancelled. {text}"
        if failures:
            listed = "\n".join(failures[:8])
            if len(failures) > 8:
                listed += f"\nand {len(failures) - 8} more"
            QMessageBox.warning(
                self, "Export Songs", f"{text}\n\nNot exported:\n{listed}",
            )
        else:
            QMessageBox.information(self, "Export Songs", text)

    def _show_export_options_dialog(
        self,
        has_loop: bool,
        loop_a: float | None,
        loop_b: float | None,
        has_bpm: bool,
        bpm: float,
    ) -> dict | None:
        """Show a dialog with export options (loop region, count-in).

        Returns a dict with option values, or None if the user cancelled.
        """
        dlg = QDialog(self)
        dlg.setWindowTitle("Export Options")
        layout = QVBoxLayout(dlg)

        loop_cb = None
        if has_loop:
            a_str = _format_time(loop_a)
            b_str = _format_time(loop_b)
            loop_cb = QCheckBox(f"Export loop region only ({a_str} -- {b_str})")
            layout.addWidget(loop_cb)

        ci_cb = None
        if has_bpm:
            beats = self._player.count_in_beats
            ci_cb = QCheckBox(
                f"Include count-in ({beats} beats at {int(bpm)} BPM)"
            )
            layout.addWidget(ci_cb)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None

        return {
            "loop_region": loop_cb.isChecked() if loop_cb else False,
            "count_in": ci_cb.isChecked() if ci_cb else False,
        }

    def _on_export_finished(self, path: str) -> None:
        QMessageBox.information(self, "Export", f"Mix successfully exported to {path}")

    def _on_export_error(self, err: str) -> None:
        QMessageBox.critical(
            self,
            "Export Error",
            f"Failed to export mix:\n{format_import_error(err)}",
        )
