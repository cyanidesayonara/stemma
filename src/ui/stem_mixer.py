"""Stem and recording-row presentation for PlayerControls."""

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.player import MultiTrackPlayer
from src.stem_tone import StemEq
from src.ui.control_primitives import (
    add_volume_presets,
    fix_button_size,
    COMPACT_BUTTON,
    STEM_ICON_SIZE,
    draw_mute,
    draw_solo,
    draw_trash,
    fit_spinbox_width,
    make_display_combo,
    make_icon,
    make_toggle_icon,
    show_preset_value,
)
from src.ui.styles import (
    DARK_COLORS,
    LIGHT_COLORS,
    STEM_COLORS_DARK,
    STEM_COLORS_LIGHT,
    recording_color,
    scaled_px,
    scaled_text_height,
)
from src.ui.stem_tone_popup import StemTonePopup, tone_summary

MAX_RECORDING_TAKES = 2
# A stem volume slider can narrow this far in a small window (#326).
_VOLUME_SLIDER_MIN = 48


class StemRow(QWidget):
    """A single stem row with mute, solo, volume, and pan and EQ controls."""

    mix_changed = Signal()
    # The stem's pan or EQ changed from its popup (#310).
    tone_changed = Signal()

    def __init__(
        self,
        stem_name: str,
        player: MultiTrackPlayer,
        theme: str = "dark",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._stem_name = stem_name
        self._player = player
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        # Scoped by selector: a bare declaration cascades to every child and
        # outranks the application sheet, which stripped the accent fill from
        # checked mute/solo buttons and left their dark checked icons blank.
        self.setObjectName("stem-row")
        self.setStyleSheet(
            "QWidget#stem-row, QWidget#stem-row QLabel, "
            "QWidget#stem-row QSlider { background: transparent; }"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        palette = (
            STEM_COLORS_DARK if theme == "dark" else STEM_COLORS_LIGHT
        )
        color = palette.get(stem_name, "#95a5a6")

        self._label = QLabel(stem_name.capitalize())
        self._label.setFixedWidth(scaled_px(70))
        self._label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self._label.setStyleSheet(
            f"color: {color}; font-weight: bold;"
        )
        layout.addWidget(self._label)

        colors = DARK_COLORS if theme == "dark" else LIGHT_COLORS
        icon_color = QColor(colors["text"])
        on_accent = QColor(colors["on_accent"])
        display = stem_name.capitalize()

        self._mute_btn = QPushButton()
        self._mute_btn.setObjectName("icon-btn")
        self._mute_btn.setCheckable(True)
        fix_button_size(self._mute_btn, COMPACT_BUTTON, COMPACT_BUTTON)
        self._mute_btn.setIcon(
            make_toggle_icon(
                draw_mute, icon_color, STEM_ICON_SIZE, checked_color=on_accent,
            )
        )
        self._mute_btn.setIconSize(QSize(STEM_ICON_SIZE, STEM_ICON_SIZE))
        self._mute_btn.setToolTip(f"Mute {display}")
        self._mute_btn.setAccessibleName(f"Mute {display}")
        self._mute_btn.toggled.connect(self._on_mute)
        layout.addWidget(self._mute_btn)

        self._solo_btn = QPushButton()
        self._solo_btn.setObjectName("icon-btn")
        self._solo_btn.setCheckable(True)
        fix_button_size(self._solo_btn, COMPACT_BUTTON, COMPACT_BUTTON)
        self._solo_btn.setIcon(
            make_toggle_icon(
                draw_solo, icon_color, STEM_ICON_SIZE, checked_color=on_accent,
            )
        )
        self._solo_btn.setIconSize(QSize(STEM_ICON_SIZE, STEM_ICON_SIZE))
        self._solo_btn.setToolTip(f"Solo {display}")
        self._solo_btn.setAccessibleName(f"Solo {display}")
        self._solo_btn.toggled.connect(self._on_solo)
        layout.addWidget(self._solo_btn)

        self._volume_slider = QSlider(Qt.Orientation.Horizontal)
        self._volume_slider.setRange(0, 200)
        self._volume_slider.setValue(100)
        # Grows with the card, capped so the mixer does not sprawl on a wide
        # window; a fixed 120 px left the Stems card mostly empty (#186).
        # The minimum is small: at 150 % text in the smallest window a 120 px
        # floor made each row wider than the player (#326).
        self._volume_slider.setMinimumWidth(_VOLUME_SLIDER_MIN)
        self._volume_slider.setMaximumWidth(360)
        self._volume_slider.setToolTip(
            f"{display} volume (0-200%, double-click to reset)"
        )
        self._volume_slider.setAccessibleName(f"{display} volume")
        self._volume_slider.valueChanged.connect(self._on_volume)
        self._volume_slider.mouseDoubleClickEvent = (
            lambda _: self._volume_slider.setValue(100)
        )
        layout.addWidget(self._volume_slider, 1)

        self._vol_combo = QComboBox()
        make_display_combo(self._vol_combo)
        add_volume_presets(self._vol_combo)
        # Room for the chevron, and for 100% at a larger text size.
        self._vol_combo.setFixedSize(
            scaled_px(70), scaled_text_height(COMPACT_BUTTON),
        )
        self._vol_combo.setToolTip(f"{display} volume")
        self._vol_combo.setAccessibleName(f"{display} volume preset")
        self._vol_combo.activated.connect(self._on_vol_combo)
        layout.addWidget(self._vol_combo)

        # Pan and EQ live in a popup, so the row stays as narrow as before;
        # the button is lit while either is in use (#310).
        self._display = display
        self._pan = 0.0
        self._eq = StemEq()
        self._tone_popup: StemTonePopup | None = None
        self._tone_btn = QPushButton("Pan/EQ")
        self._tone_btn.setCheckable(True)
        self._tone_btn.setObjectName("stem-tone-btn")
        self._tone_btn.setFixedHeight(scaled_text_height(COMPACT_BUTTON))
        self._tone_btn.setAccessibleName(f"{display} pan and EQ")
        self._tone_btn.clicked.connect(self._open_tone_popup)
        layout.addWidget(self._tone_btn)
        self._update_tone_button()

        # Take rows add a nudge spinbox and a delete button. Every row keeps
        # that slot, empty on stem rows, so the stretching sliders and the
        # preset combos line up down the mixer at any width (#201 review).
        self._take_slot = QWidget()
        # An empty slot must not paint the app's widget background as a box.
        self._take_slot.setObjectName("take-slot")
        self._take_slot.setStyleSheet("#take-slot { background: transparent; }")
        slot = QHBoxLayout(self._take_slot)
        slot.setContentsMargins(0, 0, 0, 0)
        slot.setSpacing(layout.spacing())
        self._take_slot.setFixedWidth(_take_controls_width(layout.spacing()))
        layout.addWidget(self._take_slot)

        # Every control in this row is fixed width, so without a stretch the
        # layout spreads the slack between them: at 1366px that left roughly
        # 300px of dead space between a stem's name and its own mute button.
        # The mini waveform used to absorb it before #149 removed it.
        layout.addStretch()

    def set_take_slot_reserved(self, reserved: bool) -> None:
        """Keep the take slot's width, or give it back when no row has
        takes to line up with."""
        self._take_slot.setVisible(reserved)

    def _append_control(self, widget: QWidget) -> None:
        """Add a take control to the row's reserved slot."""
        self._take_slot.layout().addWidget(widget)

    def last_tab_widget(self) -> QWidget:
        """Return the last focusable control in this row."""
        return self._tone_btn

    # -- Pan and EQ (#310) --

    def tone_popup(self) -> StemTonePopup:
        """The row's pan and EQ popup, made on first use."""
        if self._tone_popup is None:
            popup = StemTonePopup(self._display, self)
            popup.pan_changed.connect(self._on_pan)
            popup.eq_changed.connect(self._on_eq)
            self._tone_popup = popup
        return self._tone_popup

    def _open_tone_popup(self) -> None:
        popup = self.tone_popup()
        popup.set_values(self._pan, self._eq)
        popup.adjustSize()
        popup.move(self.tone_popup_position(popup.size()))
        popup.show()
        # Clicking toggles the button; its lit state says whether pan or EQ
        # is in use, not whether the popup is open.
        self._update_tone_button()

    def tone_popup_position(self, size: QSize) -> QPoint:
        """Where the popup opens: under the button, right edges aligned, or
        above it when the screen has no room below, kept on screen."""
        button = self._tone_btn
        below = button.mapToGlobal(QPoint(button.width(), button.height()))
        above = button.mapToGlobal(QPoint(button.width(), 0))
        x = below.x() - size.width()
        y = below.y()
        # The screen the button is on: a window can span two monitors.
        screen = QGuiApplication.screenAt(below) or button.screen()
        if screen is None:
            return QPoint(x, y)
        area = screen.availableGeometry()
        if y + size.height() > area.bottom() + 1:
            y = above.y() - size.height()
        x = max(area.left(), min(x, area.right() + 1 - size.width()))
        y = max(area.top(), min(y, area.bottom() + 1 - size.height()))
        return QPoint(x, y)

    def _on_pan(self, pan: float) -> None:
        self._pan = pan
        self._player.set_pan(self._stem_name, pan)
        self._update_tone_button()
        self.tone_changed.emit()

    def _on_eq(self, eq: StemEq) -> None:
        self._eq = eq
        self._player.set_eq(self._stem_name, eq)
        self._update_tone_button()
        self.tone_changed.emit()

    def set_tone(self, pan: float, eq: StemEq) -> None:
        """Apply a stored pan and EQ to the stem (announces nothing)."""
        self._pan, self._eq = pan, eq
        self._player.set_pan(self._stem_name, pan)
        self._player.set_eq(self._stem_name, eq)
        if self._tone_popup is not None:
            self._tone_popup.set_values(pan, eq)
        self._update_tone_button()

    def _update_tone_button(self) -> None:
        summary = tone_summary(self._pan, self._eq)
        self._tone_btn.setChecked(bool(summary))
        self._tone_btn.setToolTip(
            f"{self._display} pan and EQ: {summary}" if summary
            else f"{self._display} pan and EQ (centred and flat)"
        )
        self._tone_btn.setAccessibleDescription(summary or "Centred and flat")

    def _on_mute(self, checked: bool) -> None:
        self._player.set_mute(self._stem_name, checked)
        self.mix_changed.emit()

    def _on_solo(self, checked: bool) -> None:
        self._player.set_solo(self._stem_name, checked)
        self.mix_changed.emit()

    def _on_volume(self, value: int) -> None:
        self._player.set_volume(self._stem_name, value / 100.0)
        show_preset_value(self._vol_combo, value)
        self.mix_changed.emit()

    def _on_vol_combo(self, index: int) -> None:
        value = self._vol_combo.itemData(index)
        if value is not None:
            self._volume_slider.setValue(value)

    def set_muted(self, muted: bool) -> None:
        self._mute_btn.setChecked(muted)

    def set_soloed(self, soloed: bool) -> None:
        self._solo_btn.setChecked(soloed)

    def set_volume_slider(self, value: int) -> None:
        self._volume_slider.setValue(value)
        show_preset_value(self._vol_combo, value)

    def apply_stem_theme(self, theme: str) -> None:
        palette = (
            STEM_COLORS_DARK if theme == "dark" else STEM_COLORS_LIGHT
        )
        color = palette.get(self._stem_name, "#95a5a6")
        self._label.setStyleSheet(
            f"color: {color}; font-weight: bold;"
        )
        colors = DARK_COLORS if theme == "dark" else LIGHT_COLORS
        icon_color = QColor(colors["text"])
        on_accent = QColor(colors["on_accent"])
        self._mute_btn.setIcon(make_toggle_icon(
            draw_mute, icon_color, STEM_ICON_SIZE, checked_color=on_accent,
        ))
        self._solo_btn.setIcon(make_toggle_icon(
            draw_solo, icon_color, STEM_ICON_SIZE, checked_color=on_accent,
        ))


def _take_controls_width(spacing: int) -> int:
    """Width of a take row's nudge spinbox and delete button."""
    spin = QSpinBox()
    spin.setRange(-200, 200)
    spin.setSuffix(" ms")
    fit_spinbox_width(spin, sample="-200 ms")
    return spin.width() + spacing + COMPACT_BUTTON


class RecordingStemRow(StemRow):
    """A recording take row with nudge and delete controls."""

    delete_requested = Signal(str)

    def __init__(
        self,
        stem_name: str,
        display_name: str,
        player: MultiTrackPlayer,
        theme: str = "dark",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(stem_name, player, theme, parent)
        self._label.setText(display_name)
        self._display = display_name
        self._tone_btn.setAccessibleName(f"{display_name} pan and EQ")
        self._update_tone_button()
        self.apply_stem_theme(theme)

        self._nudge_spin = QSpinBox()
        self._nudge_spin.setRange(-200, 200)
        self._nudge_spin.setValue(0)
        self._nudge_spin.setSuffix(" ms")
        fit_spinbox_width(self._nudge_spin, sample="-200 ms")
        self._nudge_spin.setToolTip(
            f"Nudge {display_name} alignment (-200 to +200 ms)"
        )
        self._nudge_spin.setAccessibleName(f"Nudge {display_name}")
        self._nudge_spin.valueChanged.connect(self._on_nudge_changed)
        self._append_control(self._nudge_spin)

        colors = DARK_COLORS if theme == "dark" else LIGHT_COLORS
        self._delete_btn = QPushButton()
        self._delete_btn.setObjectName("icon-btn")
        fix_button_size(self._delete_btn, COMPACT_BUTTON, COMPACT_BUTTON)
        self._delete_btn.setIcon(
            make_icon(
                draw_trash,
                QColor(colors["text"]),
                STEM_ICON_SIZE,
            )
        )
        self._delete_btn.setIconSize(
            QSize(STEM_ICON_SIZE, STEM_ICON_SIZE)
        )
        self._delete_btn.setToolTip(f"Delete {display_name}")
        self._delete_btn.setAccessibleName(f"Delete {display_name}")
        self._delete_btn.clicked.connect(
            lambda: self.delete_requested.emit(self._stem_name)
        )
        self._append_control(self._delete_btn)


    def apply_stem_theme(self, theme: str) -> None:
        """Takes are not in the stem palette: label them in recording rose
        (the base lookup by name turned them grey on a theme switch)."""
        super().apply_stem_theme(theme)
        self._label.setStyleSheet(
            f"color: {recording_color(theme)}; font-weight: bold;"
        )
    def _on_nudge_changed(self, value: int) -> None:
        self._player.nudge_stem(self._stem_name, float(value))
        self.mix_changed.emit()

    def set_nudge(self, value: int) -> None:
        self._nudge_spin.setValue(value)

    def last_tab_widget(self) -> QWidget:
        """Return the last focusable control in this recording row."""
        return self._delete_btn


class StemMixer(QWidget):
    """Own stem and recording rows plus their visible section frames."""

    mix_changed = Signal()
    rows_changed = Signal()
    # A row's pan or EQ changed (#310).
    tone_changed = Signal()

    def __init__(
        self,
        player: MultiTrackPlayer,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._player = player
        self._theme = "dark"
        self._stem_rows: dict[str, StemRow] = {}
        self._recording_rows: dict[str, RecordingStemRow] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._mixer_label = QLabel("Stems")
        self._mixer_label.setObjectName("title-label")
        layout.addWidget(self._mixer_label)

        self._stems_frame = QFrame()
        self._stems_frame.setObjectName("card-frame")
        self._stems_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self._stem_container = QVBoxLayout(self._stems_frame)
        self._stem_container.setContentsMargins(6, 4, 6, 4)
        self._stem_container.setSpacing(2)
        layout.addWidget(self._stems_frame)

        self._recordings_label = QLabel("Recordings")
        self._recordings_label.setObjectName("title-label")
        self._recordings_label.setVisible(False)
        layout.addWidget(self._recordings_label)

        self._recordings_frame = QFrame()
        self._recordings_frame.setObjectName("card-frame")
        self._recordings_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self._recordings_frame.setVisible(False)
        self._recordings_container = QVBoxLayout(
            self._recordings_frame
        )
        self._recordings_container.setContentsMargins(6, 4, 6, 4)
        self._recordings_container.setSpacing(2)
        layout.addWidget(self._recordings_frame)
        self.rows_changed.connect(self._reserve_take_slots)

    @property
    def stem_rows(self) -> dict[str, StemRow]:
        return self._stem_rows

    @property
    def recording_rows(self) -> dict[str, RecordingStemRow]:
        return self._recording_rows

    @property
    def recording_count(self) -> int:
        return len(self._recording_rows)

    @property
    def max_recordings_reached(self) -> bool:
        return len(self._recording_rows) >= MAX_RECORDING_TAKES

    def source_stem_names(self) -> list[str]:
        """Return the song's stem row names, without recording takes."""
        return list(self._stem_rows)

    def stem_names(self) -> list[str]:
        """Return stem row names in display order (source stems, then recordings)."""
        return list(self._stem_rows) + list(self._recording_rows)

    def last_tab_widget(self) -> QWidget | None:
        """Return the last focusable control across mixer rows, if any."""
        if self._recording_rows:
            return next(reversed(self._recording_rows.values())).last_tab_widget()
        if self._stem_rows:
            return next(reversed(self._stem_rows.values())).last_tab_widget()
        return None

    def _reserve_take_slots(self) -> None:
        """Stem rows hold the take slot open only while takes are shown,
        so the rows line up with them; otherwise it is dead width."""
        reserved = bool(self._recording_rows)
        for row in self._stem_rows.values():
            row.set_take_slot_reserved(reserved)

    def set_stem_names(self, stem_names: list[str]) -> None:
        """Replace source rows while preserving matching player state."""
        saved_muted = set(self._player.muted_stems)
        saved_soloed = set(self._player.soloed_stems)
        for row in self._stem_rows.values():
            row.setParent(None)
            row.deleteLater()
        self._stem_rows.clear()
        self._clear_recording_widgets()

        for name in stem_names:
            row = StemRow(name, self._player, self._theme)
            row.mix_changed.connect(self.mix_changed.emit)
            row.tone_changed.connect(self.tone_changed.emit)
            self._stem_container.addWidget(row)
            self._stem_rows[name] = row
            if name in saved_muted:
                row.set_muted(True)
            if name in saved_soloed:
                row.set_soloed(True)
        self.rows_changed.emit()

    def restore_stem_state(
        self,
        muted: set[str],
        soloed: set[str],
        volumes: dict[str, float],
    ) -> None:
        for name, row in self._stem_rows.items():
            row.set_muted(name in muted)
            row.set_soloed(name in soloed)
            row.set_volume_slider(round(volumes.get(name, 1.0) * 100))

    def all_rows(self) -> dict[str, StemRow]:
        """Every row, stems then takes."""
        return {**self._stem_rows, **self._recording_rows}

    def restore_tone(self, pans: dict, eqs: dict) -> None:
        """Apply a song's stored pans and EQs to its rows (#310)."""
        for name, row in self.all_rows().items():
            row.set_tone(pans.get(name, 0.0), eqs.get(name, StemEq()))

    def add_recording_row(
        self,
        stem_name: str,
        display_name: str,
    ) -> RecordingStemRow:
        row = RecordingStemRow(
            stem_name,
            display_name,
            self._player,
            self._theme,
        )
        row.mix_changed.connect(self.mix_changed.emit)
        row.tone_changed.connect(self.tone_changed.emit)
        self._recordings_container.addWidget(row)
        self._recording_rows[stem_name] = row
        self._recordings_label.setVisible(True)
        self._recordings_frame.setVisible(True)
        self.rows_changed.emit()
        return row

    def remove_recording_row(self, stem_name: str) -> None:
        row = self._recording_rows.pop(stem_name, None)
        if row is not None:
            row.setParent(None)
            row.deleteLater()
        if not self._recording_rows:
            self._recordings_label.setVisible(False)
            self._recordings_frame.setVisible(False)
        self.rows_changed.emit()

    def _clear_recording_widgets(self) -> None:
        for row in self._recording_rows.values():
            row.setParent(None)
            row.deleteLater()
        self._recording_rows.clear()
        self._recordings_label.setVisible(False)
        self._recordings_frame.setVisible(False)

    def clear_recording_rows(self) -> None:
        self._clear_recording_widgets()
        self.rows_changed.emit()

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        for row in self._stem_rows.values():
            row.apply_stem_theme(theme)
        for row in self._recording_rows.values():
            row.apply_stem_theme(theme)
