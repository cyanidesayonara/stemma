"""Stacked multi-lane waveform widget for practice cockpit.

Each stem gets an equal vertical slice with colored bars, a small label on
the left, and shared playback cursor / loop markers across the full height.
Supports click-to-seek and drag-to-seek. For keyboard and screen-reader
users it is a Tab stop exposed as a "Playback position" slider: the window's
Left/Right/Home/End shortcuts seek while it has focus, and assistive tools
read the position as its value text and the loop points as its description
(#188).
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import Qt, Signal, QSize, QPointF, QRectF, QTimer
from PySide6.QtGui import (
    QAccessible,
    QAccessibleValueChangeEvent,
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import QAccessibleWidget, QSizePolicy, QWidget

from src.ui.styles import DARK_COLORS

STACK_HEIGHT = 280
# The window may be as short as 600px, which cannot afford 280px of waveform
# on top of the transport, practice controls, and mixer. Below this floor the
# lanes stop being readable, so the stack shrinks to it and no further.
STACK_MIN_HEIGHT = 120
# In a tall window the stack takes spare height up to this cap and the
# per-lane cap below; past them, lanes gain nothing a player can read.
# Whatever height is left opens between the practice cards and the mixer.
STACK_MAX_HEIGHT = 520
# Per-lane ceiling within that cap. One overall cap gave a two-stem song two
# 260px lanes; this keeps each lane readable without turning it into a wall.
# The cap never drops below STACK_HEIGHT, so few-lane songs keep the
# preferred height.
LANE_MAX_HEIGHT = 110
# Per-lane floor: six stems at the 120 px stack minimum were 20 px lanes,
# "very squished" (#159). The practice controls below scroll instead.
LANE_MIN_HEIGHT = 24
_BAR_WIDTH = 2
_BAR_GAP = 1
_BAR_STEP = _BAR_WIDTH + _BAR_GAP
_BAR_RADIUS = 1.0
_CURSOR_GLOW_WIDTH = 6
_LABEL_WIDTH = 52
_LABEL_PADDING = 4

_FOCUS_RING_WIDTH = 2.0

_MUTED_LANE_OPACITY = 0.15
# A dimmed lane needs more opacity to stay legible against a light background;
# at 0.15 on white it disappears entirely and reads as "stem has no audio".
_MUTED_LANE_OPACITY_LIGHT = 0.3


def format_loop_time(seconds: float) -> str:
    """m:ss, or h:mm:ss from an hour, for the loop marker tags."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _loop_tag_font() -> QFont:
    """The small bold font of the loop marker tags."""
    font = QFont()
    font.setPixelSize(10)
    font.setBold(True)
    return font


# Must match src.player.RECORDING_STEM_PREFIX; not imported, to keep this
# widget free of the player's sounddevice import.
_TAKE_PREFIX = "recording_take"


def lane_label(stem_name: str) -> str:
    """Short gutter label for a lane.

    Recording takes are named ``recording_takeN`` internally; label them
    "Take N" to match the mixer's "Take N" rows. Stems use their first six
    letters, which covers every stem name, capitalised like the mixer.
    """
    if stem_name.startswith(_TAKE_PREFIX):
        number = stem_name[len(_TAKE_PREFIX):]
        # ASCII digits through int(), as the mixer names takes, so a stray
        # "recording_take01" reads "Take 1" in both places.
        if number.isascii() and number.isdigit():
            return f"Take {int(number)}"
    return stem_name[:6].capitalize()


class _WaveformAccessible(QAccessibleWidget):
    """Screen-reader view of the waveform: a slider with spoken text.

    Deliberately no ``QAccessibleValueInterface``: a Python
    ``interface_cast`` returning ``self`` is not a valid C++ interface
    pointer, and Qt's UI Automation bridge crashed the app (access
    violation) as soon as Narrator or any UIA client queried it (#253
    review). The position is spoken through the value text instead; the
    keyboard seeks.
    """

    def __init__(self, widget: "WaveformStackWidget") -> None:
        QAccessibleWidget.__init__(self, widget, QAccessible.Role.Slider)
        # Weak: PySide keeps the interface wrapper alive after Qt deletes
        # it, and it must not pin the widget too.
        self._waveform_ref = weakref.ref(widget)

    def text(self, kind: QAccessible.Text) -> str:
        w = self._waveform_ref()
        if w is None:
            return ""
        if kind == QAccessible.Text.Name:
            return "Playback position"
        if kind == QAccessible.Text.Value:
            return w.accessible_value_text()
        # Qt's UI Automation bridge reads HelpText from Help, newer
        # clients read Description: name the loop points in both.
        if kind in (QAccessible.Text.Description, QAccessible.Text.Help):
            return w.accessible_description_text()
        return super().text(kind)


def _accessible_factory(key: str, obj) -> QAccessibleWidget | None:
    """Give every WaveformStackWidget its slider interface."""
    if isinstance(obj, WaveformStackWidget):
        return _WaveformAccessible(obj)
    return None


_factory_installed = False


def _install_accessible_factory() -> None:
    """Register the factory once per process (Qt keeps a list of them)."""
    global _factory_installed
    if not _factory_installed:
        QAccessible.installFactory(_accessible_factory)
        _factory_installed = True


@dataclass
class _StemLane:
    name: str
    peaks: np.ndarray
    color: str
    max_peak: float = 0.0
    cached_size: tuple[int, int] = (-1, -1)
    cached_path: QPainterPath | None = None


class WaveformStackWidget(QWidget):
    """Displays stacked stem waveforms with shared cursor and loop markers."""

    seek_requested = Signal(float)  # Emits seconds

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._lanes: list[_StemLane] = []
        self._muted: set[str] = set()
        self._soloed: set[str] = set()
        self._position_ratio: float = 0.0
        self._loop_a_ratio: float | None = None
        self._loop_b_ratio: float | None = None
        self._total_seconds: float = 0.0
        # While a song plays as it separates (#13): the separated share of
        # the song (None when it is all there) and whether playback has
        # caught up with it and is waiting for the next part.
        self._available_ratio: float | None = None
        self._waiting_for_separation: bool = False
        self._seeking: bool = False
        self._loading: bool = False
        self._shimmer_phase: float = 0.0
        # Whole second last announced to assistive tools: the playhead
        # moves 30 times a second, a screen reader needs far fewer updates.
        self._announced_second: int = -1

        _install_accessible_factory()
        # A Tab stop, not a click-focus one: clicking to seek must not pull
        # focus away from the control the user was working with.
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)

        self._shimmer_timer = QTimer(self)
        self._shimmer_timer.setInterval(30)  # ~33fps
        self._shimmer_timer.timeout.connect(self._tick_shimmer)

        self._apply_colors(DARK_COLORS)

        self.setMinimumHeight(STACK_MIN_HEIGHT)
        self.set_lane_capacity(0)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setMouseTracking(False)

    def _apply_colors(self, colors: dict[str, str]) -> None:
        self._bg_color = QColor(colors["base"])
        self._muted_opacity = (
            _MUTED_LANE_OPACITY_LIGHT
            if self._bg_color.lightness() > 127
            else _MUTED_LANE_OPACITY
        )
        self._cursor_color = QColor(colors["text"])
        self._loop_marker_color = QColor(colors["red"])
        # Tag text on the marker colour: whichever of base/text reads better.
        self._loop_tag_text_color = QColor(
            colors["base"] if QColor(colors["red"]).lightness() > 140
            else "#ffffff"
        )
        self._label_color = QColor(colors["text"])
        # The not-yet-separated part of the song: the background laid over
        # the lanes, so the zeroed buffer reads as "not here yet" rather
        # than as silence.
        self._pending_veil_color = QColor(self._bg_color)
        self._pending_veil_color.setAlpha(205)
        self._pending_hatch_color = QColor(colors["text"])
        self._pending_hatch_color.setAlpha(28)
        accent = QColor(colors["accent"])
        self._accent_color = accent
        self._loop_region_color = QColor(
            accent.red(), accent.green(), accent.blue(), 38
        )
        self._cursor_glow_color = QColor(
            self._cursor_color.red(),
            self._cursor_color.green(),
            self._cursor_color.blue(),
            50,
        )

    def set_theme_colors(self, colors: dict[str, str]) -> None:
        """Update paint colors for a new theme and repaint."""
        self._apply_colors(colors)
        self._invalidate_lane_paths()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(600, STACK_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(200, STACK_MIN_HEIGHT)

    def lane_count(self) -> int:
        return len(self._lanes)

    def set_lane_capacity(
        self, lanes: int, readable_lanes: int | None = None,
    ) -> None:
        """Cap the stack's height for *lanes* rows of waveform.

        Driven by the mixer's row count rather than by the lanes drawn, so
        the height settles when a song loads instead of jumping when its
        peaks arrive.
        """
        cap = max(STACK_HEIGHT, min(STACK_MAX_HEIGHT, lanes * LANE_MAX_HEIGHT))
        if self.maximumHeight() != cap:
            self.setMaximumHeight(cap)
        # The floor counts the song's stems, not recording takes: with two
        # takes it pushed the take rows below the fold at 1366 x 768.
        counted = lanes if readable_lanes is None else readable_lanes
        floor = max(STACK_MIN_HEIGHT, counted * LANE_MIN_HEIGHT)
        if self.minimumHeight() != floor:
            self.setMinimumHeight(floor)

    def lane_opacity(self, stem_name: str) -> float:
        """Return paint opacity for *stem_name* based on mute/solo state."""
        if self._soloed:
            if stem_name in self._soloed:
                return 1.0
            return self._muted_opacity
        if stem_name in self._muted:
            return self._muted_opacity
        return 1.0

    def set_stem_lanes(
        self,
        stems: list[tuple[str, np.ndarray, str]],
        *,
        muted: set[str],
        soloed: set[str],
    ) -> None:
        """Set stem lanes as (name, peaks, color_hex) tuples."""
        self._lanes = []
        for name, peaks, color in stems:
            max_peak = float(np.max(peaks)) if len(peaks) > 0 else 0.0
            self._lanes.append(
                _StemLane(name=name, peaks=peaks, color=color, max_peak=max_peak)
            )
        self._muted = muted
        self._soloed = soloed
        if self._loading and self._lanes:
            self.set_loading(False)
        self.update()

    def update_lane_mix(
        self,
        *,
        muted: set[str],
        soloed: set[str],
    ) -> None:
        """Refresh mute/solo opacities without replacing peak data."""
        if muted == self._muted and soloed == self._soloed:
            return
        self._muted = muted
        self._soloed = soloed
        self.update()

    def set_loading(self, loading: bool) -> None:
        """Show or hide a shimmer animation while peaks are being computed."""
        if loading == self._loading:
            return
        self._loading = loading
        if loading:
            self._shimmer_phase = 0.0
            self._shimmer_timer.start()
        else:
            self._shimmer_timer.stop()
        self.update()

    def _tick_shimmer(self) -> None:
        """Advance the shimmer phase and repaint."""
        self._shimmer_phase = (self._shimmer_phase + 0.015) % 1.0
        self.update()

    def set_position(self, ratio: float) -> None:
        """Update the playback cursor position (0.0 to 1.0)."""
        new_ratio = max(0.0, min(1.0, ratio))
        if new_ratio == self._position_ratio:
            return
        old_px = int(self._x_for_ratio(self._position_ratio, self.width()))
        new_px = int(self._x_for_ratio(new_ratio, self.width()))
        self._position_ratio = new_ratio
        if not self._seeking and old_px != new_px:
            self.update()
        self._announce_position()

    # -- Accessibility --

    def position_seconds(self) -> float:
        """The playhead in seconds (0 with no song)."""
        return self._position_ratio * max(0.0, self._total_seconds)

    def total_seconds(self) -> float:
        """The song length in seconds (0 with no song)."""
        return self._total_seconds

    def seek_to_seconds(self, seconds: float) -> None:
        """Seek as a click would, clamped to the song; no-op without one.

        While the song is still separating, the clamp is the separated part:
        the player cannot go further, and the cursor must not jump there
        only to snap back on the next position update.
        """
        if self._total_seconds <= 0:
            return
        limit = self._total_seconds
        if self._available_ratio is not None:
            limit = self._available_ratio * self._total_seconds
        seconds = max(0.0, min(limit, seconds))
        self._position_ratio = seconds / self._total_seconds
        self.update()
        self.seek_requested.emit(seconds)

    def accessible_value_text(self) -> str:
        """What a screen reader says for the position: "1:23 of 4:56"."""
        if self._total_seconds <= 0:
            return "No song loaded"
        return (
            f"{format_loop_time(self.position_seconds())} of "
            f"{format_loop_time(self._total_seconds)}"
        )

    def accessible_description_text(self) -> str:
        """Names the loop points, which are otherwise only drawn."""
        if self._total_seconds <= 0:
            return ""
        parts = [
            f"loop point {letter} at "
            f"{format_loop_time(ratio * self._total_seconds)}"
            for letter, ratio in self._loop_points()
        ]
        if self._available_ratio is not None:
            parts.append(
                "separated up to "
                f"{format_loop_time(self._available_ratio * self._total_seconds)}"
            )
        if not parts:
            return ""
        text = ", ".join(parts)
        return text[0].upper() + text[1:] + "."

    def draws_focus_ring(self) -> bool:
        """True when the keyboard focus ring is drawn."""
        return self.hasFocus()

    def _announce_position(self) -> None:
        """Tell assistive tools the value changed, once per whole second."""
        if not QAccessible.isActive():
            return
        second = int(self.position_seconds())
        if second == self._announced_second:
            return
        self._announced_second = second
        event = QAccessibleValueChangeEvent(self, float(second))
        QAccessible.updateAccessibility(event)

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().focusOutEvent(event)
        self.update()

    def set_loop_markers(
        self, a_ratio: float | None, b_ratio: float | None
    ) -> None:
        """Set loop marker positions as ratios (0.0 to 1.0), or None to clear."""
        self._loop_a_ratio = a_ratio
        self._loop_b_ratio = b_ratio
        self.update()

    def _loop_points(self) -> list[tuple[str, float]]:
        """(letter, ratio) of each loop point that is set, left to right."""
        a, b = self._loop_a_ratio, self._loop_b_ratio
        if a is not None and b is not None:
            a, b = sorted((a, b))
        points = [("A", a), ("B", b)]
        return [(letter, ratio) for letter, ratio in points if ratio is not None]

    def loop_tag_texts(self) -> tuple[str, ...] | None:
        """The "A 0:12" / "B 0:21" tags drawn on the loop markers.

        One tag when only one point is set: with the card label gone, a
        lone A would otherwise show nowhere (#201 review).
        """
        points = self._loop_points()
        if not points or self._total_seconds <= 0:
            return None
        return tuple(
            f"{letter} {format_loop_time(ratio * self._total_seconds)}"
            for letter, ratio in points
        )

    def set_total_seconds(self, total: float) -> None:
        """Set the total duration for click-to-seek and the loop tags."""
        self._total_seconds = total
        self.update()

    def set_available_ratio(self, ratio: float | None) -> None:
        """Mark how much of the song is separated (0.0 to 1.0).

        None (or 1.0) means the whole song is there and nothing is drawn.
        Below 1.0 the rest of the timeline is veiled and labelled.
        """
        if ratio is not None:
            ratio = max(0.0, min(1.0, ratio))
            if ratio >= 1.0:
                ratio = None
        if ratio is None:
            self._waiting_for_separation = False
        if ratio == self._available_ratio:
            return
        self._available_ratio = ratio
        self.update()

    def available_ratio(self) -> float | None:
        """The separated share of the song, or None when all of it is."""
        return self._available_ratio

    def set_waiting_for_separation(self, waiting: bool) -> None:
        """Say that playback has caught up and waits for the next part."""
        waiting = bool(waiting) and self._available_ratio is not None
        if waiting == self._waiting_for_separation:
            return
        self._waiting_for_separation = waiting
        self.update()

    def pending_label_text(self) -> str | None:
        """The text drawn over the not-yet-separated part, if any."""
        if self._available_ratio is None:
            return None
        if self._waiting_for_separation:
            return "Waiting for separation..."
        return "Separating..."

    def _invalidate_lane_paths(self) -> None:
        for lane in self._lanes:
            lane.cached_size = (0, 0)
            lane.cached_path = None

    def _lane_rect(self, index: int, w: int, h: int) -> tuple[int, int, int, int]:
        """Return (x, y, width, height) for lane *index* waveform area."""
        count = max(len(self._lanes), 1)
        # Spread the integer remainder over the first lanes so the stack fills
        # its full height instead of leaving a dead strip at the bottom.
        base_h, extra = divmod(h, count)
        y = index * base_h + min(index, extra)
        lane_h = base_h + (1 if index < extra else 0)
        return _LABEL_WIDTH, y, w - _LABEL_WIDTH, lane_h

    # -- Time/pixel mapping --
    #
    # Lane waveforms are drawn inset by the label gutter, so the playhead,
    # loop markers, and seek handling must map ratios onto that same inset
    # span rather than onto the full widget width.

    def _plot_span(self, w: int) -> tuple[float, float]:
        """Return (x0, span) of the shared waveform plotting area."""
        return float(_LABEL_WIDTH), max(1.0, float(w - _LABEL_WIDTH))

    def _x_for_ratio(self, ratio: float, w: int) -> float:
        """Return the x pixel where *ratio* falls within the plotting area."""
        x0, span = self._plot_span(w)
        return x0 + ratio * span

    def _ratio_for_x(self, x: float) -> float:
        """Return the clamped 0..1 ratio for an x pixel in widget coords."""
        x0, span = self._plot_span(self.width())
        return max(0.0, min(1.0, (x - x0) / span))

    # -- Paint --

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w = self.width()
            h = self.height()

            painter.fillRect(0, 0, w, h, self._bg_color)

            if self._loading:
                self._draw_shimmer(painter, w, h)
                return

            if self._lanes:
                self._draw_lanes(painter, w, h)
            if self._available_ratio is not None:
                self._draw_pending_region(painter, w, h)
            # Under the loop markers, so their tags stay on top of it.
            if self.draws_focus_ring():
                self._draw_focus_ring(painter, w, h)

            if self._loop_a_ratio is not None and self._loop_b_ratio is not None:
                self._draw_loop_region(painter, w, h)
            elif self._loop_points():
                self._draw_single_marker(painter, w, h)

            self._draw_cursor(painter, w, h)
        finally:
            painter.end()

    def _draw_focus_ring(self, painter: QPainter, w: int, h: int) -> None:
        """Accent outline while the waveform has keyboard focus."""
        pen = QPen(self._accent_color, _FOCUS_RING_WIDTH)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset = _FOCUS_RING_WIDTH / 2
        painter.drawRoundedRect(
            QRectF(inset, inset, w - _FOCUS_RING_WIDTH, h - _FOCUS_RING_WIDTH),
            4.0, 4.0,
        )

    def _draw_lanes(self, painter: QPainter, w: int, h: int) -> None:
        font = QFont()
        font.setPixelSize(10)
        painter.setFont(font)

        for i, lane in enumerate(self._lanes):
            _, y, lane_w, rect_h = self._lane_rect(i, w, h)

            if i > 0:
                divider = QColor(
                    self._label_color.red(),
                    self._label_color.green(),
                    self._label_color.blue(),
                    30,
                )
                painter.setPen(QPen(divider, 1.0))
                painter.drawLine(_LABEL_WIDTH, y, w, y)

            opacity = self.lane_opacity(lane.name)
            painter.save()
            painter.setOpacity(opacity)
            self._draw_lane_label(painter, lane.name, y, rect_h)
            self._draw_lane_waveform(painter, lane, lane_w, rect_h, y)
            painter.restore()

    def _draw_shimmer(self, painter: QPainter, w: int, h: int) -> None:
        """Draw a subtle animated shimmer bar sweeping left to right."""
        t = self._shimmer_phase
        pos = 0.5 + 0.5 * math.sin(t * 2 * math.pi - math.pi / 2)

        bar_w = w * 0.25
        bar_x = pos * (w + bar_w) - bar_w

        accent = self._accent_color
        grad = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
        grad.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), 0))
        grad.setColorAt(0.4, QColor(accent.red(), accent.green(), accent.blue(), 50))
        grad.setColorAt(0.5, QColor(accent.red(), accent.green(), accent.blue(), 70))
        grad.setColorAt(0.6, QColor(accent.red(), accent.green(), accent.blue(), 50))
        grad.setColorAt(1.0, QColor(accent.red(), accent.green(), accent.blue(), 0))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(grad)
        painter.drawRect(QRectF(bar_x, 0, bar_w, h))

        center = h / 2.0
        line_color = QColor(accent.red(), accent.green(), accent.blue(), 40)
        painter.setPen(QPen(line_color, 1.0))
        painter.drawLine(QPointF(0, center), QPointF(w, center))

    def _draw_lane_label(
        self, painter: QPainter, name: str, y: int, lane_h: int
    ) -> None:
        painter.setPen(self._label_color)
        label = lane_label(name)
        text_rect = QRectF(
            _LABEL_PADDING,
            float(y),
            float(_LABEL_WIDTH - _LABEL_PADDING * 2),
            float(lane_h),
        )
        painter.drawText(
            text_rect,
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            label,
        )

    def _draw_lane_waveform(
        self,
        painter: QPainter,
        lane: _StemLane,
        lane_w: int,
        lane_h: int,
        y_offset: int,
    ) -> None:
        if lane_w <= 0 or lane.max_peak <= 0:
            return

        size_key = (lane_w, lane_h)
        if lane.cached_size != size_key:
            lane.cached_path = self._build_lane_path(lane, lane_w, lane_h)
            lane.cached_size = size_key

        if lane.cached_path is None:
            return

        color = QColor(lane.color)
        center = lane_h / 2.0
        gradient = QLinearGradient(0, y_offset + center, 0, y_offset)
        gradient.setColorAt(
            0.0, QColor(color.red(), color.green(), color.blue(), 220)
        )
        gradient.setColorAt(
            1.0, QColor(color.red(), color.green(), color.blue(), 80)
        )

        painter.save()
        painter.translate(_LABEL_WIDTH, y_offset)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(gradient)
        painter.drawPath(lane.cached_path)
        painter.restore()

    def _build_lane_path(
        self, lane: _StemLane, lane_w: int, lane_h: int
    ) -> QPainterPath:
        num_peaks = len(lane.peaks)
        center_y = lane_h / 2.0
        max_amplitude = center_y - 2

        num_bars = max(1, lane_w // _BAR_STEP)
        path = QPainterPath()

        for i in range(num_bars):
            x = i * _BAR_STEP
            peak_idx = min(int(i * num_peaks / num_bars), num_peaks - 1)
            amplitude = lane.peaks[peak_idx] / lane.max_peak
            bar_h = amplitude * max_amplitude

            if bar_h < 0.5:
                continue

            top = center_y - bar_h
            full_h = bar_h * 2
            path.addRoundedRect(
                float(x),
                top,
                float(_BAR_WIDTH),
                full_h,
                _BAR_RADIUS,
                _BAR_RADIUS,
            )

        return path

    def _draw_pending_region(self, painter: QPainter, w: int, h: int) -> None:
        """Veil the part of the song that is not separated yet.

        A dashed accent line marks how far separation has got, and the
        veil says so in words: "Separating...", or "Waiting for
        separation..." when playback has caught up with it.
        """
        assert self._available_ratio is not None
        x0, span = self._plot_span(w)
        x = self._x_for_ratio(self._available_ratio, w)
        right = x0 + span
        if right - x < 1.0:
            return
        region = QRectF(x, 0.0, right - x, float(h))
        painter.fillRect(region, self._pending_veil_color)
        # Hatched, so the empty part reads as "not here yet" and not as a
        # silent stretch of the song.
        painter.fillRect(
            region,
            QBrush(self._pending_hatch_color, Qt.BrushStyle.BDiagPattern),
        )
        edge = QPen(self._accent_color, 1.5)
        edge.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(edge)
        painter.drawLine(QPointF(x, 0.0), QPointF(x, float(h)))

        text = self.pending_label_text()
        if not text:
            return
        font = QFont()
        font.setPixelSize(12)
        font.setBold(self._waiting_for_separation)
        metrics = QFontMetrics(font)
        pad = 8
        if metrics.horizontalAdvance(text) + 2 * pad > right - x:
            return  # Too little room left: the line alone says it.
        painter.setFont(font)
        painter.setPen(
            self._accent_color if self._waiting_for_separation
            else self._label_color
        )
        painter.drawText(
            QRectF(x + pad, 0.0, right - x - 2 * pad, float(h)),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            text,
        )

    def _draw_loop_region(self, painter: QPainter, w: int, h: int) -> None:
        assert self._loop_a_ratio is not None
        assert self._loop_b_ratio is not None
        x_a = self._x_for_ratio(self._loop_a_ratio, w)
        x_b = self._x_for_ratio(self._loop_b_ratio, w)
        if x_b < x_a:
            x_a, x_b = x_b, x_a

        painter.fillRect(
            QRectF(x_a, 0.0, x_b - x_a, float(h)), self._loop_region_color
        )

        pen = QPen(self._loop_marker_color, 2.0)
        painter.setPen(pen)
        painter.drawLine(QPointF(x_a, 0.0), QPointF(x_a, float(h)))
        painter.drawLine(QPointF(x_b, 0.0), QPointF(x_b, float(h)))
        self._draw_loop_tags(painter, [x_a, x_b], w)

    def _draw_single_marker(self, painter: QPainter, w: int, h: int) -> None:
        """A lone A (or B): its line and tag, before the loop is complete."""
        (_, ratio), = self._loop_points()
        x = self._x_for_ratio(ratio, w)
        painter.setPen(QPen(self._loop_marker_color, 2.0))
        painter.drawLine(QPointF(x, 0.0), QPointF(x, float(h)))
        self._draw_loop_tags(painter, [x], w)

    def loop_tag_rects(self, xs: list[float], w: int) -> list[QRectF]:
        """Where the loop tags go, one per marker x, inside the loop when
        it fits.

        The times used to be a label in the Loop card, and setting a loop
        widened that card enough to wrap the practice cards at 1366 px.
        Tags stay over the lanes (never over the lane names or past the
        right edge), and stack when a narrow loop at an edge crowds them.
        """
        texts = self.loop_tag_texts() or ()
        metrics = QFontMetrics(_loop_tag_font())
        pad, gap, height = 3, 2, metrics.height() + 2
        widths = [metrics.horizontalAdvance(t) + 2 * pad for t in texts]
        if len(xs) == 2 and len(widths) == 2:
            x_a, x_b = xs
            inside = x_b - x_a >= widths[0] + widths[1] + 3 * gap
            lefts = [x_a + gap if inside else x_a - gap - widths[0],
                     x_b - gap - widths[1] if inside else x_b + gap]
        else:
            lefts = [x + gap for x in xs]
        rects = []
        for left, width in zip(lefts, widths):
            left = max(float(_LABEL_WIDTH), min(left, w - width - 1.0))
            rects.append(QRectF(left, 1.0, width, height))
        if len(rects) == 2 and rects[0].intersects(rects[1]):
            rects[1].moveTop(rects[0].bottom() + gap)
        return rects

    def _draw_loop_tags(
        self, painter: QPainter, xs: list[float], w: int,
    ) -> None:
        """Label the markers with their times (see ``loop_tag_rects``)."""
        texts = self.loop_tag_texts()
        if texts is None:
            return
        painter.setFont(_loop_tag_font())
        rects = self.loop_tag_rects(xs, w)
        for rect, text in zip(rects, texts):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._loop_marker_color)
            painter.drawRoundedRect(rect, 3.0, 3.0)
            painter.setPen(self._loop_tag_text_color)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_cursor(self, painter: QPainter, w: int, h: int) -> None:
        if w <= 0:
            return
        x0, span = self._plot_span(w)
        x = self._x_for_ratio(self._position_ratio, w)
        x = max(x0, min(x, x0 + span - 1.0))

        glow_pen = QPen(self._cursor_glow_color, _CURSOR_GLOW_WIDTH)
        glow_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(glow_pen)
        painter.drawLine(QPointF(x, 0), QPointF(x, h))

        cursor_pen = QPen(self._cursor_color, 2.0)
        cursor_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(cursor_pen)
        painter.drawLine(QPointF(x, 0), QPointF(x, h))

    # -- Mouse interaction --

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if event.position().x() < _LABEL_WIDTH:
            # The label gutter is a track header, not part of the timeline.
            # Without this, clicking a stem label would jump to the start.
            return
        self._seeking = True
        self._seek_to_x(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._seeking:
            self._seek_to_x(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._seeking:
            self._seeking = False
            self._seek_to_x(event.position().x())

    def _seek_to_x(self, x: float) -> None:
        if self._total_seconds <= 0 or self.width() <= 0:
            return
        self.seek_to_seconds(self._ratio_for_x(x) * self._total_seconds)
