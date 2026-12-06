"""Experimental song-section ruler above the stacked stem waveform (#133).

One row of blocks, one per detected section, on the stem lanes' own time
axis, labelled with letters that repeat for sections that sound alike.
Click a section to jump to its start; double-click it to loop it. Its
bounds are bar lines, so the loop keeps the song's time.

Sections can be edited (#309): drag the line between two sections to move
it (it lands on a bar line), or right-click a section to rename, split, or
merge it, or to go back to the detected sections. The ruler only asks; the
player controls make the change and store it.

The blocks and letters are cached in a pixmap; each frame adds only the
current section's highlight, the looped section's outline, and the
playhead, and frames come from the existing 20 Hz position updates.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetrics,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication, QMenu, QSizePolicy, QWidget

from src.song_sections import (
    move_boundary,
    section_index_at,
    section_name,
    split_section,
)
from src.ui.styles import DARK_COLORS
from src.ui.waveform_stack_widget import (
    _LABEL_PADDING,
    _LABEL_WIDTH,
    format_loop_time,
)

SECTION_RULER_HEIGHT = 24
_PAD = 2
_LABEL_SLACK = 4
_PLACEHOLDER_INSET = 6
# Loop points come back from the player in whole frames: a loop within
# this of a section's bounds is that section.
_LOOP_TOLERANCE_S = 0.01
# How near the line between two sections, in pixels, a press grabs it.
_EDGE_GRAB_PX = 4.0

PLACEHOLDER_DETECTING = "Finding sections..."
PLACEHOLDER_NONE = "No clear sections found"
PLACEHOLDER_FAILED = "Section detection failed"
# While the song plays as it separates (#13); see chord_lane.
PLACEHOLDER_SEPARATING = "Sections appear when separation finishes"
_GUTTER_TITLE = "Sections"
_GUTTER_TAG = "beta"
_HELP = (
    "Song sections (experimental): guessed from the harmony, sound, and "
    "loudness of each bar. Sections with the same letter sound alike."
)
_EDGE_TIP = "Drag to move this section line (it lands on a bar line)."


def _font(px: int, bold: bool = False) -> QFont:
    font = QFont()
    font.setPixelSize(px)
    font.setBold(bold)
    return font


class SectionRulerWidget(QWidget):
    """The detected song sections in time, above the stem lanes."""

    seek_requested = Signal(float)  # Emits seconds
    loop_requested = Signal(float, float)  # Emits (start_s, end_s)
    rename_requested = Signal(int)  # Emits the section index
    boundary_moved = Signal(int, float)  # Emits (section index, new start_s)
    split_requested = Signal(float)  # Emits seconds
    merge_requested = Signal(int)  # Emits the first of two sections
    reset_requested = Signal()  # Back to the detected sections

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sections: list[tuple[float, float, str]] = []
        self._total = 0.0
        self._position = 0.0
        self._loop: tuple[float, float] | None = None
        self._detecting = False
        self._failed = False
        self._awaiting_separation = False
        self._edited = False
        self._bar_lines: list[float] = []
        # While a section line is dragged: its section index, where it
        # would land, and the sections as they would be if let go there.
        self._drag_index: int | None = None
        self._drag_seconds: float | None = None
        self._preview: list[tuple[float, float, str]] | None = None
        self._frame_key: tuple | None = None
        self._blocks_cache: QPixmap | None = None
        self._blocks_cache_key: tuple | None = None
        self._label_metrics = QFontMetrics(_font(10, bold=True))
        # A click on the playing section, held until it cannot be the first
        # half of a double-click (see mousePressEvent).
        self._pending_seek: float | None = None
        self._pending_seek_timer = QTimer(self)
        self._pending_seek_timer.setSingleShot(True)
        self._pending_seek_timer.timeout.connect(self._send_pending_seek)
        self._apply_colors(DARK_COLORS)

        self.setFixedHeight(SECTION_RULER_HEIGHT)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.setMouseTracking(True)
        self.setAccessibleName("Song sections (experimental)")
        self.setToolTip(_HELP)

    # -- State --

    def _apply_colors(self, colors: dict[str, str]) -> None:
        self._bg = QColor(colors["base"])
        self._shades = (QColor(colors["surface0"]), QColor(colors["surface1"]))
        self._text = QColor(colors["text"])
        self._subtext = QColor(colors["subtext"])
        self._accent = QColor(colors["accent"])
        self._on_accent = QColor(colors["on_accent"])
        self._loop_color = QColor(colors["red"])
        self._colors_key = tuple(sorted(colors.items()))

    def set_theme_colors(self, colors: dict[str, str]) -> None:
        """Repaint in a new theme's colours."""
        self._apply_colors(colors)
        self._invalidate()

    def set_sections(self, sections) -> None:
        """Show the song's sections as ``(start_s, end_s, label)``.

        None (not analysed yet) shows no sections either; the detecting
        state says when analysis is running.
        """
        self._sections = sorted(
            (float(s), float(e), str(label)) for s, e, label in sections or ()
        )
        # A line being dragged belonged to the old sections.
        self._end_drag()
        self._failed = False
        self._update_accessible_description()
        self._invalidate()

    def sections(self) -> list[tuple[float, float, str]]:
        return list(self._sections)

    def set_edited(self, edited: bool) -> None:
        """Whether the sections shown are the user's edits (#309)."""
        self._edited = bool(edited)

    def is_edited(self) -> bool:
        return self._edited

    def set_bar_lines(self, bar_lines) -> None:
        """The song's bar lines (downbeats), where edited lines land."""
        self._bar_lines = sorted(float(t) for t in bar_lines or ())

    def bar_lines(self) -> list[float]:
        return list(self._bar_lines)

    def set_total_seconds(self, total: float) -> None:
        self._total = max(0.0, float(total))
        self._invalidate()

    def set_loop(self, a: float | None, b: float | None) -> None:
        """The A-B loop, to mark a section that is being looped."""
        loop = (float(a), float(b)) if a is not None and b is not None else None
        if loop != self._loop:
            self._loop = loop
            self._frame_key = None
            self.update()

    def set_detecting(self, detecting: bool) -> None:
        """Detection running: a quiet placeholder until sections arrive."""
        if detecting:
            self._failed = False
        if detecting != self._detecting:
            self._detecting = detecting
            self.update()

    def set_awaiting_separation(self, awaiting: bool) -> None:
        """The song is still separating, so detection has not run yet."""
        if awaiting != self._awaiting_separation:
            self._awaiting_separation = awaiting
            self.update()

    def set_detection_failed(self) -> None:
        """Detection of the whole song failed: no sections, and say why."""
        self._end_drag()
        self._sections = []
        self._detecting = False
        self._failed = True
        self._update_accessible_description()
        self._invalidate()

    def clear(self) -> None:
        """Forget the song."""
        self._pending_seek_timer.stop()
        self._pending_seek = None
        self._sections = []
        self._total = 0.0
        self._position = 0.0
        self._loop = None
        self._detecting = False
        self._failed = False
        self._awaiting_separation = False
        self._edited = False
        self._bar_lines = []
        self._end_drag()
        self._update_accessible_description()
        self._invalidate()

    def set_position(self, seconds: float) -> None:
        """Move the playhead; repaints only when something visible moved."""
        self._position = max(0.0, float(seconds))
        key = self._compute_frame_key()
        if key == self._frame_key:
            return
        index_changed = (
            self._frame_key is None or key[0] != self._frame_key[0]
        )
        self._frame_key = key
        if index_changed:
            self._update_accessible_description()
        self.update()

    def _compute_frame_key(self) -> tuple:
        """What a frame shows: the current section and the playhead pixel."""
        return (self.current_index(), round(self.x_for(self._position)))

    def _invalidate(self) -> None:
        self._blocks_cache = None
        self._blocks_cache_key = None
        self._frame_key = None
        self.update()

    def _update_accessible_description(self) -> None:
        index = self.current_index()
        text = "" if index is None else section_name(self._sections[index][2])
        if self.accessibleDescription() != text:
            self.setAccessibleDescription(text)

    # -- Queries --

    def current_index(self) -> int | None:
        """Index of the section under the playhead, or None outside them."""
        return section_index_at(self._sections, self._position)

    def looped_index(self) -> int | None:
        """Index of the section the A-B loop covers exactly, if any."""
        if self._loop is None:
            return None
        a, b = self._loop
        for i, (start, end, _) in enumerate(self._sections):
            if (
                abs(start - a) <= _LOOP_TOLERANCE_S
                and abs(end - b) <= _LOOP_TOLERANCE_S
            ):
                return i
        return None

    def placeholder_text(self) -> str:
        """The quiet note shown instead of sections, or "" when none."""
        if self._total <= 0:
            return ""
        if self._awaiting_separation:
            return PLACEHOLDER_SEPARATING
        if self._sections:
            return ""
        if self._detecting:
            return PLACEHOLDER_DETECTING
        return PLACEHOLDER_FAILED if self._failed else PLACEHOLDER_NONE

    def gutter_texts(self) -> tuple[str, str]:
        """The gutter's title and its experimental tag."""
        return _GUTTER_TITLE, _GUTTER_TAG

    def _span(self) -> float:
        return max(1.0, float(self.width() - _LABEL_WIDTH))

    def x_for(self, seconds: float) -> float:
        """x of *seconds* on the stem lanes' axis (whole song)."""
        if self._total <= 0:
            return float(_LABEL_WIDTH)
        return _LABEL_WIDTH + seconds / self._total * self._span()

    def _shown_sections(self) -> list[tuple[float, float, str]]:
        """The sections drawn: a dragged line's preview, else the real ones."""
        return self._preview if self._preview is not None else self._sections

    def blocks(self) -> list[tuple[float, float, str]]:
        """(left, right, label) of each section."""
        return [
            (self.x_for(s), self.x_for(e), label)
            for s, e, label in self._shown_sections()
        ]

    def _block_rect(self, left: float, right: float) -> QRectF:
        rect = QRectF(
            left, float(_PAD), right - left,
            float(SECTION_RULER_HEIGHT - 2 * _PAD),
        )
        # One pixel short so neighbouring sections read as separate.
        return rect.adjusted(0, 0, -1, 0) if rect.width() > 2 else rect

    def seconds_at(self, x: float) -> float:
        """The song time at *x* on the stem lanes' axis."""
        return max(0.0, (x - _LABEL_WIDTH) / self._span() * self._total)

    def _index_at(self, x: float) -> int | None:
        if (
            x < _LABEL_WIDTH or self._total <= 0 or not self._sections
            or self.placeholder_text()
        ):
            return None
        return section_index_at(self._sections, self.seconds_at(x))

    def boundary_at(self, x: float) -> int | None:
        """The section whose start line is under *x*, if it can be dragged.

        Only a line between two touching sections moves; the first
        section's start and the last one's end stay where detection put
        them.
        """
        if x < _LABEL_WIDTH or self._total <= 0 or self.placeholder_text():
            return None
        best, best_distance = None, _EDGE_GRAB_PX
        for i in range(1, len(self._sections)):
            start = self._sections[i][0]
            if abs(self._sections[i - 1][1] - start) > _LOOP_TOLERANCE_S:
                continue
            distance = abs(self.x_for(start) - x)
            if distance <= best_distance:
                best, best_distance = i, distance
        return best

    def _shade(self, label: str) -> QColor:
        """Alternate two shades by letter, so A and B read apart."""
        return self._shades[(ord(label[:1] or "A") - ord("A")) % 2]

    # -- Size --

    def sizeHint(self) -> QSize:
        return QSize(600, SECTION_RULER_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(200, SECTION_RULER_HEIGHT)

    # -- Paint --

    def resizeEvent(self, event) -> None:
        self._frame_key = None
        super().resizeEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.fillRect(self.rect(), self._bg)
            if self._total <= 0:
                return
            self._draw_gutter(painter)
            placeholder = self.placeholder_text()
            if placeholder:
                self._draw_placeholder(painter, placeholder)
                return
            if not self._sections:
                return
            painter.drawPixmap(
                int(_LABEL_WIDTH), 0, self._blocks_pixmap(),
            )
            self._draw_current(painter)
            self._draw_loop_mark(painter)
            self._draw_playhead(painter)
        finally:
            painter.end()

    def _draw_gutter(self, painter: QPainter) -> None:
        width = float(_LABEL_WIDTH - 2 * _LABEL_PADDING)
        half = SECTION_RULER_HEIGHT / 2
        painter.setFont(_font(10))
        painter.setPen(self._text)
        painter.drawText(
            QRectF(_LABEL_PADDING, 0.0, width, half + 1),
            int(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft),
            _GUTTER_TITLE,
        )
        painter.setFont(_font(9))
        painter.setPen(self._subtext)
        painter.drawText(
            QRectF(_LABEL_PADDING, half - 1, width, half),
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft),
            _GUTTER_TAG,
        )

    def _draw_placeholder(self, painter: QPainter, text: str) -> None:
        painter.setFont(_font(10))
        painter.setPen(self._subtext)
        painter.drawText(
            QRectF(
                float(_LABEL_WIDTH + _PLACEHOLDER_INSET), 0.0,
                self._span(), float(self.height()),
            ),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            text,
        )

    def _draw_block(
        self, painter: QPainter, left: float, right: float, label: str,
        fill: QColor, ink: QColor,
    ) -> None:
        rect = self._block_rect(left, right)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 3.0, 3.0)
        painter.setFont(_font(10, bold=True))
        # Measured with the painter's own metrics: on some targets (the
        # offscreen render) they differ from a standalone QFontMetrics.
        text = self.fitted_label(label, rect.width(), painter.fontMetrics())
        if text:
            painter.setPen(ink)
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)

    def fitted_label(
        self, label: str, width: float, metrics: QFontMetrics | None = None,
    ) -> str:
        """*label* as it fits in a block *width* wide: whole, cut short with
        an ellipsis (a renamed section), or "" when not even that fits."""
        room = int(width - _LABEL_SLACK)
        if room <= 0:
            return ""
        text = (metrics or self._label_metrics).elidedText(
            label, Qt.TextElideMode.ElideRight, room,
        )
        # An ellipsis alone says nothing.
        return text if text == label or len(text) > 1 else ""

    def _blocks_pixmap(self) -> QPixmap:
        """Every section's block and letter, rebuilt only on change."""
        dpr = self.devicePixelRatioF()
        key = (
            self.width(), dpr, self._total, tuple(self._shown_sections()),
            self._colors_key,
        )
        if self._blocks_cache is not None and key == self._blocks_cache_key:
            return self._blocks_cache
        pixmap = QPixmap(
            max(1, round(self._span() * dpr)),
            max(1, round(SECTION_RULER_HEIGHT * dpr)),
        )
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        p = QPainter(pixmap)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.translate(-float(_LABEL_WIDTH), 0.0)
            for left, right, label in self.blocks():
                self._draw_block(
                    p, left, right, label, self._shade(label), self._text,
                )
        finally:
            p.end()
        self._blocks_cache = pixmap
        self._blocks_cache_key = key
        return pixmap

    def _draw_current(self, painter: QPainter) -> None:
        index = self.current_index()
        if index is None:
            return
        left, right, label = self.blocks()[index]
        self._draw_block(
            painter, left, right, label, self._accent, self._on_accent,
        )

    def _draw_loop_mark(self, painter: QPainter) -> None:
        index = self.looped_index()
        if index is None:
            return
        left, right, _ = self.blocks()[index]
        rect = self._block_rect(left, right).adjusted(1.0, 1.0, -1.0, -1.0)
        painter.setPen(QPen(self._loop_color, 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 3.0, 3.0)

    def _draw_playhead(self, painter: QPainter) -> None:
        x = min(self.x_for(self._position), float(self.width()) - 1.0)
        over_block = self.current_index() is not None
        pen = QPen(self._on_accent if over_block else self._text, 2.0)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLine(x, float(_PAD), x, float(SECTION_RULER_HEIGHT - _PAD))

    # -- Mouse --

    def _section_tooltip(self, index: int) -> str:
        start, end, label = self._sections[index]
        return (
            f"{section_name(label)}, {format_loop_time(start)}"
            f"–{format_loop_time(end)}\n"
            "Click to jump to it, double-click to loop it (Shift+L loops "
            "the section playing).\n"
            "Right-click to rename, split, or merge it; drag the line "
            "between two sections to move it.\n"
            "Experimental: sections with the same letter sound alike."
        )

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        x = event.position().x()
        if self._drag_index is not None:
            self._drag_to(x)
            super().mouseMoveEvent(event)
            return
        edge = self.boundary_at(x)
        index = self._index_at(x)
        if edge is not None:
            shape = Qt.CursorShape.SplitHCursor
            tip = _EDGE_TIP
        elif index is not None:
            shape = Qt.CursorShape.PointingHandCursor
            tip = self._section_tooltip(index)
        else:
            shape = Qt.CursorShape.ArrowCursor
            tip = _HELP
        if self.cursor().shape() != shape:
            self.setCursor(shape)
        if self.toolTip() != tip:
            self.setToolTip(tip)
        super().mouseMoveEvent(event)

    # -- Dragging a section line --

    def _drag_to(self, x: float) -> None:
        """Preview the dragged line at the bar line nearest *x*."""
        index = self._drag_index
        moved = move_boundary(
            self._sections, index, self.seconds_at(x), self._bar_lines,
        )
        if moved is None:
            return
        seconds = moved[index][0]
        if seconds != self._drag_seconds:
            self._drag_seconds = seconds
            self._preview = moved
            self.setToolTip(format_loop_time(seconds))
            self._invalidate()

    def _end_drag(self) -> None:
        self._drag_index = None
        self._drag_seconds = None
        self._preview = None

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._drag_index is not None
        ):
            index, seconds = self._drag_index, self._drag_seconds
            self._end_drag()
            self._invalidate()
            if seconds is not None and seconds != self._sections[index][0]:
                self.boundary_moved.emit(index, seconds)
            return
        super().mouseReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Jump to the clicked section's start.

        A click on the section already playing waits out the double-click
        interval first: if it is the start of a double-click (loop this
        section), playback must carry on where it is rather than restart.
        """
        if event.button() != Qt.MouseButton.LeftButton:
            return
        edge = self.boundary_at(event.position().x())
        if edge is not None:
            self._pending_seek_timer.stop()
            self._pending_seek = None
            self._drag_index = edge
            self._drag_seconds = self._sections[edge][0]
            return
        index = self._index_at(event.position().x())
        if index is None:
            return
        start = self._sections[index][0]
        if index == self.current_index():
            self._pending_seek = start
            self._pending_seek_timer.start(
                QApplication.doubleClickInterval()
            )
        else:
            self.seek_requested.emit(start)

    def _send_pending_seek(self) -> None:
        start, self._pending_seek = self._pending_seek, None
        if start is not None:
            self.seek_requested.emit(start)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self._pending_seek_timer.stop()
        self._pending_seek = None
        if self.boundary_at(event.position().x()) is not None:
            return
        index = self._index_at(event.position().x())
        if index is not None:
            start, end, _ = self._sections[index]
            self.loop_requested.emit(start, end)

    # -- Editing menu --

    def section_menu(self, x: float) -> QMenu | None:
        """The right-click menu for the section at *x*, or None.

        Rename, split here, merge with a neighbour, and go back to the
        detected sections. Each item only emits a request.
        """
        if not self._sections or self._total <= 0 or self.placeholder_text():
            return None
        menu = QMenu(self)
        index = self._index_at(x)
        if index is not None:
            seconds = self.seconds_at(x)
            name = section_name(self._sections[index][2]).replace("&", "&&")
            menu.addAction(f"Rename {name}...").triggered.connect(
                lambda _checked=False, i=index: self.rename_requested.emit(i)
            )
            split = menu.addAction("Split Here")
            split.setEnabled(
                split_section(self._sections, seconds, self._bar_lines)
                is not None
            )
            split.triggered.connect(
                lambda _checked=False, t=seconds: self.split_requested.emit(t)
            )
            merge_prev = menu.addAction("Merge with Previous Section")
            merge_prev.setEnabled(index > 0)
            merge_prev.triggered.connect(
                lambda _checked=False, i=index: self.merge_requested.emit(i - 1)
            )
            merge_next = menu.addAction("Merge with Next Section")
            merge_next.setEnabled(index < len(self._sections) - 1)
            merge_next.triggered.connect(
                lambda _checked=False, i=index: self.merge_requested.emit(i)
            )
            menu.addSeparator()
        reset = menu.addAction("Reset to Detected Sections")
        reset.setEnabled(self._edited)
        reset.triggered.connect(self.reset_requested.emit)
        return menu

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        if self._drag_index is not None:
            return
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            x = float(event.pos().x())
        else:
            x = self.x_for(self._position)
        menu = self.section_menu(x)
        if menu is None:
            return
        try:
            menu.exec(event.globalPos())
        finally:
            menu.deleteLater()
