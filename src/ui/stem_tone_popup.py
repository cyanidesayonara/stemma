"""A stem's pan and three-band EQ, in a small popup from its mixer row (#310).

The row's Pan/EQ button opens it. Pan runs from full left to full right in
steps of 5 %, each band from -12 to +12 dB in steps of 1 dB; double-click a
slider to centre it, or Reset to centre them all. Every move is applied at
once, so the stem can be shaped while it plays.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from src.stem_tone import EQ_MAX_DB, EQ_MIN_DB, StemEq

_PAN_STEPS = 100  # The pan slider runs -100..100 (percent).
_BAND_NAMES = ("Low", "Mid", "High")


def pan_text(pan: float) -> str:
    """Short pan readout: "C", "L 30", or "R 100"."""
    percent = round(pan * _PAN_STEPS)
    if percent == 0:
        return "C"
    return f"{'L' if percent < 0 else 'R'} {abs(percent)}"


def db_text(db: float) -> str:
    """Band readout: "0 dB", "+3 dB", "-6 dB"."""
    value = round(db)
    return "0 dB" if value == 0 else f"{value:+d} dB"


def tone_summary(pan: float, eq: StemEq) -> str:
    """One line for a tooltip: "Pan L 30, Low +3 dB", or "" when neutral."""
    parts = []
    if round(pan * _PAN_STEPS):
        parts.append(f"Pan {pan_text(pan)}")
    for name, db in zip(_BAND_NAMES, eq.as_list()):
        if round(db):
            parts.append(f"{name} {db_text(db)}")
    return ", ".join(parts)


class StemTonePopup(QFrame):
    """Pan and EQ sliders for one stem."""

    pan_changed = Signal(float)
    eq_changed = Signal(object)  # StemEq

    def __init__(self, display_name: str, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("stem-tone-popup")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAccessibleName(f"{display_name} pan and EQ")
        layout = QGridLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setHorizontalSpacing(8)

        title = QLabel(f"{display_name}: pan and EQ")
        title.setStyleSheet("font-weight: bold;")
        layout.addWidget(title, 0, 0, 1, 3)

        self._pan = self._slider(-_PAN_STEPS, _PAN_STEPS, 5)
        self._pan.setAccessibleName(f"{display_name} pan")
        self._pan.setToolTip("Pan, left to right (double-click to centre)")
        self._pan_label = QLabel(pan_text(0.0))
        self._pan.valueChanged.connect(self._on_pan)
        self._add_row(layout, 1, "Pan", self._pan, self._pan_label)

        self._bands: list[QSlider] = []
        self._band_labels: list[QLabel] = []
        for row, name in enumerate(_BAND_NAMES, start=2):
            slider = self._slider(int(EQ_MIN_DB), int(EQ_MAX_DB), 1)
            slider.setAccessibleName(f"{display_name} {name.lower()} EQ")
            slider.setToolTip(
                f"{name} EQ, {int(EQ_MIN_DB)} to +{int(EQ_MAX_DB)} dB "
                "(double-click for 0 dB)"
            )
            label = QLabel(db_text(0.0))
            slider.valueChanged.connect(self._on_band)
            self._add_row(layout, row, name, slider, label)
            self._bands.append(slider)
            self._band_labels.append(label)

        self._reset = QPushButton("Reset")
        self._reset.setAccessibleName(f"Reset {display_name} pan and EQ")
        self._reset.clicked.connect(self.reset)
        layout.addWidget(self._reset, 5, 2)

    @staticmethod
    def _slider(low: int, high: int, step: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setSingleStep(step)
        slider.setPageStep(step * 4)
        slider.setMinimumWidth(160)
        slider.mouseDoubleClickEvent = lambda _event: slider.setValue(0)
        return slider

    @staticmethod
    def _add_row(layout, row, name, slider, value_label) -> None:
        label = QLabel(name)
        label.setBuddy(slider)
        value_label.setMinimumWidth(value_label.fontMetrics().horizontalAdvance(
            "+12 dB"
        ))
        value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(label, row, 0)
        layout.addWidget(slider, row, 1)
        layout.addWidget(value_label, row, 2)

    # -- State --

    def pan(self) -> float:
        return self._pan.value() / _PAN_STEPS

    def eq(self) -> StemEq:
        return StemEq(*(float(s.value()) for s in self._bands))

    def set_values(self, pan: float, eq: StemEq) -> None:
        """Show *pan* and *eq* without announcing them."""
        for slider, value in (
            (self._pan, round(pan * _PAN_STEPS)),
            *zip(self._bands, (round(db) for db in eq.as_list())),
        ):
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        self._update_labels()

    def reset(self) -> None:
        """Centre the pan and flatten the EQ."""
        changed_pan = self._pan.value() != 0
        changed_eq = any(s.value() for s in self._bands)
        self.set_values(0.0, StemEq())
        if changed_pan:
            self.pan_changed.emit(0.0)
        if changed_eq:
            self.eq_changed.emit(StemEq())

    def _update_labels(self) -> None:
        self._pan_label.setText(pan_text(self.pan()))
        for slider, label in zip(self._bands, self._band_labels):
            label.setText(db_text(slider.value()))

    def _on_pan(self, _value: int) -> None:
        self._update_labels()
        self.pan_changed.emit(self.pan())

    def _on_band(self, _value: int) -> None:
        self._update_labels()
        self.eq_changed.emit(self.eq())
