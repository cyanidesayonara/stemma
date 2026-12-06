"""Tests for the stem rows' pan and EQ popup (#310)."""

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QRect, QSize
from PySide6.QtWidgets import QApplication

from src.player import MultiTrackPlayer
from src.stem_tone import StemEq
from src.ui.stem_mixer import StemMixer
from src.ui.stem_tone_popup import (
    StemTonePopup,
    db_text,
    pan_text,
    tone_summary,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def player(app, tmp_path):
    paths = {}
    for name in ("vocals", "bass"):
        path = tmp_path / f"{name}.wav"
        sf.write(str(path), np.zeros((100, 2), dtype=np.float32), 44100)
        paths[name] = str(path)
    result = MultiTrackPlayer()
    result.load_stems(paths)
    yield result
    result.shutdown(wait_ms=1000)


@pytest.fixture
def mixer(player):
    widget = StemMixer(player)
    widget.set_stem_names(["vocals", "bass"])
    yield widget
    widget.deleteLater()


@pytest.mark.parametrize("pan, expected", [
    (0.0, "C"), (-0.3, "L 30"), (1.0, "R 100"), (0.004, "C"),
])
def test_pan_text(pan, expected):
    assert pan_text(pan) == expected


def test_db_text_and_summary():
    assert db_text(0.0) == "0 dB"
    assert db_text(3.0) == "+3 dB"
    assert db_text(-6.0) == "-6 dB"
    assert tone_summary(0.0, StemEq()) == ""
    assert tone_summary(-0.5, StemEq(low=3.0, high=-2.0)) == (
        "Pan L 50, Low +3 dB, High -2 dB"
    )


def test_popup_announces_moves_and_reset(app):
    popup = StemTonePopup("Vocals")
    pans, eqs = [], []
    popup.pan_changed.connect(pans.append)
    popup.eq_changed.connect(eqs.append)

    popup._pan.setValue(-40)
    popup._bands[2].setValue(5)

    assert pans == [-0.4]
    assert eqs == [StemEq(high=5.0)]
    assert popup._pan_label.text() == "L 40"
    assert popup._band_labels[2].text() == "+5 dB"

    popup.reset()
    assert pans[-1] == 0.0 and eqs[-1] == StemEq()
    assert popup.pan() == 0.0 and popup.eq().is_flat
    popup.deleteLater()


def test_set_values_announces_nothing(app):
    popup = StemTonePopup("Bass")
    moves = []
    popup.pan_changed.connect(moves.append)
    popup.eq_changed.connect(moves.append)
    popup.set_values(0.25, StemEq(mid=-4.0))
    assert moves == []
    assert popup.pan() == 0.25 and popup.eq() == StemEq(mid=-4.0)
    assert popup._pan_label.text() == "R 25"
    popup.deleteLater()


def test_row_applies_tone_to_the_player_and_lights_its_button(mixer, player):
    row = mixer.stem_rows["vocals"]
    changed = []
    mixer.tone_changed.connect(lambda: changed.append(True))
    assert not row._tone_btn.isChecked()

    popup = row.tone_popup()
    popup._pan.setValue(50)
    popup._bands[0].setValue(-3)

    assert player.get_pan("vocals") == 0.5
    assert player.get_eq("vocals") == StemEq(low=-3.0)
    assert len(changed) == 2
    assert row._tone_btn.isChecked()
    assert "Pan R 50" in row._tone_btn.toolTip()
    assert "Low -3 dB" in row._tone_btn.accessibleDescription()


def test_opening_the_popup_keeps_the_button_state(mixer, player):
    row = mixer.stem_rows["bass"]
    row._tone_btn.click()  # opens the popup; nothing is in use yet
    assert row._tone_popup.isVisible()
    assert not row._tone_btn.isChecked()
    row._tone_popup.hide()


def test_restore_tone_sets_each_row_and_resets_the_rest(mixer, player):
    player.set_pan("bass", 0.3)
    changed = []
    mixer.tone_changed.connect(lambda: changed.append(True))
    mixer.restore_tone({"vocals": -1.0}, {"vocals": StemEq(high=2.0)})
    assert player.get_pan("vocals") == -1.0
    assert player.get_eq("vocals") == StemEq(high=2.0)
    assert player.get_pan("bass") == 0.0
    assert changed == []
    assert mixer.stem_rows["vocals"]._tone_btn.isChecked()
    assert not mixer.stem_rows["bass"]._tone_btn.isChecked()


def test_take_rows_are_named_for_the_take(mixer):
    row = mixer.add_recording_row("recording_take1", "Take 1")
    assert row._tone_btn.accessibleName() == "Take 1 pan and EQ"
    assert row.last_tab_widget() is not row._vol_combo


def test_popup_stays_on_screen_and_opens_above_near_the_bottom(mixer):
    row = mixer.stem_rows["vocals"]
    mixer.show()
    area = row.screen().availableGeometry()
    size = QSize(280, 170)

    mixer.move(area.left() + 20, area.top() + 20)
    QApplication.processEvents()
    button_bottom = row._tone_btn.mapToGlobal(
        row._tone_btn.rect().bottomLeft()
    ).y()
    top = row.tone_popup_position(size)
    assert top.y() == button_bottom + 1  # room below: opens below

    mixer.move(area.left() + 20, area.bottom() - mixer.height())
    QApplication.processEvents()
    low = row.tone_popup_position(size)
    button_top = row._tone_btn.mapToGlobal(row._tone_btn.rect().topLeft()).y()
    assert low.y() + size.height() <= button_top  # no room: opens above
    assert area.contains(QRect(low, size))
    mixer.hide()
