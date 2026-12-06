"""Panels View can hide, and room for the practice cards on one row."""

import pytest
from PySide6.QtWidgets import QApplication

from src.app_settings import open_settings
from src.ui.player_controls import PANEL_TITLES, PlayerControls
from src.ui.practice_rack import CARD_TITLES, PracticeRack
from src.ui.song_info_bar import SongInfoBar
from tests.test_section_ruler import _main_window


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def rack(app):
    widget = PracticeRack(SongInfoBar())
    yield widget
    widget.deleteLater()


@pytest.fixture
def window(app):
    for key in PANEL_TITLES:
        open_settings().remove(f"view/panel_{key}")
    win = _main_window()
    yield win
    # Not close(): that saves the mock player's session into the store.
    win.deleteLater()


def _between_two_and_three_cards(rack):
    """A width where two cards fit side by side but three do not."""
    rack.set_card_visible("metronome", False)
    two = rack._required_card_width()
    rack.set_card_visible("metronome", True)
    three = rack._required_card_width()
    assert two < three
    return (two + three) // 2


# -- Practice rack ---------------------------------------------------------


def test_hiding_a_card_lets_the_others_share_a_row(rack):
    width = _between_two_and_three_cards(rack)
    rack.resize(width, 300)
    rack._reflow_cards()
    assert not rack.cards_side_by_side

    rack.set_card_visible("metronome", False)
    assert rack._metronome_card.isHidden()
    assert not rack.card_visible("metronome")
    assert rack.cards_side_by_side
    assert rack.side_by_side_shortfall == 0

    rack.set_card_visible("metronome", True)
    assert not rack._metronome_card.isHidden()
    assert not rack.cards_side_by_side
    assert rack.side_by_side_shortfall > 0


@pytest.mark.parametrize("hidden", ["loop", "speed"])
def test_any_card_can_go_and_the_rest_keep_their_order(rack, hidden):
    rack.set_card_visible(hidden, False)
    rack.resize(2000, 300)
    rack._reflow_cards()
    grid = rack._cards_grid
    shown = [key for key in CARD_TITLES if key != hidden]
    for column, key in enumerate(shown):
        assert grid.itemAtPosition(0, column).widget() is rack._cards[key]
    assert grid.indexOf(rack._cards[hidden]) == -1


def test_wrapped_cards_ask_for_room(rack):
    asks = []
    rack.cards_wrapped.connect(lambda: asks.append(True))
    rack.resize(_between_two_and_three_cards(rack), 300)
    rack._reflow_cards()
    assert asks


def test_a_card_title_offers_to_hide_it(rack):
    hidden = []
    rack.card_hide_requested.connect(hidden.append)
    menu = rack.card_menu("speed")
    (action,) = menu.actions()
    assert action.text() == "Hide Speed and Pitch"
    action.trigger()
    assert hidden == ["speed"]


def test_the_song_info_strip_offers_to_hide_it(app):
    bar = SongInfoBar()
    hidden = []
    bar.hide_requested.connect(lambda: hidden.append(True))
    (action,) = bar.hide_menu().actions()
    assert action.text() == "Hide Key, Chord and Tempo"
    action.trigger()
    assert hidden == [True]
    bar.deleteLater()


# -- View menu -------------------------------------------------------------


def test_view_lists_every_panel_shown_by_default(window):
    assert set(window._panel_actions) == set(PANEL_TITLES)
    for key, action in window._panel_actions.items():
        assert action.isCheckable() and action.isChecked()
        assert window._player_controls.panel_visible(key)
        assert action.text().replace("&", "") == PANEL_TITLES[key]


def test_a_hidden_panel_stays_hidden_next_time(app, window):
    controls = window._player_controls
    window._panel_actions["metronome"].trigger()
    assert not controls.panel_visible("metronome")
    assert controls._practice_rack._metronome_card.isHidden()
    assert open_settings().value(
        "view/panel_metronome", True, type=bool,
    ) is False

    window._panel_actions["song_info"].trigger()
    assert controls._song_info_bar.isHidden()

    reopened = _main_window()
    assert not reopened._panel_actions["metronome"].isChecked()
    assert not reopened._player_controls.panel_visible("metronome")
    assert reopened._player_controls._song_info_bar.isHidden()
    assert reopened._panel_actions["loop"].isChecked()
    reopened.deleteLater()


def test_right_click_hide_unchecks_the_view_item(window):
    controls = window._player_controls
    controls._practice_rack.card_menu("loop").actions()[0].trigger()
    assert not window._panel_actions["loop"].isChecked()
    assert not controls.panel_visible("loop")
    assert open_settings().value("view/panel_loop", True, type=bool) is False

    controls._song_info_bar.hide_menu().actions()[0].trigger()
    assert not window._panel_actions["song_info"].isChecked()


def test_show_all_brings_back_panels_lanes_and_rulers(window):
    for action in window._panel_actions.values():
        action.setChecked(False)
    window._chord_lane_action.setChecked(False)
    window._section_ruler_action.setChecked(False)

    window._show_all_panels()

    for key, action in window._panel_actions.items():
        assert action.isChecked()
        assert window._player_controls.panel_visible(key)
    assert window._chord_lane_action.isChecked()
    assert window._section_ruler_action.isChecked()


# -- Room for the cards ----------------------------------------------------


def _shortfall(monkeypatch, pixels):
    monkeypatch.setattr(
        PlayerControls, "cards_shortfall", property(lambda self: pixels),
    )


def _sized(window, app):
    window.resize(1360, 820)
    window.show()
    app.processEvents()
    return window._splitter.sizes()


def test_the_library_narrows_a_little_to_put_the_cards_on_one_row(
    app, window, monkeypatch,
):
    library, player = _sized(window, app)
    _shortfall(monkeypatch, 20)
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library - 20, player + 20]


def test_the_library_keeps_a_fifth_of_the_window(app, window, monkeypatch):
    library, player = _sized(window, app)
    _shortfall(monkeypatch, library - int((library + player) * 0.2) + 1)
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library, player]


def test_a_divider_the_user_dragged_is_left_alone(app, window, monkeypatch):
    sizes = _sized(window, app)
    window._splitter.splitterMoved.emit(sizes[0], 1)
    _shortfall(monkeypatch, 20)
    window._make_room_for_cards()
    assert window._splitter.sizes() == sizes


def test_no_shortfall_changes_nothing(app, window, monkeypatch):
    sizes = _sized(window, app)
    _shortfall(monkeypatch, 0)
    window._make_room_for_cards()
    assert window._splitter.sizes() == sizes
