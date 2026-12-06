"""Panels View can hide, and room for the practice cards on one row."""

from itertools import combinations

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


def _forget_panels():
    for key in PANEL_TITLES:
        open_settings().remove(f"view/panel_{key}")


@pytest.fixture
def window(app):
    _forget_panels()
    win = _main_window()
    yield win
    # Not close(): that saves the mock player's session into the store.
    win.deleteLater()
    # Later tests build windows from the same settings file.
    _forget_panels()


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
    assert rack.side_by_side_shortfall <= 0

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


@pytest.mark.parametrize("hidden", [
    subset for size in range(3) for subset in combinations(CARD_TITLES, size)
])
def test_hiding_cards_never_widens_the_rack(rack, hidden):
    """Narrow, the rack must fit wherever all three wrapped cards fit: the
    scroll area does not scroll sideways, so a wider rack is clipped."""
    all_three = rack.minimumWidth()
    for key in hidden:
        rack.set_card_visible(key, False)
    rack.resize(all_three, 300)
    rack._reflow_cards()
    assert rack.minimumWidth() <= all_three


def test_two_narrow_cards_stack(rack):
    rack.set_card_visible("speed", False)
    rack.resize(rack.minimumWidth(), 300)
    rack._reflow_cards()
    assert not rack.cards_side_by_side
    grid = rack._cards_grid
    assert grid.itemAtPosition(0, 0).widget() is rack._loop_card
    assert grid.itemAtPosition(1, 0).widget() is rack._metronome_card


def test_every_reflow_is_reported(rack):
    asks = []
    rack.cards_reflowed.connect(lambda: asks.append(True))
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


def test_the_library_lends_a_little_width_and_gets_it_back(
    app, window, monkeypatch,
):
    library, player = _sized(window, app)
    _shortfall(monkeypatch, 20)
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library - 20, player + 20]

    # The cards now have 30 px to spare: 20 of it was the loan.
    _shortfall(monkeypatch, -30)
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library, player]
    assert window._room_lent == 0


def test_a_partial_repayment_keeps_the_cards_on_one_row(
    app, window, monkeypatch,
):
    library, player = _sized(window, app)
    _shortfall(monkeypatch, 30)
    window._make_room_for_cards()
    _shortfall(monkeypatch, -10)  # a card got narrower
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library - 20, player + 20]


def test_no_loan_past_the_cap_and_none_kept_when_it_would_not_help(
    app, window, monkeypatch,
):
    library, player = _sized(window, app)
    _shortfall(monkeypatch, 41)
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library, player]

    _shortfall(monkeypatch, 30)
    window._make_room_for_cards()
    # Loop points widen a card past what the cap can cover: repay it all.
    _shortfall(monkeypatch, 15)
    window._make_room_for_cards()
    assert window._splitter.sizes() == [library, player]


def test_shrinking_step_by_step_does_not_ratchet_the_library(
    app, window, monkeypatch,
):
    """A live edge drag narrows the window a few pixels at a time; the
    loans are one loan from the library's own width, capped, and repaid in
    full once the cards would wrap anyway."""
    library, player = _sized(window, app)
    need = player
    monkeypatch.setattr(
        PlayerControls, "cards_shortfall",
        property(lambda self: need - self.width()),
    )
    lent = []
    for _ in range(12):
        need += 5  # the same as the window losing 5 px of player width
        window._make_room_for_cards()
        lent.append(window._room_lent)
    assert max(lent) <= 40
    assert lent[:8] == [5, 10, 15, 20, 25, 30, 35, 40]
    assert lent[8:] == [0, 0, 0, 0]
    assert window._splitter.sizes() == [library, player]


def test_a_divider_the_user_dragged_is_left_alone(app, window, monkeypatch):
    sizes = _sized(window, app)
    window._splitter.splitterMoved.emit(sizes[0], 1)
    _shortfall(monkeypatch, 20)
    window._make_room_for_cards()
    assert window._splitter.sizes() == sizes


def test_cards_that_just_miss_a_row_get_one_in_a_real_window(app, window):
    """The wiring: a reflow reaches the window, which lends the width."""
    window.resize(1900, 820)
    window.show()
    controls = window._player_controls
    controls._empty_widget.setVisible(False)
    controls._controls_scroll.setVisible(True)
    for _ in range(3):
        app.processEvents()
    rack = controls._practice_rack
    assert rack.cards_side_by_side and window._room_lent == 0

    # Give the player just 15 px too little for one row.
    library, player = window._splitter.sizes()
    squeeze = 15 - rack.side_by_side_shortfall
    window._splitter.setSizes([library + squeeze, player - squeeze])
    for _ in range(3):
        app.processEvents()
    assert rack.cards_side_by_side
    assert 0 < window._room_lent <= 40

    # Room to spare again: the loan is repaid.
    window._splitter.setSizes([library, player])
    for _ in range(3):
        app.processEvents()
    assert window._room_lent == 0
