"""stemma's terminal UI, built on Textual.

The library is on the left; the open song's waveform, transport readout,
and stem mixer are on the right. All work goes through ``TuiSession``; this
module only draws it and maps keys to it. A Textual timer pumps the Qt
event loop, so the player's and separation queue's signals arrive on this
thread.
"""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import QCoreApplication
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import (
    Button,
    Footer,
    Input,
    Label,
    OptionList,
    RadioButton,
    RadioSet,
    Static,
)
from textual.widgets.option_list import Option

from src.app_settings import (
    SEPARATION_MODELS,
    normalize_output_device_setting,
    read_default_import_model,
)
from src.tui.render import (
    column_at,
    format_clock,
    level_bar,
    stem_label,
    waveform_rows,
)
from src.tui.session import MAX_VOLUME, SEEK_STEP_S, VOLUME_STEP, TuiSession
from src.ui.styles import DARK_COLORS, LIGHT_COLORS

PUMP_INTERVAL_S = 1 / 30
WAVE_ROWS = 4
VOLUME_BAR_WIDTH = 16
MIN_VOLUME_BAR_WIDTH = 4
STEM_NAME_WIDTH = 10
# Solo by the shifted digit on a US layout; o solos the selected stem on
# any layout.
_SHIFTED_DIGITS = (
    "exclamation_mark", "at", "number_sign", "dollar_sign", "percent_sign",
    "circumflex_accent",
)


def stemma_theme(name: str) -> Theme:
    """Textual theme from the GUI's dark or light palette."""
    colors = LIGHT_COLORS if name == "light" else DARK_COLORS
    return Theme(
        name=f"stemma-{name}",
        primary=colors["accent"],
        accent=colors["accent"],
        error=colors["red"],
        foreground=colors["text"],
        background=colors["base"],
        surface=colors["mantle"],
        panel=colors["surface0"],
        dark=name != "light",
    )


class ImportScreen(ModalScreen[tuple[str, str] | None]):
    """Ask for a file and a model; dismiss with (path, model_key)."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, session: TuiSession) -> None:
        super().__init__()
        self._session = session

    def compose(self) -> ComposeResult:
        with Vertical(id="import-dialog"):
            yield Label("Import a song", id="import-title")
            yield Input(placeholder="Path to an audio file", id="import-path")
            with RadioSet(id="import-model"):
                for key, label in SEPARATION_MODELS:
                    yield RadioButton(
                        label, value=key == self._session.default_model,
                        name=key,
                    )
            yield Static("", id="import-hint")
            with Horizontal(id="import-buttons"):
                yield Button("Import", variant="primary", id="import-ok")
                yield Button("Cancel", id="import-cancel")

    def on_mount(self) -> None:
        self._update_hint()
        self.query_one("#import-path", Input).focus()

    def _model_key(self) -> str:
        pressed = self.query_one("#import-model", RadioSet).pressed_button
        if pressed is not None and pressed.name:
            return pressed.name
        return self._session.default_model

    def _update_hint(self) -> None:
        size_mb = self._session.model_needs_download(self._model_key())
        hint = (
            f"This model downloads once first (about {size_mb} MB)."
            if size_mb else "This model is downloaded."
        )
        self.query_one("#import-hint", Static).update(hint)

    def on_radio_set_changed(self, _event: RadioSet.Changed) -> None:
        self._update_hint()

    def on_input_submitted(self, _event: Input.Submitted) -> None:
        self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "import-ok":
            self._submit()
        else:
            self.dismiss(None)

    def _submit(self) -> None:
        path = self.query_one("#import-path", Input).value.strip()
        if not path:
            self.query_one("#import-hint", Static).update(
                "Type the path of an audio file."
            )
            return
        self.dismiss((path, self._model_key()))

    def action_cancel(self) -> None:
        self.dismiss(None)


class StemmaTui(App):
    """The terminal UI over one ``TuiSession``."""

    TITLE = "stemma"
    CSS = """
    #body { height: 1fr; }
    #library {
        width: 30%; min-width: 22; max-width: 40;
        border-right: solid $panel;
    }
    #search { margin: 0 0 1 0; }
    #songs { height: 1fr; border: none; }
    #player { padding: 0 1; }
    #now { height: auto; }
    #wave { height: 5; margin: 1 0 0 0; }
    #mixer { height: auto; }
    #status { height: 1; padding: 0 1; color: $text-muted; }
    ImportScreen { align: center middle; }
    #import-dialog {
        width: 70; height: auto; padding: 1 2;
        border: round $primary; background: $surface;
    }
    #import-title { text-style: bold; margin-bottom: 1; }
    #import-model { width: 100%; margin: 1 0; }
    #import-hint { color: $text-muted; }
    #import-buttons { height: auto; margin-top: 1; align-horizontal: right; }
    #import-buttons Button { margin-left: 1; }
    """
    BINDINGS = [
        Binding("space", "toggle_play", "Play/Pause"),
        Binding("s", "stop", "Stop"),
        Binding("left", "seek(-1)", "-5 s", show=False),
        Binding("right", "seek(1)", "+5 s", show=False),
        Binding("shift+up", "speed(1)", "Faster", show=False),
        Binding("shift+down", "speed(-1)", "Slower", show=False),
        Binding("shift+right", "pitch(1)", "Pitch up", show=False),
        Binding("shift+left", "pitch(-1)", "Pitch down", show=False),
        Binding("a", "loop_a", "Loop A", show=False),
        Binding("b", "loop_b", "Loop B", show=False),
        Binding("l", "toggle_loop", "Loop"),
        Binding("left_square_bracket", "select_stem(-1)", "Prev stem", show=False),
        Binding("right_square_bracket", "select_stem(1)", "Next stem", show=False),
        Binding("o", "solo_selected", "Solo", show=False),
        Binding("minus", "stem_volume(-1)", "Stem vol -", show=False),
        Binding("equals_sign,plus", "stem_volume(1)", "Stem vol +",
                show=False),
        Binding("comma", "master(-1)", "Vol -", show=False),
        Binding("full_stop", "master(1)", "Vol +", show=False),
        Binding("n", "advance(1)", "Next", show=False),
        Binding("p", "advance(-1)", "Prev", show=False),
        Binding("slash", "search", "Search"),
        Binding("i", "import", "Import"),
        Binding("delete", "cancel_separation", "Cancel separation",
                show=False),
        Binding("q", "quit_main", "Quit"),
        *(
            Binding(str(i + 1), f"mute({i})", f"Mute {i + 1}", show=False)
            for i in range(6)
        ),
        *(
            Binding(key, f"solo({i})", f"Solo {i + 1}", show=False)
            for i, key in enumerate(_SHIFTED_DIGITS)
        ),
    ]

    def __init__(self, session: TuiSession, theme: str = "dark") -> None:
        super().__init__()
        self.session = session
        self._theme_name = "light" if theme == "light" else "dark"
        self._dirty = True
        self._list_dirty = True
        self._listed: list[tuple[str, str]] = []
        self._status_text = (
            "Enter opens a song. Space plays. 1-6 mute stems, i imports, "
            "q quits."
        )
        session.changed.connect(self._mark_dirty)
        session.library_changed.connect(self._mark_list_dirty)
        session.message.connect(self._show_message)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Horizontal(id="body"):
            with Vertical(id="library"):
                yield Input(placeholder="Search (/)", id="search")
                yield OptionList(id="songs")
            with VerticalScroll(id="player"):
                yield Static("", id="now")
                yield Static("", id="wave")
                yield Static("", id="mixer")
        yield Static("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        theme = stemma_theme(self._theme_name)
        self.register_theme(theme)
        self.theme = theme.name
        self._refresh_songs()
        self._main("#songs", OptionList).focus()
        self.set_interval(PUMP_INTERVAL_S, self._tick)
        self._redraw()

    def _tick(self) -> None:
        """Deliver Qt's queued signals, then redraw what changed."""
        app = QCoreApplication.instance()
        if app is not None:
            app.processEvents()
        if self._list_dirty:
            self._list_dirty = False
            self._refresh_songs()
        if self._dirty:
            self._dirty = False
            self._redraw()
        elif self.session.player.is_playing:
            self._redraw_now()
            self._redraw_wave()

    def _main(self, selector: str, kind=None):
        """Query the library-and-player screen, even under a dialog."""
        screen = self.screen_stack[0]
        if kind is None:
            return screen.query_one(selector)
        return screen.query_one(selector, kind)

    def _mark_dirty(self) -> None:
        self._dirty = True

    def _mark_list_dirty(self) -> None:
        self._list_dirty = True

    def _show_message(self, text: str) -> None:
        self._status_text = text
        if self.screen_stack:
            self._main("#status", Static).update(text)

    def on_unmount(self) -> None:
        # The session outlives the screen (its shutdown still reports).
        for signal, slot in (
            (self.session.changed, self._mark_dirty),
            (self.session.library_changed, self._mark_list_dirty),
            (self.session.message, self._show_message),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass  # Already disconnected.

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _refresh_songs(self) -> None:
        query = self._main("#search", Input).value
        songs = self.session.songs(query)
        rows = []
        for song in songs:
            status = self.session.song_status(song)
            label = song.title if not status else f"{song.title}  [{status}]"
            rows.append((song.id, label))
        if rows == self._listed:
            return
        option_list = self._main("#songs", OptionList)
        highlighted = option_list.highlighted
        keep = (
            self._listed[highlighted][0]
            if highlighted is not None and highlighted < len(self._listed)
            else None
        )
        option_list.clear_options()
        option_list.add_options(
            Option(Text(label), id=song_id) for song_id, label in rows
        )
        self._listed = rows
        if keep is not None:
            ids = [song_id for song_id, _label in rows]
            if keep in ids:
                option_list.highlighted = ids.index(keep)
        elif rows:
            option_list.highlighted = 0

    def _redraw(self) -> None:
        self._redraw_now()
        self._redraw_wave()
        self._redraw_mixer()
        self._main("#status", Static).update(self._status_text)

    def _redraw_now(self) -> None:
        session = self.session
        player = session.player
        song = session.current_song
        text = Text()
        if song is None:
            if session.loading_song_id is not None:
                loading = session.library.get_song(session.loading_song_id)
                name = loading.title if loading else ""
                text.append(f"Loading {name}...", style="bold")
            else:
                text.append("No song open", style="bold")
            text.append("\nPick a song on the left and press Enter.")
            self._main("#now", Static).update(text)
            return
        text.append(song.title, style="bold")
        if song.artist:
            text.append(f"  {song.artist}", style="dim")
        state = "playing" if player.is_playing else "paused"
        text.append(
            f"\n{format_clock(player.current_seconds)} / "
            f"{format_clock(player.total_seconds)}  {state}"
        )
        text.append(
            f"\nSpeed {player.speed:.2f}x  Pitch {player.pitch_semitones:+d}"
            f"  Vol {round(player.master_volume * 100)}%\nLoop "
        )
        a, b = player.loop_a, player.loop_b
        if a is None and b is None:
            text.append("off (A, B to set)", style="dim")
        else:
            text.append(f"{format_clock(a)}-{format_clock(b)} ")
            text.append(
                "on" if player.looping else "off",
                style="bold" if player.looping else "dim",
            )
        self._main("#now", Static).update(text)

    def _redraw_wave(self) -> None:
        wave = self._main("#wave", Static)
        width = max(10, wave.size.width or 60)
        peaks = self.session.overview()
        if peaks is None:
            wave.update("")
            return
        player = self.session.player
        total = player.total_seconds
        head = column_at(player.current_seconds, total, width)
        a = column_at(player.loop_a, total, width)
        b = column_at(player.loop_b, total, width)
        accent = self.current_theme.primary
        text = Text()
        for row_index, row in enumerate(waveform_rows(peaks, width, WAVE_ROWS)):
            if row_index:
                text.append("\n")
            for col, char in enumerate(row):
                style = accent if head is not None and col <= head else "dim"
                if a is not None and b is not None and a <= col <= b:
                    style += " on #2a3b3b" if self._theme_name == "dark" \
                        else " on #d6ecec"
                if col == head:
                    style = "reverse " + accent
                text.append(char, style=style)
        ruler = [" "] * width
        for col, mark in ((a, "A"), (b, "B")):
            if col is not None:
                ruler[col] = mark
        text.append("\n" + "".join(ruler), style="bold")
        wave.update(text)

    def _redraw_mixer(self) -> None:
        session = self.session
        player = session.player
        names = session.stem_names()
        text = Text()
        if not names:
            self._main("#mixer", Static).update(text)
            return
        width = self._main("#mixer", Static).size.width or 60
        # "> 1 " + name + " " + bar + " 100% " + "muted"
        bar_width = max(
            MIN_VOLUME_BAR_WIDTH,
            min(VOLUME_BAR_WIDTH, width - 4 - STEM_NAME_WIDTH - 1 - 6 - 5),
        )
        text.append("1-6 mute  [ ] pick  o solo  - + vol\n", style="dim")
        for index, name in enumerate(names):
            selected = index == session.selected_stem
            audible = session.stem_audible(name)
            volume = player.get_volume(name)
            key = str(index + 1) if index < 6 else " "
            line = Text()
            line.append("> " if selected else "  ", style="bold")
            shown = stem_label(name, STEM_NAME_WIDTH)
            line.append(
                f"{key} {shown:<{STEM_NAME_WIDTH}} ",
                style="bold" if selected else "",
            )
            line.append(
                level_bar(volume, MAX_VOLUME, bar_width),
                style=self.current_theme.primary if audible else "dim",
            )
            line.append(f" {round(volume * 100):>3}% ")
            if name in player.soloed_stems:
                line.append("solo", style="bold reverse")
            elif name in player.muted_stems:
                line.append("muted", style="dim")
            elif not audible:
                line.append("off", style="dim")
            text.append(line)
            text.append("\n")
        self._main("#mixer", Static).update(text)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "search":
            self._refresh_songs()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "search":
            self._main("#songs", OptionList).focus()

    def on_option_list_option_selected(
        self, event: OptionList.OptionSelected,
    ) -> None:
        if event.option_id is not None:
            self.session.open_song(event.option_id)

    def on_key(self, event) -> None:
        if event.key == "escape" and self.focused is self._main(
            "#search", Input,
        ):
            self._main("#songs", OptionList).focus()
            event.stop()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def check_action(self, action: str, parameters) -> bool | None:
        """Keep the player's keys from acting behind a dialog.

        Ctrl+Q (Textual's own quit) still works everywhere.
        """
        if len(self.screen_stack) > 1 and action in _PLAYER_ACTIONS:
            return False
        return True

    def action_quit_main(self) -> None:
        self.exit()

    def action_toggle_play(self) -> None:
        self.session.toggle_play()

    def action_stop(self) -> None:
        self.session.stop()

    def action_seek(self, direction: int) -> None:
        self.session.seek_by(direction * SEEK_STEP_S)

    def action_speed(self, direction: int) -> None:
        self.session.step_speed(direction)

    def action_pitch(self, semitones: int) -> None:
        self.session.step_pitch(semitones)

    def action_loop_a(self) -> None:
        self.session.set_loop_a()

    def action_loop_b(self) -> None:
        self.session.set_loop_b()

    def action_toggle_loop(self) -> None:
        self.session.toggle_looping()

    def action_mute(self, index: int) -> None:
        self.session.toggle_mute(index)

    def action_solo(self, index: int) -> None:
        self.session.toggle_solo(index)

    def action_solo_selected(self) -> None:
        self.session.toggle_solo()

    def action_select_stem(self, step: int) -> None:
        self.session.select_stem(step)

    def action_stem_volume(self, direction: int) -> None:
        self.session.nudge_stem_volume(direction * VOLUME_STEP)

    def action_master(self, direction: int) -> None:
        self.session.nudge_master(direction * VOLUME_STEP)

    def action_advance(self, step: int) -> None:
        """Open the next or previous song in the list."""
        ids = [song_id for song_id, _label in self._listed]
        if not ids:
            return
        current = self.session.current_song_id
        index = ids.index(current) if current in ids else -1
        target = (index + step) % len(ids)
        self._main("#songs", OptionList).highlighted = target
        self.session.open_song(ids[target])

    def action_search(self) -> None:
        self._main("#search", Input).focus()

    def action_cancel_separation(self) -> None:
        highlighted = self._main("#songs", OptionList).highlighted
        if highlighted is not None and highlighted < len(self._listed):
            self.session.cancel_separation(self._listed[highlighted][0])

    def action_import(self) -> None:
        def done(result: tuple[str, str] | None) -> None:
            if result is not None:
                self.session.import_file(*result)

        self.push_screen(ImportScreen(self.session), done)


# Actions of StemmaTui's own bindings; Textual's (focus, quit) stay live.
_PLAYER_ACTIONS = frozenset(
    binding.action.split("(", 1)[0] for binding in StemmaTui.BINDINGS
)


def run(argv: list[str]) -> int:
    """Open the library and player headless and run the terminal UI."""
    # Deferred: these load the audio and inference stack, which only a
    # process that got the lock should pay for.
    from src.cli import acquire_instance_lock  # noqa: PLC0415
    from src.data_paths import resolve_data_dir  # noqa: PLC0415
    from src.import_messages import describe_error  # noqa: PLC0415
    from src.launch_modes import (  # noqa: PLC0415
        PORTAUDIO_MISSING,
        is_portaudio_missing,
    )
    from src.library import SongLibrary  # noqa: PLC0415
    from src.model_manager import ModelManager  # noqa: PLC0415
    from src.paths import app_root  # noqa: PLC0415
    from src.separation_queue import SeparationQueue  # noqa: PLC0415
    from src.settings_store import open_settings  # noqa: PLC0415

    qt_app = QCoreApplication.instance() or QCoreApplication(argv[:1])
    qt_app.setApplicationName("stemma")
    lock = acquire_instance_lock(sys.stderr)
    if lock is None:
        return 1
    settings = open_settings()
    try:
        data_dir = resolve_data_dir(app_root(), settings)
        library = SongLibrary(data_dir=data_dir)
    except OSError as exc:
        print(describe_error(exc, "Could not open the library"),
              file=sys.stderr)
        return 1
    try:
        # Deferred: importing player pulls in sounddevice, which raises
        # OSError when PortAudio is not installed on Linux source runs.
        from src.player import MultiTrackPlayer  # noqa: PLC0415

        player = MultiTrackPlayer()
    except OSError as exc:
        if is_portaudio_missing(exc):
            print(PORTAUDIO_MISSING, file=sys.stderr)
        else:
            print(describe_error(exc, "Could not start audio"), file=sys.stderr)
        return 1
    player.set_output_device(normalize_output_device_setting(settings))
    session = TuiSession(
        library, player, ModelManager(data_dir=data_dir), SeparationQueue(),
    )
    session.default_model = read_default_import_model(settings)
    theme = settings.value("theme", "dark")
    try:
        StemmaTui(session, theme=theme if isinstance(theme, str) else "dark")\
            .run()
    finally:
        if session.queue.active_song_id is not None:
            print("Stopping the separation...", file=sys.stderr, flush=True)
        if not session.shutdown():
            # A stage that cannot be interrupted (a stuck DirectML call)
            # would leave the process hanging; the GUI ends it the same way.
            print("The separation did not stop; ending stemma.",
                  file=sys.stderr, flush=True)
            os._exit(0)
        _ = lock  # held until the work is done
    return 0
