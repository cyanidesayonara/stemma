"""Generate the Microsoft Store screenshot set from the real application UI.

    python scripts/generate_screenshots.py [--song-dir DIR]
        [--title TITLE] [--artist ARTIST] [--out DIR]

Renders the real MainWindow offscreen, scripted into each state, so the Store
art always matches the build instead of going stale. The set follows the
plan in issue #146: two composed shots (headline and trust line beside the
window) lead, then bare full-window shots, each showing one feature. Every
shot is 1920x1080. Captions for Partner Center are written to
``captions.txt`` next to the images.

``--song-dir`` points at a separated song folder (``vocals.wav``,
``drums.wav``, ...). Use a song you have the rights to show: the generated
fixture used without it is for layout checks only, since its waveforms look
too regular for Store art. Like ``render_ui_review.py``, it runs against a
private data directory and throwaway settings files, never your library.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import shutil
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QRadialGradient,
)
from PySide6.QtSvg import QSvgRenderer  # noqa: E402

from scripts.qt_capture import pump  # noqa: E402
from scripts.render_ui_review import (  # noqa: E402
    MODEL_KEYS,
    close_window,
    load_song,
    open_window,
    prepare_library,
    stage_practice,
    start_app,
    wait_for_detection,
)
from src.beat_detector import transpose_chord  # noqa: E402
from src.library import SongLibrary  # noqa: E402
from src.practice_state import PracticeState  # noqa: E402
from src.separation_state import (  # noqa: E402
    EXPECTED_STEMS,
    write_completion_marker,
)

DEFAULT_OUT = os.path.join(_ROOT, "assets", "store_listing", "screenshots")
# The v2.x set this one replaces; cleared from the output folder so the
# release gate does not count stale shots.
LEGACY_SHOTS = ("01_empty_dark.png", "02_player_dark.png",
                "02_player_light.png")
_WORDMARK_SVG = os.path.join(_ROOT, "assets", "icons",
                             "logo_arpeggio_dark.svg")
# The wordmark SVG uses live <text> in Palatino italic, which offscreen Qt
# only renders once the font file is registered.
_WORDMARK_FONTS = (
    r"C:\Windows\Fonts\palai.ttf",
    r"C:\Windows\Fonts\georgiai.ttf",
)
CANVAS = (1920, 1080)
# Composed shots frame a window at the Partner Center minimum size, so its
# UI text stays legible after scaling into the art.
COMPOSED_WINDOW = (1366, 768)
STEM_NAMES = ("vocals", "drums", "bass", "other", "guitar", "piano")
_DATA_DIR = os.path.join(_ROOT, "build", "store-screenshots", ".data")


@dataclasses.dataclass(frozen=True)
class Shot:
    """One Store screenshot: what to stage, and how to present it."""

    name: str
    state: str
    theme: str
    caption: str
    headline: str = ""
    subline: str = ""
    chips: tuple[str, ...] = ()

    @property
    def composed(self) -> bool:
        return bool(self.headline)


# Every shot that shows a loaded song: keep the metronome BPM next to
# the detected tempo, including shot 3 ("loaded"), which never enters
# the practice staging path.
SYNC_METRONOME_STATES = frozenset(
    ("practice", "loop_trainer", "takes", "loaded", "import", "setlists"),
)

COMPANION_SONGS = (
    {
        "title": "Blackbird",
        "artist": "Acoustic Trio",
        "tags": ["gig", "acoustic"],
        "practice_status": "ready",
        "practice": PracticeState(speed=0.85),
    },
    {
        "title": "Midnight Groove",
        "artist": "Session Band",
        "tags": ["gig", "funk"],
        "practice_status": "learning",
        "practice": PracticeState(loop_a=12.0, loop_b=24.0, looping=True, pitch=-2),
    },
    {
        "title": "Autumn Waltz",
        "artist": "Quartet",
        "tags": ["jazz", "lesson"],
        "practice_status": "practicing",
        "practice": PracticeState(speed=0.9),
    },
)

SHOTS = (
    Shot(
        "01_practice", "practice", "dark",
        caption="Mute your part and play along with the band",
        headline="Mute your part.\nPlay along.",
        subline=(
            "stemma splits any song into stems, so you can drop the part "
            "you play and loop the bars you are learning."
        ),
        chips=("Runs on your PC", "No account", "No subscription"),
    ),
    Shot(
        "02_loop_trainer", "loop_trainer", "dark",
        caption="Slow down, transpose, and loop the hard bars",
        headline="Slow it down.\nLoop the hard bars.",
        subline=(
            "Loop Trainer speeds a passage up one step each time it "
            "repeats, until you play it at full tempo."
        ),
        chips=("Slow down, same pitch", "Transpose", "Metronome"),
    ),
    Shot(
        "03_detected", "loaded", "light",
        caption="Key and tempo detected, with the chords ahead in a lane",
    ),
    Shot(
        "04_import", "import", "dark",
        caption="Split into 2, 4, or 6 stems with GPU acceleration",
    ),
    Shot(
        "05_takes", "takes", "dark",
        caption="Record takes over the stems and line them up",
    ),
    Shot(
        "06_setlists", "setlists", "dark",
        caption=(
            "Organize songs with tags and setlists, and line up what plays "
            "next in a queue"
        ),
    ),
)


def import_song_dir(stemma_dir, song_dir, title, artist):
    """Copy a separated song folder into the private library."""
    if not os.path.isdir(song_dir):
        raise SystemExit(f"{song_dir}: not a folder")
    stems = [s for s in STEM_NAMES
             if os.path.isfile(os.path.join(song_dir, f"{s}.wav"))]
    supported = _expected_stems()
    model_key = next(
        (key for key, names in supported.items() if set(names) == set(stems)),
        None,
    )
    if model_key is None:
        options = "; ".join(
            ", ".join(names) for names in supported.values()
        )
        raise SystemExit(
            f"{song_dir}: found stems {stems}; need one of: {options}"
        )
    for stale in ("songs", "library.json", "library.json.bak"):
        path = os.path.join(stemma_dir, stale)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.isfile(path):
            os.remove(path)
    os.makedirs(stemma_dir, exist_ok=True)
    library = SongLibrary(stemma_dir)
    first = os.path.join(song_dir, f"{stems[0]}.wav")
    song = library.add_song(title, artist, first, model_key)
    for name in stems:
        shutil.copy2(os.path.join(song_dir, f"{name}.wav"), song.stems_path)
    write_completion_marker(song.stems_path, model_key)
    return library, song.id


def _expected_stems():
    return {k: v for k, v in EXPECTED_STEMS.items() if k in MODEL_KEYS.values()}


def clear_previous_set(out_dir: str) -> None:
    """Delete the screenshots this script writes, and the v2.x set.

    Only those names: ``--out`` may point at a folder holding other images.
    """
    for name in [f"{shot.name}.png" for shot in SHOTS] + list(LEGACY_SHOTS):
        path = os.path.join(out_dir, name)
        if os.path.isfile(path):
            os.remove(path)


def write_takes(song_dir: str) -> None:
    """Add a recording take derived from the song's own stems.

    It stands in for a player's take: a quieter, offset copy of an
    instrument stem, so the take lane reads as music rather than silence.
    """
    source = next(
        (os.path.join(song_dir, f"{s}.wav") for s in ("guitar", "other", "bass")
         if os.path.isfile(os.path.join(song_dir, f"{s}.wav"))),
        None,
    )
    if source is None:
        return
    data, sr = sf.read(source, dtype="float32", always_2d=True)
    # One take: at the two-take limit Record disables itself, which would
    # read as broken in Store art.
    shifted = np.roll(data, int(sr * 0.25), axis=0) * 0.7
    sf.write(os.path.join(song_dir, "recording_take1.wav"), shifted, sr)


def shot_shows_metronome_on(shot: Shot) -> bool:
    """Shot 2 advertises the metronome, so the power button should be on."""
    return "Metronome" in shot.chips


def show_current_chord(window) -> None:
    """Show the chord at the playhead, as the badge does during playback.

    Paused, the badge deliberately reads "--"; the shots are stills of a
    playing session. Transposed as the live badge does.
    """
    controls = window._player_controls
    player = window._player
    chord = player.chord_at(int(player.current_seconds * player.sample_rate))
    if chord:
        shown = transpose_chord(chord, int(player.pitch_semitones))
        controls._chord_label.setText(controls._badge_html("Chord:", shown))


def populate_demo_library(
    library: SongLibrary, primary_song_id: str,
) -> tuple[str, list[str]]:
    """Populate *library* with tags, practice statuses, companion songs, and setlists."""
    primary = library.get_song(primary_song_id)
    if primary is None:
        raise ValueError(f"Primary song not found: {primary_song_id}")
    model_used = primary.model_used or "htdemucs"
    stems = EXPECTED_STEMS.get(model_used, EXPECTED_STEMS["htdemucs"])
    library.update_song(
        primary_song_id,
        tags=["gig", "rock"],
        practice_status="practicing",
    )

    sr = 22050
    silence = np.zeros((int(sr * 0.5), 2), dtype=np.float32)
    source_wav = os.path.join(primary.stems_path, f"{stems[0]}.wav")
    companion_ids: list[str] = []
    for spec in COMPANION_SONGS:
        song = library.add_song(
            spec["title"],
            spec["artist"],
            source_wav,
            model_used,
        )
        library.update_song(
            song.id,
            tags=list(spec["tags"]),
            practice_status=spec["practice_status"],
        )
        for name in stems:
            sf.write(os.path.join(song.stems_path, f"{name}.wav"), silence, sr)
        write_completion_marker(song.stems_path, model_used)
        companion_ids.append(song.id)

    friday_gig = library.create_setlist(
        "Friday Gig", [primary_song_id, *companion_ids],
    )
    library.create_setlist(
        "Lesson Prep", [companion_ids[1], primary_song_id],
    )
    return friday_gig.id, companion_ids


def stage_setlists(
    app, window, setlist_id: str | None, companion_ids: tuple[str, ...] | list[str],
) -> None:
    """Show a filtered setlist, tags, practice badges, and an active play queue."""
    for song_id, spec in zip(companion_ids, COMPANION_SONGS):
        state = spec["practice"]
        if not state.is_default:
            window._settings.setValue(f"practice/{song_id}", state.to_json())
            window._library_panel.update_song_practice(song_id)
    if setlist_id:
        setlist = window._library.get_setlist(setlist_id)
        if setlist is not None and setlist.song_ids:
            window._library_panel.set_collection_filter("setlist", setlist.id)
            window._play_queue.start_setlist(
                setlist.id, setlist.song_ids, name=setlist.name, start_index=0,
            )
    for song_id in companion_ids[:2]:
        window.add_to_queue(song_id)
    window._refresh_queue_ui()
    window._library_panel.set_queue_visible(True)
    pump(app, 0.3)


def stage(
    app, window, shot, song_id,
    *, setlist_id: str | None = None, companion_ids: tuple[str, ...] | list[str] = (),
) -> None:
    """Drive the window into the state *shot* shows."""
    load_song(app, window, song_id, 90.0)
    if shot.state in ("practice", "loop_trainer", "takes"):
        stage_practice(app, window)
        pump(app, 0.5)
        wait_for_detection(app, window._player_controls, 20.0)
    if shot.state in SYNC_METRONOME_STATES:
        sync_metronome(window)
    if shot_shows_metronome_on(shot):
        toggle = window._player_controls._metronome_toggle
        if not toggle.isChecked():
            toggle.click()
    if shot.state == "loop_trainer":
        rack = window._player_controls.practice_rack
        rack._trainer_check.setChecked(True)
        index = rack.speed_combo.findData(0.75)
        if index >= 0 and rack.speed_combo.currentIndex() != index:
            rack.speed_combo.setCurrentIndex(index)
        rack.pitch_spin.setValue(-2)
        # Speed and pitch apply live (#217); the speed and pitch boxes only
        # wait out their short debounce before they reach the player.
        pump(app, 1.0)
    if shot.state == "setlists":
        stage_setlists(app, window, setlist_id, companion_ids)
    show_current_chord(window)
    pump(app, 0.2)
    clear_focus(app)


def clear_focus(app) -> None:
    """Drop keyboard focus, so no caret or focus ring draws the eye."""
    focused = app.focusWidget()
    if focused is not None:
        focused.clearFocus()
    pump(app, 0.1)


def sync_metronome(window) -> None:
    """Set the metronome to the detected tempo and sync it to the beats.

    Otherwise it reads its 120 BPM default beside the detected tempo. Sync
    alone does not fix that in a still: its live BPM updates only while
    playing.
    """
    controls = window._player_controls
    digits = "".join(c for c in controls._detected_bpm_raw if c.isdigit())
    if digits:
        controls._bpm_spin.setValue(int(digits))
    button = controls._beat_sync_btn
    if button.isEnabled() and not button.isChecked():
        button.click()


def grab_import_over(app, window, library, stemma_dir):
    """The window with the import dialog open over it, as the user sees it."""
    # Deferred: src.ui is imported only after start_app() has pointed
    # LOCALAPPDATA at the private data directory.
    from src.model_manager import ModelManager
    from src.ui.import_dialog import ImportDialog

    dialog = ImportDialog(library, ModelManager(stemma_dir), window)
    # Show the two-stem option in the import model selector.
    index = dialog._model_combo.findData(MODEL_KEYS[2])
    if index >= 0:
        dialog._model_combo.setCurrentIndex(index)
    sync_metronome(window)
    show_current_chord(window)
    dialog.show()
    pump(app, 0.5)
    clear_focus(app)
    base = window.grab().toImage()
    top = dialog.grab().toImage()
    painter = QPainter(base)
    painter.fillRect(base.rect(), _rgba(0, 0, 0, 90))
    # Offscreen windows have no frame; without a title bar the dialog read
    # as a floating panel (#211 review).
    bar_h = 32
    height = top.height() + bar_h
    # Over the waveform, clear of the card edges below it.
    origin = QPoint((base.width() - top.width()) // 2,
                    max(60, (base.height() - height) // 2 - 180))
    _shadow(painter, origin.x(), origin.y(), top.width(), height)
    _draw_title_bar(painter, origin, top.width(), bar_h,
                    dialog.windowTitle(), window.palette())
    painter.drawImage(QPoint(origin.x(), origin.y() + bar_h), top)
    painter.end()
    dialog.close()
    pump(app, 0.2)
    return base


def _draw_title_bar(painter, origin, width, height, title, palette) -> None:
    """A plain Windows-style title bar: the dialog title and a close X."""
    window_color = palette.window().color().darker(115)
    text_color = palette.windowText().color()
    painter.fillRect(origin.x(), origin.y(), width, height, window_color)
    font = QFont(painter.font())
    font.setPixelSize(12)
    painter.setFont(font)
    painter.setPen(text_color)
    painter.drawText(
        QRectF(origin.x() + 12, origin.y(), width - 60, height),
        int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
        title,
    )
    cx = origin.x() + width - 23
    cy = origin.y() + height / 2
    painter.drawLine(QPointF(cx - 5, cy - 5), QPointF(cx + 5, cy + 5))
    painter.drawLine(QPointF(cx - 5, cy + 5), QPointF(cx + 5, cy - 5))


def _rgba(r, g, b, a):
    return QColor(r, g, b, a)


def _shadow(painter, x, y, w, h, radius=10, spread=18) -> None:
    """A soft drop shadow: stacked translucent rounded rectangles."""
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    for i in range(spread, 0, -3):
        painter.setBrush(_rgba(0, 0, 0, max(4, 40 - i * 2)))
        painter.drawRoundedRect(
            QRectF(x - i, y - i + 8, w + 2 * i, h + 2 * i),
            radius + i, radius + i,
        )
    painter.restore()


HEADLINE_PX = 56
WORDMARK_HEIGHT = 56


def _draw_wordmark(painter, left: float, top: float) -> None:
    """Draw the stemma arpeggio wordmark, the logo at the end of the app's transport row."""
    for path in _WORDMARK_FONTS:
        if os.path.isfile(path):
            QFontDatabase.addApplicationFont(path)
    renderer = QSvgRenderer(_WORDMARK_SVG)
    size = renderer.defaultSize()
    width = WORDMARK_HEIGHT * size.width() / size.height()
    renderer.render(painter, QRectF(left, top, width, WORDMARK_HEIGHT))


def _text_block_height(painter, shot, font_family, text_width) -> float:
    """Height of the brand, headline, subline, and chips as compose() lays them."""
    height = WORDMARK_HEIGHT + 14.0
    headline = QFont(font_family, 1)
    headline.setPixelSize(HEADLINE_PX)
    headline.setWeight(QFont.Weight.Bold)
    painter.setFont(headline)
    height += painter.boundingRect(
        QRectF(0, 0, text_width, 400), Qt.TextFlag.TextWordWrap, shot.headline,
    ).height() + 28
    sub = QFont(font_family, 1)
    sub.setPixelSize(25)
    painter.setFont(sub)
    height += painter.boundingRect(
        QRectF(0, 0, text_width - 20, 400), Qt.TextFlag.TextWordWrap,
        shot.subline,
    ).height() + 36
    chip = QFont(font_family, 1)
    chip.setPixelSize(20)
    painter.setFont(chip)
    rows, x = 1, 0.0
    for label in shot.chips:
        width = painter.fontMetrics().horizontalAdvance(label) + 36
        if x and x + width > text_width:
            rows, x = rows + 1, 0.0
        x += width + 12
    return height + rows * 52 - 12


def compose(window_image, shot, colors, font_family):
    """Lay the window out beside the shot's headline, subline, and chips."""
    canvas = QImage(*CANVAS, QImage.Format.Format_ARGB32)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    ground = QLinearGradient(0, 0, 0, CANVAS[1])
    ground.setColorAt(0.0, QColor("#11111b"))
    ground.setColorAt(1.0, QColor(colors["base"]))
    painter.fillRect(canvas.rect(), ground)
    glow = QRadialGradient(QPointF(CANVAS[0] * 0.78, CANVAS[1] * 0.9), 900)
    accent = QColor(colors["accent"])
    glow.setColorAt(0.0, QColor(accent.red(), accent.green(), accent.blue(), 60))
    glow.setColorAt(1.0, QColor(0, 0, 0, 0))
    painter.fillRect(canvas.rect(), glow)

    left, text_width = 110, 560
    # Lay the text out once off-canvas to measure it, then center the
    # block on the window beside it.
    y = (CANVAS[1] - _text_block_height(painter, shot, font_family,
                                         text_width)) / 2
    _draw_wordmark(painter, left - 12, y)
    y += WORDMARK_HEIGHT + 14

    headline = QFont(font_family, 1)
    headline.setPixelSize(HEADLINE_PX)
    headline.setWeight(QFont.Weight.Bold)
    painter.setFont(headline)
    painter.setPen(QColor("#f4f5fb"))
    rect = QRectF(left, y, text_width, 260)
    bounds = painter.boundingRect(rect, Qt.TextFlag.TextWordWrap, shot.headline)
    painter.drawText(rect, Qt.TextFlag.TextWordWrap, shot.headline)
    y += bounds.height() + 28

    sub = QFont(font_family, 1)
    sub.setPixelSize(25)
    painter.setFont(sub)
    painter.setPen(QColor(colors["text"]))
    rect = QRectF(left, y, text_width - 20, 200)
    bounds = painter.boundingRect(rect, Qt.TextFlag.TextWordWrap, shot.subline)
    painter.drawText(rect, Qt.TextFlag.TextWordWrap, shot.subline)
    y += bounds.height() + 36

    chip = QFont(font_family, 1)
    chip.setPixelSize(20)
    painter.setFont(chip)
    x = float(left)
    for label in shot.chips:
        width = painter.fontMetrics().horizontalAdvance(label) + 36
        if x + width > left + text_width:
            x = float(left)
            y += 52
        box = QRectF(x, y, width, 40)
        painter.setPen(accent)
        painter.setBrush(QColor(accent.red(), accent.green(), accent.blue(), 28))
        painter.drawRoundedRect(box, 20, 20)
        painter.setPen(QColor("#e6e9f5"))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
        x += width + 12

    scaled = window_image.scaledToWidth(
        1130, Qt.TransformationMode.SmoothTransformation,
    )
    wx = CANVAS[0] - scaled.width() - 70
    wy = (CANVAS[1] - scaled.height()) // 2
    _shadow(painter, wx, wy, scaled.width(), scaled.height())
    clip = QPainterPath()
    clip.addRoundedRect(QRectF(wx, wy, scaled.width(), scaled.height()), 10, 10)
    painter.setClipPath(clip)
    painter.drawImage(wx, wy, scaled)
    painter.setClipping(False)
    painter.setPen(QColor(255, 255, 255, 28))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(
        QRectF(wx + 0.5, wy + 0.5, scaled.width() - 1, scaled.height() - 1),
        10, 10,
    )
    painter.end()
    return canvas


def generate(out_dir, song_dir=None, title="", artist="", data_dir=_DATA_DIR):
    """Render every shot in SHOTS into *out_dir*; return the written paths."""
    app = start_app(data_dir)

    # Deferred: src.ui is imported only after start_app() has pointed
    # LOCALAPPDATA at the private data directory.
    from src.data_paths import platform_user_data_dir
    from src.ui.styles import get_colors

    font_family = app.font().family()
    stemma_dir = platform_user_data_dir()
    if song_dir:
        library, song_id = import_song_dir(
            stemma_dir, song_dir, title or "Song", artist or "Artist",
        )
    else:
        print("  note: no --song-dir; using the generated fixture "
              "(layout checks only, not Store art)")
        library, song_id = prepare_library(stemma_dir, 6)
    setlist_id, companion_ids = populate_demo_library(library, song_id)

    os.makedirs(out_dir, exist_ok=True)
    clear_previous_set(out_dir)

    written = []
    for shot in SHOTS:
        if shot.state == "takes":
            write_takes(library.get_song(song_id).stems_path)
        size = COMPOSED_WINDOW if shot.composed else CANVAS
        settings = os.path.join(data_dir, "settings", f"{shot.name}.ini")
        window = open_window(
            app, library, stemma_dir, settings, shot.theme, size,
        )
        if shot.state == "import":
            load_song(app, window, song_id, 90.0)
            image = grab_import_over(app, window, library, stemma_dir)
        else:
            stage(
                app, window, shot, song_id,
                setlist_id=setlist_id, companion_ids=companion_ids,
            )
            image = window.grab().toImage()
        if shot.composed:
            image = compose(image, shot, get_colors(shot.theme), font_family)
        path = os.path.join(out_dir, f"{shot.name}.png")
        image.save(path)
        written.append(path)
        # Not relpath: --out may be on another drive than the repository.
        print("wrote", path)
        close_window(app, window)

    with open(os.path.join(out_dir, "captions.txt"), "w",
              encoding="utf-8") as handle:
        for shot in SHOTS:
            handle.write(f"{shot.name}.png: {shot.caption}\n")
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--song-dir", help="separated song folder to show")
    parser.add_argument("--title", default="")
    parser.add_argument("--artist", default="")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--data-dir", default=_DATA_DIR)
    args = parser.parse_args(argv)
    generate(
        os.path.abspath(args.out), args.song_dir, args.title, args.artist,
        data_dir=os.path.abspath(args.data_dir),
    )


if __name__ == "__main__":
    main()
