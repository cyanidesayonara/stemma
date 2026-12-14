"""Generate the itch.io page art: cover, header, GIFs, and screenshots.

    python scripts/generate_itch_art.py [--out DIR] [--song ID]

Writes to ``build/itch-art/`` (gitignored), which the maintainer uploads by
hand on itch.io/game/edit; itch.io has no API for page content. See
``docs/itch-page.md`` for where each file goes.

  - cover-630x500.png     itch.io's cover size: the main logo and tagline
  - header-960x320.png    the page theme's banner: wordmark and stem lanes
  - screenshots/01_*.gif  the mixer in use: mute and solo across the lanes
  - screenshots/02_*.gif  an A-B loop with the Loop Trainer stepping up
  - screenshots/03_*.png  the Microsoft Store stills, copied from
    ``assets/store_listing/screenshots/`` and renumbered after the GIFs
  - short-description.txt and description.txt, copied from ``store/itch/``
    where the page text is kept and edited

The GIFs render the real MainWindow offscreen, like
``generate_screenshots.py``, on a song from the website's demo
(``site/demo/<id>/``; the default is CC0). The playhead is moved by seeking,
so no audio device is needed. ffmpeg encodes them (on PATH, or bundled).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402

from scripts.generate_screenshots import (  # noqa: E402
    _WORDMARK_FONTS,
    _WORDMARK_SVG,
    clear_focus,
    import_song_dir,
    show_current_chord,
    sync_metronome,
)
from scripts.generate_store_listing_assets import MAIN_SVG, ink_bounds  # noqa: E402
from scripts.qt_capture import pump  # noqa: E402
from scripts.render_ui_review import (  # noqa: E402
    close_window,
    load_song,
    open_window,
    start_app,
    wait_for_detection,
)
from src.audio_io import ffmpeg_exe  # noqa: E402
from src.ui.styles import DARK_COLORS, STEM_COLORS_DARK  # noqa: E402

DEFAULT_OUT = os.path.join(_ROOT, "build", "itch-art")
DEMO_DIR = os.path.join(_ROOT, "site", "demo")
STORE_SHOTS = os.path.join(_ROOT, "assets", "store_listing", "screenshots")
PAGE_TEXT_DIR = os.path.join(_ROOT, "store", "itch")
PAGE_TEXT_FILES = ("short-description.txt", "description.txt")
_BUILD_DIR = os.path.join(_ROOT, "build")
DEFAULT_SONG = "makes-shift-salvation"
_DATA_DIR = os.path.join(_ROOT, "build", "itch-art-data")

TAGLINE = "Practice any song with the band."
COVER_SUBLINE = "Stem separation on your PC  |  Windows and Linux"
HEADER_SUBLINE = "Split a song into stems. Mute your part. Play along."

# The window the GIFs show, cropped to the player side and scaled down.
GIF_WINDOW = (1280, 760)
GIF_WIDTH = 900
GIF_FPS = 10
CAPTION_BAND = 44
STEM_ORDER = ("vocals", "drums", "bass", "other", "guitar", "piano")


def _color(name: str) -> QColor:
    return QColor(DARK_COLORS[name])


def _register_wordmark_fonts() -> None:
    # Deferred: QFontDatabase needs the application object first.
    from PySide6.QtGui import QFontDatabase

    for path in _WORDMARK_FONTS:
        if os.path.isfile(path):
            QFontDatabase.addApplicationFont(path)


def _ui_font(app, pixels: int, bold: bool = False) -> QFont:
    font = QFont(app.font().family(), 1)
    font.setPixelSize(pixels)
    if bold:
        font.setWeight(QFont.Weight.DemiBold)
    return font


def _blank(width: int, height: int) -> QImage:
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(_color("base"))
    return image


def _render_svg_centered(path: str, width: int, height: int, span: float,
                         center_y: float) -> QImage:
    """*path* spanning *span* of the width, its ink centred on *center_y*."""
    renderer = QSvgRenderer(path)
    view = renderer.viewBoxF()
    logo_w = width * span
    logo_h = logo_w * view.height() / view.width()
    rect = QRectF((width - logo_w) / 2, 0, logo_w, logo_h)

    def paint(target: QRectF) -> QImage:
        image = _blank(width, height)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(painter, target)
        painter.end()
        return image

    left, top, right, bottom = ink_bounds(paint(rect))
    dx = width / 2 - (left + right + 1) / 2
    dy = center_y - (top + bottom + 1) / 2
    return paint(rect.translated(dx, dy))


def cover(app) -> QImage:
    """630x500: the main logo over the tagline, on the dark theme's base."""
    width, height = 630, 500
    image = _render_svg_centered(MAIN_SVG, width, height, 0.86, 200)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setFont(_ui_font(app, 30, bold=True))
    painter.setPen(_color("text"))
    painter.drawText(QRectF(0, 372, width, 44),
                     Qt.AlignmentFlag.AlignCenter, TAGLINE)
    painter.setFont(_ui_font(app, 18))
    painter.setPen(_color("subtext"))
    painter.drawText(QRectF(0, 420, width, 30),
                     Qt.AlignmentFlag.AlignCenter, COVER_SUBLINE)
    painter.end()
    return image


def stem_envelopes(song_dir: str, stems, bins: int,
                   start_s: float, seconds: float) -> dict[str, np.ndarray]:
    """Peak level per bin for each stem, scaled to the loudest stem."""
    envelopes = {}
    for name in stems:
        data, sr = sf.read(os.path.join(song_dir, f"{name}.mp3"),
                           dtype="float32", always_2d=True)
        mono = np.abs(data.mean(axis=1))
        clip = mono[int(start_s * sr):int((start_s + seconds) * sr)]
        usable = len(clip) // bins * bins
        envelopes[name] = clip[:usable].reshape(bins, -1).max(axis=1)
    peak = max(float(e.max()) for e in envelopes.values()) or 1.0
    return {name: e / peak for name, e in envelopes.items()}


def header(app, song_dir: str, stems) -> QImage:
    """960x320: the arpeggio wordmark beside one lane per stem.

    The lanes are the demo song's real stem levels, drawn as the app's
    waveform draws them; the guitar lane is dimmed, as a muted stem is.
    """
    width, height = 960, 320
    image = _blank(width, height)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    renderer = QSvgRenderer(_WORDMARK_SVG)
    view = renderer.viewBoxF()
    mark_w = 360
    mark_h = mark_w * view.height() / view.width()
    text_h = 56
    # The wordmark and two lines of text, centred as one block.
    mark_top = (height - (mark_h + 18 + text_h)) / 2
    renderer.render(painter, QRectF(40, mark_top, mark_w, mark_h))
    painter.setFont(_ui_font(app, 19))
    painter.setPen(_color("text"))
    painter.drawText(QRectF(52, mark_top + mark_h + 18, 360, text_h),
                     int(Qt.TextFlag.TextWordWrap), HEADER_SUBLINE)

    left, right, top, bottom = 440, width - 36, 40, height - 40
    lanes = [s for s in STEM_ORDER if s in stems]
    lane_h = (bottom - top) / len(lanes)
    bar_w, gap = 3.0, 2.0
    bins = int((right - left - 64) // (bar_w + gap))
    envelopes = stem_envelopes(song_dir, lanes, bins, 8.0, 20.0)
    label_font = _ui_font(app, 12)
    hairline = QColor(_color("surface1"))
    for i, name in enumerate(lanes):
        y0 = top + i * lane_h
        mid = y0 + lane_h / 2
        color = QColor(STEM_COLORS_DARK[name])
        if name == "guitar":
            color.setAlpha(70)
        painter.setPen(_color("subtext") if name != "guitar"
                       else QColor(_color("surface2")))
        painter.setFont(label_font)
        painter.drawText(QRectF(left, y0, 60, lane_h),
                         Qt.AlignmentFlag.AlignVCenter, name.capitalize())
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for j, level in enumerate(envelopes[name]):
            h = max(1.0, float(level) * (lane_h - 8))
            x = left + 64 + j * (bar_w + gap)
            painter.drawRect(QRectF(x, mid - h / 2, bar_w, h))
        if i:
            painter.setPen(hairline)
            painter.drawLine(QRectF(left, y0, 1, 1).topLeft(),
                             QRectF(right, y0, 1, 1).topLeft())
    painter.end()
    return image


def _demo_song(song_id: str) -> dict:
    with open(os.path.join(DEMO_DIR, "songs.json"), encoding="utf-8") as fh:
        songs = json.load(fh)["songs"]
    for song in songs:
        if song["id"] == song_id:
            return song
    raise SystemExit(f"{song_id}: not in site/demo/songs.json")


def stems_as_wav(song_dir: str, stems, out_dir: str) -> str:
    """Decode the demo's MP3 stems to WAV, which the library import expects."""
    os.makedirs(out_dir, exist_ok=True)
    for name in stems:
        data, sr = sf.read(os.path.join(song_dir, f"{name}.mp3"),
                           dtype="float32", always_2d=True)
        sf.write(os.path.join(out_dir, f"{name}.wav"), data, sr)
    return out_dir


def _frame(app, window, caption: str) -> QImage:
    """The player side of the window, scaled, over a caption band."""
    pump(app, 0.03)
    shot = window._player_controls.grab().toImage().scaledToWidth(
        GIF_WIDTH, Qt.TransformationMode.SmoothTransformation,
    )
    image = QImage(shot.width(), shot.height() + CAPTION_BAND,
                   QImage.Format.Format_ARGB32)
    image.fill(_color("mantle"))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.drawImage(0, 0, shot)
    painter.setPen(_color("surface1"))
    painter.drawLine(0, shot.height(), shot.width(), shot.height())
    painter.setFont(_ui_font(app, 17, bold=True))
    painter.setPen(_color("text"))
    painter.drawText(QRectF(20, shot.height(), shot.width() - 40, CAPTION_BAND),
                     int(Qt.AlignmentFlag.AlignVCenter), caption)
    painter.end()
    return image


def _set_row(window, name: str, *, mute=None, solo=None) -> None:
    row = window._player_controls._stem_rows.get(name)
    if row is None:
        return
    if mute is not None and row._mute_btn.isChecked() != mute:
        row._mute_btn.click()
    if solo is not None and row._solo_btn.isChecked() != solo:
        row._solo_btn.click()


def mixer_frames(app, window, stems) -> list[QImage]:
    """Mute one part, solo another, then bring the band back."""
    player = window._player
    controls = window._player_controls
    if controls._loop_toggle_btn.isChecked():
        controls._loop_toggle_btn.click()
    part = "guitar" if "guitar" in stems else "other"
    rhythm = [s for s in ("drums", "bass") if s in stems]
    steps = [
        ("All six stems playing" if len(stems) == 6
         else "Every stem playing", {}),
        (f"Mute the {part}: your part, your playing",
         {part: {"mute": True}}),
        ("Solo the rhythm section to lock in",
         {part: {"mute": False}, **{s: {"solo": True} for s in rhythm}}),
        ("Back to the full band",
         {s: {"solo": False} for s in rhythm}),
    ]
    position = 6.0
    frames = []
    for caption, changes in steps:
        for name, change in changes.items():
            _set_row(window, name, **change)
        clear_focus(app)
        for _ in range(int(GIF_FPS * 2.2)):
            player.seek(position)
            show_current_chord(window)
            frames.append(_frame(app, window, caption))
            position += 1.0 / GIF_FPS
    return frames


def loop_frames(app, window, beats) -> list[QImage]:
    """An A-B loop over two bars, the Loop Trainer speeding up each pass."""
    player = window._player
    controls = window._player_controls
    rack = controls.practice_rack
    downbeats = [b for b in beats if b >= 10.0]
    loop_a, loop_b = downbeats[0], downbeats[2]
    player.seek(loop_a)
    pump(app, 0.1)
    controls._loop_a_btn.click()
    player.seek(loop_b)
    pump(app, 0.1)
    controls._loop_b_btn.click()
    if not controls._loop_toggle_btn.isChecked():
        controls._loop_toggle_btn.click()
    rack._trainer_check.setChecked(True)
    # Setting a loop re-runs key and tempo on the loop region: wait for it,
    # or the looping GIF flips from "detecting" to a result every cycle.
    pump(app, 0.3)
    wait_for_detection(app, controls, 30.0)
    frames = []
    for speed in (0.75, 0.85, 1.0):
        index = rack.speed_combo.findData(speed)
        if index >= 0:
            rack.speed_combo.setCurrentIndex(index)
        pump(app, 0.4)
        clear_focus(app)
        caption = (f"A-B loop over two bars, Loop Trainer at {speed:g}x"
                   if speed < 1.0 else "Full tempo: the Loop Trainer is done")
        position = loop_a
        while position < loop_b:
            player.seek(position)
            show_current_chord(window)
            frames.append(_frame(app, window, caption))
            # A GIF frame is 1/GIF_FPS s; the song moves at the loop speed,
            # sped up 2x so a pass fits in a couple of seconds.
            position += 2.0 * speed / GIF_FPS
    return frames


def encode_gif(frames: list[QImage], path: str) -> None:
    """Write *frames* as a looping GIF with one palette for the clip."""
    ffmpeg = ffmpeg_exe()
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found: install it or put it on PATH")
    with tempfile.TemporaryDirectory() as tmp:
        for i, frame in enumerate(frames):
            frame.save(os.path.join(tmp, f"f{i:04d}.png"))
        graph = ("split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];"
                 "[b][p]paletteuse=dither=none")
        subprocess.run(
            [ffmpeg, "-loglevel", "error", "-y", "-framerate", str(GIF_FPS),
             "-i", os.path.join(tmp, "f%04d.png"), "-filter_complex", graph,
             "-loop", "0", path],
            check=True,
        )


def render_gifs(app, song: dict, out_dir: str, data_dir: str) -> list[str]:
    """Both GIFs, from a private library holding the demo song."""
    # Deferred: src.data_paths reads LOCALAPPDATA, which start_app() set.
    from src.data_paths import platform_user_data_dir

    stems = song["stems"]
    wav_dir = stems_as_wav(os.path.join(DEMO_DIR, song["id"]), stems,
                           os.path.join(data_dir, "song"))
    stemma_dir = platform_user_data_dir()
    library, song_id = import_song_dir(stemma_dir, wav_dir, song["title"],
                                       song["artist"])
    written = []
    jobs = (
        ("01_mute_and_solo.gif", lambda w: mixer_frames(app, w, stems)),
        ("02_ab_loop_trainer.gif",
         lambda w: loop_frames(app, w, song["downbeats"])),
    )
    for name, make in jobs:
        settings = os.path.join(data_dir, "settings", f"{name}.ini")
        window = open_window(app, library, stemma_dir, settings, "dark",
                             GIF_WINDOW)
        load_song(app, window, song_id, 90.0)
        # A 40 s demo clip is too short for sections: the ruler would only
        # say "No clear sections found".
        if window._section_ruler_action.isChecked():
            window._section_ruler_action.setChecked(False)
        sync_metronome(window)
        frames = make(window)
        path = os.path.join(out_dir, name)
        encode_gif(frames, path)
        written.append(path)
        print("wrote", path, f"({len(frames)} frames)")
        close_window(app, window)
    return written


def copy_store_stills(out_dir: str, first_number: int) -> list[str]:
    """The Store screenshots, renumbered to follow the GIFs."""
    names = sorted(n for n in os.listdir(STORE_SHOTS) if n.endswith(".png"))
    written = []
    for offset, name in enumerate(names):
        stem = name.split("_", 1)[1]
        target = os.path.join(out_dir, f"{first_number + offset:02d}_{stem}")
        shutil.copy2(os.path.join(STORE_SHOTS, name), target)
        written.append(target)
        print("wrote", target)
    return written


def copy_page_text(out_dir: str) -> list[str]:
    """The page text from ``store/itch/``, next to the art it goes with."""
    written = []
    for name in PAGE_TEXT_FILES:
        target = os.path.join(out_dir, name)
        shutil.copy2(os.path.join(PAGE_TEXT_DIR, name), target)
        written.append(target)
        print("wrote", target)
    return written


def _inside(path: str, parent: str) -> bool:
    path, parent = os.path.normcase(path), os.path.normcase(parent)
    try:
        return os.path.commonpath([path, parent]) == parent and path != parent
    except ValueError:  # different drives
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--song", default=DEFAULT_SONG,
                        help="demo song id from site/demo/songs.json")
    parser.add_argument("--data-dir", default=_DATA_DIR)
    parser.add_argument("--no-gifs", action="store_true",
                        help="skip the GIFs (cover, header, stills only)")
    args = parser.parse_args(argv)

    out_dir = os.path.abspath(args.out)
    shots_dir = os.path.join(out_dir, "screenshots")
    if os.path.isdir(shots_dir):
        shutil.rmtree(shots_dir)
    os.makedirs(shots_dir)
    data_dir = os.path.abspath(args.data_dir)
    if os.path.isdir(data_dir):
        # Throwaway library and settings; never delete outside build/.
        if not _inside(data_dir, _BUILD_DIR):
            raise SystemExit(f"{data_dir}: --data-dir must be under build/")
        shutil.rmtree(data_dir)

    app = start_app(data_dir)
    _register_wordmark_fonts()
    song = _demo_song(args.song)
    song_dir = os.path.join(DEMO_DIR, song["id"])

    cover(app).save(os.path.join(out_dir, "cover-630x500.png"))
    print("wrote", os.path.join(out_dir, "cover-630x500.png"))
    header(app, song_dir, song["stems"]).save(
        os.path.join(out_dir, "header-960x320.png"))
    print("wrote", os.path.join(out_dir, "header-960x320.png"))

    copy_page_text(out_dir)
    gifs = [] if args.no_gifs else render_gifs(app, song, shots_dir, data_dir)
    copy_store_stills(shots_dir, len(gifs) + 1 if gifs else 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
