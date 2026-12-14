"""itch.io page art: sizes, and the Store stills renumbered after the GIFs."""

import importlib.util
import os

import pytest
from PySide6.QtWidgets import QApplication

_SCRIPT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts", "generate_itch_art.py",
)
_spec = importlib.util.spec_from_file_location("itch_art", _SCRIPT)
art = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(art)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_cover_is_itch_cover_size(app):
    image = art.cover(app)
    assert (image.width(), image.height()) == (630, 500)


def test_header_is_banner_size(app):
    song = art._demo_song(art.DEFAULT_SONG)
    image = art.header(app, os.path.join(art.DEMO_DIR, song["id"]),
                       song["stems"])
    assert (image.width(), image.height()) == (960, 320)


def test_default_demo_song_is_cc0():
    # The art is published on itch.io with no credits line.
    assert art._demo_song(art.DEFAULT_SONG)["licence"] == "CC0 1.0"


def test_store_stills_follow_the_gifs(tmp_path):
    written = art.copy_store_stills(str(tmp_path), 3)
    names = [os.path.basename(p) for p in written]
    store = sorted(n for n in os.listdir(art.STORE_SHOTS) if n.endswith(".png"))
    assert len(names) == len(store)
    assert names[0].startswith("03_")
    assert [n.split("_", 1)[1] for n in names] == [
        n.split("_", 1)[1] for n in store
    ]


def test_envelopes_are_normalised():
    song = art._demo_song(art.DEFAULT_SONG)
    envelopes = art.stem_envelopes(
        os.path.join(art.DEMO_DIR, song["id"]), song["stems"], 40, 8.0, 10.0,
    )
    peak = max(float(e.max()) for e in envelopes.values())
    assert peak == pytest.approx(1.0)
    assert all(len(e) == 40 for e in envelopes.values())


def test_page_text_is_tracked_and_copied(tmp_path):
    written = art.copy_page_text(str(tmp_path))
    assert [os.path.basename(p) for p in written] == list(art.PAGE_TEXT_FILES)
    body = (tmp_path / "description.txt").read_text(encoding="utf-8")
    assert "chmod +x stemma-x86_64.AppImage" in body
    short = (tmp_path / "short-description.txt").read_text(encoding="utf-8")
    assert len(short.strip().splitlines()) == 1


def test_data_dir_must_be_inside_build():
    build = art._BUILD_DIR
    assert art._inside(os.path.join(build, "itch-art-data"), build)
    assert not art._inside(build, build)
    assert not art._inside(os.path.dirname(build), build)
