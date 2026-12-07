"""The website: palette held to the app, templates filled from a release."""

import ast
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


site_palette = _load("site_palette")
build_site = _load("build_site")

COLOUR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\(")

# store/listing.yaml as v2.6.0 shipped it: no store identity block
OLD_LISTING = """\
listing_version: "2.6.0"

short_description: |
  Practice any song: split it into stems, mute the part you play, slow it
  down, and loop the hard bars.

description: |
  stemma turns any song into a practice tool.

features:
  - "Split any song into vocals, drums, bass, guitar, piano, and other"

search_terms:
  - stem splitter

whats_new:
  "2.6.0": |
    What's new in version 2.6.0

    Faster 2-stem separation -- with GPU acceleration when available.
"""


def _png(path: Path, width: int, height: int) -> None:
    """Write just enough of a PNG for png_size to read."""
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
        + struct.pack(">II", width, height) + b"\x08\x02\x00\x00\x00"
    )


def _release(tmp_path: Path, *, captions: bool = True) -> Path:
    """A fake released checkout: a listing and two screenshots."""
    source = tmp_path / "rel"
    (source / "store").mkdir(parents=True)
    shutil.copy2(ROOT / "store" / "listing.yaml", source / "store")
    shots = source / "assets" / "store_listing" / "screenshots"
    shots.mkdir(parents=True)
    _png(shots / "01_one.png", 1920, 1080)
    _png(shots / "02_two.png", 1366, 768)
    if captions:
        (shots / "captions.txt").write_text(
            "02_two.png: Second & last\n01_one.png: First\n", encoding="utf-8"
        )
    return source


def _version() -> str:
    return build_site.load_listing(
        ROOT / "store" / "listing.yaml"
    ).listing_version


def test_palette_matches_the_app_themes():
    current = (ROOT / "site" / "palette.css").read_text(encoding="utf-8")
    assert current == site_palette.render(), (
        "site/palette.css is stale; run python scripts/site_palette.py"
    )


@pytest.mark.parametrize("name", ["style.css", "demo.js", "site.js"])
def test_site_sources_use_palette_variables_only(name):
    text = (ROOT / "site" / name).read_text(encoding="utf-8")
    assert COLOUR.findall(text) == []


def test_build_fills_every_block_and_links_resolve(tmp_path):
    out = tmp_path / "site"
    build_site.build(ROOT, _version(), "2026-11-19", out)
    for rel_page in ("index.html", "ca/index.html", "es/index.html"):
        page_path = out / rel_page
        page = page_path.read_text(encoding="utf-8")
        for match in build_site.BLOCK.finditer(page):
            assert match.group(3).strip(), f"{rel_page} gen:{match.group(2)} is empty"
        assert " -- " not in page
        for ref in re.findall(r'(?:src|href|srcset)="([^"#:]+)"', page):
            target = (page_path.parent / ref).resolve()
            if ref.endswith("/"):
                target = target / "index.html"
            assert target.is_file(), f"{rel_page} links a missing {ref}"
    en_page = (out / "index.html").read_text(encoding="utf-8")
    assert "November 19, 2026" in en_page
    assert "What's new in version" not in en_page
    assert (out / ".nojekyll").is_file()


def test_screenshots_follow_captions_order_with_real_sizes(tmp_path):
    out = tmp_path / "site"
    build_site.build(_release(tmp_path), _version(), "2026-11-19", out)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert page.index("02_two.png") < page.index("01_one.png")
    assert 'alt="Second &amp; last" width="1366" height="768"' in page
    assert (out / "img" / "shots" / "01_one.png").is_file()


def test_release_without_captions_lists_every_screenshot(tmp_path):
    source = _release(tmp_path, captions=False)
    assert build_site.screenshots(source) == [
        ("01_one.png", ""), ("02_two.png", ""),
    ]


def test_builds_from_an_older_release_listing(tmp_path):
    source = _release(tmp_path, captions=False)
    (source / "store" / "listing.yaml").write_text(OLD_LISTING,
                                                   encoding="utf-8")
    out = tmp_path / "site"
    build_site.build(source, "2.6.0", "2026-07-31T19:48:21Z", out)
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "Practice any song: split it into stems" in page
    assert "Faster 2-stem separation – with GPU" in page
    assert "July 31, 2026" in page
    assert 'alt="stemma screenshot: one"' in page


def test_uncaptioned_alt_text_names_the_view_and_theme():
    assert build_site.screenshot_alt("02_player_light.png") == (
        "stemma screenshot: player, light theme"
    )
    assert build_site.screenshot_alt("01_empty_dark.png") == (
        "stemma screenshot: empty, dark theme"
    )


def test_unknown_version_fails(tmp_path):
    with pytest.raises(SystemExit, match="no whats_new for 0.0.1"):
        build_site.build(ROOT, "0.0.1", "2026-11-19", tmp_path / "site")


def test_unpaired_marker_fails():
    with pytest.raises(SystemExit, match="gen:pitch"):
        build_site.check_markers(
            "index.html", "<!-- gen:pitch --> no end", ["pitch"]
        )


def test_missing_marker_fails():
    with pytest.raises(SystemExit, match="no <!-- gen:shots --> marker"):
        build_site.check_markers("index.html", "", ["shots"])


# ---- the feature cards -----------------------------------------------------

def _cards():
    return json.loads(build_site.FEATURES.read_text(encoding="utf-8"))[
        "cards"
    ]


def test_every_listed_feature_has_a_card():
    features = build_site.load_listing(
        ROOT / "store" / "listing.yaml"
    ).features
    covered = {f for card in _cards() for f in card["covers"]}
    assert set(features) <= covered, (
        "give these Store features a card in site/features.json: "
        f"{sorted(set(features) - covered)}"
    )
    html_out = build_site.feature_cards(list(features))
    assert 'class="ficon"' in html_out
    assert html_out.count("<li") == len(_cards())


def test_feature_cards_show_only_released_features():
    first = _cards()[0]
    # one of the first card's features is missing from this release
    released = first["covers"][1:] + ["A feature no card covers"]
    html_out = build_site.feature_cards(released)
    assert first["title"] not in html_out
    for feature in released:
        assert build_site._e(feature) in html_out


@pytest.mark.parametrize(
    "icon", sorted(p.name for p in build_site.FEATURE_ICONS.glob("*.svg"))
)
def test_feature_icons_use_palette_variables_only(icon):
    text = (build_site.FEATURE_ICONS / icon).read_text(encoding="utf-8")
    assert COLOUR.findall(text) == []
    assert text.startswith('<svg class="ficon"')
    assert 'aria-hidden="true"' in text
    # a filled shape with no colour class would fall back to black
    for shape in re.findall(r"<(?:circle|rect|ellipse)[^>]*>", text):
        classes = re.search(r'class="([^"]*)"', shape)
        names = classes.group(1).split() if classes else []
        assert any(n.startswith("f") or n == "ring" for n in names), shape


def test_every_card_has_an_icon():
    for card in _cards():
        assert (build_site.FEATURE_ICONS / f"{card['id']}.svg").is_file()
    assert (build_site.FEATURE_ICONS / "note.svg").is_file()


# ---- the mixer demo's songs ------------------------------------------------

DEMO = ROOT / "site" / "demo"
NOTE_NAMES = {"C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"}
# licences that allow stems (derivatives) on a page promoting a Store app:
# no NoDerivatives, no NonCommercial
ALLOWED_LICENCES = {
    "CC0 1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC BY 3.0": "https://creativecommons.org/licenses/by/3.0/",
    "CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
}


def _songs():
    return json.loads((DEMO / "songs.json").read_text(encoding="utf-8"))[
        "songs"
    ]


def test_demo_songs_are_credited_and_freely_licensed():
    songs = _songs()
    assert len(songs) >= 2
    for song in songs:
        for field in ("id", "title", "artist", "genre", "source"):
            assert song[field], f"{song.get('id')}: no {field}"
        assert ALLOWED_LICENCES.get(song["licence"]) == song["licence_url"]
        assert song["source"].startswith("https://")


def _app_order(name, module):
    """A tuple constant from the app's source, read without importing Qt."""
    text = (ROOT / module).read_text(encoding="utf-8")
    found = re.search(rf"^{name} = \(([^)]*)\)", text, re.M)
    return [ast.literal_eval(v.strip()) for v in found.group(1).split(",")
            if v.strip()]


APP_STEMS = _app_order("ALL_STEM_NAMES", "src/song_files.py")


def test_demo_songs_have_their_stems_and_overview():
    for song in _songs():
        # any of the app's stems (a 4-stem song too), in the app's order
        stems = song["stems"]
        assert len(stems) >= 2, song["id"]
        assert stems == [s for s in APP_STEMS if s in stems], song["id"]
        for stem in song["stems"]:
            path = DEMO / song["id"] / f"{stem}.mp3"
            assert path.is_file(), f"missing {path}"
            assert path.stat().st_size < 1_500_000, f"{path} is too large"
            peaks = song["peaks"][stem]
            assert len(peaks) > 100
            assert all(0 <= p <= 99 for p in peaks)


def test_every_demo_lane_has_something_playing():
    # a stem that stays silent in the clip draws an empty lane, which
    # undersells the separation the demo is there to show
    for song in _songs():
        for name, peaks in song["peaks"].items():
            assert max(peaks) >= 20, f"{song['id']}: {name} is near silent"
            busy = sum(1 for p in peaks if p >= 8) / len(peaks)
            # drums are short hits, so a busy share counts bins, not seconds
            assert busy >= 0.15, f"{song['id']}: {name} plays too little"


def test_demo_song_timings_fit_the_clip():
    for song in _songs():
        duration = song["duration"]
        assert 20 <= duration <= 60
        for key in ("beats", "downbeats"):
            times = song[key]
            assert times == sorted(times)
            assert all(0 <= t <= duration for t in times)
        for start, chord in song["chords"]:
            assert 0 <= start <= duration
            # spelled as demo.js's NOTE_NAMES, which it transposes
            assert chord == "N" or chord.rstrip("m") in NOTE_NAMES, chord


def test_every_demo_song_is_credited_on_the_built_page(tmp_path):
    out = tmp_path / "site"
    build_site.build(ROOT, _version(), "2026-11-19", out)
    page = (out / "index.html").read_text(encoding="utf-8")
    block = re.search(r"<!-- gen:credits -->(.*?)<!-- /gen:credits -->",
                      page, re.S).group(1)
    for song in _songs():
        who = song.get("credit_as") or song["artist"]
        line = next(li for li in block.splitlines()
                    if f"\u201c{song['title']}\u201d" in li)
        assert f"by {who}," in line
        assert f'<a href="{song["licence_url"]}">{song["licence"]}</a>' in line
        assert f'<a href="{song["source"]}">source</a>' in line


def test_head_carries_theme_colours_and_the_app_record(tmp_path):
    out = tmp_path / "site"
    version = _version()
    build_site.build(ROOT, version, "2026-11-19", out)
    page = (out / "index.html").read_text(encoding="utf-8")
    palette = (ROOT / "site" / "palette.css").read_text(encoding="utf-8")
    for scheme in ("dark", "light"):
        colour = re.search(
            rf'<meta name="theme-color" media="\(prefers-color-scheme: '
            rf'{scheme}\)" content="(#[0-9a-f]{{6}})">', page).group(1)
        assert f"--mantle: {colour};" in palette
    record = json.loads(re.search(
        r'<script type="application/ld\+json">(.*?)</script>', page, re.S
    ).group(1))
    assert record["@type"] == "SoftwareApplication"
    assert record["name"] == "stemma"
    assert record["softwareVersion"] == version
    assert record["applicationCategory"] == "MultimediaApplication"
    assert record["offers"]["price"] == "0"
    store = build_site.load_listing(ROOT / "store" / "listing.yaml").store
    assert record["downloadUrl"] == store.url
    assert '<link rel="apple-touch-icon" href="img/icon.png">' in page


def test_demo_speed_list_is_the_apps_presets():
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    select = re.search(r'<select data-act="speed">(.*?)</select>', page,
                       re.S).group(1)
    values = [float(v) for v in re.findall(r'value="([^"]+)"', select)]
    assert values == _app_order("SPEED_PRESETS", "src/player.py")


def test_demo_copy_is_published_with_the_site(tmp_path):
    out = tmp_path / "site"
    build_site.build(ROOT, _version(), "2026-11-19", out)
    assert (out / "stretch-worklet.js").is_file()
    assert (out / "audio" / "arpeggio.wav").is_file()
    for song in _songs():
        for stem in song["stems"]:
            assert (out / "demo" / song["id"] / f"{stem}.mp3").is_file()


def test_style_css_references_only_defined_variables():
    palette = (ROOT / "site" / "palette.css").read_text(encoding="utf-8")
    style = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    defined = set(re.findall(r"(--[a-z0-9-]+)\s*:", palette + "\n" + style))
    used = set(re.findall(r"var\(\s*(--[a-z0-9-]+)", style))
    missing = sorted(used - defined)
    assert not missing, f"undefined CSS variables in style.css: {missing}"


# ---- the demo's audio engine, run in Node -----------------------------------

NODE = shutil.which("node")
HARNESS = ROOT / "tests" / "js" / "worklet_harness.js"
WORKLET = ROOT / "site" / "stretch-worklet.js"
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _scenario(name, *extra):
    done = subprocess.run(
        [NODE, str(HARNESS), str(WORKLET), name, *map(str, extra)],
        capture_output=True, text=True, check=True, timeout=120,
    )
    return json.loads(done.stdout or "{}")


@needs_node
@pytest.mark.parametrize("speed", [0.75, 1.25])
def test_worklet_stretcher_matches_the_apps(tmp_path, speed):
    sys.path.insert(0, str(ROOT))
    from src.stretch import StreamingStretcher

    rate = 44100
    t = np.arange(rate * 3) / rate
    # Music-like: notes with harmonics, and noise. Phase locking (#227)
    # picks peaks by comparing neighbouring bins, and in a noiseless
    # sine's flat floor, 100 dB down, the two FFTs' rounding can pick
    # differently; a noise floor keeps the comparison to real peaks.
    rng = np.random.default_rng(0)
    left = 0.03 * rng.standard_normal(len(t))
    for note in [110.0, 220.0, 261.63, 329.63, 392.0]:
        for harmonic in range(1, 9):
            left += 0.05 / harmonic * np.sin(
                2 * np.pi * note * harmonic * t + rng.uniform(0, 2 * np.pi))
    right = np.roll(left, 301) * 0.9
    signal = np.stack([left, right]).astype(np.float32)
    (tmp_path / "in.f32").write_bytes(signal.tobytes())
    _scenario("stretch", tmp_path / "in.f32", tmp_path / "out.f32", speed)
    js = np.frombuffer((tmp_path / "out.f32").read_bytes(), np.float32)
    js = js.reshape(2, -1).T

    stretcher = StreamingStretcher(rate, 2)
    stretcher.set_params(speed, 0)
    frames = signal.T
    position = [0]

    def source(count):
        chunk = frames[position[0]:position[0] + count]
        start = position[0]
        position[0] += len(chunk)
        return chunk, start

    py = stretcher.read(len(js) + 1, source)
    # the JS resampler starts one sample ahead (read = 1)
    assert np.max(np.abs(js[: len(js) - 1] - py[1:len(js)])) < 1e-5


@needs_node
def test_worklet_never_boosts_when_a_loop_moves():
    """A loop dragged later, or turned back on after a wrap, never plays
    louder than the mix (the seam fade once went negative: 1238x)."""
    mix_peak = 0.48
    for step, found in _scenario("loop-moves").items():
        assert not found["nan"], step
        assert found["peak"] < mix_peak * 1.1, (step, found["peak"])


@needs_node
def test_worklet_pause_survives_a_jump_during_its_fade():
    found = _scenario("pause-in-fade")
    assert found["playingAfterPause"] is False
    assert found["heard"] == pytest.approx(3.0, abs=0.01)


@needs_node
def test_worklet_path_follows_the_last_speed_in_a_fade():
    assert _scenario("switch-in-fade")["direct"] is True


@needs_node
def test_worklet_clicks_every_beat_of_every_loop_pass():
    for speed, found in _scenario("clicks").items():
        # a 1 s loop with two beats, heard for 4 s of song time
        passes = found["wraps"] + 1
        assert found["clicks"] == passes * 2, (speed, found)


@needs_node
def test_worklet_clamps_a_loop_past_the_end():
    found = _scenario("past-the-end")
    assert found["loopB"] == found["length"]
    assert not found["direct"]["nan"]
    assert not found["stretched"]["nan"]


@needs_node
def test_worklet_stops_at_the_end_of_the_clip_without_a_loop():
    for name, found in _scenario("end").items():
        speed = float(name.removeprefix("speed"))
        assert found["ended"] == 1, speed
        assert found["wraps"] == 0, speed
        assert found["playing"] is False, speed
        # ready to play again from 0:00, and it does
        assert found["heard"] == 0, speed
        # 0.25 s of listening is 0.25 s of song at 1.0x, less when slower
        assert found["heardAfterReplay"] == pytest.approx(0.25 * speed,
                                                          abs=0.04)
        # faded out, never cut: no step like a hard stop, then silence
        assert found["step"] < 0.1, (speed, found["step"])
        assert found["tail"] == 0, speed


@needs_node
def test_worklet_loads_a_new_song_only_after_the_fade_out():
    found = _scenario("load-in-fade")
    assert found["genAtOnce"] == 1
    assert found["gen"] == 2
    assert found["playing"] is True
    assert found["stopped"] == 1
    assert found["step"] < 0.1, found["step"]


@needs_node
def test_demo_lanes_and_rows_follow_each_songs_stems():
    done = subprocess.run(
        [NODE, str(ROOT / "tests" / "js" / "demo_harness.js"),
         str(ROOT / "site" / "demo.js"), str(DEMO / "songs.json")],
        capture_output=True, text=True, check=True, timeout=60,
    )
    found = json.loads(done.stdout)
    assert found["stems"] == APP_STEMS
    assert found["presets"] == _app_order("SPEED_PRESETS", "src/player.py")
    # a 4-stem song gets four lanes and rows, in the app's order
    assert found["fourStem"] == ["vocals", "drums", "bass", "other"]
    for song in _songs():
        assert found["songs"][song["id"]] == song["stems"]
    # the Trainer steps one preset per repeat, as the app does
    assert found["trainer"] == [0.75, 0.85, 1.0]


@needs_node
@pytest.mark.parametrize("scenario, last", [
    ("switch-twice", 2),   # A playing, then B and C at once: C plays
    ("switch-back", 0),    # A playing, then B and back to A: A plays
])
def test_demo_stale_load_does_not_cancel_the_current_play(scenario, last):
    done = subprocess.run(
        [NODE, str(ROOT / "tests" / "js" / "page_harness.js"),
         str(ROOT / "site" / "demo.js"), str(DEMO / "songs.json"), scenario],
        capture_output=True, text=True, check=True, timeout=60,
    )
    found = json.loads(done.stdout)
    first = _songs()[0]["id"]
    # one load for the first play and one for the song picked last: the
    # song between them sends nothing, and nothing is loaded twice
    assert found["loads"] == [first, _songs()[last]["id"]]
    assert found["playAfterLastLoad"] is True
    assert found["pressed"] == "true"
    assert found["suspends"] == 0


@needs_node
def test_worklet_reports_carry_the_load_id():
    assert _scenario("gens")["gens"] == [1]


# ---- link previews and download stats ---------------------------------------

release_stats = _load("release_stats")


def test_link_preview_uses_absolute_urls_for_the_first_screenshot(tmp_path):
    out = tmp_path / "site"
    build_site.build(ROOT, _version(), "2026-11-19", out,
                     site_url="https://stemma.example")
    page = (out / "index.html").read_text(encoding="utf-8")
    first = build_site.screenshots(ROOT)[0][0]
    image = f"https://stemma.example/img/shots/{first}"
    assert f'<meta property="og:image" content="{image}">' in page
    assert f'<meta name="twitter:image" content="{image}">' in page
    assert '<meta name="twitter:image:alt" content="' in page
    assert '<link rel="canonical" href="https://stemma.example/">' in page
    assert (out / "img" / "shots" / first).is_file()


def test_release_stats_count_only_the_installable_downloads():
    releases = [
        {"tag_name": "v3.0.0", "published_at": "2026-11-20T10:00:00Z",
         "assets": [
             {"name": "stemma.zip", "download_count": 4},
             {"name": "stemma.msix", "download_count": 9},
             {"name": "SHA256SUMS.txt", "download_count": 50},
         ]},
        {"tag_name": "v3.0.1-beta.1", "prerelease": True,
         "published_at": "2026-11-21T10:00:00Z",
         "assets": [{"name": "stemma.zip", "download_count": 1}]},
        # v1 shipped a single stemma.exe
        {"tag_name": "v1.0.0", "published_at": "2026-03-24T10:00:00Z",
         "assets": [{"name": "stemma.exe", "download_count": 4}]},
    ]
    rows = release_stats.summarise(releases)
    assert [r["total"] for r in rows] == [13, 1, 4]
    table = release_stats.markdown(rows)
    assert "| v3.0.0 | 2026-11-20 | 4 | 9 | 0 | 13 |" in table
    assert "v3.0.1-beta.1 (prerelease)" in table
    assert "| v1.0.0 | 2026-03-24 | 0 | 0 | 4 | 4 |" in table
    assert table.endswith("| **All releases** | | 5 | 9 | 4 | **18** |")


def test_long_date_formats_catalan_and_spanish():
    assert build_site.long_date("2026-11-19", "en") == "November 19, 2026"
    assert build_site.long_date("2026-11-19", "ca") == "19 de novembre de 2026"
    assert build_site.long_date("2026-04-12", "ca") == "12 d'abril de 2026"
    assert build_site.long_date("2026-11-19", "es") == "19 de noviembre de 2026"


def test_localized_pages_render_translated_copy_and_hreflang(tmp_path):
    out = tmp_path / "site"
    build_site.build(
        ROOT, _version(), "2026-11-19", out, site_url="https://stemma.example",
    )
    ca = (out / "ca" / "index.html").read_text(encoding="utf-8")
    es = (out / "es" / "index.html").read_text(encoding="utf-8")

    assert "19 de novembre de 2026" in ca
    assert "Practica qualsevol cançó amb la banda" in ca
    assert "Cada instrument pel seu compte" in ca
    assert "Silencia la teva part i toca amb la banda" in ca
    assert "../img/shots/" in ca
    assert '<link rel="canonical" href="https://stemma.example/ca/">' in ca
    assert '<link rel="alternate" hreflang="ca" href="https://stemma.example/ca/">' in ca

    assert "19 de noviembre de 2026" in es
    assert "Practica cualquier canción con la banda" in es
    assert "Cada parte por separado" in es
    assert "Silencia tu parte y toca con la banda" in es
    assert "../img/shots/" in es
    assert '<link rel="canonical" href="https://stemma.example/es/">' in es
    assert '<link rel="alternate" hreflang="es" href="https://stemma.example/es/">' in es


def test_localized_pages_build_from_older_release_without_translations(tmp_path):
    source = _release(tmp_path, captions=False)
    (source / "store" / "listing.yaml").write_text(OLD_LISTING, encoding="utf-8")
    out = tmp_path / "site"
    build_site.build(source, "2.6.0", "2026-07-31T19:48:21Z", out)
    ca = (out / "ca" / "index.html").read_text(encoding="utf-8")
    es = (out / "es" / "index.html").read_text(encoding="utf-8")
    assert "31 de juliol de 2026" in ca
    assert "31 de julio de 2026" in es
