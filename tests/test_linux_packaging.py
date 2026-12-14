"""Tests for the Linux desktop entry and AppStream metainfo (Flathub, AppImage)."""

import configparser
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from src.version import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_ID = "io.github.cyanidesayonara.stemma"
LINUX_DIR = REPO_ROOT / "packaging" / "linux"
METAINFO = LINUX_DIR / f"{APP_ID}.metainfo.xml"
DESKTOP = LINUX_DIR / f"{APP_ID}.desktop"
SCREENSHOT_URL = re.compile(
    r"https://raw\.githubusercontent\.com/cyanidesayonara/stemma/"
    r"v(?P<tag>\d+\.\d+\.\d+)/(?P<path>assets/store_listing/screenshots/[\w.-]+\.png)"
)


def _metainfo() -> ET.Element:
    return ET.parse(METAINFO).getroot()


def _desktop_entry() -> configparser.SectionProxy:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read(DESKTOP, encoding="utf-8")
    return parser["Desktop Entry"]


def test_metainfo_id_and_launchable_match_desktop_file() -> None:
    root = _metainfo()
    assert root.findtext("id") == APP_ID
    assert root.findtext("launchable") == DESKTOP.name
    assert root.findtext("icon") == APP_ID


def test_newest_metainfo_release_is_app_version() -> None:
    releases = _metainfo().find("releases")
    assert releases is not None
    newest = releases.find("release")
    assert newest is not None
    assert newest.get("version") == __version__, (
        f"Add a <release version=\"{__version__}\"> entry at the top of "
        f"{METAINFO.relative_to(REPO_ROOT)}"
    )


def test_metainfo_screenshots_exist_in_repository() -> None:
    images = [img.text or "" for img in _metainfo().iter("image")]
    assert images
    app_version = tuple(int(part) for part in __version__.split("."))
    for url in images:
        match = SCREENSHOT_URL.fullmatch(url)
        assert match, url
        tag_version = tuple(int(part) for part in match["tag"].split("."))
        assert tag_version <= app_version, f"{url} names an unreleased tag"
        assert (REPO_ROOT / match["path"]).is_file(), url


def test_desktop_entry_uses_app_id_icon() -> None:
    entry = _desktop_entry()
    assert entry["Type"] == "Application"
    assert entry["Exec"] == "stemma"
    assert entry["Icon"] == APP_ID


def test_main_and_appimage_use_app_id() -> None:
    assert f'setDesktopFileName("{APP_ID}")' in (
        REPO_ROOT / "main.py"
    ).read_text(encoding="utf-8")
    assert f'APP_ID="{APP_ID}"' in (
        REPO_ROOT / "scripts" / "build_appimage.sh"
    ).read_text(encoding="utf-8")


def test_metainfo_links_the_tip_page() -> None:
    urls = {u.get("type"): u.text for u in _metainfo().findall("url")}
    assert urls.get("donation") == "https://ko-fi.com/santtunykanen"
