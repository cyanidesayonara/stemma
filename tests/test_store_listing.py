"""Tests for Store listing-as-code helpers."""

import importlib.util
import json
import re
import struct
import zlib
from pathlib import Path

import pytest

from src.store_listing import (
    DEFAULT_LISTING_YAML,
    DEFAULT_MARKDOWN,
    DEFAULT_SCREENSHOTS,
    DEFAULT_SKELETON,
    DEFAULT_VERSION_PY,
    MAX_WHATS_NEW_LENGTH,
    REPO_ROOT,
    ListingData,
    LocalizedListing,
    StoreIdentity,
    ValidationError,
    load_listing,
    outputs_match,
    png_size,
    read_app_version,
    render_markdown,
    render_metadata_update,
    merge_submission_listing_metadata,
    parse_msstore_submission_json,
    verify_submission_listing_metadata,
    verify_submission_listing_metadata_applied,
    render_product_update,
    render_skeleton,
    tag_to_version,
    unstaged_listing_translations,
    validate_listing,
    write_outputs,
)


def _minimal_png(width: int, height: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(
        b"\x00" + bytes([0, 0, 255, 255] * width) for _ in range(height)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _data(**overrides) -> ListingData:
    base = dict(
        listing_version="2.6.0",
        short_description="Short",
        description="Desc",
        features=["Feature one"],
        search_terms=["stem"],
        whats_new={"2.6.0": "What's new in version 2.6.0\n\nNotes."},
    )
    base.update(overrides)
    return ListingData(**base)


def test_load_listing_reads_required_fields(tmp_path: Path) -> None:
    yaml_path = tmp_path / "listing.yaml"
    yaml_path.write_text(
        """
listing_version: "2.6.0"
store:
  product_id: "9P2W12L8F381"
  package_family_name: "SanttuNyknen.stemma_rt9h3xsn8gsh8"
  url: "https://apps.microsoft.com/detail/9p2w12l8f381"
  publisher_display_name: "Santtu Nykänen"
short_description: Short text
description: |
  Longer description.
features:
  - Feature one
search_terms:
  - stem separation
whats_new:
  "2.5.0": |
    What's new in version 2.5.0
  "2.6.0": |
    What's new in version 2.6.0
""".lstrip(),
        encoding="utf-8",
    )

    data = load_listing(yaml_path)

    assert data.listing_version == "2.6.0"
    assert data.short_description == "Short text"
    assert "Longer description." in data.description
    assert data.features == ["Feature one"]
    assert data.search_terms == ["stem separation"]
    assert "2.6.0" in data.whats_new
    assert data.store == StoreIdentity(
        product_id="9P2W12L8F381",
        package_family_name="SanttuNyknen.stemma_rt9h3xsn8gsh8",
        url="https://apps.microsoft.com/detail/9p2w12l8f381",
        publisher_display_name="Santtu Nykänen",
    )


def test_load_listing_rejects_null_store_fields(tmp_path: Path) -> None:
    yaml_path = tmp_path / "listing.yaml"
    yaml_path.write_text(
        """
listing_version: "2.6.0"
store:
  product_id: "9P2W12L8F381"
  package_family_name: "SanttuNyknen.stemma_rt9h3xsn8gsh8"
  url: null
  publisher_display_name: "Santtu Nykänen"
short_description: Short text
description: Desc
features:
  - Feature one
search_terms:
  - stem
whats_new:
  "2.6.0": |
    What's new in version 2.6.0
""".lstrip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="url"):
        load_listing(yaml_path)


def test_png_size_reads_ihdr(tmp_path: Path) -> None:
    path = tmp_path / "tiny.png"
    path.write_bytes(_minimal_png(8, 4))

    assert png_size(path) == (8, 4)


def test_read_app_version(tmp_path: Path) -> None:
    path = tmp_path / "version.py"
    path.write_text('__version__ = "2.6.0"\n', encoding="utf-8")
    assert read_app_version(path) == "2.6.0"


def test_validate_listing_requires_whats_new(tmp_path: Path) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    with pytest.raises(ValidationError) as exc:
        validate_listing(
            _data(whats_new={"2.5.0": "old"}),
            version="2.6.0",
            screenshots_dir=shots,
        )
    assert any("whats_new" in err for err in exc.value.errors)


def test_validate_listing_rejects_overlong_whats_new(tmp_path: Path) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    notes = "x" * (MAX_WHATS_NEW_LENGTH + 1)
    with pytest.raises(ValidationError) as exc:
        validate_listing(
            _data(whats_new={"2.6.0": notes}),
            version="2.6.0",
            screenshots_dir=shots,
        )
    assert any(
        f"exceeds {MAX_WHATS_NEW_LENGTH}" in err for err in exc.value.errors
    )


def test_validate_listing_counts_whats_new_line_breaks_as_crlf(
    tmp_path: Path,
) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    # At the limit with LF line breaks, one over it with CRLF.
    notes = "x" * (MAX_WHATS_NEW_LENGTH - 2) + "\nx"
    with pytest.raises(ValidationError) as exc:
        validate_listing(
            _data(whats_new={"2.6.0": notes}),
            version="2.6.0",
            screenshots_dir=shots,
        )
    assert any(
        f"exceeds {MAX_WHATS_NEW_LENGTH}" in err for err in exc.value.errors
    )


def test_validate_listing_accepts_whats_new_at_the_limit(
    tmp_path: Path,
) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    notes = "x" * MAX_WHATS_NEW_LENGTH
    with pytest.raises(ValidationError) as exc:
        validate_listing(
            _data(whats_new={"2.6.0": notes}),
            version="2.6.0",
            screenshots_dir=shots,
        )
    # Only the empty screenshot folder fails.
    assert not any("whats_new" in err for err in exc.value.errors)


def test_validate_listing_rejects_too_many_features(tmp_path: Path) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    with pytest.raises(ValidationError):
        validate_listing(
            _data(features=[f"f{i}" for i in range(21)]),
            version="2.6.0",
            screenshots_dir=shots,
        )


def test_validate_listing_rejects_undersized_screenshots(
    tmp_path: Path,
) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    for name in ("a.png", "b.png", "c.png"):
        (shots / name).write_bytes(_minimal_png(8, 4))
    with pytest.raises(ValidationError) as exc:
        validate_listing(
            _data(),
            version="2.6.0",
            screenshots_dir=shots,
        )
    assert any(
        "1366" in err or "screenshot" in err.lower()
        for err in exc.value.errors
    )


def test_render_markdown_marks_generated_and_includes_sections() -> None:
    text = render_markdown(_data(), release_version="2.6.0")
    assert "generated from" in text.lower()
    assert "store/listing.yaml" in text
    assert "## Short description" in text
    assert "Short" in text
    assert "## Product features" in text
    assert "Feature one" in text
    assert "What's new in version 2.6.0" in text


def test_render_skeleton_includes_package_url_placeholder() -> None:
    payload = render_skeleton(_data(), release_version="2.6.0")
    assert "packages" in payload
    assert "v2.6.0/stemma.msix" in payload["packages"][0]["packageUrl"]
    assert payload["listing"]["shortDescription"] == "Short"
    assert "productId" not in payload


def test_render_skeleton_includes_store_identity() -> None:
    identity = StoreIdentity(
        product_id="9P2W12L8F381",
        package_family_name="SanttuNyknen.stemma_rt9h3xsn8gsh8",
        url="https://apps.microsoft.com/detail/9p2w12l8f381",
        publisher_display_name="Santtu Nykänen",
    )
    payload = render_skeleton(_data(store=identity), release_version="2.6.0")
    assert payload["productId"] == "9P2W12L8F381"
    assert payload["packageFamilyName"] == identity.package_family_name
    assert payload["storeUrl"] == identity.url
    assert payload["publisherDisplayName"] == identity.publisher_display_name


def test_tag_to_version_strips_prefix() -> None:
    assert tag_to_version("v2.6.0") == "2.6.0"
    assert tag_to_version("refs/tags/v2.6.0") == "2.6.0"


def test_render_product_update_uses_release_msix_url() -> None:
    payload = render_product_update(
        _data(),
        release_version="2.6.0",
        repository="cyanidesayonara/stemma",
    )
    assert payload["packages"][0]["architectures"] == ["X64"]
    assert (
        payload["packages"][0]["packageUrl"]
        == "https://github.com/cyanidesayonara/stemma/releases/download/v2.6.0/stemma.msix"
    )


def test_packages_from_v3_7_name_the_release_run_artifact() -> None:
    """From v3.7.0 the MSIX is the Release run's stemma-msix artifact, not a
    release download (#338), so a release-asset URL would point nowhere."""
    data = _data(whats_new={"3.7.0": "What's new in version 3.7.0"})
    for package in (
        render_skeleton(data, release_version="3.7.0")["packages"][0],
        render_product_update(
            data, release_version="3.7.0", repository="cyanidesayonara/stemma",
        )["packages"][0],
    ):
        assert "packageUrl" not in package
        assert package["packageArtifact"] == {
            "workflow": "release.yml",
            "tag": "v3.7.0",
            "name": "stemma-msix",
        }


def test_releases_up_to_v3_6_keep_the_release_asset_url() -> None:
    package = render_skeleton(_data(), release_version="3.6.0")["packages"][0]
    assert package["packageUrl"].endswith("/download/v3.6.0/stemma.msix")
    assert "packageArtifact" not in package


def test_render_metadata_update_maps_listing_fields() -> None:
    payload = render_metadata_update(_data(), release_version="2.6.0")
    assert payload["language"] == "en-us"
    listing = payload["BaseListing"]
    assert listing["ShortDescription"] == "Short"
    assert listing["Description"] == "Desc"
    assert listing["Features"] == ["Feature one"]
    assert listing["Keywords"] == ["stem"]
    assert "What's new in version 2.6.0" in listing["ReleaseNotes"]


def test_parse_msstore_submission_json_repairs_multiline_strings() -> None:
    raw = """\
Retrieving Submission
{
  "Id": "1",
  "Listings": {
    "en-us": {
      "BaseListing": {
        "Description": "Line one
Line two"
      }
    }
  }
}
"""
    parsed = parse_msstore_submission_json(raw)
    assert parsed["Id"] == "1"
    assert parsed["Listings"]["en-us"]["BaseListing"]["Description"] == (
        "Line one\nLine two"
    )


def test_merge_submission_listing_metadata_updates_base_listing() -> None:
    submission = {
        "Id": "1152921505701556700",
        "Listings": {
            "en-us": {
                "BaseListing": {
                    "Description": "Old",
                    "ReleaseNotes": "Old notes",
                    "Features": ["old"],
                    "Keywords": ["old"],
                }
            }
        },
    }
    merged = merge_submission_listing_metadata(
        submission,
        _data(),
        release_version="2.6.0",
    )
    base = merged["Listings"]["en-us"]["BaseListing"]
    assert base["Description"] == "Desc"
    assert base["ShortDescription"] == "Short"
    assert base["Features"] == ["Feature one"]
    assert "What's new in version 2.6.0" in base["ReleaseNotes"]
    assert submission["Listings"]["en-us"]["BaseListing"]["Description"] == "Old"


def test_verify_submission_listing_metadata_passes_when_fields_match() -> None:
    data = _data()
    submission = merge_submission_listing_metadata(
        {
            "Listings": {
                "en-us": {
                    "BaseListing": {
                        "Description": "Old",
                        "ReleaseNotes": "Old notes",
                    }
                }
            }
        },
        data,
        release_version="2.6.0",
    )
    verify_submission_listing_metadata(
        submission,
        data,
        release_version="2.6.0",
    )


def test_verify_submission_listing_metadata_raises_on_mismatch() -> None:
    submission = {
        "Listings": {
            "en-us": {
                "BaseListing": {
                    "Description": "Wrong",
                    "ShortDescription": "Short",
                    "ReleaseNotes": "Old notes",
                    "Features": ["Feature one"],
                    "Keywords": ["stem separation"],
                }
            }
        }
    }
    with pytest.raises(ValueError, match="Description"):
        verify_submission_listing_metadata(
            submission,
            _data(),
            release_version="2.6.0",
        )


def test_verify_submission_listing_metadata_applied_normalizes_line_endings() -> None:
    expected = {
        "Listings": {
            "en-us": {
                "BaseListing": {
                    "Description": "Line one\nLine two",
                    "ShortDescription": "Short",
                    "ReleaseNotes": "Notes",
                    "Features": ["Feature one"],
                    "Keywords": ["stem separation"],
                }
            }
        }
    }
    actual = {
        "Listings": {
            "en-us": {
                "BaseListing": {
                    "Description": "Line one\r\nLine two\r\n",
                    "ShortDescription": "Short",
                    "ReleaseNotes": "Notes",
                    "Features": ["Feature one"],
                    "Keywords": ["stem separation"],
                }
            }
        }
    }
    verify_submission_listing_metadata_applied(actual, expected)


def test_verify_submission_listing_metadata_applied_raises_on_mismatch() -> None:
    expected = {
        "Listings": {
            "en-us": {
                "BaseListing": {
                    "Description": "Expected",
                    "ShortDescription": "Short",
                    "ReleaseNotes": "Notes",
                    "Features": ["Feature one"],
                    "Keywords": ["stem separation"],
                }
            }
        }
    }
    actual = {
        "Listings": {
            "en-us": {
                "BaseListing": {
                    "Description": "Different",
                    "ShortDescription": "Short",
                    "ReleaseNotes": "Notes",
                    "Features": ["Feature one"],
                    "Keywords": ["stem separation"],
                }
            }
        }
    }
    with pytest.raises(ValueError, match="Description"):
        verify_submission_listing_metadata_applied(actual, expected)


def test_build_check_detects_stale_markdown(tmp_path: Path) -> None:
    yaml_path = tmp_path / "listing.yaml"
    yaml_path.write_text(
        """
listing_version: "2.6.0"
short_description: Short text
description: |
  Longer description.
features:
  - Feature one
search_terms:
  - stem separation
whats_new:
  "2.6.0": |
    What's new in version 2.6.0

    Notes.
""".lstrip(),
        encoding="utf-8",
    )
    data = load_listing(yaml_path)
    markdown_path = tmp_path / "store-listing.md"
    skeleton_path = tmp_path / "product-update.skeleton.json"
    write_outputs(
        data,
        release_version="2.6.0",
        markdown_path=markdown_path,
        skeleton_path=skeleton_path,
    )
    assert outputs_match(
        data,
        release_version="2.6.0",
        markdown_path=markdown_path,
        skeleton_path=skeleton_path,
    )
    markdown_path.write_text(
        markdown_path.read_text(encoding="utf-8") + "\nstale\n",
        encoding="utf-8",
    )
    assert not outputs_match(
        data,
        release_version="2.6.0",
        markdown_path=markdown_path,
        skeleton_path=skeleton_path,
    )


def test_committed_store_listing_is_valid_and_fresh() -> None:
    """Smoke test real repo paths; catches listing, screenshot, and drift regressions."""
    data = load_listing(DEFAULT_LISTING_YAML)
    version = read_app_version(DEFAULT_VERSION_PY)
    validate_listing(data, version=version, screenshots_dir=DEFAULT_SCREENSHOTS)
    assert outputs_match(
        data,
        release_version=version,
        markdown_path=DEFAULT_MARKDOWN,
        skeleton_path=DEFAULT_SKELETON,
    )


@pytest.mark.parametrize("overrides, message", [
    ({"search_terms": ["x" * 31]}, "exceeds 30 chars"),
    ({"search_terms": ["one two three four"] * 6}, "24 words"),
    ({"description": "d" * 10001}, "description exceeds 10000"),
])
def test_validate_listing_enforces_partner_center_text_limits(
    tmp_path: Path, overrides, message,
) -> None:
    shots = tmp_path / "shots"
    shots.mkdir()
    with pytest.raises(ValidationError) as exc:
        validate_listing(
            _data(**overrides), version="2.6.0", screenshots_dir=shots,
        )
    assert any(message in err for err in exc.value.errors)


def test_unwrap_paragraphs_joins_wraps_and_keeps_breaks() -> None:
    """Partner Center shows newlines as-is: wrapped source lines must not
    reach it, blank-line paragraph breaks must."""
    from src.store_listing import unwrap_paragraphs

    text = "Heading\n\nOne two\n  three.\n\nFour\nfive.\n"

    assert unwrap_paragraphs(text) == "Heading\n\nOne two three.\n\nFour five."


def test_loaded_listing_has_no_wrapped_lines() -> None:
    data = load_listing(DEFAULT_LISTING_YAML)
    for text in (data.short_description, data.description,
                 *data.whats_new.values()):
        for paragraph in text.split("\n\n"):
            assert "\n" not in paragraph


def test_validate_listing_needs_five_screenshots(tmp_path: Path) -> None:
    """The v3.0 set has five shots; the gate was still at three."""
    shots = tmp_path / "shots"
    shots.mkdir()
    for index in range(4):
        (shots / f"{index}.png").write_bytes(_minimal_png(1920, 1080))
    with pytest.raises(ValidationError) as exc:
        validate_listing(_data(), version="2.6.0", screenshots_dir=shots)
    assert any("need >= 5 screenshots" in err for err in exc.value.errors)


def test_canonical_docs_agree_on_latest_stable_release_and_versions() -> None:
    app_version = read_app_version(DEFAULT_VERSION_PY)
    data = load_listing(DEFAULT_LISTING_YAML)

    manifest = (REPO_ROOT / "msix" / "AppxManifest.xml").read_text(encoding="utf-8")
    identity_match = re.search(
        r'<Identity\b[^>]*\bVersion="(\d+\.\d+\.\d+\.\d+)"',
        manifest,
    )
    assert identity_match is not None
    assert identity_match.group(1).startswith(f"{app_version}.")

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    project = (REPO_ROOT / "PROJECT.md").read_text(encoding="utf-8")
    agents = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    roadmap = (REPO_ROOT / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

    readme_ver = re.search(r"Latest stable release:\s+\*\*v(\d+\.\d+\.\d+)\*\*", readme)
    project_ver = re.search(r"Latest stable release:\s+\*\*v(\d+\.\d+\.\d+)\*\*", project)
    agents_header_ver = re.search(
        r"Latest stable release:\s+\*\*v(\d+\.\d+\.\d+)\*\*", agents,
    )
    agents_status_ver = re.search(
        r"Latest stable:\s+\*\*v(\d+\.\d+\.\d+)\*\*", agents,
    )
    roadmap_ver = re.search(r"Latest stable release:\s+\*\*v(\d+\.\d+\.\d+)\*\*", roadmap)
    changelog_ver = re.search(r"^##\s+\[v(\d+\.\d+\.\d+)\]", changelog, re.MULTILINE)

    versions = {
        "README.md": readme_ver.group(1) if readme_ver else None,
        "PROJECT.md": project_ver.group(1) if project_ver else None,
        "AGENTS.md (header)": (
            agents_header_ver.group(1) if agents_header_ver else None
        ),
        "AGENTS.md (status)": (
            agents_status_ver.group(1) if agents_status_ver else None
        ),
        "docs/ROADMAP.md": roadmap_ver.group(1) if roadmap_ver else None,
        "CHANGELOG.md": changelog_ver.group(1) if changelog_ver else None,
        "store/listing.yaml": data.listing_version,
    }
    assert all(v is not None for v in versions.values()), versions
    assert len(set(versions.values())) == 1, versions

    latest_stable = next(iter(versions.values()))
    major_minor = ".".join(latest_stable.split(".")[:2])
    section_match = re.search(
        rf"^##\s+v{re.escape(major_minor)}\b[^\n]*\n(.*?)(?=^##\s+|\Z)",
        roadmap,
        re.MULTILINE | re.DOTALL,
    )
    assert section_match is not None
    section_heading = roadmap[section_match.start():section_match.start() + 120].splitlines()[0]
    assert "(shipped)" in section_heading
    section_body = section_match.group(1).lower()
    assert "on main" not in section_body
    assert "pending acceptance" not in section_body

    assert "3.12" in project
    assert re.search(r"CI/release|CI and releases", project)


def test_default_listing_includes_catalan_and_spanish_translations() -> None:
    data = load_listing(DEFAULT_LISTING_YAML)
    assert set(data.translations) == {"ca-ES", "es-ES"}
    for lang, loc in data.translations.items():
        assert loc.short_description, lang
        assert loc.description, lang
        assert len(loc.features) == 20, lang
        assert len(loc.search_terms) == 7, lang
        assert "3.3.0" in loc.whats_new, lang
        assert len(loc.captions) == 6, lang
        for text in (loc.short_description, loc.description, *loc.whats_new.values()):
            for paragraph in text.split("\n\n"):
                assert "\n" not in paragraph


def test_validate_listing_checks_translations_limits(tmp_path: Path) -> None:
    from src.store_listing import LocalizedListing

    shots = tmp_path / "shots"
    shots.mkdir()
    for index in range(5):
        (shots / f"{index}.png").write_bytes(_minimal_png(1920, 1080))
    bad = LocalizedListing(
        short_description="Short",
        description="Long description",
        features=["Feature one"],
        search_terms=["x" * 31],
        whats_new={},
    )
    data = _data(translations={"es-ES": bad})
    with pytest.raises(ValidationError) as exc:
        validate_listing(data, version="2.6.0", screenshots_dir=shots)
    assert any("[es-ES] whats_new missing" in err for err in exc.value.errors)
    assert any("[es-ES] search term exceeds 30 chars" in err for err in exc.value.errors)


def test_merge_and_verify_submission_handles_present_translations() -> None:
    data = _es_ca_data()

    # When only en-us is in Listings, merge does not invent new locale keys.
    sub_en_only = {"Listings": {"en-us": {"BaseListing": {"Title": "stemma"}}}}
    merged_en = merge_submission_listing_metadata(
        sub_en_only, data, release_version="3.3.0",
    )
    assert list(merged_en["Listings"]) == ["en-us"]

    # When es-es is present in Listings (and ca-es is not), only en-us and es-es update.
    sub_with_es = {
        "Listings": {
            "en-us": {"BaseListing": {"Title": "stemma"}},
            "es-es": {"BaseListing": {"Title": "stemma"}},
        }
    }
    merged_es = merge_submission_listing_metadata(
        sub_with_es, data, release_version="3.3.0",
    )
    assert list(merged_es["Listings"]) == ["en-us", "es-es"]
    assert merged_es["Listings"]["es-es"]["BaseListing"]["Description"] == (
        "Descripción en español"
    )
    verify_submission_listing_metadata(
        merged_es, data, release_version="3.3.0",
    )
    verify_submission_listing_metadata_applied(merged_es, merged_es)

    # Mismatch in translated listing raises ValueError.
    broken = merge_submission_listing_metadata(
        sub_with_es, data, release_version="3.3.0",
    )
    broken["Listings"]["es-es"]["BaseListing"]["Description"] = "Old"
    with pytest.raises(ValueError, match="es-es"):
        verify_submission_listing_metadata(
            broken, data, release_version="3.3.0",
        )
    with pytest.raises(ValueError, match="es-es"):
        verify_submission_listing_metadata_applied(broken, merged_es)

    # Base-language fallback ("es" in actual submission vs "es-es" in expected/YAML).
    sub_base_es = {
        "Listings": {
            "en-us": {"BaseListing": {"Title": "stemma"}},
            "es": {"BaseListing": {"Title": "stemma"}},
        }
    }
    merged_base_es = merge_submission_listing_metadata(
        sub_base_es, data, release_version="3.3.0",
    )
    assert merged_base_es["Listings"]["es"]["BaseListing"]["Description"] == (
        "Descripción en español"
    )
    verify_submission_listing_metadata(
        merged_base_es, data, release_version="3.3.0",
    )
    verify_submission_listing_metadata_applied(merged_base_es, merged_es)


def _es_ca_data() -> ListingData:
    es = LocalizedListing(
        short_description="Corta",
        description="Descripción en español",
        features=["Función 1"],
        search_terms=["stems"],
        whats_new={"3.3.0": "Novedades 3.3.0"},
    )
    ca = LocalizedListing(
        short_description="Curta",
        description="Descripció en català",
        features=["Funció 1"],
        search_terms=["stems"],
        whats_new={"3.3.0": "Novetats 3.3.0"},
    )
    return _data(
        whats_new={"3.3.0": "What's new in version 3.3.0\n\nFaster."},
        translations={"es-ES": es, "ca-ES": ca},
    )


def test_unstaged_translations_reports_languages_the_draft_lacks() -> None:
    data = _es_ca_data()
    sub_en_only = {"Listings": {"en-us": {"BaseListing": {"Title": "stemma"}}}}
    assert unstaged_listing_translations(sub_en_only, data) == ["ca-ES", "es-ES"]


def test_unstaged_translations_empty_when_draft_has_every_language() -> None:
    data = _es_ca_data()
    sub_all = {
        "Listings": {
            "en-us": {"BaseListing": {"Title": "stemma"}},
            "es-es": {"BaseListing": {"Title": "stemma"}},
            "ca": {"BaseListing": {"Title": "stemma"}},
        }
    }
    assert unstaged_listing_translations(sub_all, data) == []


def test_merge_script_prints_a_line_per_unstaged_translation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "merge_partner_center_metadata",
        REPO_ROOT / "scripts" / "merge_partner_center_metadata.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_listing", lambda _path: _es_ca_data())

    secret = "https://example.invalid/upload?sig=SECRET"
    submission = tmp_path / "submission.json"
    submission.write_text(
        json.dumps({
            "FileUploadUrl": secret,
            "Listings": {
                "en-us": {"BaseListing": {"Title": "stemma"}},
                "es-es": {"BaseListing": {"Title": "stemma"}},
            },
        }),
        encoding="utf-8",
    )
    out = tmp_path / "merged.json"
    assert module.main([
        "--submission", str(submission),
        "--tag", "v3.3.0",
        "--out", str(out),
        "--annotate",
    ]) == 0
    printed = capsys.readouterr().out
    assert (
        "::warning::Translation ca-ES not staged: the draft has no ca-ES "
        "listing; add the language in Partner Center"
    ) in printed
    assert "es-ES not staged" not in printed
    assert secret not in printed


@pytest.mark.parametrize("version, key", [
    ("3.6", "packageUrl"),
    ("3.6.0", "packageUrl"),
    ("3.6.1", "packageArtifact"),
    ("3.10.0", "packageArtifact"),
    ("3.7.0-rc.1", "packageArtifact"),
    ("3.7.0rc1", "packageArtifact"),
])
def test_package_source_reads_the_version_numbers(version, key) -> None:
    package = render_skeleton(_data(), release_version=version)["packages"][0]
    assert key in package
