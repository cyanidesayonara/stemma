"""Store listing load/validate/render helpers (issue #134 slice 1)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import struct

import yaml

MAX_FEATURES = 20
MAX_FEATURE_LENGTH = 200
MAX_SEARCH_TERMS = 7
# Partner Center: each term up to 30 characters, 21 words across all terms.
MAX_SEARCH_TERM_LENGTH = 30
MAX_SEARCH_TERM_WORDS = 21
MAX_DESCRIPTION_LENGTH = 10000
MAX_SHORT_DESCRIPTION_LENGTH = 1000
# Partner Center's "What's new in this version" field.
MAX_WHATS_NEW_LENGTH = 1500
MIN_SCREENSHOTS = 5
MIN_SCREENSHOT_WIDTH = 1366
MIN_SCREENSHOT_HEIGHT = 768

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LISTING_YAML = REPO_ROOT / "store" / "listing.yaml"
DEFAULT_MARKDOWN = REPO_ROOT / "docs" / "store-listing.md"
DEFAULT_SKELETON = REPO_ROOT / "store" / "product-update.skeleton.json"
DEFAULT_SCREENSHOTS = REPO_ROOT / "assets" / "store_listing" / "screenshots"
DEFAULT_VERSION_PY = REPO_ROOT / "src" / "version.py"

_ANSI_ESCAPE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


@dataclass(frozen=True)
class StoreIdentity:
    """Microsoft Store product identity for Partner Center / public listing."""

    product_id: str
    package_family_name: str
    url: str
    publisher_display_name: str


@dataclass(frozen=True)
class LocalizedListing:
    """Localized Store listing copy for one non-default language."""

    short_description: str
    description: str
    features: list[str]
    search_terms: list[str]
    whats_new: dict[str, str]
    captions: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ListingData:
    listing_version: str
    short_description: str
    description: str
    features: list[str]
    search_terms: list[str]
    whats_new: dict[str, str]
    store: StoreIdentity | None = None
    translations: dict[str, LocalizedListing] = field(default_factory=dict)


def _load_store_identity(raw: dict) -> StoreIdentity | None:
    block = raw.get("store")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError("store must be a mapping")
    required = (
        "product_id",
        "package_family_name",
        "url",
        "publisher_display_name",
    )
    values: dict[str, str] = {}
    missing: list[str] = []
    for key in required:
        value = block.get(key)
        if value is None or not isinstance(value, str) or not value.strip():
            missing.append(key)
        else:
            values[key] = value.strip()
    if missing:
        raise ValueError(f"store missing fields: {', '.join(missing)}")
    return StoreIdentity(
        product_id=values["product_id"],
        package_family_name=values["package_family_name"],
        url=values["url"],
        publisher_display_name=values["publisher_display_name"],
    )


def unwrap_paragraphs(text: str) -> str:
    """Join the wrapped lines of each paragraph; keep blank-line breaks.

    listing.yaml wraps prose at about 76 columns for review. Sent as is,
    Partner Center would show those wraps as ragged line breaks.
    """
    paragraphs = re.split(r"\n[ \t]*\n", text.strip())
    return "\n\n".join(
        " ".join(line.strip() for line in paragraph.splitlines() if line.strip())
        for paragraph in paragraphs
    )


def _load_translations(raw: dict) -> dict[str, LocalizedListing]:
    block = raw.get("translations")
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise ValueError("translations must be a mapping")
    out: dict[str, LocalizedListing] = {}
    for lang, entry in block.items():
        if not isinstance(entry, dict):
            raise ValueError(f"translation {lang!r} must be a mapping")
        whats_new = entry.get("whats_new") or {}
        if not isinstance(whats_new, dict):
            raise ValueError(f"translation {lang!r} whats_new must be a mapping")
        captions_raw = entry.get("captions") or {}
        if not isinstance(captions_raw, dict):
            raise ValueError(f"translation {lang!r} captions must be a mapping")
        out[str(lang).strip()] = LocalizedListing(
            short_description=unwrap_paragraphs(str(entry.get("short_description", ""))),
            description=unwrap_paragraphs(str(entry.get("description", ""))),
            features=[str(item).strip() for item in entry.get("features") or []],
            search_terms=[str(item).strip() for item in entry.get("search_terms") or []],
            whats_new={
                str(key): unwrap_paragraphs(str(value))
                for key, value in whats_new.items()
            },
            captions={
                str(key).strip(): str(value).strip()
                for key, value in captions_raw.items()
            },
        )
    return out


def load_listing(path: str | Path) -> ListingData:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("listing YAML must be a mapping")
    whats_new = raw.get("whats_new") or {}
    if not isinstance(whats_new, dict):
        raise ValueError("whats_new must be a mapping")
    return ListingData(
        listing_version=str(raw["listing_version"]).strip(),
        short_description=unwrap_paragraphs(str(raw["short_description"])),
        description=unwrap_paragraphs(str(raw["description"])),
        features=[str(item).strip() for item in raw.get("features") or []],
        search_terms=[
            str(item).strip() for item in raw.get("search_terms") or []
        ],
        whats_new={
            str(key): unwrap_paragraphs(str(value))
            for key, value in whats_new.items()
        },
        store=_load_store_identity(raw),
        translations=_load_translations(raw),
    )


def png_size(path: str | Path) -> tuple[int, int]:
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"not a PNG: {path}")
    length = struct.unpack(">I", data[8:12])[0]
    tag = data[12:16]
    if tag != b"IHDR" or length < 8:
        raise ValueError(f"PNG missing IHDR: {path}")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def read_app_version(version_py: str | Path) -> str:
    text = Path(version_py).read_text(encoding="utf-8")
    match = re.search(
        r'^__version__\s*=\s*["\']([^"\']+)["\']',
        text,
        flags=re.MULTILINE,
    )
    if match is None:
        raise ValueError(f"could not parse __version__ from {version_py}")
    return match.group(1)


class ValidationError(Exception):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def _validate_listing_fields(
    short_description: str,
    description: str,
    features: list[str],
    search_terms: list[str],
    whats_new: dict[str, str],
    *,
    version: str,
    prefix: str = "",
) -> list[str]:
    errors: list[str] = []
    notes = whats_new.get(version, "").strip()
    if not notes:
        errors.append(f"{prefix}whats_new missing entry for version {version}")
    else:
        # Counted with CRLF line breaks, the form Partner Center hands the
        # text back in (see _normalize_listing_text), in case it enforces
        # the limit on that form.
        length = len(notes.replace("\n", "\r\n"))
        if length > MAX_WHATS_NEW_LENGTH:
            errors.append(
                f"{prefix}whats_new for {version} is {length} chars, "
                f"exceeds {MAX_WHATS_NEW_LENGTH}"
            )
    if not (1 <= len(features) <= MAX_FEATURES):
        errors.append(
            f"{prefix}features count {len(features)} not in 1..{MAX_FEATURES}"
        )
    for feature in features:
        if not feature:
            errors.append(f"{prefix}empty feature entry")
        elif len(feature) > MAX_FEATURE_LENGTH:
            errors.append(
                f"{prefix}feature exceeds {MAX_FEATURE_LENGTH} chars: {feature!r}"
            )
    if not short_description:
        errors.append(f"{prefix}short_description is empty")
    elif len(short_description) > MAX_SHORT_DESCRIPTION_LENGTH:
        errors.append(f"{prefix}short_description exceeds max length")
    if not description.strip():
        errors.append(f"{prefix}description is empty")
    elif len(description) > MAX_DESCRIPTION_LENGTH:
        errors.append(
            f"{prefix}description exceeds {MAX_DESCRIPTION_LENGTH} chars"
        )
    if not (1 <= len(search_terms) <= MAX_SEARCH_TERMS):
        errors.append(
            f"{prefix}search_terms count {len(search_terms)} "
            f"not in 1..{MAX_SEARCH_TERMS}"
        )
    for term in search_terms:
        if len(term) > MAX_SEARCH_TERM_LENGTH:
            errors.append(
                f"{prefix}search term exceeds {MAX_SEARCH_TERM_LENGTH} chars: {term!r}"
            )
    words = sum(len(term.split()) for term in search_terms)
    if words > MAX_SEARCH_TERM_WORDS:
        errors.append(
            f"{prefix}search terms use {words} words, exceeds {MAX_SEARCH_TERM_WORDS}"
        )
    return errors


def validate_listing(
    data: ListingData,
    *,
    version: str,
    screenshots_dir: str | Path,
) -> None:
    errors = _validate_listing_fields(
        data.short_description,
        data.description,
        data.features,
        data.search_terms,
        data.whats_new,
        version=version,
    )
    for lang, loc in data.translations.items():
        errors.extend(
            _validate_listing_fields(
                loc.short_description,
                loc.description,
                loc.features,
                loc.search_terms,
                loc.whats_new,
                version=version,
                prefix=f"[{lang}] ",
            )
        )

    shot_dir = Path(screenshots_dir)
    shots = sorted(shot_dir.glob("*.png")) if shot_dir.is_dir() else []
    if len(shots) < MIN_SCREENSHOTS:
        errors.append(
            f"need >= {MIN_SCREENSHOTS} screenshots, found {len(shots)}"
        )
    for shot in shots:
        try:
            width, height = png_size(shot)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if width < MIN_SCREENSHOT_WIDTH or height < MIN_SCREENSHOT_HEIGHT:
            errors.append(
                f"{shot.name} is {width}x{height}; "
                f"need >= {MIN_SCREENSHOT_WIDTH}x{MIN_SCREENSHOT_HEIGHT}"
            )
    if errors:
        raise ValidationError(errors)


def render_markdown(data: ListingData, *, release_version: str) -> str:
    """Render Partner Center paste-ready markdown from listing data."""
    whats_new = data.whats_new[release_version].strip()
    features = "\n".join(data.features)
    # Comma-separated for Partner Center paste; wrap roughly like the
    # historical hand-edited listing.
    search_terms = ", ".join(data.search_terms)
    if data.store is not None:
        store_line = (
            f"\nPublic Store listing: {data.store.url} "
            f"(product id `{data.store.product_id}`).\n"
        )
    else:
        store_line = "\n"
    localized_sections = []
    for lang, loc in data.translations.items():
        loc_whats_new = loc.whats_new.get(release_version, "").strip()
        loc_features = "\n".join(loc.features)
        loc_search = ", ".join(loc.search_terms)
        localized_sections.append(
            f"""---

## Localized listing ({lang})

### Short description ({lang})

{loc.short_description}

### Description ({lang})

{loc.description}

### What's new in this version ({lang})

{loc_whats_new}

### Product features ({lang})

{loc_features}

### Search terms ({lang})

{loc_search}
"""
        )
    localized_block = "\n".join(localized_sections)
    return f"""# Microsoft Store listing copy

Generated from `store/listing.yaml`. Edit the YAML, then run
`python scripts/build_store_listing.py` to regenerate this file.
Do not edit this markdown by hand.

This copy reflects listing content for version **{release_version}**.
{store_line}
Fields map to Partner Center as follows:

| Partner Center field | Section below |
|---|---|
| Description | [Description](#description) |
| What's new in this version | [What's new](#whats-new-in-this-version) |
| Product features (max 20, one per line) | [Product features](#product-features) |
| Short description | [Short description](#short-description) |
| Search terms | [Search terms](#search-terms) |

Assets: `assets/store_listing/` (regenerate with
`python scripts/generate_store_listing_assets.py`).
Screenshots: `assets/store_listing/screenshots/` (regenerate with
`python scripts/generate_screenshots.py`).

---

## Short description

{data.short_description}

---

## Description

{data.description}

---

## What's new in this version

{whats_new}

---

## Product features

{features}

---

## Search terms

{search_terms}

{localized_block}---

## Notes for future submissions

- Update `What's new` for every Store submission; keep the version
  number in the first line (Partner Center shows it verbatim).
- The Description avoids naming specific model versions (HTDemucs,
  MDX-Net): those change, and the Store copy should not need a rewrite
  when they do. Attribution for the models lives in the README.
- All stem separation paths (2-, 4-, and 6-stem) attempt DirectML GPU
  acceleration first and fall back to the CPU when unavailable.
"""


# The last release with stemma.msix as a GitHub Release download. Later
# releases keep it only as the Release run's stemma-msix artifact (#338).
_LAST_MSIX_RELEASE_ASSET = (3, 6, 0)


def _package_source(release_version: str, repository: str) -> dict:
    """Where Partner Center's MSIX for *release_version* comes from."""
    # Numbers only: a pre-release suffix ("3.7.0-rc.1") must not raise.
    match = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", release_version)
    if match is None:
        raise ValueError(f"not a release version: {release_version!r}")
    parts = tuple(int(part or 0) for part in match.groups())
    if parts <= _LAST_MSIX_RELEASE_ASSET:
        return {
            "packageUrl": (
                f"https://github.com/{repository}/releases/"
                f"download/v{release_version}/stemma.msix"
            ),
        }
    return {
        "packageArtifact": {
            "workflow": "release.yml",
            "tag": f"v{release_version}",
            "name": "stemma-msix",
        },
    }


def render_skeleton(data: ListingData, *, release_version: str) -> dict:
    """Render Partner Center product-update skeleton JSON payload."""
    listing: dict = {
        "shortDescription": data.short_description,
        "description": data.description,
        "features": data.features,
        "searchTerms": data.search_terms,
    }
    if release_version in data.whats_new:
        listing["whatsNew"] = data.whats_new[release_version]
    payload: dict = {
        "packages": [
            {
                **_package_source(release_version, "cyanidesayonara/stemma"),
                "languages": ["en-us"],
                "architectures": ["x64"],
                "installerParameters": "",
                "isSilentInstall": True,
            }
        ],
        "listing": listing,
    }
    if data.store is not None:
        payload["productId"] = data.store.product_id
        payload["packageFamilyName"] = data.store.package_family_name
        payload["storeUrl"] = data.store.url
        payload["publisherDisplayName"] = data.store.publisher_display_name
    return payload


def tag_to_version(tag: str) -> str:
    """Normalize a release tag (v2.6.0) to a listing version (2.6.0)."""
    trimmed = tag.strip()
    if trimmed.startswith("refs/tags/"):
        trimmed = trimmed[len("refs/tags/") :]
    if trimmed.startswith("v") or trimmed.startswith("V"):
        trimmed = trimmed[1:]
    if not trimmed:
        raise ValueError(f"empty version from tag: {tag!r}")
    return trimmed


def render_product_update(
    data: ListingData,
    *,
    release_version: str,
    repository: str = "cyanidesayonara/stemma",
) -> dict:
    """Build Partner Center product-update JSON (packages only; reference/debug)."""
    if release_version not in data.whats_new:
        raise ValueError(f"whats_new missing entry for version {release_version}")
    return {
        "packages": [
            {
                **_package_source(release_version, repository),
                "languages": ["en-us"],
                "architectures": ["X64"],
                "installerParameters": "",
                "isSilentInstall": True,
            }
        ]
    }


def render_metadata_update(
    data: ListingData,
    *,
    release_version: str,
    language: str = "en-us",
) -> dict:
    """Preview BaseListing fields applied by merge_submission_listing_metadata."""
    if release_version not in data.whats_new:
        raise ValueError(f"whats_new missing entry for version {release_version}")
    return {
        "language": language,
        "BaseListing": {
            "Description": data.description,
            "ShortDescription": data.short_description,
            "ReleaseNotes": data.whats_new[release_version],
            "Features": data.features,
            "Keywords": data.search_terms,
        },
    }


def _escape_json_string_control_chars(text: str) -> str:
    """Escape raw control characters inside JSON string literals."""
    out: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if escape:
            out.append(ch)
            escape = False
            continue
        if in_string and ch == "\\":
            out.append(ch)
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string and ord(ch) < 32:
            if ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(f"\\u{ord(ch):04x}")
            continue
        out.append(ch)
    return "".join(out)


def parse_msstore_submission_json(raw: str) -> dict:
    """Parse JSON from ``msstore submission get`` stdout.

    The CLI may emit ANSI color codes and JSON with unescaped newlines inside
    string fields (for example Description). Repair those before parsing.
    """
    cleaned = _ANSI_ESCAPE.sub("", raw)
    start = cleaned.find("{")
    if start < 0:
        raise ValueError("msstore submission output does not contain JSON")
    payload = cleaned[start:]
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        parsed = json.loads(_escape_json_string_control_chars(payload))
    if not isinstance(parsed, dict):
        raise ValueError("msstore submission JSON root must be an object")
    return parsed


def _normalize_listing_text(text: str) -> str:
    """Normalize Partner Center listing text for comparison."""
    return text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")


def _listing_field_equal(actual: object, expected: object) -> bool:
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return all(
            _normalize_listing_text(str(item)) == _normalize_listing_text(str(other))
            for item, other in zip(actual, expected, strict=True)
        )
    return _normalize_listing_text(str(actual)) == _normalize_listing_text(str(expected))


def _submission_base_listing(
    submission: dict,
    *,
    language: str,
) -> dict:
    listings = submission.get("Listings")
    if not isinstance(listings, dict):
        raise ValueError("submission JSON missing Listings object")
    lang_key = _resolve_listing_language_key(listings, language)
    base = listings[lang_key].get("BaseListing")
    if not isinstance(base, dict):
        raise ValueError(f"submission listing {lang_key!r} missing BaseListing")
    return base


def _find_listing_language_key(listings: dict, language: str) -> str | None:
    if language in listings:
        return language
    target = language.lower()
    for key in listings:
        if key.lower() == target:
            return key
    base = target.split("-", 1)[0]
    for key in listings:
        if key.lower() == base:
            return key
    return None


def _apply_listing_fields(
    base: dict,
    *,
    description: str,
    short_description: str,
    release_notes: str,
    features: list[str],
    search_terms: list[str],
) -> None:
    base["Description"] = description
    base["ShortDescription"] = short_description
    base["ReleaseNotes"] = release_notes
    base["Features"] = list(features)
    base["Keywords"] = list(search_terms)


def verify_submission_listing_metadata_applied(
    submission: dict,
    expected_submission: dict,
    *,
    language: str = "en-us",
    fields: tuple[str, ...] = (
        "Description",
        "ShortDescription",
        "ReleaseNotes",
        "Features",
        "Keywords",
    ),
) -> None:
    """Raise ValueError when GET submission listing differs from pushed payload."""
    actual_listings = submission.get("Listings")
    expected_listings = expected_submission.get("Listings")
    if not isinstance(actual_listings, dict) or not isinstance(expected_listings, dict):
        raise ValueError("submission JSON missing Listings object")
    lang_pairs: list[tuple[str, str]] = [(language, language)]
    for exp_key in expected_listings:
        if exp_key.lower() == language.lower():
            continue
        actual_key = _find_listing_language_key(actual_listings, exp_key)
        if actual_key is not None:
            lang_pairs.append((actual_key, exp_key))
    for actual_lang, exp_lang in lang_pairs:
        actual_base = _submission_base_listing(submission, language=actual_lang)
        expected_base = _submission_base_listing(
            expected_submission, language=exp_lang,
        )
        for field_name in fields:
            actual = actual_base.get(field_name)
            want = expected_base.get(field_name)
            if not _listing_field_equal(actual, want):
                raise ValueError(
                    f"submission BaseListing.{field_name} ({actual_lang}) "
                    "does not match the updateMetadata payload",
                )


def verify_submission_listing_metadata(
    submission: dict,
    data: ListingData,
    *,
    release_version: str,
    language: str = "en-us",
) -> None:
    """Raise ValueError when submission listing fields differ from YAML."""
    expected = render_metadata_update(
        data,
        release_version=release_version,
        language=language,
    )["BaseListing"]
    base = _submission_base_listing(submission, language=language)
    for field_name in (
        "Description",
        "ShortDescription",
        "ReleaseNotes",
        "Features",
        "Keywords",
    ):
        if not _listing_field_equal(base.get(field_name), expected[field_name]):
            raise ValueError(
                f"submission BaseListing.{field_name} does not match store/listing.yaml "
                f"for version {release_version}",
            )
    listings = submission.get("Listings") or {}
    for lang, loc in data.translations.items():
        if release_version not in loc.whats_new:
            continue
        lang_key = _find_listing_language_key(listings, lang)
        if lang_key is None:
            continue
        loc_base = _submission_base_listing(submission, language=lang_key)
        loc_expected = {
            "Description": loc.description,
            "ShortDescription": loc.short_description,
            "ReleaseNotes": loc.whats_new[release_version],
            "Features": loc.features,
            "Keywords": loc.search_terms,
        }
        for field_name, want in loc_expected.items():
            if not _listing_field_equal(loc_base.get(field_name), want):
                raise ValueError(
                    f"submission BaseListing.{field_name} ({lang_key}) does not match "
                    f"store/listing.yaml for version {release_version}",
                )


def unstaged_listing_translations(
    submission: dict,
    data: ListingData,
) -> list[str]:
    """Return the translation languages the submission has no listing for.

    ``merge_submission_listing_metadata`` and
    ``verify_submission_listing_metadata`` skip these languages, because
    Partner Center only accepts listings for languages added to the product.
    Callers report them so an English-only draft does not pass silently.
    """
    listings = submission.get("Listings")
    if not isinstance(listings, dict):
        raise ValueError("submission JSON missing Listings object")
    return sorted(
        lang
        for lang in data.translations
        if _find_listing_language_key(listings, lang) is None
    )


def merge_submission_listing_metadata(
    submission: dict,
    data: ListingData,
    *,
    release_version: str,
    language: str = "en-us",
) -> dict:
    """Patch msstore submission get JSON with listing fields from YAML.

    Translations whose language the submission has no listing for are left
    out; ``unstaged_listing_translations`` names them.
    """
    if release_version not in data.whats_new:
        raise ValueError(f"whats_new missing entry for version {release_version}")
    merged = copy.deepcopy(submission)
    listings = merged.get("Listings")
    if not isinstance(listings, dict):
        raise ValueError("submission JSON missing Listings object")
    lang_key = _resolve_listing_language_key(listings, language)
    entry = listings[lang_key]
    base = entry.get("BaseListing")
    if not isinstance(base, dict):
        raise ValueError(f"submission listing {lang_key!r} missing BaseListing")
    _apply_listing_fields(
        base,
        description=data.description,
        short_description=data.short_description,
        release_notes=data.whats_new[release_version],
        features=data.features,
        search_terms=data.search_terms,
    )
    for lang, loc in data.translations.items():
        if release_version not in loc.whats_new:
            continue
        loc_key = _find_listing_language_key(listings, lang)
        if loc_key is None or loc_key == lang_key:
            continue
        loc_base = listings[loc_key].get("BaseListing")
        if not isinstance(loc_base, dict):
            raise ValueError(f"submission listing {loc_key!r} missing BaseListing")
        _apply_listing_fields(
            loc_base,
            description=loc.description,
            short_description=loc.short_description,
            release_notes=loc.whats_new[release_version],
            features=loc.features,
            search_terms=loc.search_terms,
        )
    return merged


def _resolve_listing_language_key(listings: dict, language: str) -> str:
    if language in listings:
        return language
    target = language.lower()
    for key in listings:
        if key.lower() == target:
            return key
    raise ValueError(f"submission missing listing for language {language!r}")


def write_outputs(
    data: ListingData,
    *,
    release_version: str,
    markdown_path: str | Path,
    skeleton_path: str | Path,
) -> None:
    """Write generated markdown and skeleton JSON to disk."""
    markdown = render_markdown(data, release_version=release_version)
    skeleton = render_skeleton(data, release_version=release_version)
    md_path = Path(markdown_path)
    sk_path = Path(skeleton_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    sk_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8", newline="\n")
    sk_path.write_text(
        json.dumps(skeleton, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def outputs_match(
    data: ListingData,
    *,
    release_version: str,
    markdown_path: str | Path,
    skeleton_path: str | Path,
) -> bool:
    """Return True when committed outputs match a fresh render."""
    md_path = Path(markdown_path)
    sk_path = Path(skeleton_path)
    if not md_path.is_file() or not sk_path.is_file():
        return False
    expected_md = render_markdown(data, release_version=release_version)
    expected_sk = render_skeleton(data, release_version=release_version)
    actual_md = md_path.read_text(encoding="utf-8")
    try:
        actual_sk = json.loads(sk_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return actual_md == expected_md and actual_sk == expected_sk
