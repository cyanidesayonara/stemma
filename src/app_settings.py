"""Typed reads for stemma QSettings keys used across the app."""

from __future__ import annotations

from PySide6.QtCore import QSettings

# Re-exported so UI code keeps one import site for settings helpers.
from src.settings_store import SETTINGS_FILE_ENV, open_settings  # noqa: F401


def output_device_indices_with_output() -> frozenset[int] | None:
    """Return indices with at least one output channel, or None if query fails."""
    try:
        # Deferred: headless CLI (`separate`) reads settings without needing
        # PortAudio installed.
        import sounddevice as sd  # noqa: PLC0415

        devices = sd.query_devices()
        out: list[int] = []
        for i, dev in enumerate(devices):
            ch = int(dev.get("max_output_channels", 0) or 0)
            if ch > 0:
                out.append(i)
        return frozenset(out)
    except (OSError, ValueError, RuntimeError):
        return None


def parse_stored_output_device_index(settings: QSettings) -> int | None:
    """Read the stored PortAudio output device index without mutating settings.

    Returns ``None`` for system default (unset, empty, negative, or non-numeric).
    Does not check whether the index is still valid for the current host API.
    """
    v = settings.value("audio/output_device", -1)
    if v in (None, ""):
        return None
    try:
        i = int(v)
    except (TypeError, ValueError):
        return None
    if i < 0:
        return None
    return i


def normalize_output_device_setting(settings: QSettings) -> int | None:
    """Resolve the output device for playback: valid index, or None for default.

    If the stored index is not a current output device, it is cleared in
    *settings* (set to -1) and None is returned. Call at startup and after
    saving preferences, not when merely loading the preferences dialog.
    """
    i = parse_stored_output_device_index(settings)
    if i is None:
        return None
    valid = output_device_indices_with_output()
    if valid is not None and i not in valid:
        settings.setValue("audio/output_device", -1)
        return None
    return i


def read_output_device_index(settings: QSettings) -> int | None:
    """Same as :func:`normalize_output_device_setting` (backward-compatible name)."""
    return normalize_output_device_setting(settings)


def read_default_mp3_bitrate(settings: QSettings) -> int:
    """Return preferred MP3 export bitrate (192, 256, or 320 kbps)."""
    v = settings.value("export/mp3_bitrate", 320)
    try:
        b = int(v)
    except (TypeError, ValueError):
        return 320
    if b not in (192, 256, 320):
        return 320
    return b


def read_default_export_format(settings: QSettings) -> str:
    """Return ``wav`` or ``mp3`` for the export mix dialog default."""
    v = settings.value("export/default_format", "wav")
    if isinstance(v, str) and v.lower() in ("wav", "mp3"):
        return v.lower()
    return "wav"


# Separation models offered in Import and Preferences, in menu order: by
# stems, then quickest first (#301). Labels say what you get; the model
# names are in the hint under the list. The stem the app calls Other is
# "other" here too, never "backing".
SEPARATION_MODELS: tuple[tuple[str, str], ...] = (
    ("mdx_inst_hq3", "2 stems: vocals + other, fast"),
    ("roformer_vocals", "2 stems: vocals + other, best vocals"),
    ("scnet_small", "4 stems, fast"),
    ("htdemucs", "4 stems"),
    ("htdemucs_6s", "6 stems, adds guitar and piano"),
)
SEPARATION_MODEL_TOOLTIP = (
    "2 stems split the vocals from everything else (the Other stem); 4 stems "
    "split vocals, drums, bass, and other; 6 stems add guitar and piano. "
    "Every model uses your graphics card (GPU) when it can, and the "
    "processor otherwise."
)
# What each model gives, how long it takes, and its name. Speeds are
# relative to the standard 4 stems, which is anchored in time: measured for
# #301 on one 5:13 song with DirectML, all five in one run, twice. Absolute
# times on the same laptop GPU varied about 2x between runs (heat); the
# ratios held: 2 stems fast about 0.4x, 4 stems fast about 0.8x, 6 stems
# about 1x, best vocals about 3x.
_MODEL_DETAILS: dict[str, tuple[str, str, str]] = {
    "mdx_inst_hq3": (
        "Vocals and other.",
        "The quickest, under half the time of 4 stems.",
        "MDX-Net",
    ),
    "roformer_vocals": (
        "Vocals and other, with the cleanest vocals.",
        "Takes about three times as long as 4 stems.",
        "Mel-Band RoFormer",
    ),
    "scnet_small": (
        "Vocals, drums, bass, and other.",
        "A little quicker than the standard 4 stems.",
        "SCNet Small",
    ),
    "htdemucs": (
        "Vocals, drums, bass, and other.",
        "A minute or two for a five-minute song with a graphics card.",
        "HTDemucs",
    ),
    "htdemucs_6s": (
        "Vocals, drums, bass, guitar, piano, and other.",
        "About as long as 4 stems.",
        "HTDemucs 6-stem",
    ),
}


def separation_model_hint(model_key: str, download_mb: int = 0) -> str:
    """One line on *model_key*: its stems, speed, name, and any download.

    *download_mb* is what is still to download (0 once it is on this PC).
    """
    details = _MODEL_DETAILS.get(model_key)
    if details is None:
        return ""
    stems, speed, name = details
    hint = f"{stems} {speed} {name}"
    if download_mb > 0:
        hint += f", {download_mb} MB download"
    return hint + "."


def read_default_import_model(settings: QSettings) -> str:
    """Return the model key the import dialog starts on."""
    value = settings.value("import/default_model", "")
    if value in dict(SEPARATION_MODELS):
        return value
    # Before 3.0 only a 4-vs-6-stem choice was stored.
    if settings.value("import/default_6_stem", False, type=bool):
        return "htdemucs_6s"
    return "htdemucs"


# -- Input device helpers ---------------------------------------------------

def input_device_indices_with_input() -> frozenset[int] | None:
    """Return indices with at least one input channel, or None if query fails."""
    try:
        # Deferred: headless CLI (`separate`) reads settings without needing
        # PortAudio installed.
        import sounddevice as sd  # noqa: PLC0415

        devices = sd.query_devices()
        result: list[int] = []
        for i, dev in enumerate(devices):
            ch = int(dev.get("max_input_channels", 0) or 0)
            if ch > 0:
                result.append(i)
        return frozenset(result)
    except (OSError, ValueError, RuntimeError):
        return None


def parse_stored_input_device_index(settings: QSettings) -> int | None:
    """Read the stored PortAudio input device index without mutating settings.

    Returns ``None`` for system default (unset, empty, negative, or non-numeric).
    """
    v = settings.value("audio/input_device", -1)
    if v in (None, ""):
        return None
    try:
        i = int(v)
    except (TypeError, ValueError):
        return None
    if i < 0:
        return None
    return i


def normalize_input_device_setting(settings: QSettings) -> int | None:
    """Resolve the input device for recording: valid index, or None for default.

    If the stored index is not a current input device, it is cleared in
    *settings* (set to -1) and None is returned.
    """
    i = parse_stored_input_device_index(settings)
    if i is None:
        return None
    valid = input_device_indices_with_input()
    if valid is not None and i not in valid:
        settings.setValue("audio/input_device", -1)
        return None
    return i


def read_latency_offset_ms(settings: QSettings) -> float:
    """Return the manual recording latency compensation in milliseconds.

    Positive values shift the recording earlier (compensate for input latency).
    Clamped to -200..+200 ms.
    """
    v = settings.value("audio/latency_offset_ms", 0.0)
    try:
        ms = float(v)
    except (TypeError, ValueError):
        return 0.0
    return max(-200.0, min(200.0, ms))


def read_startup_play_sound(settings: QSettings) -> bool:
    """Return True if the startup arpeggio sound should play (default True)."""
    return bool(settings.value("startup/play_sound", True, type=bool))


def read_sync_recording_pitch(settings: QSettings) -> bool:
    """Return True if recording takes should follow the stems' pitch shift.

    Default is False — recording stems are left un-pitched so practice
    playback matches what was actually sung/played.
    """
    return bool(
        settings.value("playback/sync_recording_pitch", False, type=bool)
    )
