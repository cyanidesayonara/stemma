"""Typed reads for stemma QSettings keys used across the app."""

from __future__ import annotations

import sounddevice as sd
from PySide6.QtCore import QSettings

# Re-exported so UI code keeps one import site for settings helpers.
from src.settings_store import SETTINGS_FILE_ENV, open_settings  # noqa: F401


def output_device_indices_with_output() -> frozenset[int] | None:
    """Return indices with at least one output channel, or None if query fails."""
    try:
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


# Separation models offered in Import and Preferences, in menu order.
SEPARATION_MODELS: tuple[tuple[str, str], ...] = (
    ("htdemucs", "4-stem (vocals, drums, bass, other)"),
    ("htdemucs_6s", "6-stem (+ guitar, piano)"),
    ("mdx_inst_hq3", "2-stem fast (vocals + other)"),
    ("scnet_small", "4-stem fast (SCNet)"),
    ("roformer_vocals", "2-stem HQ (RoFormer, 443 MB)"),
)
SEPARATION_MODEL_TOOLTIP = (
    "4 and 6 stems separate every instrument; 4-stem fast (SCNet) is a "
    "compact 4-stem option; 2 stems splits the vocals from everything else "
    "(the Other stem), with RoFormer offering higher vocal quality at a "
    "larger download. All models use your GPU when available and fall back "
    "to the CPU."
)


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
