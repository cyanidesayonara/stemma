"""Where a separated song's audio files are, without any UI.

Shared by the terminal UI and anything else that opens a song outside the
main window. Kept free of Qt and the audio stack.
"""

from __future__ import annotations

import glob
import os

# Display and shortcut order of the stems every model can produce.
ALL_STEM_NAMES = ("vocals", "drums", "bass", "other", "guitar", "piano")

# player.RECORDING_STEM_PREFIX; importing the player here would load the
# audio stack into every caller.
_TAKE_PREFIX = "recording_take"


def source_stem_paths(stems_path: str) -> dict[str, str]:
    """Return the separated stems in *stems_path*, in display order."""
    paths: dict[str, str] = {}
    for name in ALL_STEM_NAMES:
        path = os.path.join(stems_path, f"{name}.wav")
        if os.path.isfile(path):
            paths[name] = path
    return paths


def song_stem_paths(stems_path: str) -> dict[str, str]:
    """Return every playable file of a song: its stems, then its takes.

    Empty when the song has no separated stems, since takes alone are not
    a song.
    """
    paths = source_stem_paths(stems_path)
    if not paths:
        return {}
    pattern = os.path.join(stems_path, f"{_TAKE_PREFIX}*.wav")
    for take_path in sorted(glob.glob(pattern)):
        paths[os.path.splitext(os.path.basename(take_path))[0]] = take_path
    return paths
