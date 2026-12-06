"""Text renderings for the terminal UI: clocks, bars, and the waveform.

Pure functions over numbers and numpy arrays, no Textual or Qt, so they
can be tested on their own.
"""

from __future__ import annotations

import numpy as np

# Eighth blocks, quietest to loudest. Index 0 is silence.
BLOCKS = " ▁▂▃▄▅▆▇█"
BAR_FULL = "█"
BAR_EMPTY = "░"


def format_clock(seconds: float | None) -> str:
    """Return ``m:ss`` (or ``h:mm:ss``) for *seconds*; ``-:--`` for None."""
    if seconds is None or not np.isfinite(seconds):
        return "-:--"
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def resample_peaks(peaks: np.ndarray, width: int) -> np.ndarray:
    """Reduce or stretch *peaks* to *width* columns, keeping each maximum."""
    if width <= 0:
        return np.zeros(0, dtype=np.float32)
    peaks = np.asarray(peaks, dtype=np.float32)
    if peaks.size == 0:
        return np.zeros(width, dtype=np.float32)
    if peaks.size >= width:
        edges = np.linspace(0, peaks.size, width + 1).astype(np.int64)
        starts = np.minimum(edges[:-1], peaks.size - 1)
        return np.maximum.reduceat(peaks, starts).astype(np.float32)
    index = (np.arange(width) * peaks.size // width).astype(np.int64)
    return peaks[index]


def peak_blocks(peaks: np.ndarray, width: int) -> str:
    """Return a one-line block-character waveform *width* columns wide.

    Heights are relative to the loudest column, so a quiet song still
    fills the line.
    """
    columns = resample_peaks(peaks, width)
    if columns.size == 0:
        return ""
    top = float(columns.max())
    if top <= 0.0:
        return BLOCKS[0] * width
    levels = np.ceil(columns / top * (len(BLOCKS) - 1)).astype(np.int64)
    levels = np.clip(levels, 0, len(BLOCKS) - 1)
    return "".join(BLOCKS[level] for level in levels)


def waveform_rows(peaks: np.ndarray, width: int, rows: int) -> list[str]:
    """Return *rows* lines of block characters drawing *peaks* bottom-up.

    Each column is a bar whose height, in eighths of a row, follows the
    column's peak relative to the loudest one. The first line is the top.
    """
    if rows <= 0 or width <= 0:
        return []
    columns = resample_peaks(peaks, width)
    top = float(columns.max()) if columns.size else 0.0
    steps = (len(BLOCKS) - 1) * rows
    if top <= 0.0:
        heights = np.zeros(width, dtype=np.int64)
    else:
        heights = np.ceil(columns / top * steps).astype(np.int64)
        heights = np.clip(heights, 0, steps)
    per_row = len(BLOCKS) - 1
    lines = []
    for row in range(rows - 1, -1, -1):
        filled = np.clip(heights - row * per_row, 0, per_row)
        lines.append("".join(BLOCKS[level] for level in filled))
    return lines


def column_at(seconds: float | None, total: float, width: int) -> int | None:
    """Return the column *seconds* falls in, or None when off the line."""
    if seconds is None or total <= 0.0 or width <= 0:
        return None
    fraction = min(max(seconds / total, 0.0), 1.0)
    return min(int(fraction * width), width - 1)


def level_bar(value: float, maximum: float, width: int) -> str:
    """Return a filled/empty bar for *value* out of *maximum*."""
    if width <= 0:
        return ""
    if maximum <= 0.0:
        filled = 0
    else:
        filled = round(min(max(value / maximum, 0.0), 1.0) * width)
    return BAR_FULL * filled + BAR_EMPTY * (width - filled)
