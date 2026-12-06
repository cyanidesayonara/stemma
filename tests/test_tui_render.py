"""Tests for the terminal UI's text renderings (src/tui/render.py)."""

import numpy as np
import pytest

from src.tui.render import (
    BAR_EMPTY,
    BAR_FULL,
    BLOCKS,
    column_at,
    format_clock,
    level_bar,
    peak_blocks,
    resample_peaks,
    waveform_rows,
)


@pytest.mark.parametrize("seconds, expected", [
    (0, "0:00"),
    (5.9, "0:05"),
    (65, "1:05"),
    (3725, "1:02:05"),
    (-3, "0:00"),
    (None, "-:--"),
    (float("nan"), "-:--"),
])
def test_format_clock(seconds, expected):
    assert format_clock(seconds) == expected


def test_resample_keeps_each_columns_maximum():
    peaks = np.array([0.1, 0.9, 0.2, 0.3, 0.8, 0.0], dtype=np.float32)
    assert resample_peaks(peaks, 3).tolist() == pytest.approx([0.9, 0.3, 0.8])


def test_resample_stretches_short_input_and_handles_empty():
    assert resample_peaks(np.array([0.5, 1.0]), 4).tolist() == [
        0.5, 0.5, 1.0, 1.0,
    ]
    assert resample_peaks(np.array([]), 3).tolist() == [0.0, 0.0, 0.0]
    assert resample_peaks(np.array([1.0]), 0).size == 0


def test_peak_blocks_scale_to_the_loudest_column():
    line = peak_blocks(np.array([0.0, 0.25, 0.5, 1.0]), 4)
    assert line == BLOCKS[0] + BLOCKS[2] + BLOCKS[4] + BLOCKS[8]


def test_peak_blocks_of_silence_are_blank():
    assert peak_blocks(np.zeros(10), 5) == " " * 5


def test_waveform_rows_stack_bottom_up():
    rows = waveform_rows(np.array([1.0, 0.5, 0.0]), 3, 2)
    assert len(rows) == 2
    top, bottom = rows
    # Full column: both rows full. Half: bottom full, top empty.
    assert top == BLOCKS[8] + BLOCKS[0] + BLOCKS[0]
    assert bottom == BLOCKS[8] + BLOCKS[8] + BLOCKS[0]
    assert all(len(row) == 3 for row in rows)


def test_waveform_rows_degenerate_sizes():
    assert waveform_rows(np.ones(4), 0, 3) == []
    assert waveform_rows(np.ones(4), 3, 0) == []
    assert waveform_rows(np.zeros(4), 2, 2) == ["  ", "  "]


def test_column_at():
    assert column_at(0.0, 100.0, 50) == 0
    assert column_at(50.0, 100.0, 50) == 25
    assert column_at(100.0, 100.0, 50) == 49
    assert column_at(150.0, 100.0, 50) == 49
    assert column_at(None, 100.0, 50) is None
    assert column_at(10.0, 0.0, 50) is None


def test_level_bar():
    assert level_bar(1.0, 2.0, 4) == BAR_FULL * 2 + BAR_EMPTY * 2
    assert level_bar(5.0, 2.0, 3) == BAR_FULL * 3
    assert level_bar(1.0, 0.0, 2) == BAR_EMPTY * 2
    assert level_bar(1.0, 1.0, 0) == ""
