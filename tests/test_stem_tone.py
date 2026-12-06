"""Tests for per-stem pan and EQ (src/stem_tone.py, #310)."""

import numpy as np
import pytest
from scipy.signal import sosfreqz

from src.stem_tone import (
    EQ_MAX_DB,
    EQ_MIN_DB,
    HIGH_SHELF_HZ,
    LOW_SHELF_HZ,
    MID_PEAK_HZ,
    EqFilter,
    StemEq,
    clamp_db,
    clamp_pan,
    eq_sections,
    pan_gains,
    shape_stem,
)

SR = 44100


def _gain_db(sos, hz):
    _, response = sosfreqz(sos, worN=[hz], fs=SR)
    return 20 * np.log10(abs(response[0]))


@pytest.mark.parametrize("pan, expected", [
    (0.0, (1.0, 1.0)), (-1.0, (1.0, 0.0)), (1.0, (0.0, 1.0)),
    (0.5, (0.5, 1.0)), (-0.25, (1.0, 0.75)), (7.0, (0.0, 1.0)),
])
def test_pan_is_a_balance(pan, expected):
    assert pan_gains(pan) == pytest.approx(expected)


@pytest.mark.parametrize("value", [None, "x", float("nan"), float("inf")])
def test_unusable_values_are_centre_and_flat(value):
    assert clamp_pan(value) == 0.0
    assert clamp_db(value) == 0.0


def test_eq_is_clamped_and_flat_is_no_filter():
    assert StemEq.of(30, -30, 2) == StemEq(EQ_MAX_DB, EQ_MIN_DB, 2.0)
    assert StemEq().is_flat
    assert eq_sections(StemEq(), SR) is None


@pytest.mark.parametrize("band, hz, far_hz", [
    ("low", 20.0, 15000.0),
    ("high", 18000.0, 40.0),
])
def test_shelves_lift_their_end_and_leave_the_other(band, hz, far_hz):
    sos = eq_sections(StemEq(**{band: 6.0}), SR)
    assert _gain_db(sos, hz) == pytest.approx(6.0, abs=0.3)
    assert _gain_db(sos, far_hz) == pytest.approx(0.0, abs=0.3)


def test_shelves_are_half_way_at_their_corner():
    low = eq_sections(StemEq(low=12.0), SR)
    high = eq_sections(StemEq(high=12.0), SR)
    assert _gain_db(low, LOW_SHELF_HZ) == pytest.approx(6.0, abs=0.5)
    assert _gain_db(high, HIGH_SHELF_HZ) == pytest.approx(6.0, abs=0.5)


def test_mid_peaks_at_its_centre():
    sos = eq_sections(StemEq(mid=-9.0), SR)
    assert _gain_db(sos, MID_PEAK_HZ) == pytest.approx(-9.0, abs=0.1)
    assert _gain_db(sos, 20.0) == pytest.approx(0.0, abs=0.3)
    assert _gain_db(sos, 18000.0) == pytest.approx(0.0, abs=0.5)


def test_block_by_block_matches_one_pass():
    rng = np.random.default_rng(0)
    audio = rng.standard_normal((SR // 4, 2)).astype(np.float32)
    eq = StemEq(low=4.0, mid=-3.0, high=5.0)
    whole = shape_stem(audio, SR, eq=eq)
    live = EqFilter(eq, SR)
    blocks = [live.process(audio[i:i + 512]) for i in range(0, len(audio), 512)]
    assert np.allclose(np.concatenate(blocks), whole, atol=1e-4)


def test_changing_the_eq_keeps_the_state():
    live = EqFilter(StemEq(low=6.0), SR)
    tone = np.sin(np.arange(4096) * 2 * np.pi * 100 / SR)
    audio = np.stack([tone, tone], axis=1).astype(np.float32)
    first = live.process(audio[:2048])
    live.set_eq(StemEq(low=7.0))
    second = live.process(audio[2048:])
    # No jump at the seam: the step is like any other sample's.
    steps = np.abs(np.diff(np.concatenate([first, second])[:, 0]))
    assert steps[2047] < 3 * steps[:2047].max()


def test_a_flat_filter_passes_audio_through():
    live = EqFilter(StemEq(), SR)
    audio = np.ones((16, 2), dtype=np.float32)
    assert live.is_flat
    assert live.process(audio) is audio


def test_shape_stem_pans_and_widens_mono():
    stereo = np.ones((4, 2), dtype=np.float32)
    assert np.allclose(shape_stem(stereo, SR, pan=-0.5), [[1.0, 0.5]] * 4)
    assert shape_stem(stereo, SR) is not None
    mono = np.ones(4, dtype=np.float32)
    assert shape_stem(mono, SR, pan=1.0).shape == (4, 2)
    assert np.allclose(shape_stem(mono, SR, pan=1.0), [[0.0, 1.0]] * 4)
