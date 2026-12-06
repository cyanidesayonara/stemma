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


def _sine(seconds=1.0, hz=80.0, amplitude=0.25):
    t = np.arange(int(SR * seconds)) / SR
    tone = amplitude * np.sin(2 * np.pi * hz * t)
    return np.stack([tone, tone], axis=1).astype(np.float32)


def _largest_step(live, audio, change_at, new_eq, block=512):
    """Run *audio* through *live* in blocks, switching to *new_eq* at
    *change_at*; return the largest sample step after the change and the
    largest one in the settled stretch before it."""
    out = []
    for begin in range(0, len(audio), block):
        if begin == change_at:
            live.target = new_eq
        out.append(live.process(audio[begin:begin + block]))
    left = np.concatenate(out)[:, 0]
    steps = np.abs(np.diff(left))
    return steps[change_at - 1:].max(), steps[change_at // 2:change_at - 1].max()


@pytest.mark.parametrize("start_eq, new_eq", [
    (StemEq(low=12.0), StemEq()),  # Reset, or double-click to centre
    (StemEq(low=12.0), StemEq(low=-12.0)),
    (StemEq(low=12.0), StemEq(low=1.0)),
    (StemEq(), StemEq(low=12.0)),
])
def test_big_changes_glide_without_a_click(start_eq, new_eq):
    audio = _sine()
    change_at = 512 * 40
    after, before = _largest_step(EqFilter(start_eq, SR), audio, change_at, new_eq)
    # No step larger than the louder of the two settings makes on its own.
    settled = max(before, _largest_step(
        EqFilter(new_eq, SR), audio, change_at, new_eq,
    )[1])
    assert after <= 1.05 * settled


def test_a_change_glides_to_its_target_and_flat_settles():
    live = EqFilter(StemEq(low=12.0), SR)
    live.target = StemEq()
    audio = _sine(0.2)
    first = live.process(audio[:512])
    assert not live.is_flat  # 512 frames moves 4 dB of the 12
    live.process(audio[512:])  # well past the ~70 ms glide
    assert live.is_flat
    assert live.process(audio[:16]) is audio[:16] or np.array_equal(
        live.process(audio[:16]), audio[:16],
    )
    assert not np.allclose(first, audio[:512])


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
