"""Per-stem pan and three-band EQ (#310).

Pan is a stereo balance: centre leaves both channels alone, and turning it
one way fades the other channel out, so a stem keeps its own stereo image
and centre costs nothing. The EQ is three RBJ-cookbook biquads (a low
shelf, a mid peak, and a high shelf) run as one second-order-sections
filter that keeps its state from one audio block to the next, so it adds
no latency and no seams between blocks; a change glides there in small
steps, so it never clicks. A flat EQ is no filter at all.

The same functions shape the live mix (``MultiTrackPlayer``) and the
exported mix (``src/exporter.py``), so what you hear is what you export.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.signal import sosfilt

PAN_MIN = -1.0
PAN_MAX = 1.0
EQ_MIN_DB = -12.0
EQ_MAX_DB = 12.0
EQ_BANDS = ("low", "mid", "high")
# Band centres: below the vocal range, the middle of it, and the presence
# and air above it.
LOW_SHELF_HZ = 250.0
MID_PEAK_HZ = 1000.0
HIGH_SHELF_HZ = 4000.0
_SHELF_SLOPE = 1.0
_MID_Q = 0.7


def clamp_pan(pan) -> float:
    """*pan* as a number from -1 (left) to 1 (right); 0 when unusable."""
    try:
        value = float(pan)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return min(PAN_MAX, max(PAN_MIN, value))


def clamp_db(db) -> float:
    """*db* as a band gain within the EQ's range; 0 when unusable."""
    try:
        value = float(db)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    return min(EQ_MAX_DB, max(EQ_MIN_DB, value))


def pan_gains(pan: float) -> tuple[float, float]:
    """Left and right channel gains for *pan* (a stereo balance)."""
    pan = clamp_pan(pan)
    return min(1.0, 1.0 - pan), min(1.0, 1.0 + pan)


@dataclass(frozen=True)
class StemEq:
    """Band gains in dB for one stem; all zero is flat."""

    low: float = 0.0
    mid: float = 0.0
    high: float = 0.0

    @classmethod
    def of(cls, low=0.0, mid=0.0, high=0.0) -> StemEq:
        """An EQ with each band clamped to the range."""
        return cls(clamp_db(low), clamp_db(mid), clamp_db(high))

    @property
    def is_flat(self) -> bool:
        return self.low == 0.0 and self.mid == 0.0 and self.high == 0.0

    def as_list(self) -> list[float]:
        return [self.low, self.mid, self.high]


def _shelf(freq: float, db: float, sr: int, high: bool) -> np.ndarray:
    """One RBJ shelf as a second-order section ``[b0 b1 b2 1 a1 a2]``."""
    a = 10.0 ** (db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / 2.0 * math.sqrt((a + 1.0 / a) * (1.0 / _SHELF_SLOPE - 1.0) + 2.0)
    root = 2.0 * math.sqrt(a) * alpha
    sign = -1.0 if high else 1.0
    b0 = a * ((a + 1) - sign * (a - 1) * cos_w + root)
    b1 = sign * 2 * a * ((a - 1) - sign * (a + 1) * cos_w)
    b2 = a * ((a + 1) - sign * (a - 1) * cos_w - root)
    a0 = (a + 1) + sign * (a - 1) * cos_w + root
    a1 = -sign * 2 * ((a - 1) + sign * (a + 1) * cos_w)
    a2 = (a + 1) + sign * (a - 1) * cos_w - root
    return np.array([b0, b1, b2, a0, a1, a2]) / a0


def _peak(freq: float, db: float, sr: int) -> np.ndarray:
    """One RBJ peaking section ``[b0 b1 b2 1 a1 a2]``."""
    a = 10.0 ** (db / 40.0)
    w0 = 2.0 * math.pi * freq / sr
    alpha = math.sin(w0) / (2.0 * _MID_Q)
    cos_w = math.cos(w0)
    b = [1 + alpha * a, -2 * cos_w, 1 - alpha * a]
    den = [1 + alpha / a, -2 * cos_w, 1 - alpha / a]
    return np.array(b + den) / den[0]


def eq_sections(eq: StemEq, sr: int) -> np.ndarray | None:
    """The EQ as a ``(3, 6)`` second-order-sections array; None when flat."""
    if eq.is_flat or sr <= 0:
        return None
    return _all_sections(eq, sr)


# A live EQ change glides: each band moves at most this far per this many
# frames (24 dB in about 70 ms at 44.1 kHz), so even Reset from +12 dB has
# no step a listener hears as a click.
GLIDE_DB = 0.5
GLIDE_FRAMES = 64


def _step_towards(current: float, target: float) -> float:
    if abs(target - current) <= GLIDE_DB:
        return target
    return current + GLIDE_DB if target > current else current - GLIDE_DB


@lru_cache(maxsize=1024)
def _all_sections(eq: StemEq, sr: int) -> np.ndarray:
    """The three sections even for flat bands (a 0 dB band is identity).

    Cached: a glide steps through a 0.5 dB grid, so the audio thread
    mostly reuses sections instead of rebuilding them. Callers only read
    the array.
    """
    return np.vstack([
        _shelf(LOW_SHELF_HZ, eq.low, sr, high=False),
        _peak(MID_PEAK_HZ, eq.mid, sr),
        _shelf(min(HIGH_SHELF_HZ, sr * 0.45), eq.high, sr, high=True),
    ])


class EqFilter:
    """One stem's live EQ on one read path, run block by block.

    The filter state carries over between blocks, so the EQ adds no latency
    and no seams. ``target`` is set from the GUI thread (one attribute
    swap); ``process`` glides the bands to it ``GLIDE_DB`` at a time, so a
    big change, including back to flat, is smooth. Once flat and settled it
    passes audio through untouched.

    Each read path (the direct mix, each stretcher's source reader) owns its
    filters: the state is the audio that path has read, and two paths read
    different places in the song.
    """

    def __init__(self, eq: StemEq, sr: int, channels: int = 2) -> None:
        self._sr = sr
        self.target = eq
        self._current = eq
        self._sos = _all_sections(eq, sr)
        self._zi = np.zeros((3, 2, channels))

    @property
    def is_flat(self) -> bool:
        """True when flat and not gliding: audio passes through."""
        return self._current.is_flat and self.target == self._current

    def _filter(self, chunk: np.ndarray) -> np.ndarray:
        zi = self._zi
        if zi.shape[2] != chunk.shape[1]:
            zi = np.zeros((3, 2, chunk.shape[1]))
        out, self._zi = sosfilt(self._sos, chunk, axis=0, zi=zi)
        return out

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """*chunk* ``(frames, channels)`` filtered, continuing the last."""
        target = self.target
        if chunk.shape[0] == 0:
            return chunk
        if target == self._current:
            if target.is_flat:
                # Settled flat: nothing to do, and no stale state to replay
                # when a band moves again.
                self._zi = np.zeros_like(self._zi)
                return chunk
            return self._filter(chunk).astype(np.float32, copy=False)
        pieces = []
        for begin in range(0, chunk.shape[0], GLIDE_FRAMES):
            if self._current != target:
                self._current = StemEq(
                    _step_towards(self._current.low, target.low),
                    _step_towards(self._current.mid, target.mid),
                    _step_towards(self._current.high, target.high),
                )
                self._sos = _all_sections(self._current, self._sr)
            pieces.append(self._filter(chunk[begin:begin + GLIDE_FRAMES]))
        return np.concatenate(pieces).astype(np.float32, copy=False)


def shape_stem(
    audio: np.ndarray, sr: int, pan: float = 0.0, eq: StemEq | None = None,
) -> np.ndarray:
    """A whole stem with its EQ and pan applied, for export.

    Mono audio is panned by giving it two channels first.
    """
    out = np.asarray(audio, dtype=np.float32)
    sos = eq_sections(eq, sr) if eq is not None else None
    if sos is not None:
        out = sosfilt(sos, out, axis=0).astype(np.float32, copy=False)
    left, right = pan_gains(pan)
    if left == right == 1.0:
        return out
    if out.ndim == 1:
        out = np.stack([out, out], axis=1)
    elif out.shape[1] == 1:
        out = np.repeat(out, 2, axis=1)
    return out * np.array([left, right], dtype=np.float32)
