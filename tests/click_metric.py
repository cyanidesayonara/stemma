"""A click measure for live audio changes (#310).

A pure low tone has almost nothing above 2 kHz, so whatever an 8th-order
2 kHz high-pass finds around a change is the change's own artifact: a jump
in gain or coefficients shows up there even when the sample-to-sample step
stays small.
"""

import numpy as np
from scipy.signal import butter, sosfilt


def click_db(signal: np.ndarray, start: int, length: int, sr: int) -> float:
    """Peak high-pass residual of *signal* in ``start:start+length``, dBFS."""
    sos = butter(8, 2000, "highpass", fs=sr, output="sos")
    residual = np.abs(sosfilt(sos, signal)[start:start + length]).max()
    return float(20 * np.log10(max(residual, 1e-12)))
