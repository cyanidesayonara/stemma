"""SCNet 4-stem separation engine (ONNX Runtime, DirectML-accelerated).

Runs SCNet Small (``scnet_small_T476_f16w.onnx``, MIT) to separate a stereo
mix into ``drums``, ``bass``, ``other``, and ``vocals`` stems.

The ONNX graph maps a spectrogram chunk to four stem spectrograms:
    input  [1, 4, 2049, 476]   -- (L.re, L.im, R.re, R.im) x freq x time
    output [1, 16, 2049, 476]  -- [drums, bass, other, vocals] x [L, R] x [re, im]

STFT and iSTFT run outside the graph via ``src/stft_utils.py`` (``n_fft=4096``,
``hop_length=1024``, 44.1 kHz) with SCNet's own conventions: a rectangular
window, reflect padding, and ``normalized=True`` scaling (see
``STFT_WINDOW``). On DirectML, ``src/htdemucs_dml.py`` rewrites
SCNet's 21 GLU ``Split`` nodes to ``Slice`` nodes in a cached ``.dml.onnx``
sidecar so GPU execution matches CPU output.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import soundfile as sf
import soxr
from PySide6.QtCore import QThread, Signal

from src.audio_io import read_audio
from src.htdemucs_dml import is_dml_patchable_model_path, prepare_dml_model_path
from src.import_messages import ModelDamagedError, describe_error
from src.model_manager import discard_model_files
from src.onnx_session import create_onnx_session, session_provider_label
from src.separation_state import (
    clear_completion_marker,
    write_completion_marker,
)
from src.separator import to_stereo
from src.stft_utils import istft_frames_first, stft_batch

SAMPLE_RATE = 44100
SCNET_STEMS = ("drums", "bass", "other", "vocals")
# SCNet's STFT is ``torch.stft(..., center=True, normalized=True)`` with no
# window: a rectangular window, reflect padding, and the spectrum scaled by
# 1/sqrt(n_fft) (``torch.istft`` scales back by sqrt(n_fft)). The network is
# not scale-invariant, so both matter. On a real 5-minute song, Hann and no
# scaling gave stems about 1.9x too loud that summed back to the mix at 1 dB
# SNR; with these conventions they sum at 32 dB, and the vocals agree with
# Mel-Band RoFormer's at 7.5 dB (#294).
STFT_WINDOW = "ones"
STFT_PAD_MODE = "reflect"
STFT_NORMALIZED = True


def _spectrum_scale(n_fft: int) -> float:
    """``torch.stft(normalized=True)``'s factor: 1/sqrt(frame length)."""
    return 1.0 / float(np.sqrt(n_fft)) if STFT_NORMALIZED else 1.0


SCNET_MODELS: dict[str, dict] = {
    "scnet_small": {
        "display_name": "SCNet Small (4-stem)",
        "file": "scnet_small_T476_f16w.onnx",
        "url": (
            "https://huggingface.co/Healthykid/scnet-small-onnx/resolve/"
            "8b5c0b04596657ea37474640c688c87b47ab1af7/"
            "scnet_small_T476_f16w.onnx"
        ),
        "sha256": (
            "26027c926d6f7043875dd0c0d41bf022"
            "0857121680a9b4c1c3a09fe7f6b17113"
        ),
        "size": 22_970_286,
        "n_fft": 4096,
        "hop_length": 1024,
        "stft_frames": 476,
        "chunk_samples": 485_100,
        "overlap": 0.25,
    },
}


def pack_chunk_spectrogram(
    chunk_stereo: np.ndarray,
    *,
    n_fft: int = 4096,
    hop_length: int = 1024,
    stft_frames: int = 476,
) -> np.ndarray:
    """Convert ``(2, N)`` stereo audio into ``(1, 4, n_fft//2+1, stft_frames)`` float32."""
    target_samples = (stft_frames - 1) * hop_length
    n_samples = chunk_stereo.shape[1]
    if n_samples < target_samples:
        padded = np.zeros((2, target_samples), dtype=np.float32)
        padded[:, :n_samples] = chunk_stereo
    elif n_samples > target_samples:
        padded = np.asarray(chunk_stereo[:, :target_samples], dtype=np.float32)
    else:
        padded = np.asarray(chunk_stereo, dtype=np.float32)

    spec = stft_batch(
        padded,
        n_fft=n_fft,
        hop_length=hop_length,
        pad_mode=STFT_PAD_MODE,
        window=STFT_WINDOW,
    )
    if spec.shape[-1] != stft_frames:
        raise ValueError(
            f"Expected {stft_frames} STFT frames, got {spec.shape[-1]}"
        )
    spec *= np.float32(_spectrum_scale(n_fft))
    out = np.empty((1, 4, spec.shape[1], stft_frames), dtype=np.float32)
    out[0, 0] = spec[0].real
    out[0, 1] = spec[0].imag
    out[0, 2] = spec[1].real
    out[0, 3] = spec[1].imag
    return out


def unpack_stems_spectrogram(
    out: np.ndarray,
    *,
    n_fft: int = 4096,
    hop_length: int = 1024,
    stft_frames: int = 476,
    length: int = 485_100,
) -> np.ndarray:
    """Invert ``(1, 16, n_fft//2+1, stft_frames)`` into ``(4, 2, length)`` float32."""
    n_stems = len(SCNET_STEMS)
    n_bins = out.shape[2]
    target_samples = (stft_frames - 1) * hop_length
    view = out[0].reshape(n_stems, 2, 2, n_bins, stft_frames)
    spec = np.empty((n_stems, 2, n_bins, stft_frames), dtype=np.complex64)
    spec.real = view[:, :, 0, :, :]
    spec.imag = view[:, :, 1, :, :]
    spec /= np.float32(_spectrum_scale(n_fft))
    audio = istft_frames_first(
        np.swapaxes(spec, -1, -2),
        n_fft=n_fft,
        hop_length=hop_length,
        length=target_samples,
        overwrite_x=True,
        window=STFT_WINDOW,
    )
    return np.ascontiguousarray(audio[:, :, :length], dtype=np.float32)


def _fade_window(chunk_samples: int) -> np.ndarray:
    """Linear fade-in/out window matching HTDemucs overlap-add weighting."""
    half = chunk_samples // 2
    ramp = np.linspace(1.0, float(half), half, dtype=np.float32)
    win = np.concatenate([ramp, ramp[::-1]])
    if len(win) < chunk_samples:
        win = np.concatenate([ramp, np.array([float(half)], dtype=np.float32), ramp[::-1]])
    return (win / win.max()).astype(np.float32)


def separate_audio_chunks(
    audio_stereo: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    *,
    chunk_samples: int = 485_100,
    overlap: float = 0.25,
    n_fft: int = 4096,
    hop_length: int = 1024,
    stft_frames: int = 476,
    on_progress: Callable[[int, int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_chunk_ready: Callable[[int, int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Separate ``(2, total_samples)`` audio into ``(4, 2, total_samples)`` stems."""
    n_stems = len(SCNET_STEMS)
    total_samples = audio_stereo.shape[1]
    if total_samples == 0:
        return np.zeros((n_stems, 2, 0), dtype=np.float32)

    stride = max(1, int(chunk_samples * (1.0 - overlap)))
    starts = list(range(0, max(1, total_samples - chunk_samples + 1), stride))
    if starts[-1] + chunk_samples < total_samples:
        starts.append(max(0, total_samples - chunk_samples))

    window = _fade_window(chunk_samples)
    out = np.zeros((n_stems, 2, total_samples), dtype=np.float32)
    weight_sum = np.zeros(total_samples, dtype=np.float32)

    total_chunks = len(starts)
    emitted_until = 0
    for idx, start in enumerate(starts):
        if is_cancelled is not None and is_cancelled():
            return out
        end = min(start + chunk_samples, total_samples)
        valid = end - start
        chunk = np.zeros((2, chunk_samples), dtype=np.float32)
        chunk[:, :valid] = audio_stereo[:, start:end]

        spec_in = pack_chunk_spectrogram(
            chunk, n_fft=n_fft, hop_length=hop_length, stft_frames=stft_frames,
        )
        spec_out = infer_fn(spec_in)
        stems_chunk = unpack_stems_spectrogram(
            spec_out,
            n_fft=n_fft,
            hop_length=hop_length,
            stft_frames=stft_frames,
            length=chunk_samples,
        )
        w = window[:valid]
        out[:, :, start:end] += stems_chunk[:, :, :valid] * w
        weight_sum[start:end] += w

        if on_chunk_ready is not None:
            safe_end = (
                min(total_samples, starts[idx + 1])
                if idx + 1 < total_chunks
                else total_samples
            )
            if safe_end > emitted_until:
                w_slice = np.maximum(weight_sum[emitted_until:safe_end], 1e-8)
                norm = np.clip(
                    out[:, :, emitted_until:safe_end] / w_slice, -1.0, 1.0,
                )
                on_chunk_ready(emitted_until, safe_end, norm)
                emitted_until = safe_end

        if on_progress is not None:
            on_progress(idx + 1, total_chunks)

    nonzero = weight_sum > 1e-8
    out[:, :, nonzero] /= weight_sum[nonzero]
    return out


class ScnetSeparatorWorker(QThread):
    """Background thread that runs SCNet 4-stem separation."""

    progress = Signal(int, str)
    finished = Signal(dict)
    error = Signal(str)
    progressive_ready = Signal(tuple, int, int)
    progressive_chunk = Signal(int, int, dict)

    def __init__(
        self,
        input_path: str,
        output_dir: str,
        model_path: str,
        model_key: str = "scnet_small",
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_dir = output_dir
        self.model_path = model_path
        self.model_key = model_key
        self.params = SCNET_MODELS[model_key]
        self._is_cancelled = False

    def cancel(self) -> None:
        """Request cancellation of the running separation."""
        self._is_cancelled = True

    def run(self) -> None:
        try:
            self._separate()
        except Exception as exc:
            self.error.emit(describe_error(exc, "Separation failed"))

    def _separate(self) -> None:
        self.progress.emit(0, "Loading audio file...")
        audio, sr = self._load_audio()
        orig_len = audio.shape[1]

        self.progress.emit(5, "Resampling audio...")
        audio_44k = self._resample(audio, sr, SAMPLE_RATE)

        self.progress.emit(10, "Initializing SCNet model...")
        session = self._create_session()
        input_name = session.get_inputs()[0].name
        run_session = session.run
        self.progress.emit(
            12,
            f"Using {session_provider_label(session)} for SCNet separation.",
        )

        self.progress.emit(15, "Separating (4 stems, fast)...")
        self.progressive_ready.emit(SCNET_STEMS, audio_44k.shape[1], SAMPLE_RATE)

        def on_chunk(done: int, total: int) -> None:
            pct = 15 + int(75 * done / max(1, total))
            self.progress.emit(pct, f"Separating... ({done}/{total})")

        def on_chunk_ready(s_idx: int, e_idx: int, norm: np.ndarray) -> None:
            chunk_dict = {
                name: np.ascontiguousarray(norm[i].T, dtype=np.float32)
                for i, name in enumerate(SCNET_STEMS)
            }
            self.progressive_chunk.emit(s_idx, e_idx, chunk_dict)

        stems_44k = separate_audio_chunks(
            audio_44k,
            lambda x: run_session(None, {input_name: x})[0],
            chunk_samples=self.params["chunk_samples"],
            overlap=self.params["overlap"],
            n_fft=self.params["n_fft"],
            hop_length=self.params["hop_length"],
            stft_frames=self.params["stft_frames"],
            on_progress=on_chunk,
            is_cancelled=lambda: self._is_cancelled,
            on_chunk_ready=on_chunk_ready,
        )
        run_session = None
        session = None

        if self._is_cancelled:
            self.error.emit("Separation cancelled by user.")
            return

        self.progress.emit(92, "Saving separated files...")
        result_files = self._save(stems_44k, sr, orig_len)
        self.progress.emit(100, "Done")
        self.finished.emit(result_files)

    def _load_audio(self) -> tuple[np.ndarray, int]:
        if not os.path.isfile(self.input_path):
            raise FileNotFoundError(
                f"Input audio file not found: {self.input_path}"
            )
        audio, sr = read_audio(self.input_path)
        return to_stereo(audio.T.astype(np.float32)), sr

    def _resample(self, audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        if src_sr == dst_sr or audio.shape[1] == 0:
            return audio
        resampled = soxr.resample(audio.T, src_sr, dst_sr, quality="HQ")
        return np.ascontiguousarray(resampled.T, dtype=np.float32)

    def _create_session(self):
        if is_dml_patchable_model_path(self.model_path):
            dml_path = prepare_dml_model_path(self.model_path)
            if dml_path != self.model_path:
                try:
                    return create_onnx_session(dml_path, use_gpu=True)
                except ModelDamagedError:
                    # Sidecar failed to load; retry the original graph on CPU.
                    pass
                try:
                    return create_onnx_session(self.model_path, use_gpu=False)
                except ModelDamagedError:
                    discard_model_files(self.model_path)
                    raise
        try:
            return create_onnx_session(self.model_path)
        except ModelDamagedError:
            discard_model_files(self.model_path)
            raise

    def _save(
        self, stems_44k: np.ndarray, target_sr: int, target_len: int,
    ) -> dict[str, str]:
        os.makedirs(self.output_dir, exist_ok=True)
        clear_completion_marker(self.output_dir)
        result_files: dict[str, str] = {}
        for idx, stem_name in enumerate(SCNET_STEMS):
            stem = self._resample(stems_44k[idx], SAMPLE_RATE, target_sr)
            if target_sr != SAMPLE_RATE and stem.shape[1] != target_len:
                if stem.shape[1] > target_len:
                    stem = stem[:, :target_len]
                else:
                    stem = np.pad(stem, ((0, 0), (0, target_len - stem.shape[1])))
            stem = np.clip(stem, -1.0, 1.0)
            out_path = os.path.join(self.output_dir, f"{stem_name}.wav")
            sf.write(out_path, stem.T, target_sr, subtype="FLOAT")
            result_files[stem_name] = out_path
        write_completion_marker(self.output_dir, self.model_key)
        return result_files
