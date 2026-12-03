"""Mel-Band RoFormer 2-stem high-quality separation engine (ONNX Runtime).

Runs Kimberley Jensen's Mel-Band RoFormer vocals model
(``mel-roformer.fp16.onnx``, MIT) to separate vocals from the mix; the
accompaniment (``other``) is ``mix - vocals``.

The ONNX graph maps one 8-second spectrogram chunk to a vocals spectrogram:
    input  [1, 4, 1025, 801]  -- (L.re, L.im, R.re, R.im) x freq x time
    output [1, 4, 1025, 801]  -- vocals (L.re, L.im, R.re, R.im)

STFT and iSTFT run outside the graph via ``src/stft_utils.py`` (``n_fft=2048``,
``hop_length=441``, 44.1 kHz, ``reflect`` padding). The graph runs directly on
DirectML and CPU with float32 parity (~1.6e-7 max diff) and needs no sidecar.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
import soundfile as sf
import soxr
from PySide6.QtCore import QThread, Signal

from src.audio_io import read_audio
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
ROFORMER_STEMS = ("vocals", "other")

ROFORMER_MODELS: dict[str, dict] = {
    "roformer_vocals": {
        "display_name": "Mel-Band RoFormer (2-stem HQ)",
        "file": "mel-roformer.fp16.onnx",
        "url": (
            "https://huggingface.co/audiojs/mel-roformer/resolve/"
            "c1aba02c00a0bee852d6754fe6ede8164f90a4b3/"
            "mel-roformer.fp16.onnx"
        ),
        "sha256": (
            "adcbbb826f12453fbb86652b503242d5"
            "65a9c81cdef1bca2fe0e54752eba91ef"
        ),
        "size": 464_050_097,
        "n_fft": 2048,
        "hop_length": 441,
        "stft_frames": 801,
        "chunk_samples": 352_800,
        "overlap": 0.5,
        "fade_samples": 35_280,
    },
}


def pack_chunk_spectrogram(
    chunk_stereo: np.ndarray,
    *,
    n_fft: int = 2048,
    hop_length: int = 441,
    stft_frames: int = 801,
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
        padded, n_fft=n_fft, hop_length=hop_length, pad_mode="reflect",
    )
    if spec.shape[-1] != stft_frames:
        raise ValueError(
            f"Expected {stft_frames} STFT frames, got {spec.shape[-1]}"
        )
    out = np.empty((1, 4, spec.shape[1], stft_frames), dtype=np.float32)
    out[0, 0] = spec[0].real
    out[0, 1] = spec[0].imag
    out[0, 2] = spec[1].real
    out[0, 3] = spec[1].imag
    return out


def unpack_vocals_spectrogram(
    out: np.ndarray,
    *,
    n_fft: int = 2048,
    hop_length: int = 441,
    length: int = 352_800,
) -> np.ndarray:
    """Invert ``(1, 4, n_fft//2+1, stft_frames)`` into ``(2, length)`` float32."""
    n_bins, n_frames = out.shape[2], out.shape[3]
    spec = np.empty((2, n_bins, n_frames), dtype=np.complex64)
    spec.real[0] = out[0, 0]
    spec.imag[0] = out[0, 1]
    spec.real[1] = out[0, 2]
    spec.imag[1] = out[0, 3]
    audio = istft_frames_first(
        np.swapaxes(spec, -1, -2),
        n_fft=n_fft,
        hop_length=hop_length,
        length=length,
        overwrite_x=True,
    )
    return np.ascontiguousarray(audio, dtype=np.float32)


def _trapezoid_window(chunk_samples: int, fade_samples: int) -> np.ndarray:
    """Flat 1.0 window with linear fade-in/out over *fade_samples* at both ends."""
    win = np.ones(chunk_samples, dtype=np.float32)
    fade = min(fade_samples, chunk_samples // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade + 2, dtype=np.float32)[1:-1]
        win[:fade] = ramp
        win[-fade:] = ramp[::-1]
    return win


def separate_vocals_chunks(
    audio_stereo: np.ndarray,
    infer_fn: Callable[[np.ndarray], np.ndarray],
    *,
    chunk_samples: int = 352_800,
    overlap: float = 0.5,
    fade_samples: int = 35_280,
    n_fft: int = 2048,
    hop_length: int = 441,
    stft_frames: int = 801,
    on_progress: Callable[[int, int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_chunk_ready: Callable[[int, int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Separate ``(2, total_samples)`` audio into ``(2, total_samples)`` vocals."""
    total_samples = audio_stereo.shape[1]
    if total_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    pad = min(fade_samples, max(0, total_samples - 1))
    pad_mode = "reflect" if pad > 0 else "constant"
    padded = np.pad(audio_stereo, ((0, 0), (pad, pad)), mode=pad_mode)
    padded_len = padded.shape[1]

    stride = max(1, int(chunk_samples * (1.0 - overlap)))
    starts = list(range(0, max(1, padded_len - chunk_samples + 1), stride))
    if starts[-1] + chunk_samples < padded_len:
        starts.append(max(0, padded_len - chunk_samples))

    window = _trapezoid_window(chunk_samples, fade_samples)
    out = np.zeros((2, padded_len), dtype=np.float32)
    weight_sum = np.zeros(padded_len, dtype=np.float32)

    total_chunks = len(starts)
    emitted_until = 0
    for idx, start in enumerate(starts):
        if is_cancelled is not None and is_cancelled():
            return np.zeros((2, total_samples), dtype=np.float32)
        end = min(start + chunk_samples, padded_len)
        valid = end - start
        chunk = np.zeros((2, chunk_samples), dtype=np.float32)
        chunk[:, :valid] = padded[:, start:end]

        spec_in = pack_chunk_spectrogram(
            chunk, n_fft=n_fft, hop_length=hop_length, stft_frames=stft_frames,
        )
        spec_out = infer_fn(spec_in)
        vocals_chunk = unpack_vocals_spectrogram(
            spec_out, n_fft=n_fft, hop_length=hop_length, length=chunk_samples,
        )
        w = window[:valid]
        out[:, start:end] += vocals_chunk[:, :valid] * w
        weight_sum[start:end] += w

        if on_chunk_ready is not None:
            next_start = (
                starts[idx + 1]
                if idx + 1 < total_chunks
                else pad + total_samples
            )
            safe_end = min(total_samples, max(0, next_start - pad))
            if safe_end > emitted_until:
                sl = slice(pad + emitted_until, pad + safe_end)
                w_slice = np.maximum(weight_sum[sl], 1e-8)
                norm = out[:, sl] / w_slice
                on_chunk_ready(emitted_until, safe_end, norm)
                emitted_until = safe_end

        if on_progress is not None:
            on_progress(idx + 1, total_chunks)

    nonzero = weight_sum > 1e-8
    out[:, nonzero] /= weight_sum[nonzero]
    return np.ascontiguousarray(out[:, pad : pad + total_samples], dtype=np.float32)


class RoformerSeparatorWorker(QThread):
    """Background thread that runs Mel-Band RoFormer 2-stem HQ separation."""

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
        model_key: str = "roformer_vocals",
    ) -> None:
        super().__init__()
        self.input_path = input_path
        self.output_dir = output_dir
        self.model_path = model_path
        self.model_key = model_key
        self.params = ROFORMER_MODELS[model_key]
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

        self.progress.emit(10, "Initializing RoFormer model...")
        session = self._create_session()
        input_name = session.get_inputs()[0].name
        run_session = session.run
        self.progress.emit(
            12,
            f"Using {session_provider_label(session)} for RoFormer separation.",
        )

        self.progress.emit(15, "Separating (2 stems, best vocals)...")
        self.progressive_ready.emit(
            ROFORMER_STEMS, audio_44k.shape[1], SAMPLE_RATE,
        )

        def on_chunk(done: int, total: int) -> None:
            pct = 15 + int(75 * done / max(1, total))
            self.progress.emit(pct, f"Separating... ({done}/{total})")

        def on_chunk_ready(s_idx: int, e_idx: int, vocals_part: np.ndarray) -> None:
            v_clip = np.clip(vocals_part, -1.0, 1.0)
            o_clip = np.clip(audio_44k[:, s_idx:e_idx] - v_clip, -1.0, 1.0)
            self.progressive_chunk.emit(
                s_idx,
                e_idx,
                {
                    "vocals": np.ascontiguousarray(v_clip.T, dtype=np.float32),
                    "other": np.ascontiguousarray(o_clip.T, dtype=np.float32),
                },
            )

        vocals_44k = separate_vocals_chunks(
            audio_44k,
            lambda x: run_session(None, {input_name: x})[0],
            chunk_samples=self.params["chunk_samples"],
            overlap=self.params["overlap"],
            fade_samples=self.params["fade_samples"],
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

        other_44k = audio_44k - vocals_44k
        self.progress.emit(92, "Saving separated files...")
        result_files = self._save(vocals_44k, other_44k, sr, orig_len)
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
        try:
            return create_onnx_session(self.model_path)
        except ModelDamagedError:
            discard_model_files(self.model_path)
            raise

    def _save(
        self,
        vocals_44k: np.ndarray,
        other_44k: np.ndarray,
        target_sr: int,
        target_len: int,
    ) -> dict[str, str]:
        os.makedirs(self.output_dir, exist_ok=True)
        clear_completion_marker(self.output_dir)
        result_files: dict[str, str] = {}
        for stem_name, stem_44k in (("vocals", vocals_44k), ("other", other_44k)):
            stem = self._resample(stem_44k, SAMPLE_RATE, target_sr)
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
