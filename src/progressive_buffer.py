"""The stems of the song being separated, kept as they arrive (#300).

A separation streams finished chunks (``progressive_chunk``). They are
written into one set of full-length stem arrays from the first chunk on,
whether or not the song is open, so the song can be opened at any point of
its separation. Opening it hands these same arrays to the player: there is
one copy of the stems, which the memory estimate already counts (#293).
"""

from __future__ import annotations

import numpy as np


def write_stem_chunk(
    stems: dict[str, np.ndarray],
    total_frames: int,
    start_frame: int,
    end_frame: int,
    stems_chunk: dict[str, np.ndarray],
) -> int:
    """Copy *stems_chunk* into *stems* at ``[start, end)``.

    Mono chunks are spread to both channels; stems the chunk lacks are left
    as they are. Returns the end of the written range, clamped to the song,
    or the start when nothing was written.
    """
    start = max(0, min(int(start_frame), total_frames))
    end = max(start, min(int(end_frame), total_frames))
    length = end - start
    if length <= 0:
        return start
    for name, buf in stems.items():
        chunk = stems_chunk.get(name)
        if chunk is None:
            continue
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.repeat(arr[:, np.newaxis], 2, axis=1)
        copy_len = min(length, arr.shape[0])
        if copy_len > 0:
            buf[start:start + copy_len] = arr[:copy_len, :2]
    return end


class SeparationBuffer:
    """Full-length stems of one separating song, filled as chunks arrive."""

    def __init__(
        self,
        song_id: str,
        stem_names: tuple[str, ...],
        total_frames: int,
        sample_rate: int,
    ) -> None:
        self.song_id = song_id
        self.stem_names = tuple(stem_names)
        self.total_frames = max(0, int(total_frames))
        self.sample_rate = int(sample_rate)
        self.stems: dict[str, np.ndarray] = {
            name: np.zeros((self.total_frames, 2), dtype=np.float32)
            for name in self.stem_names
        }
        self.available_frames = 0
        # Set once the song has been opened from this buffer: the empty
        # player takes a separating song over by itself only the first time,
        # so closing it is not undone by the next chunk.
        self.opened = False

    def write(
        self, start_frame: int, end_frame: int, stems_chunk: dict,
    ) -> int:
        """Write a finished chunk; returns the new ``available_frames``."""
        end = write_stem_chunk(
            self.stems, self.total_frames, start_frame, end_frame, stems_chunk,
        )
        self.available_frames = max(self.available_frames, end)
        return self.available_frames
