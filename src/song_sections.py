"""Experimental song-section detection on the bar grid (#133).

Finds where a song changes section (intro, verse, chorus, ...) from the
analysis stemma already runs: the chroma that chord detection computes,
plus a cheap timbre and loudness summary. Everything is measured per bar,
so every boundary is a detected downbeat and a loop set on a section
starts and ends on a bar line.

Method, kept to numpy and librosa:

1. Average the features over each bar of the beat grid, then over a
   few bars around it, so a section cycling through its progression
   reads as one steady thing; scale them by how much single bars vary.
2. Build a bar-by-bar self-similarity matrix and slide a checkerboard
   kernel along its diagonal (Foote novelty) at a length-scaled width
   (``section_scale``): the score peaks where the bars before and after
   a point are alike among themselves but unlike each other.
3. Keep novelty peaks spaced by ``section_scale`` (4 bars on short
   excerpts, widening up to 8 bars on full-length songs), and only those
   where the bars on the two sides differ both far more than chance allows
   and by a meaningful share of the song's total variance
   (``confirm_boundaries``), so random variation or small fills on steady
   songs do not split them.
4. Give sections that sound alike the same letter (A, B, A, B, C, ...),
   comparing each segment against each letter's running mean. Naming them
   verse or chorus would need far more than this knows, so the letters
   only say which sections repeat.

Sections are ``(start_s, end_s, label)`` and tile the song from its
first bar line to the end of its last bar.
"""

from __future__ import annotations

import bisect
import statistics

import librosa
import numpy as np

# A section is at least this many bars; shorter changes are fills.
MIN_SECTION_BARS = 4
# Cap for length-scaled minimum section spacing and kernel half-width.
_MAX_SECTION_BARS = 8
# Bars on each side of the checkerboard kernel's centre.
_KERNEL_BARS = 4
# Bars each bar's features are averaged over (a typical progression).
_CONTEXT_BARS = 4
# Songs (or bar grids) shorter than this are not split.
_MIN_SONG_BARS = 2 * MIN_SECTION_BARS
# A novelty peak counts when it stands this many standard deviations
# above the mean novelty, and above an absolute floor (novelty is 1 for a
# change between two halves with nothing in common, 0 for no change). The
# floor keeps a song that never changes from being split anyway: one 4-bar
# loop repeated scores at most about 0.2, while the changes in the demo
# songs and the test fixtures score 0.33 to 0.55.
_PEAK_STD = 0.25
_MIN_NOVELTY = 0.3
# Two sections share a letter when their mean features are at least this
# similar (``self_similarity``) against the letter's running centroid.
_SAME_LABEL_SIMILARITY = 0.55
# Without detected downbeats (the librosa fallback), a bar is this many
# beats.
_FALLBACK_BEATS_PER_BAR = 4
# Feature weights: harmony, timbre, loudness.
_CHROMA_WEIGHT = 1.0
_TIMBRE_WEIGHT = 1.0
_LOUDNESS_WEIGHT = 0.5
_N_MFCC = 13
# A novelty peak must also move the music this many times further than
# chance (``boundary_contrast``), comparing up to 8 bars on each side, and
# span at least ``_MIN_STEP_RATIO`` of the song's total per-bar variance,
# so random bars or minor phrasing shifts on steady songs do not split.
_MIN_CONTRAST = 3.0
_MIN_STEP_RATIO = 0.35
_CONTRAST_BARS = 8
_REPEAT_LAGS = (1, 2, 4, 8)
# Least reference distance, in squared single-bar-spread units, so a song
# whose bars repeat exactly (synthetic tones) cannot divide by ~0.
_CONTRAST_REFERENCE_FLOOR = 1e-3
# Squared feature distance that scores exp(-1) similarity. Distances are
# in units of single-bar spread, and context-averaged bars of one section
# sit well under a quarter of that apart.
_SIMILARITY_SCALE = 0.5


def bar_grid(
    beat_times: list[float],
    downbeat_times: list[float],
    duration: float,
) -> list[float]:
    """Bar lines to segment on, ending with the end of the last bar.

    Uses the downbeats, or every fourth beat when there are none. The
    last bar runs one median bar past the last bar line, clipped to the
    song. Returns ``[]`` when there is no usable grid.
    """
    lines = sorted(float(t) for t in downbeat_times if 0.0 <= t < duration)
    if len(lines) < 2:
        beats = sorted(float(t) for t in beat_times if 0.0 <= t < duration)
        lines = beats[::_FALLBACK_BEATS_PER_BAR]
    if len(lines) < 2:
        return []
    gaps = [b - a for a, b in zip(lines, lines[1:]) if b > a]
    if not gaps:
        return []
    end = min(duration, lines[-1] + statistics.median(gaps))
    if end > lines[-1]:
        lines.append(end)
    return lines


def _bar_means(features: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Mean of each feature row over each bar ``[frames[i], frames[i+1])``.

    Returns ``(n_bars, n_features)``. A bar shorter than a frame takes the
    frame it starts in.
    """
    n_frames = features.shape[1]
    rows = []
    for start, end in zip(frames[:-1], frames[1:]):
        start = int(min(max(start, 0), n_frames - 1))
        end = int(min(max(end, start + 1), n_frames))
        rows.append(features[:, start:end].mean(axis=1))
    return np.asarray(rows, dtype=np.float64)


def _smooth_bars(block: np.ndarray, width: int = _CONTEXT_BARS) -> np.ndarray:
    """Average each bar with its neighbours over a centred *width*-bar span.

    A section usually cycles through a chord progression a bar or two per
    chord, so single bars of one section differ as much as bars of two.
    Averaged over a progression's length, the section's bars look alike,
    and the window being centred keeps a change where it happens.
    """
    n = block.shape[0]
    if n == 0 or width <= 1:
        return block
    before = width // 2
    after = width - before
    padded = np.concatenate([
        np.repeat(block[:1], before, axis=0), block,
        np.repeat(block[-1:], after - 1, axis=0),
    ])
    sums = np.cumsum(np.vstack([np.zeros((1, block.shape[1])), padded]), axis=0)
    return (sums[width:width + n] - sums[:n]) / width


def _scaled(raw: np.ndarray, weight: float) -> np.ndarray:
    """Centre per-bar features and scale them by the bar-to-bar spread.

    Each column is divided by its spread across single bars, then by the
    square root of the column count, so a group's squared distances
    average over its columns and *weight* sets its share.
    """
    centred = raw - raw.mean(axis=0, keepdims=True)
    spread = raw.std(axis=0, keepdims=True)
    centred = centred / np.where(spread < 1e-9, 1.0, spread)
    return centred * np.sqrt(weight / raw.shape[1])


def single_bar_features(
    mono: np.ndarray,
    sr: int,
    bars: list[float],
    chroma: np.ndarray | None = None,
    hop_length: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """One row per bar of harmony, timbre, and loudness, and column weights.

    Rows are in units of single-bar spread (see ``_scaled``). The weights
    are each column's share of the whole, summing to 1.

    *chroma* is the ``(12, n_frames)`` chroma at *hop_length* that chord
    detection already computed; it is computed here when not given.
    """
    if chroma is None:
        chroma = librosa.feature.chroma_cqt(
            y=mono, sr=sr, hop_length=hop_length,
        )
    mfcc = librosa.feature.mfcc(
        y=mono, sr=sr, n_mfcc=_N_MFCC, hop_length=hop_length,
        n_fft=hop_length,
    )
    rms = librosa.feature.rms(
        y=mono, frame_length=hop_length, hop_length=hop_length,
    )
    loudness = np.log1p(100.0 * rms)
    n_frames = min(chroma.shape[1], mfcc.shape[1], loudness.shape[1])
    frames = librosa.time_to_frames(bars, sr=sr, hop_length=hop_length)
    frames = np.clip(frames, 0, n_frames)

    total = _CHROMA_WEIGHT + _TIMBRE_WEIGHT + _LOUDNESS_WEIGHT
    groups = (
        (chroma[:, :n_frames], _CHROMA_WEIGHT),
        # The first coefficient is overall level, which loudness covers.
        (mfcc[1:, :n_frames], _TIMBRE_WEIGHT),
        (loudness[:, :n_frames], _LOUDNESS_WEIGHT),
    )
    blocks, weights = [], []
    for data, weight in groups:
        blocks.append(_scaled(_bar_means(data, frames), weight / total))
        weights.extend([weight / total / data.shape[0]] * data.shape[0])
    return np.hstack(blocks), np.asarray(weights)


def bar_features(
    mono: np.ndarray,
    sr: int,
    bars: list[float],
    chroma: np.ndarray | None = None,
    hop_length: int = 4096,
) -> np.ndarray:
    """One row per bar: harmony, timbre, and loudness in context.

    Each bar is averaged with its neighbours (``_CONTEXT_BARS``), in units
    of single-bar spread. A section usually cycles through a progression,
    so its single bars differ as much as bars of two sections do;
    averaged, they look alike, and a song that repeats one progression
    throughout stays near zero.
    """
    rows, _ = single_bar_features(mono, sr, bars, chroma, hop_length)
    return _smooth_bars(rows)


def repeat_distance(rows: np.ndarray) -> float:
    """How far a bar usually is from the bar it repeats.

    The median squared distance between single bars 1, 2, 4, or 8 bars
    apart, whichever lag is closest: music repeats its progression every
    few bars, so for it this is small; for bars that vary at random it is
    twice their spread, whatever the lag.
    """
    lags = [lag for lag in _REPEAT_LAGS if lag < rows.shape[0]]
    if not lags:
        return 0.0
    return min(
        float(np.median(np.sum((rows[lag:] - rows[:-lag]) ** 2, axis=1)))
        for lag in lags
    )


def _boundary_step(
    rows: np.ndarray, boundary: int, previous: int, following: int,
) -> tuple[int, float]:
    """Comparison span and squared distance between means around *boundary*."""
    span = min(_CONTRAST_BARS, boundary - previous, following - boundary)
    if span < 1:
        return 0, 0.0
    before = rows[boundary - span:boundary].mean(axis=0)
    after = rows[boundary:boundary + span].mean(axis=0)
    return span, float(np.sum((after - before) ** 2))


def boundary_contrast(
    rows: np.ndarray, boundary: int, previous: int, following: int,
    reference: float,
) -> float:
    """How far the music moves at *boundary*, against chance.

    The squared distance between the mean of the single bars before the
    line and after it (up to ``_CONTRAST_BARS`` each side, stopping at the
    *previous* and *following* boundaries), divided by the distance two
    such means would be apart if bars only varied as much as they do from
    the bar they repeat (*reference*, from ``repeat_distance``). Bars that
    vary at random score about 1; a real section change scores well
    above.
    """
    span, step = _boundary_step(rows, boundary, previous, following)
    if span < 1:
        return 0.0
    chance = max(reference, _CONTRAST_REFERENCE_FLOOR) / span
    return step / chance


def self_similarity(features: np.ndarray) -> np.ndarray:
    """Gaussian similarity between every pair of bars, 1 for identical.

    A squared distance of ``_SIMILARITY_SCALE`` in ``bar_features``
    units scores ``exp(-1)``.
    """
    sq = np.sum(features ** 2, axis=1)
    dist = np.maximum(sq[:, None] + sq[None, :] - 2 * features @ features.T, 0)
    return np.exp(-dist / _SIMILARITY_SCALE)


def _checkerboard(half: int) -> np.ndarray:
    """A ``2*half`` square Gaussian-tapered checkerboard kernel."""
    signs = np.concatenate([-np.ones(half), np.ones(half)])
    kernel = np.outer(signs, signs)
    axis = (np.arange(2 * half) - half + 0.5) / half
    taper = np.exp(-2.0 * axis ** 2)
    return kernel * np.outer(taper, taper)


def novelty(ssm: np.ndarray, half: int = _KERNEL_BARS) -> np.ndarray:
    """Foote novelty at each bar line: high where the music changes.

    Entry ``i`` scores the boundary between bar ``i - 1`` and bar ``i``,
    scaled so two uniform halves with nothing in common score 1 and no
    change scores 0. The matrix is zero-padded, so scores near the ends
    see half a kernel.
    """
    n = ssm.shape[0]
    kernel = _checkerboard(half)
    padded = np.zeros((n + 2 * half, n + 2 * half))
    padded[half:half + n, half:half + n] = ssm
    scores = np.zeros(n + 1)
    for i in range(n + 1):
        window = padded[i:i + 2 * half, i:i + 2 * half]
        scores[i] = float(np.sum(window * kernel))
    return 2.0 * scores / float(np.abs(kernel).sum())


def section_scale(n_bars: int) -> int:
    """Minimum section length and kernel half-width in bars for *n_bars*.

    Short excerpts (< 50 bars) keep ``MIN_SECTION_BARS`` (4 bars) so short
    clips still split; full-length songs widen up to ``_MAX_SECTION_BARS``
    (8 bars) so 4-bar fills and phrasing changes do not become slivers.
    """
    return max(MIN_SECTION_BARS, min(_MAX_SECTION_BARS, n_bars // 10))


def pick_boundaries(
    scores: np.ndarray, min_bars: int = MIN_SECTION_BARS,
) -> list[int]:
    """Bar indices where a new section starts, strongest first wins.

    A peak must clear ``_MIN_NOVELTY`` and stand ``_PEAK_STD``
    deviations above the mean, sit at least *min_bars* from the song's
    first and last bar line, and at least *min_bars* from any stronger
    peak already chosen.
    """
    n_bars = len(scores) - 1
    inner = scores[min_bars:n_bars - min_bars + 1]
    if inner.size == 0:
        return []
    threshold = max(
        _MIN_NOVELTY, float(inner.mean() + _PEAK_STD * inner.std()),
    )
    candidates = [
        i for i in range(min_bars, n_bars - min_bars + 1)
        if scores[i] > threshold
        and scores[i] >= scores[i - 1] and scores[i] >= scores[i + 1]
    ]
    chosen: list[int] = []
    for i in sorted(candidates, key=lambda j: -scores[j]):
        if all(abs(i - c) >= min_bars for c in chosen):
            chosen.append(i)
    return sorted(chosen)


def _label_name(index: int) -> str:
    if index < 26:
        return chr(ord("A") + index)
    return f"S{index + 1}"


def label_segments(
    features: np.ndarray, starts: list[int], ends: list[int],
) -> list[str]:
    """A letter per segment; segments that sound alike share one.

    Each segment is compared with each letter's running mean (centroid)
    so far, in song order, and takes the most similar letter at or above
    ``_SAME_LABEL_SIMILARITY``, or the next new letter.
    """
    means = [features[s:e].mean(axis=0) for s, e in zip(starts, ends)]
    representatives: list[np.ndarray] = []
    counts: list[int] = []
    labels: list[str] = []
    for mean in means:
        best, best_sim = None, _SAME_LABEL_SIMILARITY
        for k, rep in enumerate(representatives):
            sim = float(self_similarity(np.vstack([mean, rep]))[0, 1])
            if sim >= best_sim:
                best, best_sim = k, sim
        if best is None:
            representatives.append(mean.copy())
            counts.append(1)
            best = len(representatives) - 1
        else:
            counts[best] += 1
            representatives[best] = (
                representatives[best]
                + (mean - representatives[best]) / counts[best]
            )
        labels.append(_label_name(best))
    return labels


def detect_sections(
    mono: np.ndarray,
    sr: int,
    beat_times: list[float],
    downbeat_times: list[float],
    chroma: np.ndarray | None = None,
    hop_length: int = 4096,
) -> list[tuple[float, float, str]]:
    """Sections of a whole song as ``(start_s, end_s, label)``.

    Boundaries are bar lines from the beat grid. Returns ``[]`` when the
    song is too short, has no beat grid, or never clearly changes (one
    section would say nothing). Neighbours with one letter are joined.
    """
    duration = len(mono) / sr if sr else 0.0
    bars = bar_grid(beat_times, downbeat_times, duration)
    n_bars = len(bars) - 1
    if n_bars < _MIN_SONG_BARS:
        return []
    rows, _ = single_bar_features(mono, sr, bars, chroma, hop_length)
    features = _smooth_bars(rows)
    scale = section_scale(n_bars)
    boundaries = confirm_boundaries(
        rows,
        pick_boundaries(
            novelty(self_similarity(features), half=scale),
            min_bars=scale,
        ),
    )
    if not boundaries:
        return []
    starts = [0] + boundaries
    ends = starts[1:] + [n_bars]
    labels = label_segments(features, starts, ends)
    sections = merge_repeats([
        (bars[s], bars[e], label)
        for s, e, label in zip(starts, ends, labels)
    ])
    return sections if len(sections) > 1 else []


def confirm_boundaries(rows: np.ndarray, candidates: list[int]) -> list[int]:
    """Keep candidates clearing both ``_MIN_CONTRAST`` and ``_MIN_STEP_RATIO``.

    Each is judged against its neighbours among the candidates still
    kept, weakest dropped first, so dropping one widens the windows of
    the boundaries beside it.
    """
    if rows.shape[0] < 2:
        return []
    total_var = float(np.sum(rows.var(axis=0)))
    if total_var <= 0.0:
        return []
    min_step = _MIN_STEP_RATIO * total_var
    reference = repeat_distance(rows)
    kept = sorted(candidates)
    n_bars = rows.shape[0]
    while kept:
        edges = [0] + kept + [n_bars]
        margins = []
        for i, b in enumerate(kept):
            span, step = _boundary_step(rows, b, edges[i], edges[i + 2])
            if span < 1:
                margins.append(0.0)
                continue
            chance = max(reference, _CONTRAST_REFERENCE_FLOOR) / span
            contrast = step / chance
            margins.append(min(contrast / _MIN_CONTRAST, step / min_step))
        weakest = int(np.argmin(margins))
        if margins[weakest] >= 1.0:
            break
        del kept[weakest]
    return kept


def merge_repeats(
    sections: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """Join neighbouring sections that got the same letter.

    The boundary between them was a change too small to call a new
    section; one longer section is the more useful loop.
    """
    merged: list[tuple[float, float, str]] = []
    for start, end, label in sections:
        if merged and merged[-1][2] == label:
            merged[-1] = (merged[-1][0], end, label)
        else:
            merged.append((start, end, label))
    return merged


def section_index_at(
    sections: list[tuple[float, float, str]], seconds: float,
) -> int | None:
    """Index of the section playing at *seconds*, or None outside them."""
    starts = [start for start, _, _ in sections]
    index = bisect.bisect_right(starts, seconds) - 1
    if index < 0 or seconds >= sections[index][1]:
        return None
    return index


def parse_sections(raw) -> list[tuple[float, float, str]]:
    """Sections from saved JSON data, dropping anything malformed.

    Sections do not overlap: one that starts before the previous one
    (in start order) ends is dropped.
    """
    candidates: list[tuple[float, float, str]] = []
    if not isinstance(raw, list):
        return candidates
    for item in raw:
        try:
            start, end, label = item
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            continue
        if end > start >= 0.0:
            candidates.append((start, end, str(label)))
    sections: list[tuple[float, float, str]] = []
    for section in sorted(candidates):
        if not sections or section[0] >= sections[-1][1]:
            sections.append(section)
    return sections


# -- Editing (#309) ----------------------------------------------------------

# An edited section is at least this long, so it stays a block you can see
# and click.
MIN_EDITED_SECTION_S = 1.0
MAX_SECTION_NAME_LENGTH = 40  # as a saved loop name


def _is_detected_label(label: str) -> bool:
    """True for a letter detection gave (``A``, ``B``, ... ``S27``)."""
    if len(label) == 1:
        return "A" <= label <= "Z"
    return label[:1] == "S" and label[1:].isascii() and label[1:].isdigit()


def section_name(label: str) -> str:
    """How a section is named to the user: "Section B", or its own name.

    Detection labels sections with letters; a section the user renamed
    ("Chorus") is called by that name. A name that is itself one capital
    letter (or ``S`` and a number) reads as a section letter, which is
    what such a name says anyway.
    """
    return f"Section {label}" if _is_detected_label(label) else label


def clean_section_name(name: str) -> str:
    """*name* trimmed and cut to ``MAX_SECTION_NAME_LENGTH``."""
    return " ".join(str(name).split())[:MAX_SECTION_NAME_LENGTH].strip()


def snap_to_bar(
    seconds: float, bar_lines, low: float, high: float,
) -> float | None:
    """The bar line nearest *seconds* within ``[low, high]``.

    Without bar lines, *seconds* itself, kept within the range. With bar
    lines but none in range, None: the edit has nowhere to land.
    """
    if high < low:
        return None
    lines = [float(t) for t in bar_lines or () if low <= t <= high]
    if bar_lines:
        if not lines:
            return None
        return min(lines, key=lambda t: abs(t - seconds))
    return min(max(float(seconds), low), high)


def rename_section(sections, index: int, name: str):
    """Sections with section *index* renamed, or None if it cannot be.

    A blank name, or the one it already has (its label, or "Section B"
    for detected B), changes nothing.
    """
    name = clean_section_name(name)
    if not name or not 0 <= index < len(sections):
        return None
    start, end, label = sections[index]
    if name in (label, section_name(label)):
        return None
    edited = list(sections)
    edited[index] = (start, end, name)
    return edited


def move_boundary(sections, index: int, seconds: float, bar_lines=()):
    """Sections with section *index*'s start moved to near *seconds*.

    The previous section's end moves with it. Both keep at least
    ``MIN_EDITED_SECTION_S``, and the line lands on the nearest bar line
    when there are bar lines. Returns None when it cannot move.
    """
    if not 1 <= index < len(sections):
        return None
    prev_start, _, prev_label = sections[index - 1]
    _, end, label = sections[index]
    at = snap_to_bar(
        seconds, bar_lines,
        prev_start + MIN_EDITED_SECTION_S, end - MIN_EDITED_SECTION_S,
    )
    if at is None:
        return None
    edited = list(sections)
    edited[index - 1] = (prev_start, at, prev_label)
    edited[index] = (at, end, label)
    return edited


def split_section(sections, seconds: float, bar_lines=()):
    """Sections with the one at *seconds* cut in two there.

    Both halves keep its name and at least ``MIN_EDITED_SECTION_S``; the
    cut lands on the nearest bar line when there are bar lines. Returns
    None when there is no section there or no room to cut.
    """
    index = section_index_at(sections, seconds)
    if index is None:
        return None
    start, end, label = sections[index]
    at = snap_to_bar(
        seconds, bar_lines,
        start + MIN_EDITED_SECTION_S, end - MIN_EDITED_SECTION_S,
    )
    if at is None:
        return None
    edited = list(sections)
    edited[index:index + 1] = [(start, at, label), (at, end, label)]
    return edited


def merge_with_next(sections, index: int):
    """Sections with section *index* joined to the next, keeping its name.

    Returns None when there is no next section.
    """
    if not 0 <= index < len(sections) - 1:
        return None
    start, _, label = sections[index]
    _, end, _ = sections[index + 1]
    edited = list(sections)
    edited[index:index + 2] = [(start, end, label)]
    return edited
