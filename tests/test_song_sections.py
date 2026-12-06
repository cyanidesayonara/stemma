"""Tests for experimental song-section detection (#133)."""

import numpy as np
import pytest

from src.song_sections import (
    MAX_SECTION_NAME_LENGTH,
    MIN_EDITED_SECTION_S,
    MIN_SECTION_BARS,
    bar_grid,
    clean_section_name,
    confirm_boundaries,
    detect_sections,
    label_segments,
    merge_repeats,
    merge_with_next,
    move_boundary,
    novelty,
    parse_sections,
    pick_boundaries,
    rename_section,
    section_index_at,
    section_name,
    section_scale,
    self_similarity,
    snap_to_bar,
    split_section,
)

SR = 22050
BAR_S = 2.0  # 120 BPM in 4/4


def _tone(freqs, t, harmonics=1):
    out = np.zeros_like(t)
    for f in freqs:
        for h in range(1, harmonics + 1):
            out += np.sin(2 * np.pi * f * h * t) / h
    return out


def _section(kind: str, bars: int, rng) -> np.ndarray:
    """Eight bars of a quiet sine verse (A) or a loud bright chorus (B)."""
    n = int(bars * BAR_S * SR)
    t = np.arange(n) / SR
    bar = (t // BAR_S).astype(int) % 2
    if kind == "A":
        # C major and G major triads, soft and pure.
        chords = [(261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
        audio = np.where(
            bar == 0, _tone(chords[0], t), _tone(chords[1], t),
        ) * 0.2
    else:
        # F major and A minor, loud, with harmonics and noise hits.
        chords = [(174.61, 220.0, 261.63), (220.0, 261.63, 329.63)]
        audio = np.where(
            bar == 0, _tone(chords[0], t, 6), _tone(chords[1], t, 6),
        ) * 0.5
        beat = np.mod(t, BAR_S / 4)
        audio += 0.4 * np.exp(-40 * beat) * rng.standard_normal(n)
    return audio.astype(np.float32)


def _structured_song(layout: str = "ABAB", bars: int = 8):
    rng = np.random.default_rng(0)
    audio = np.concatenate([_section(k, bars, rng) for k in layout])
    n_bars = bars * len(layout)
    downbeats = [i * BAR_S for i in range(n_bars)]
    beats = [i * BAR_S / 4 for i in range(n_bars * 4)]
    return audio, beats, downbeats


def _uniform_loop(n_bars: int = 32):
    """One four-bar progression with a drum hit, repeated: no sections."""
    t = np.arange(int(n_bars * BAR_S * SR)) / SR
    bar = (t // BAR_S).astype(int) % 4
    roots = np.array([220.0, 174.61, 261.63, 196.0])[bar]
    audio = sum(
        np.sin(2 * np.pi * np.cumsum(roots * m) / SR) for m in (1, 1.26, 1.5)
    )
    audio += 0.3 * np.exp(-40 * np.mod(t, BAR_S / 4)) * (
        np.random.default_rng(0).standard_normal(t.size)
    )
    downbeats = [i * BAR_S for i in range(n_bars)]
    beats = [i * BAR_S / 4 for i in range(n_bars * 4)]
    return (audio / np.abs(audio).max()).astype(np.float32), beats, downbeats


@pytest.fixture(scope="module")
def abab():
    """(sections, downbeats) of the 32-bar verse/chorus fixture, once."""
    audio, beats, downbeats = _structured_song("ABAB")
    return detect_sections(audio, SR, beats, downbeats), downbeats


class TestBarGrid:
    def test_downbeats_plus_the_end_of_the_last_bar(self):
        assert bar_grid([], [0.5, 2.5, 4.5], 10.0) == [0.5, 2.5, 4.5, 6.5]

    def test_last_bar_clipped_to_the_song(self):
        assert bar_grid([], [0.0, 2.0, 4.0], 5.0) == [0.0, 2.0, 4.0, 5.0]

    def test_every_fourth_beat_without_downbeats(self):
        beats = [i * 0.5 for i in range(16)]
        assert bar_grid(beats, [], 100.0) == [0.0, 2.0, 4.0, 6.0, 8.0]

    def test_no_grid(self):
        assert bar_grid([], [], 10.0) == []
        assert bar_grid([1.0], [], 10.0) == []


class TestNovelty:
    def test_peaks_at_the_change(self):
        # Eight bars of one thing, then eight of another.
        features = np.vstack([
            np.tile([1.0, 0.0], (8, 1)), np.tile([0.0, 1.0], (8, 1)),
        ])
        scores = novelty(self_similarity(features))
        assert len(scores) == 17
        assert int(np.argmax(scores)) == 8

    def test_halves_with_nothing_in_common_score_one(self):
        features = np.vstack([
            np.tile([10.0, 0.0], (8, 1)), np.tile([-10.0, 0.0], (8, 1)),
        ])
        assert novelty(self_similarity(features))[8] == pytest.approx(1.0)

    def test_no_change_scores_zero(self):
        features = np.tile([1.0, 2.0], (16, 1))
        assert novelty(self_similarity(features))[8] == pytest.approx(0.0)

    def test_weak_peaks_are_not_boundaries(self):
        scores = np.full(33, 0.05)
        scores[16] = 0.25  # stands out, but under the absolute floor
        assert pick_boundaries(scores) == []

    def test_boundaries_keep_their_distance(self):
        scores = np.zeros(33)
        scores[8] = 5.0
        scores[10] = 4.0  # too close to the stronger peak at 8
        scores[16] = 3.0
        scores[24] = 4.0
        assert pick_boundaries(scores) == [8, 16, 24]

    def test_no_boundary_too_near_the_ends(self):
        scores = np.zeros(33)
        scores[2] = 9.0
        scores[31] = 9.0
        scores[16] = 1.0
        assert pick_boundaries(scores) == [16]


class TestConfirmBoundaries:
    def test_a_real_step_is_kept(self):
        rng = np.random.default_rng(0)
        rows = np.vstack([
            np.tile([1.0, 0.0], (16, 1)), np.tile([-1.0, 0.0], (16, 1)),
        ]) + 0.05 * rng.standard_normal((32, 2))
        assert confirm_boundaries(rows, [16]) == [16]

    def test_random_bars_are_not_boundaries(self):
        rows = np.random.default_rng(1).standard_normal((48, 6))
        assert confirm_boundaries(rows, [8, 16, 24, 32, 40]) == []

    def test_small_step_on_steady_song_is_not_a_boundary(self):
        """Low bar-to-bar noise must not turn a minor phrasing shift into a
        section boundary when the step is a tiny fraction of song variance."""
        rng = np.random.default_rng(2)
        rows = 0.02 * rng.standard_normal((80, 2))
        rows[20:40, 0] += 0.35
        rows[40:, :] += 2.0
        assert confirm_boundaries(rows, [20, 40]) == [40]


class TestLabels:
    def test_alike_segments_share_a_letter(self):
        a = np.tile([1.0, 0.0, 0.1], (8, 1))
        b = np.tile([0.0, 1.0, 0.1], (8, 1))
        c = np.tile([0.0, 0.0, 1.0], (8, 1))
        features = np.vstack([a, b, a, b, c])
        starts = [0, 8, 16, 24, 32]
        ends = [8, 16, 24, 32, 40]
        assert label_segments(features, starts, ends) == [
            "A", "B", "A", "B", "C",
        ]

    def test_drifted_repeated_sections_share_a_letter(self):
        """Repeated sections with moderate arrangement drift keep one letter."""
        a1 = np.tile([0.0, 0.0, 0.0], (8, 1))
        b1 = np.tile([0.0, 2.0, 0.0], (8, 1))
        a2 = np.tile([0.5, 0.0, 0.0], (8, 1))
        b2 = np.tile([0.1, 2.0, 0.0], (8, 1))
        a3 = np.tile([0.75, 0.0, 0.0], (8, 1))
        features = np.vstack([a1, b1, a2, b2, a3])
        starts = [0, 8, 16, 24, 32]
        ends = [8, 16, 24, 32, 40]
        assert label_segments(features, starts, ends) == [
            "A", "B", "A", "B", "A",
        ]


def test_neighbours_with_one_letter_merge():
    sections = [
        (0.0, 8.0, "A"), (8.0, 16.0, "A"), (16.0, 24.0, "B"),
        (24.0, 32.0, "A"),
    ]
    assert merge_repeats(sections) == [
        (0.0, 16.0, "A"), (16.0, 24.0, "B"), (24.0, 32.0, "A"),
    ]
    assert merge_repeats([]) == []


class TestDetectSections:
    def test_finds_the_verse_chorus_structure(self, abab):
        sections, _ = abab
        starts = [round(s, 3) for s, _, _ in sections]
        assert starts == [0.0, 16.0, 32.0, 48.0]
        assert [label for _, _, label in sections] == ["A", "B", "A", "B"]
        assert sections[-1][1] == pytest.approx(64.0)

    def test_boundaries_are_bar_lines(self, abab):
        sections, downbeats = abab
        song_end = 64.0
        for start, end, _ in sections:
            assert start in downbeats
            assert end in downbeats or end == pytest.approx(song_end)
            assert end - start >= MIN_SECTION_BARS * BAR_S - 1e-6

    def test_sections_tile_the_bar_grid(self, abab):
        sections, _ = abab
        for (_, end, _), (start, _, _) in zip(sections, sections[1:]):
            assert end == start

    def test_sections_that_cycle_through_chords_each_bar(self):
        """Verse and chorus each change chord every bar; single bars of
        one section then differ as much as bars of two (render fixture:
        eight bars of verse, eight of chorus, four of verse, at 100 BPM)."""
        from scripts.render_ui_review import SAMPLE_RATE, synth_stems

        stems = synth_stems(4)
        mono = sum(s.mean(axis=1) for s in stems.values()).astype(np.float32)
        downbeats = [i * 2.4 for i in range(20)]
        sections = detect_sections(mono, SAMPLE_RATE, [], downbeats)
        assert [(round(s, 1), label) for s, _, label in sections] == [
            (0.0, "A"), (19.2, "B"), (38.4, "A"),
        ]

    @pytest.mark.parametrize("seed", range(6))
    def test_white_noise_has_no_sections(self, seed):
        """Bars that vary at random are not sections (#246 review)."""
        audio = (
            0.3 * np.random.default_rng(seed).standard_normal(SR * 120)
        ).astype(np.float32)
        downbeats = [i * BAR_S for i in range(60)]
        assert detect_sections(audio, SR, [], downbeats) == []

    def test_a_song_that_never_changes_has_none(self):
        audio, beats, downbeats = _uniform_loop()
        assert detect_sections(audio, SR, beats, downbeats) == []

    def test_too_short_or_no_grid_is_empty(self):
        audio, beats, downbeats = _structured_song("A", bars=6)
        assert detect_sections(audio, SR, beats, downbeats) == []
        long_audio, _, _ = _structured_song("AB")
        assert detect_sections(long_audio, SR, [], []) == []

    def test_reuses_given_chroma(self):
        audio, beats, downbeats = _structured_song("AB")
        chroma = np.zeros((12, 400))
        chroma[0] = 1.0
        # Flat harmony leaves timbre and loudness to find the change.
        sections = detect_sections(
            audio, SR, beats, downbeats, chroma=chroma,
            hop_length=int(SR * 32.0 / 400),
        )
        assert [round(s) for s, _, _ in sections] == [0, 16]

    def test_full_length_song_with_fills_and_drift_does_not_over_segment(self):
        """A 160-bar song with 4-bar call-and-response licks, a turnaround, and
        gradual arrangement drift keeps 4 clean ABAB sections of >= 8 bars."""
        rng = np.random.default_rng(7)
        hop = 4096
        n_bars = 160
        bar_n = int(BAR_S * SR)
        t_bar = np.arange(bar_n) / SR
        downbeats = [i * BAR_S for i in range(n_bars)]

        a_chords = [(261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
        b_chords = [(174.61, 220.0, 261.63), (220.0, 261.63, 329.63)]
        bars_audio = []
        bar_pcs = []
        for i in range(n_bars):
            if i < 40:
                freqs = a_chords[i % 2]
                pcs = (0, 4, 7) if i % 2 == 0 else (7, 11, 2)
                amp, harm, drum = 0.20, 2, 0.04
            elif i < 80:
                freqs = b_chords[i % 2]
                pcs = (5, 9, 0) if i % 2 == 0 else (9, 0, 4)
                call = ((i - 40) // 4) % 2 == 0
                amp = 0.50 if call else 0.36
                harm = 6 if call else 2
                drum = 0.35 if call else 0.08
            elif i < 120:
                freqs = a_chords[i % 2]
                pcs = (0, 4, 7) if i % 2 == 0 else (7, 11, 2)
                fill = 96 <= i < 100
                amp = 0.30 if fill else 0.24
                harm = 3 if fill else 2
                drum = 0.26 if fill else 0.14
            else:
                freqs = b_chords[i % 2]
                pcs = (5, 9, 0) if i % 2 == 0 else (9, 0, 4)
                call = ((i - 120) // 4) % 2 == 0
                amp = 0.55 if call else 0.40
                harm = 6 if call else 2
                drum = 0.39 if call else 0.10
            sig = _tone(freqs, t_bar, harmonics=harm) * amp
            beat = np.mod(t_bar, BAR_S / 4)
            sig += drum * np.exp(-40 * beat) * rng.standard_normal(bar_n)
            bars_audio.append(sig.astype(np.float32))
            bar_pcs.append(pcs)

        audio = np.concatenate(bars_audio)
        n_frames = int(np.ceil(len(audio) / hop)) + 1
        chroma = np.full((12, n_frames), 0.05, dtype=np.float32)
        for i, pcs in enumerate(bar_pcs):
            f0 = int(i * BAR_S * SR // hop)
            f1 = min(n_frames, int((i + 1) * BAR_S * SR // hop) + 1)
            for pc in pcs:
                chroma[pc, f0:f1] = 1.0

        sections = detect_sections(
            audio, SR, [], downbeats, chroma=chroma, hop_length=hop,
        )
        assert len(sections) == 4
        assert [label for _, _, label in sections] == ["A", "B", "A", "B"]
        for start, end, _ in sections:
            assert end - start >= section_scale(n_bars) * BAR_S - 1e-6


def test_section_scale_widens_for_full_length_songs():
    assert section_scale(20) == 4
    assert section_scale(32) == 4
    assert section_scale(60) == 6
    assert section_scale(80) == 8
    assert section_scale(200) == 8


class TestQueries:
    SECTIONS = [(1.0, 9.0, "A"), (9.0, 17.0, "B"), (17.0, 25.0, "A")]

    @pytest.mark.parametrize("seconds, index", [
        (0.5, None), (1.0, 0), (8.99, 0), (9.0, 1), (24.9, 2), (25.0, None),
    ])
    def test_section_index_at(self, seconds, index):
        assert section_index_at(self.SECTIONS, seconds) == index

    def test_empty(self):
        assert section_index_at([], 3.0) is None

    def test_parse_sections_drops_malformed(self):
        raw = [[9, 17, "B"], [1, 9, "A"], ["x", 2, "C"], [5, 4, "D"], 7]
        assert parse_sections(raw) == [(1.0, 9.0, "A"), (9.0, 17.0, "B")]
        assert parse_sections("nope") == []

    def test_parse_sections_drops_overlaps(self):
        """Saved sections tile the song; one that starts inside another
        is corrupt and dropped (#246 review)."""
        raw = [[0, 1, "A"], [0.5, 3, "D"], [1, 2, "B"], [2, 4, "C"]]
        assert parse_sections(raw) == [
            (0.0, 1.0, "A"), (1.0, 2.0, "B"), (2.0, 4.0, "C"),
        ]


# -- Editing (#309) -------------------------------------------------------------

EDIT_SECTIONS = [(2.0, 18.0, "A"), (18.0, 34.0, "B"), (34.0, 50.0, "A")]
BARS = [2.0 + 2.0 * i for i in range(25)]  # every 2 s from 2 to 50


@pytest.mark.parametrize("label, expected", [
    ("A", "Section A"), ("Z", "Section Z"), ("S27", "Section S27"),
    ("Chorus", "Chorus"), ("a", "a"), ("S", "Section S"), ("S1x", "S1x"), ("S\u00b2", "S\u00b2"),
])
def test_section_name(label, expected):
    assert section_name(label) == expected


def test_clean_section_name_trims_and_caps():
    assert clean_section_name("  Big   chorus ") == "Big chorus"
    assert len(clean_section_name("x" * 100)) == MAX_SECTION_NAME_LENGTH
    assert clean_section_name("   ") == ""


def test_snap_to_bar():
    assert snap_to_bar(9.1, BARS, 0.0, 50.0) == 10.0
    # The nearest bar line in range, not the nearest overall.
    assert snap_to_bar(9.1, BARS, 11.0, 50.0) == 12.0
    assert snap_to_bar(9.1, BARS, 10.5, 11.5) is None
    # No bar lines: the time itself, kept in range.
    assert snap_to_bar(9.1, [], 0.0, 50.0) == 9.1
    assert snap_to_bar(60.0, [], 0.0, 50.0) == 50.0
    assert snap_to_bar(5.0, [], 6.0, 5.0) is None


def test_rename_section():
    edited = rename_section(EDIT_SECTIONS, 1, "  Chorus ")
    assert edited == [(2.0, 18.0, "A"), (18.0, 34.0, "Chorus"), (34.0, 50.0, "A")]
    assert EDIT_SECTIONS[1][2] == "B"  # the input is left alone
    assert rename_section(EDIT_SECTIONS, 1, "  ") is None
    # Its own name, either way it is shown, is no change.
    assert rename_section(EDIT_SECTIONS, 1, "B") is None
    assert rename_section(EDIT_SECTIONS, 1, " Section B ") is None
    assert rename_section(EDIT_SECTIONS, 3, "Solo") is None


def test_move_boundary_lands_on_a_bar_line():
    edited = move_boundary(EDIT_SECTIONS, 1, 21.3, BARS)
    assert edited == [(2.0, 22.0, "A"), (22.0, 34.0, "B"), (34.0, 50.0, "A")]


def test_move_boundary_keeps_both_sides_long_enough():
    edited = move_boundary(EDIT_SECTIONS, 1, 100.0)
    assert edited[1] == (34.0 - MIN_EDITED_SECTION_S, 34.0, "B")
    edited = move_boundary(EDIT_SECTIONS, 1, -5.0)
    assert edited[0] == (2.0, 2.0 + MIN_EDITED_SECTION_S, "A")
    # The first section's start is not a line between two sections.
    assert move_boundary(EDIT_SECTIONS, 0, 5.0) is None
    assert move_boundary(EDIT_SECTIONS, 3, 5.0) is None


def test_split_section_cuts_on_a_bar_line_and_keeps_the_name():
    edited = split_section(EDIT_SECTIONS, 25.1, BARS)
    assert edited == [
        (2.0, 18.0, "A"), (18.0, 26.0, "B"), (26.0, 34.0, "B"),
        (34.0, 50.0, "A"),
    ]
    assert split_section(EDIT_SECTIONS, 70.0, BARS) is None
    # No room: a section of one bar cannot be cut on a bar line.
    assert split_section([(2.0, 4.0, "A")], 3.0, BARS) is None


def test_merge_with_next_keeps_the_first_name():
    edited = merge_with_next(EDIT_SECTIONS, 0)
    assert edited == [(2.0, 34.0, "A"), (34.0, 50.0, "A")]
    assert merge_with_next(EDIT_SECTIONS, 2) is None
    assert merge_with_next(EDIT_SECTIONS, -1) is None
