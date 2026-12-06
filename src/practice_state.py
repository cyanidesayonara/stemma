"""Per-song practice state: the loop region, speed, and pitch last used,
the loops saved for the song, the song's sections as the user edited
them, and each stem's pan and EQ.

Kept in the settings store next to the per-song detection results rather
than in ``library.json``: it changes on every loop or speed adjustment, and
must not be blocked by (or add writes to) the durable library index.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math

from src.player import PITCH_MAX_SEMITONES, PITCH_MIN_SEMITONES, SPEED_PRESETS
from src.song_sections import clean_section_name, parse_sections, section_name
from src.stem_tone import StemEq, clamp_db, clamp_pan

# A song keeps at most this many saved loops (#299): enough for every hard
# spot in a long song, few enough for one menu.
MAX_SAVED_LOOPS = 20
MAX_LOOP_NAME_LENGTH = 40
# A loop within this of a section's bounds is that section: loop points come
# back from the player in whole frames.
_SECTION_TOLERANCE_S = 0.01


def _loop_point(value) -> float | None:
    """Return *value* as a loop point in seconds, or None if unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        seconds = float(value)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _clock(seconds: float) -> str:
    """Format *seconds* as m:ss."""
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}:{rest:02d}"


@dataclass(frozen=True)
class SavedLoop:
    """A named A-B region the player wants to come back to."""

    name: str
    a: float
    b: float

    def label(self) -> str:
        """Menu text: the name and its times, "Solo (1:40-2:12)"."""
        return f"{self.name} ({_clock(self.a)}-{_clock(self.b)})"


def _saved_loop(item) -> SavedLoop | None:
    """Parse one stored loop, or None when it cannot be used."""
    if not isinstance(item, dict):
        return None
    name = item.get("name")
    if not isinstance(name, str):
        return None
    name = name.strip()[:MAX_LOOP_NAME_LENGTH].strip()
    a = _loop_point(item.get("a"))
    b = _loop_point(item.get("b"))
    if not name or a is None or b is None or b <= a:
        return None
    return SavedLoop(name, a, b)


def _saved_loops(value) -> tuple[SavedLoop, ...]:
    """Parse the stored list, keeping the usable loops, at most the cap.

    A repeated name or region (only a hand-edited store has one) keeps its
    first entry, as saving would have refused the rest.
    """
    if not isinstance(value, list):
        return ()
    loops: list[SavedLoop] = []
    names: set[str] = set()
    regions: set[tuple[float, float]] = set()
    for loop in map(_saved_loop, value):
        if loop is None:
            continue
        name = loop.name.casefold()
        if name in names or (loop.a, loop.b) in regions:
            continue
        names.add(name)
        regions.add((loop.a, loop.b))
        loops.append(loop)
    return tuple(loops[:MAX_SAVED_LOOPS])


def unique_loop_name(name: str, taken) -> str:
    """*name*, numbered ("Solo 2") if a saved loop already has it.

    Names compare without case or surrounding spaces, as a reader would.
    """
    base = name.strip()[:MAX_LOOP_NAME_LENGTH].strip()
    used = {loop.name.strip().casefold() for loop in taken}
    if base.casefold() not in used:
        return base
    number = 2
    while f"{base} {number}".casefold() in used:
        number += 1
    return f"{base} {number}"


def default_loop_name(a: float, b: float, sections, taken) -> str:
    """The name a new loop is offered: its section, else its times.

    A loop over exactly one section is named for it ("Section B", or
    "Chorus" once renamed); any other is "1:40-3:00". Either is numbered if
    a saved loop already has it.
    """
    for start, end, label in sections or ():
        if (
            abs(start - a) <= _SECTION_TOLERANCE_S
            and abs(end - b) <= _SECTION_TOLERANCE_S
        ):
            return unique_loop_name(section_name(label), taken)
    return unique_loop_name(f"{_clock(a)}-{_clock(b)}", taken)


def _edited_sections(value) -> tuple[tuple[float, float, str], ...] | None:
    """Parse the stored section edits; None (use detection) when unusable."""
    if not isinstance(value, list):
        return None
    sections = tuple(
        (start, end, clean_section_name(label) or "A")
        for start, end, label in parse_sections(value)
    )
    return sections or None


def _stem_pans(value) -> dict[str, float]:
    """Parse stored pans, keeping the stems that are off centre."""
    if not isinstance(value, dict):
        return {}
    pans = {}
    for name, pan in value.items():
        if isinstance(name, str) and not isinstance(pan, bool):
            pan = clamp_pan(pan)
            if pan:
                pans[name] = pan
    return pans


def _stem_eqs(value) -> dict[str, tuple[float, float, float]]:
    """Parse stored EQs as ``name: (low, mid, high)``, dropping flat ones."""
    if not isinstance(value, dict):
        return {}
    eqs = {}
    for name, bands in value.items():
        if not isinstance(name, str) or not isinstance(bands, list):
            continue
        if len(bands) != 3 or any(isinstance(b, bool) for b in bands):
            continue
        eq = tuple(clamp_db(b) for b in bands)
        if any(eq):
            eqs[name] = eq
    return eqs


@dataclass(frozen=True)
class PracticeState:
    """The practice settings a song was last left with."""

    loop_a: float | None = None
    loop_b: float | None = None
    looping: bool = False
    speed: float = 1.0
    pitch: int = 0
    saved_loops: tuple[SavedLoop, ...] = ()
    # The song's sections as the user edited them (#309), or None to show
    # what detection found.
    sections: tuple[tuple[float, float, str], ...] | None = None
    # Each stem's pan (-1 left to 1 right) and EQ (low, mid, high in dB),
    # for the stems that are not centred or flat (#310).
    stem_pans: dict[str, float] = field(default_factory=dict)
    stem_eqs: dict[str, tuple[float, float, float]] = field(
        default_factory=dict,
    )

    def stem_eq(self, name: str) -> StemEq:
        """The stored EQ for stem *name* (flat when none)."""
        return StemEq(*self.stem_eqs.get(name, (0.0, 0.0, 0.0)))

    @property
    def is_default(self) -> bool:
        """True when there is nothing worth storing or showing."""
        return self == PracticeState()

    @property
    def has_region(self) -> bool:
        """True when both loop points are set in order."""
        return (
            self.loop_a is not None
            and self.loop_b is not None
            and self.loop_b > self.loop_a
        )

    def to_json(self) -> str:
        """Serialize for the settings store."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw) -> PracticeState:
        """Parse stored text; anything malformed falls back to its default."""
        try:
            data = json.loads(raw) if isinstance(raw, str) and raw else {}
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            return cls()
        speed = data.get("speed")
        if isinstance(speed, bool) or speed not in SPEED_PRESETS:
            speed = 1.0
        pitch = data.get("pitch")
        if isinstance(pitch, bool) or not isinstance(pitch, int):
            pitch = 0
        return cls(
            loop_a=_loop_point(data.get("loop_a")),
            loop_b=_loop_point(data.get("loop_b")),
            looping=data.get("looping") is True,
            speed=float(speed),
            pitch=max(PITCH_MIN_SEMITONES, min(PITCH_MAX_SEMITONES, pitch)),
            saved_loops=_saved_loops(data.get("saved_loops")),
            sections=_edited_sections(data.get("sections")),
            stem_pans=_stem_pans(data.get("stem_pans")),
            stem_eqs=_stem_eqs(data.get("stem_eqs")),
        )

    def badge_text(self) -> str:
        """Compact form for a library row, e.g. ``A-B 0.75x +2``."""
        parts = []
        if self.has_region:
            parts.append("A-B")
        if self.speed != 1.0:
            parts.append(f"{self.speed:g}x")
        if self.pitch:
            parts.append(f"{self.pitch:+d}")
        return " ".join(parts)

    def description_lines(self) -> list[str]:
        """Spelled-out form for tooltips and assistive technology."""
        lines = []
        if self.has_region:
            lines.append(f"Loop {_clock(self.loop_a)} to {_clock(self.loop_b)}")
        if self.speed != 1.0:
            lines.append(f"Speed {self.speed:g}x")
        if self.pitch:
            unit = "semitone" if abs(self.pitch) == 1 else "semitones"
            lines.append(f"Pitch {self.pitch:+d} {unit}")
        if self.saved_loops:
            count = len(self.saved_loops)
            lines.append(f"{count} saved loop{'' if count == 1 else 's'}")
        return lines
