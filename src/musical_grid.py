"""Musical Grid module — derives BPM, key, and scale from mood.

Establishes a shared set of musical parameters that all downstream
pipeline stages (MIDI melody, DiffSinger, MusicGen, alignment) use
to stay synchronized.
"""

import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


# Semitone intervals from root for each scale type
SCALE_INTERVALS = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "natural_minor": (0, 2, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
}

# Note name → semitone offset from C
NOTE_TO_SEMITONE = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4,
    "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10,
    "B": 11,
}

# Common ragas with ascending pitch intervals (relative to root)
RAGA_INTERVALS = {
    "bhairav": (0, 1, 4, 5, 7, 8, 11),
    "yaman": (0, 2, 4, 6, 7, 9, 11),
    "malkauns": (0, 3, 5, 8, 10),
    "kafi": (0, 2, 3, 5, 7, 9, 10),
    "bhimpalasi": (0, 2, 3, 5, 7, 9, 10),
    "desh": (0, 2, 4, 5, 7, 9, 10),
}

# Mood keyword lists (reused from LyricsGenerator for consistency)
SLOW_KEYWORDS = [
    "sad", "melancholic", "lonely", "heartbreak", "pain", "dard",
    "grief", "sorrow", "tragic", "crying", "tears", "separation",
    "judai", "alvida", "broken", "lost", "despair", "gloomy",
]

MODERATE_KEYWORDS = [
    "romantic", "love", "pyaar", "monsoon", "rain", "dreamy",
    "tender", "gentle", "longing", "desire", "ishq", "mohabbat",
    "baarish", "soothing", "calm", "peaceful", "beautiful",
    "nazuk", "soft", "sweet",
]

FAST_KEYWORDS = [
    "happy", "celebration", "dance", "party", "energetic", "joy",
    "festive", "exciting", "upbeat", "wedding", "shaadi", "masti",
    "dhamaal", "dhoom", "khushi", "fun", "lively", "peppy", "groovy",
]

# Mood category → key options
MOOD_KEY_MAP = {
    "slow": [("A", "natural_minor"), ("D", "natural_minor"), ("E", "natural_minor")],
    "moderate": [("C", "major"), ("G", "major"), ("F", "major"), ("D", "natural_minor")],
    "fast": [("D", "major"), ("A", "major"), ("G", "major"), ("C", "major")],
}


@dataclass(frozen=True)
class MusicalGrid:
    """Immutable musical parameters shared across all pipeline stages."""

    bpm: int
    key_root: str
    scale_type: str
    allowed_pitches: Tuple[int, ...]
    raga: Optional[str] = None

    @classmethod
    def from_mood(cls, mood: str, raga: Optional[str] = None) -> "MusicalGrid":
        """
        Derive a musical grid from a mood string.

        Maps mood keywords to BPM range, key, and scale. If a raga is
        specified, uses the raga's pitch set instead of a standard scale.

        Args:
            mood: Natural language mood description
            raga: Optional raga name (bhairav, yaman, malkauns, kafi, bhimpalasi, desh)

        Returns:
            Frozen MusicalGrid instance
        """
        tempo_category = _derive_tempo_category(mood)
        bpm = _derive_bpm(tempo_category)
        key_root, scale_type = _derive_key(tempo_category)

        if raga and raga.lower() in RAGA_INTERVALS:
            intervals = RAGA_INTERVALS[raga.lower()]
            allowed_pitches = _build_pitch_set(key_root, intervals)
            return cls(
                bpm=bpm,
                key_root=key_root,
                scale_type=f"raga_{raga.lower()}",
                allowed_pitches=tuple(allowed_pitches),
                raga=raga.lower(),
            )

        intervals = SCALE_INTERVALS[scale_type]
        allowed_pitches = _build_pitch_set(key_root, intervals)

        return cls(
            bpm=bpm,
            key_root=key_root,
            scale_type=scale_type,
            allowed_pitches=tuple(allowed_pitches),
            raga=None,
        )


def _derive_tempo_category(mood: str) -> str:
    """Map mood to tempo category: slow, moderate, or fast."""
    mood_lower = mood.lower()

    for keyword in SLOW_KEYWORDS:
        if keyword in mood_lower:
            return "slow"

    for keyword in FAST_KEYWORDS:
        if keyword in mood_lower:
            return "fast"

    for keyword in MODERATE_KEYWORDS:
        if keyword in mood_lower:
            return "moderate"

    return "moderate"


def _derive_bpm(category: str) -> int:
    """Map tempo category to a BPM value with slight randomization."""
    ranges = {
        "slow": (60, 90),
        "moderate": (91, 130),
        "fast": (131, 180),
    }
    low, high = ranges.get(category, (91, 130))
    center = (low + high) // 2
    jitter = random.randint(-5, 5)
    return max(low, min(high, center + jitter))


def _derive_key(category: str) -> Tuple[str, str]:
    """Map tempo category to a key root and scale type."""
    options = MOOD_KEY_MAP.get(category, MOOD_KEY_MAP["moderate"])
    return random.choice(options)


def _build_pitch_set(key_root: str, intervals: Tuple[int, ...]) -> List[int]:
    """Build all MIDI pitches in range 36-84 belonging to the given scale."""
    root_semitone = NOTE_TO_SEMITONE.get(key_root, 0)
    valid_pitch_classes = set((root_semitone + i) % 12 for i in intervals)

    pitches = []
    for midi_note in range(36, 85):
        if midi_note % 12 in valid_pitch_classes:
            pitches.append(midi_note)

    return pitches
