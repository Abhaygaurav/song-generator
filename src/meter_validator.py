"""Meter Validator — programmatic syllable counting and enforcement.

Uses the Hindi Phonemizer to decompose Devanagari text into phonemes,
then counts vowel nuclei to determine exact syllable count. Provides
validation against a target meter derived from BPM.
"""

import re
from typing import List

from src.hindi_phonemizer import HindiPhonemizer


# Vowel nuclei in the romanized phonemizer output
VOWEL_PATTERNS = re.compile(
    r"(aa|ee|oo|ai|au|ri|a|i|u|e|o)",
    re.IGNORECASE,
)


class MeterValidator:
    """Validates syllable counts in Hindi lyrics lines."""

    def __init__(
        self,
        phonemizer: HindiPhonemizer,
        target_syllables: int,
        tolerance: int = 2,
    ):
        """
        Args:
            phonemizer: HindiPhonemizer instance for transliteration
            target_syllables: Target syllable count per line
            tolerance: Acceptable deviation from target (±tolerance)
        """
        self.phonemizer = phonemizer
        self.target_syllables = target_syllables
        self.tolerance = tolerance

    def count_syllables(self, line: str) -> int:
        """
        Count syllables in a Devanagari line.

        Phonemizes the text, then counts vowel nuclei in the romanized
        output. Each vowel nucleus = 1 syllable.

        Args:
            line: Hindi text in Devanagari script

        Returns:
            Number of syllables detected
        """
        if not line.strip():
            return 0

        romanized = self.phonemizer.phonemize(line)
        if not romanized.strip():
            return 0

        # Count vowel nuclei
        # We need to match longer patterns first (aa, ee, oo, ai, au)
        # before single vowels (a, i, u, e, o)
        vowels = VOWEL_PATTERNS.findall(romanized)
        return len(vowels)

    def validate_line(self, line: str) -> bool:
        """
        Check if a line's syllable count is within target ± tolerance.

        Args:
            line: Hindi text line to validate

        Returns:
            True if syllable count is in [target - tolerance, target + tolerance]
        """
        count = self.count_syllables(line)
        low = self.target_syllables - self.tolerance
        high = self.target_syllables + self.tolerance
        return low <= count <= high

    def count_all_lines(self, lines: List[str]) -> List[int]:
        """Count syllables for a list of lines."""
        return [self.count_syllables(line) for line in lines]

    @staticmethod
    def get_target_for_bpm(bpm: int) -> int:
        """
        Map BPM to target syllable count.

        60-90 BPM (slow) → 8 syllables
        91-130 BPM (moderate) → 10 syllables
        131-180 BPM (fast) → 12 syllables

        Args:
            bpm: Beats per minute

        Returns:
            Target syllable count per line
        """
        if bpm <= 90:
            return 8
        elif bpm <= 130:
            return 10
        else:
            return 12
