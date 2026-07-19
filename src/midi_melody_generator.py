"""MIDI Melody Generator — procedural melody constrained to musical grid.

Generates one MIDI note per syllable, locked to the BPM grid, with pitches
constrained to the scale/raga defined in the MusicalGrid. Favors stepwise
motion and limits max interval to a perfect fifth (7 semitones).
"""

import random
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import mido

from src.musical_grid import MusicalGrid


@dataclass
class MidiNote:
    """A single MIDI note."""

    pitch: int  # MIDI note number
    onset_beats: float  # Onset time in beats from start
    duration_beats: float  # Duration in beats
    velocity: int = 80  # 1-127


@dataclass
class MidiSequence:
    """A complete MIDI melody sequence."""

    notes: List[MidiNote] = field(default_factory=list)
    bpm: int = 120
    ticks_per_beat: int = 480


class MidiMelodyGenerator:
    """Generates MIDI melodies constrained to a musical grid."""

    MAX_INTERVAL = 7  # Perfect fifth in semitones

    def __init__(
        self,
        grid: MusicalGrid,
        vocal_range: Tuple[int, int] = (48, 72),
    ):
        """
        Args:
            grid: MusicalGrid defining BPM, key, and allowed pitches
            vocal_range: (low, high) MIDI note bounds for the singer
        """
        self.grid = grid
        self.vocal_range = vocal_range

        # Filter allowed pitches to vocal range
        self.pitches_in_range = [
            p for p in grid.allowed_pitches
            if vocal_range[0] <= p <= vocal_range[1]
        ]

        if not self.pitches_in_range:
            # Fallback: use full allowed pitches
            self.pitches_in_range = list(grid.allowed_pitches)

    def generate_melody(
        self,
        syllable_counts: List[List[int]],
    ) -> MidiSequence:
        """
        Generate MIDI for all sections.

        Args:
            syllable_counts: Per-section, per-line syllable counts
                e.g., [[10, 10, 8, 8], [10, 10, 10, 10], ...]

        Returns:
            Complete MidiSequence with all notes
        """
        sequence = MidiSequence(bpm=self.grid.bpm)
        cumulative_onset = 0.0
        prev_pitch: Optional[int] = None

        for section_counts in syllable_counts:
            for line_syllables in section_counts:
                line_notes = self.generate_line_melody(line_syllables, prev_pitch)

                # Assign onsets relative to cumulative position
                for note in line_notes:
                    note.onset_beats += cumulative_onset
                    sequence.notes.append(note)

                # Advance cumulative onset by line duration
                cumulative_onset += float(line_syllables)

                # Track last pitch for continuity
                if line_notes:
                    prev_pitch = line_notes[-1].pitch

            # Add 2 beats of rest between sections
            cumulative_onset += 2.0

        return sequence

    def generate_line_melody(
        self,
        syllable_count: int,
        prev_pitch: Optional[int] = None,
    ) -> List[MidiNote]:
        """
        Generate melody for a single line. One note per syllable.

        Args:
            syllable_count: Number of syllables (= number of notes)
            prev_pitch: Last pitch of previous line for continuity

        Returns:
            List of MidiNote objects (onset_beats are relative to line start)
        """
        if syllable_count <= 0:
            return []

        notes: List[MidiNote] = []
        current_pitch = prev_pitch or self._pick_starting_pitch()

        for i in range(syllable_count):
            if i == 0 and prev_pitch is None:
                pitch = current_pitch
            else:
                pitch = self._pick_next_pitch(current_pitch)

            note = MidiNote(
                pitch=pitch,
                onset_beats=float(i),
                duration_beats=1.0,
                velocity=random.randint(70, 100),
            )
            notes.append(note)
            current_pitch = pitch

        return notes

    def _pick_starting_pitch(self) -> int:
        """Pick a starting pitch near the center of the vocal range."""
        center = (self.vocal_range[0] + self.vocal_range[1]) // 2
        # Find closest pitch in range to center
        closest = min(self.pitches_in_range, key=lambda p: abs(p - center))
        return closest

    def _pick_next_pitch(self, current: int) -> int:
        """
        Pick the next pitch favoring stepwise motion.

        Rules:
        - Must be in pitches_in_range
        - Must be within MAX_INTERVAL (7 semitones) of current
        - Weighted toward smaller intervals (±1-2 semitones preferred)
        """
        candidates = [
            p for p in self.pitches_in_range
            if abs(p - current) <= self.MAX_INTERVAL and p != current
        ]

        if not candidates:
            # Fallback: allow repeating current pitch
            return current

        # Weight by proximity (closer = higher weight)
        weights = []
        for p in candidates:
            distance = abs(p - current)
            if distance <= 2:
                weights.append(4.0)
            elif distance <= 4:
                weights.append(2.0)
            else:
                weights.append(1.0)

        return random.choices(candidates, weights=weights, k=1)[0]

    def save_midi(self, sequence: MidiSequence, output_path: Optional[Path] = None) -> Path:
        """
        Save MidiSequence to a standard MIDI file.

        Args:
            sequence: The melody to save
            output_path: Where to save (auto-generated if None)

        Returns:
            Path to the saved MIDI file
        """
        if output_path is None:
            output_path = Path(tempfile.mktemp(suffix=".mid", prefix="melody_"))

        mid = mido.MidiFile(ticks_per_beat=sequence.ticks_per_beat)
        track = mido.MidiTrack()
        mid.tracks.append(track)

        # Set tempo
        tempo = mido.bpm2tempo(sequence.bpm)
        track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))

        # Convert notes to MIDI events sorted by onset
        events = []
        for note in sorted(sequence.notes, key=lambda n: n.onset_beats):
            onset_ticks = int(note.onset_beats * sequence.ticks_per_beat)
            duration_ticks = int(note.duration_beats * sequence.ticks_per_beat)
            events.append(("note_on", onset_ticks, note.pitch, note.velocity))
            events.append(("note_off", onset_ticks + duration_ticks, note.pitch, 0))

        # Sort by absolute tick time
        events.sort(key=lambda e: e[1])

        # Convert to delta times
        prev_tick = 0
        for event_type, abs_tick, pitch, velocity in events:
            delta = abs_tick - prev_tick
            if event_type == "note_on":
                track.append(mido.Message("note_on", note=pitch, velocity=velocity, time=delta))
            else:
                track.append(mido.Message("note_off", note=pitch, velocity=0, time=delta))
            prev_tick = abs_tick

        output_path.parent.mkdir(parents=True, exist_ok=True)
        mid.save(str(output_path))
        return output_path
