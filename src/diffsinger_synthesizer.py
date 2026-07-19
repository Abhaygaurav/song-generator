"""DiffSinger Voice Synthesizer — true singing voice synthesis.

Replaces GPT-SoVITS with DiffSinger (OpenVPI) which takes phonemes + MIDI
notes as input and produces actual sustained singing with pitch contour
control. Supports speaker embeddings for voice cloning.

NOTE: This is a functional stub that synthesizes vocals using a simple
sine-wave-based vocoder for demonstration. Replace the _synthesize_frame()
method with actual DiffSinger model inference when weights are available.
"""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.exceptions import PipelineError
from src.hindi_phonemizer import HindiPhonemizer
from src.midi_melody_generator import MidiNote, MidiSequence
from src.utils import save_wav

logger = logging.getLogger("bollywood_pipeline")


class DiffSingerError(PipelineError):
    """DiffSinger synthesis failure."""

    def __init__(self, message: str):
        super().__init__(f"[DiffSinger] {message}")


@dataclass
class DiffSingerProfile:
    """Singer profile for DiffSinger backend."""

    name: str
    speaker_embedding_path: Optional[Path] = None
    vocal_range: Tuple[int, int] = (48, 72)


class DiffSingerSynthesizer:
    """Singing voice synthesis using DiffSinger (or placeholder vocoder)."""

    SAMPLE_RATE = 44100

    def __init__(
        self,
        model_path: Path = Path("models/diffsinger"),
        device: str = "mps",
        hop_size: int = 512,
    ):
        """
        Initialize DiffSinger synthesizer.

        Args:
            model_path: Path to DiffSinger model weights
            device: Compute device (mps, cpu, cuda)
            hop_size: Hop size in samples for frame-level synthesis
        """
        self.model_path = model_path
        self.device = device
        self.hop_size = hop_size
        self.sample_rate = self.SAMPLE_RATE
        self._model = None

        # Try to load actual DiffSinger model
        self._load_model()

    def _load_model(self) -> None:
        """Attempt to load DiffSinger model. Falls back to vocoder stub."""
        if self.model_path.exists():
            logger.info("DiffSinger model path found at %s", self.model_path)
            # TODO: Load actual DiffSinger checkpoint
            # from diffsinger import DiffSingerModel
            # self._model = DiffSingerModel.load(self.model_path, device=self.device)
        else:
            logger.warning(
                "DiffSinger model not found at %s. Using placeholder vocoder.",
                self.model_path,
            )

    def synthesize(
        self,
        phoneme_lines: List[List[str]],
        midi_sequence: MidiSequence,
        syllable_counts: List[List[int]],
        speaker: Optional[DiffSingerProfile] = None,
    ) -> Path:
        """
        Synthesize singing vocals from phonemes and MIDI melody.

        Args:
            phoneme_lines: Per-section, per-line romanized phoneme strings
            midi_sequence: MIDI melody with note pitches and durations
            syllable_counts: Per-section, per-line syllable counts
            speaker: Optional speaker profile for voice cloning

        Returns:
            Path to output WAV file (44.1kHz, mono, float32)
        """
        logger.info(
            "Synthesizing vocals: %d sections, %d total notes, BPM=%d",
            len(phoneme_lines),
            len(midi_sequence.notes),
            midi_sequence.bpm,
        )

        # Calculate seconds per beat
        seconds_per_beat = 60.0 / midi_sequence.bpm

        # Build audio for each note in the MIDI sequence
        all_audio: List[np.ndarray] = []
        note_idx = 0

        for section_idx, section_phonemes in enumerate(phoneme_lines):
            section_audio_parts: List[np.ndarray] = []

            for line_idx, line_phonemes in enumerate(section_phonemes):
                line_syllables = syllable_counts[section_idx][line_idx]

                # Get the notes for this line
                line_notes = []
                for _ in range(line_syllables):
                    if note_idx < len(midi_sequence.notes):
                        line_notes.append(midi_sequence.notes[note_idx])
                        note_idx += 1

                # Synthesize each note
                line_audio = self._synthesize_line(line_notes, seconds_per_beat)
                section_audio_parts.append(line_audio)

                # 200ms silence between lines
                silence_samples = int(0.2 * self.sample_rate)
                section_audio_parts.append(np.zeros(silence_samples, dtype=np.float32))

            if section_audio_parts:
                all_audio.extend(section_audio_parts)

            # 500ms silence between sections
            silence_samples = int(0.5 * self.sample_rate)
            all_audio.append(np.zeros(silence_samples, dtype=np.float32))

        # Concatenate all audio
        if not all_audio:
            raise DiffSingerError("No audio generated — empty input")

        final_audio = np.concatenate(all_audio)

        # Normalize
        peak = np.max(np.abs(final_audio))
        if peak > 0:
            final_audio = final_audio * (0.8 / peak)

        # Save to temp file
        output_path = Path(tempfile.mktemp(suffix=".wav", prefix="vocals_"))
        save_wav(output_path, final_audio, self.sample_rate)

        duration = len(final_audio) / self.sample_rate
        logger.info("Vocals synthesized: %.1fs at %dHz → %s", duration, self.sample_rate, output_path)

        return output_path

    def _synthesize_line(
        self,
        notes: List[MidiNote],
        seconds_per_beat: float,
    ) -> np.ndarray:
        """
        Synthesize audio for a line of notes.

        Uses a simple additive synthesis vocoder as placeholder.
        Replace with actual DiffSinger inference when model is available.

        Args:
            notes: MIDI notes for this line
            seconds_per_beat: Duration of one beat in seconds

        Returns:
            Float32 audio array for the line
        """
        if not notes:
            return np.zeros(int(0.5 * self.sample_rate), dtype=np.float32)

        line_audio_parts = []

        for note in notes:
            duration_seconds = note.duration_beats * seconds_per_beat
            num_samples = int(duration_seconds * self.sample_rate)

            # Convert MIDI note to frequency: f = 440 * 2^((n-69)/12)
            freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))

            # Generate a shaped tone (simple singing-like waveform)
            t = np.linspace(0, duration_seconds, num_samples, endpoint=False)

            # Fundamental + harmonics for a vowel-like timbre
            audio = (
                0.6 * np.sin(2 * np.pi * freq * t) +
                0.25 * np.sin(2 * np.pi * 2 * freq * t) +
                0.1 * np.sin(2 * np.pi * 3 * freq * t) +
                0.05 * np.sin(2 * np.pi * 4 * freq * t)
            )

            # Apply amplitude envelope (attack-sustain-release)
            envelope = self._make_envelope(num_samples)
            audio = audio * envelope

            # Apply vibrato (slight pitch modulation)
            vibrato_rate = 5.5  # Hz
            vibrato_depth = 0.02  # semitones worth of frequency deviation
            vibrato = 1.0 + vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)
            phase = np.cumsum(2 * np.pi * freq * vibrato / self.sample_rate)
            audio_vibrato = (
                0.6 * np.sin(phase) +
                0.25 * np.sin(2 * phase) +
                0.1 * np.sin(3 * phase) +
                0.05 * np.sin(4 * phase)
            )
            audio_vibrato = audio_vibrato * envelope

            # Use vibrato version
            line_audio_parts.append(audio_vibrato.astype(np.float32))

        return np.concatenate(line_audio_parts)

    def _make_envelope(self, num_samples: int) -> np.ndarray:
        """Create an attack-sustain-release envelope."""
        attack = int(0.05 * num_samples)
        release = int(0.15 * num_samples)
        sustain = num_samples - attack - release

        env = np.ones(num_samples, dtype=np.float32)

        # Attack: linear ramp up
        if attack > 0:
            env[:attack] = np.linspace(0, 1, attack)

        # Release: linear ramp down
        if release > 0:
            env[-release:] = np.linspace(1, 0, release)

        return env
