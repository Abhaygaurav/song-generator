"""Alignment Layer — BPM/key detection and correction via librosa + pyrubberband.

Detects actual BPM and key of generated audio tracks, then applies
time-stretching or pitch-shifting to force synchronization when drift
exceeds acceptable tolerances.
"""

import logging
import tempfile
from pathlib import Path

import numpy as np

from src.musical_grid import MusicalGrid, NOTE_TO_SEMITONE

logger = logging.getLogger("bollywood_pipeline")

# Pitch class names for chroma detection
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class AlignmentLayer:
    """Detects and corrects BPM/key drift between vocal and beat tracks."""

    def __init__(self, grid: MusicalGrid, bpm_tolerance: int = 5):
        """
        Args:
            grid: Target musical grid (BPM + key)
            bpm_tolerance: Max acceptable BPM drift before correction
        """
        self.grid = grid
        self.bpm_tolerance = bpm_tolerance

    def align(self, vocal_path: Path, beat_path: Path) -> Path:
        """
        Detect drift and correct the beat track if needed.

        Args:
            vocal_path: Path to vocal WAV
            beat_path: Path to beat WAV

        Returns:
            Path to aligned beat (original if no correction needed)
        """
        try:
            import librosa
            import soundfile as sf
        except ImportError:
            logger.warning("librosa/soundfile not available — skipping alignment")
            return beat_path

        # Detect beat BPM
        detected_bpm = self.detect_bpm(beat_path)
        logger.info("Beat BPM detected: %.1f (target: %d)", detected_bpm, self.grid.bpm)

        corrected_path = beat_path
        needs_correction = False

        # Check BPM drift
        bpm_drift = abs(detected_bpm - self.grid.bpm)
        if bpm_drift > self.bpm_tolerance and detected_bpm > 0:
            logger.info(
                "BPM drift %.1f exceeds tolerance %d — time-stretching",
                bpm_drift, self.bpm_tolerance,
            )
            corrected_path = self.time_stretch(
                corrected_path, detected_bpm, float(self.grid.bpm)
            )
            needs_correction = True

        # Detect key
        detected_key = self.detect_key(beat_path)
        target_key = self.grid.key_root
        logger.info("Beat key detected: %s (target: %s)", detected_key, target_key)

        if detected_key != target_key:
            semitones = self._calc_pitch_shift(detected_key, target_key)
            if abs(semitones) > 0 and abs(semitones) <= 6:
                logger.info("Key mismatch — pitch-shifting by %d semitones", semitones)
                corrected_path = self.pitch_shift(corrected_path, semitones)
                needs_correction = True

        if not needs_correction:
            logger.info("Beat is within tolerance — no alignment needed")

        return corrected_path

    def detect_bpm(self, audio_path: Path) -> float:
        """Detect BPM using librosa beat tracking."""
        try:
            import librosa

            y, sr = librosa.load(str(audio_path), sr=None)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)

            # librosa may return array or scalar
            if hasattr(tempo, "__len__"):
                return float(tempo[0]) if len(tempo) > 0 else 0.0
            return float(tempo)
        except Exception as e:
            logger.warning("BPM detection failed: %s", e)
            return 0.0

    def detect_key(self, audio_path: Path) -> str:
        """Detect predominant key using chroma analysis."""
        try:
            import librosa

            y, sr = librosa.load(str(audio_path), sr=None)
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            mean_chroma = np.mean(chroma, axis=1)
            dominant_idx = int(np.argmax(mean_chroma))
            return PITCH_CLASSES[dominant_idx]
        except Exception as e:
            logger.warning("Key detection failed: %s", e)
            return self.grid.key_root

    def time_stretch(self, audio_path: Path, source_bpm: float, target_bpm: float) -> Path:
        """Time-stretch audio to match target BPM."""
        try:
            import librosa
            import soundfile as sf

            y, sr = librosa.load(str(audio_path), sr=None)
            rate = target_bpm / source_bpm
            y_stretched = librosa.effects.time_stretch(y, rate=rate)

            output_path = Path(tempfile.mktemp(suffix=".wav", prefix="beat_aligned_"))
            sf.write(str(output_path), y_stretched, sr)
            logger.info("Time-stretched: %.1f BPM → %.1f BPM", source_bpm, target_bpm)
            return output_path
        except ImportError:
            logger.warning("librosa not available for time-stretch")
            return audio_path
        except Exception as e:
            logger.warning("Time-stretch failed: %s", e)
            return audio_path

    def pitch_shift(self, audio_path: Path, semitones: int) -> Path:
        """Pitch-shift audio by given semitones."""
        try:
            import librosa
            import soundfile as sf

            y, sr = librosa.load(str(audio_path), sr=None)
            y_shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)

            output_path = Path(tempfile.mktemp(suffix=".wav", prefix="beat_pitched_"))
            sf.write(str(output_path), y_shifted, sr)
            logger.info("Pitch-shifted by %d semitones", semitones)
            return output_path
        except ImportError:
            logger.warning("librosa not available for pitch-shift")
            return audio_path
        except Exception as e:
            logger.warning("Pitch-shift failed: %s", e)
            return audio_path

    def _calc_pitch_shift(self, detected: str, target: str) -> int:
        """Calculate minimum semitones to shift from detected key to target key."""
        detected_st = NOTE_TO_SEMITONE.get(detected, 0)
        target_st = NOTE_TO_SEMITONE.get(target, 0)

        diff = (target_st - detected_st) % 12
        if diff > 6:
            diff -= 12
        return diff
