"""Audio mixing and mastering module using Pedalboard and pydub.

Combines vocal and instrumental tracks into a final polished mix.
Applies EQ, compression, limiting, loudness normalization, and fades.
Supports WAV (16-bit, 44.1kHz) and MP3 (320kbps) output formats.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from pedalboard import Compressor, HighpassFilter, Limiter, Pedalboard
from pydub import AudioSegment

from src.exceptions import AudioInputError, MixingError

logger = logging.getLogger("bollywood_pipeline")

# Target sample rate for final output
TARGET_SAMPLE_RATE = 44100


@dataclass
class MixConfig:
    """Configuration for the audio mixing and mastering process.

    Attributes:
        instrumental_gain_db: Volume reduction for beat track in dB (range: -12 to 0)
        intro_offset_ms: Time before vocals start in ms (range: 0 to 10000)
        outro_duration_s: Extra beat time after vocals end in seconds (range: 0 to 10)
        fade_in_ms: Fade-in duration at start in ms
        fade_out_ms: Fade-out duration at end in ms
        target_lufs: Target integrated loudness in LUFS
        output_format: Output file format - "wav" or "mp3"
        mp3_bitrate: Bitrate for MP3 export in kbps
    """

    instrumental_gain_db: float = -6.0
    intro_offset_ms: int = 2000
    outro_duration_s: float = 3.0
    fade_in_ms: int = 500
    fade_out_ms: int = 3000
    target_lufs: float = -14.0
    output_format: str = "wav"
    mp3_bitrate: int = 320

    def __post_init__(self) -> None:
        """Validate configuration ranges."""
        if not (-12.0 <= self.instrumental_gain_db <= 0.0):
            raise ValueError(
                f"instrumental_gain_db must be between -12 and 0, got {self.instrumental_gain_db}"
            )
        if not (0 <= self.intro_offset_ms <= 10000):
            raise ValueError(
                f"intro_offset_ms must be between 0 and 10000, got {self.intro_offset_ms}"
            )
        if not (0.0 <= self.outro_duration_s <= 10.0):
            raise ValueError(
                f"outro_duration_s must be between 0 and 10, got {self.outro_duration_s}"
            )
        if self.output_format not in ("wav", "mp3"):
            raise ValueError(
                f"output_format must be 'wav' or 'mp3', got '{self.output_format}'"
            )


class AudioMixer:
    """Audio mixing and mastering engine.

    Combines vocal and beat tracks into a final polished mix using
    Pedalboard for audio effects and pydub for track manipulation.
    """

    def __init__(self, mix_config: Optional[MixConfig] = None):
        """
        Initialize the mixer with configuration.

        Args:
            mix_config: Mixing parameters (uses defaults if None)
        """
        self.config = mix_config if mix_config is not None else MixConfig()

    def mix(self, vocals_path: Path, beat_path: Path, output_path: Path) -> Path:
        """
        Mix vocal and beat tracks with mastering effects.

        Steps:
        1. Load and resample both tracks to 44.1kHz
        2. Apply EQ (high-pass 80Hz) and compression to vocals via Pedalboard
        3. Reduce beat volume by configured gain
        4. Loop beat if shorter than vocals + outro
        5. Align vocals at intro offset
        6. Overlay tracks via pydub
        7. Apply limiter (-1 dBFS) via Pedalboard
        8. Apply fade-in/fade-out
        9. Normalize to -14 LUFS
        10. Export to WAV (16-bit, 44.1kHz) or MP3 (320kbps)

        Args:
            vocals_path: Path to the vocal WAV file
            beat_path: Path to the beat WAV file
            output_path: Path for the output mixed file

        Returns:
            Path to the final mixed audio file

        Raises:
            AudioInputError: If input files are invalid
            MixingError: If processing fails
        """
        vocals_path = Path(vocals_path)
        beat_path = Path(beat_path)
        output_path = Path(output_path)

        # Step 1: Load and resample both tracks to 44.1kHz
        logger.info("Loading and resampling audio tracks to %d Hz", TARGET_SAMPLE_RATE)
        vocals_segment = self._load_audio(vocals_path, "vocals")
        beat_segment = self._load_audio(beat_path, "beat")

        # Resample to target sample rate
        vocals_segment = vocals_segment.set_frame_rate(TARGET_SAMPLE_RATE)
        beat_segment = beat_segment.set_frame_rate(TARGET_SAMPLE_RATE)

        try:
            # Step 2: Apply EQ (high-pass 80Hz) and compression to vocals
            logger.info("Applying vocal effects (high-pass + compression)")
            vocals_array = self._audiosegment_to_numpy(vocals_segment)
            vocals_processed = self._apply_vocal_effects(vocals_array, TARGET_SAMPLE_RATE)
            vocals_segment = self._numpy_to_audiosegment(
                vocals_processed, TARGET_SAMPLE_RATE, vocals_segment.channels
            )

            # Step 3: Reduce beat volume by configured gain
            logger.info(
                "Reducing beat volume by %.1f dB", self.config.instrumental_gain_db
            )
            beat_segment = beat_segment + self.config.instrumental_gain_db

            # Step 4: Loop beat if shorter than vocals + outro
            vocal_duration_ms = len(vocals_segment)
            outro_ms = int(self.config.outro_duration_s * 1000)
            target_beat_duration_ms = (
                self.config.intro_offset_ms + vocal_duration_ms + outro_ms
            )

            if len(beat_segment) < target_beat_duration_ms:
                logger.info(
                    "Looping beat from %d ms to %d ms",
                    len(beat_segment),
                    target_beat_duration_ms,
                )
                beat_segment = self._loop_beat(beat_segment, target_beat_duration_ms)

            # Step 5: Align vocals at intro offset
            logger.info("Aligning vocals at %d ms offset", self.config.intro_offset_ms)

            # Step 6: Overlay tracks via pydub
            logger.info("Overlaying vocal and beat tracks")
            combined = beat_segment.overlay(
                vocals_segment, position=self.config.intro_offset_ms
            )

            # Step 7: Apply limiter (-1 dBFS) via Pedalboard
            logger.info("Applying limiter at -1 dBFS")
            combined_array = self._audiosegment_to_numpy(combined)
            limited_array = self._apply_limiter(combined_array, TARGET_SAMPLE_RATE)
            combined = self._numpy_to_audiosegment(
                limited_array, TARGET_SAMPLE_RATE, combined.channels
            )

            # Step 8: Apply fade-in/fade-out
            logger.info(
                "Applying fade-in (%d ms) and fade-out (%d ms)",
                self.config.fade_in_ms,
                self.config.fade_out_ms,
            )
            combined = combined.fade_in(self.config.fade_in_ms)
            combined = combined.fade_out(self.config.fade_out_ms)

            # Step 9: Normalize to target LUFS
            logger.info("Normalizing to %.1f LUFS", self.config.target_lufs)
            combined = self._normalize_lufs(combined, self.config.target_lufs)

            # Step 10: Export to WAV or MP3
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if self.config.output_format == "mp3":
                logger.info("Exporting to MP3 at %d kbps", self.config.mp3_bitrate)
                # Ensure output path has .mp3 extension
                if output_path.suffix.lower() != ".mp3":
                    output_path = output_path.with_suffix(".mp3")
                combined.export(
                    str(output_path),
                    format="mp3",
                    bitrate=f"{self.config.mp3_bitrate}k",
                )
            else:
                logger.info("Exporting to WAV (16-bit, 44.1kHz)")
                # Ensure output path has .wav extension
                if output_path.suffix.lower() != ".wav":
                    output_path = output_path.with_suffix(".wav")
                combined.export(
                    str(output_path),
                    format="wav",
                    parameters=["-ar", "44100", "-sample_fmt", "s16"],
                )

            logger.info("Mix exported to: %s", output_path)
            return output_path

        except (AudioInputError, MixingError):
            raise
        except Exception as e:
            raise MixingError(
                "audio_mixer",
                f"Processing failed during mixing: {e}",
                cause=e,
            )

    def _apply_vocal_effects(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply high-pass filter (80Hz) and compression to vocals.

        Uses Pedalboard to apply:
        - High-pass filter at 80Hz to remove sub-bass rumble
        - Compressor with ratio 3:1 and threshold -20dB to even out dynamics

        Args:
            audio: Audio data as float32 numpy array (shape: samples or channels x samples)
            sample_rate: Sample rate in Hz

        Returns:
            Processed audio as float32 numpy array (same shape as input)
        """
        vocal_board = Pedalboard(
            [
                HighpassFilter(cutoff_frequency_hz=80.0),
                Compressor(threshold_db=-20.0, ratio=3.0),
            ]
        )

        # Pedalboard expects float32 array shaped (channels, samples) or (samples,) for mono
        audio_float32 = audio.astype(np.float32)
        processed = vocal_board(audio_float32, sample_rate=sample_rate)
        return processed

    def _apply_limiter(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply limiter at -1 dBFS ceiling to prevent clipping.

        Args:
            audio: Audio data as float32 numpy array
            sample_rate: Sample rate in Hz

        Returns:
            Limited audio as float32 numpy array
        """
        limiter_board = Pedalboard([Limiter(threshold_db=-1.0)])

        audio_float32 = audio.astype(np.float32)
        limited = limiter_board(audio_float32, sample_rate=sample_rate)
        return limited

    def _loop_beat(self, beat: AudioSegment, target_duration_ms: int) -> AudioSegment:
        """Loop the beat track to reach target duration.

        If the beat is shorter than the target, it is repeated (looped)
        until it reaches or exceeds the target duration, then trimmed.

        Args:
            beat: Beat audio as pydub AudioSegment
            target_duration_ms: Target duration in milliseconds

        Returns:
            Looped and trimmed AudioSegment matching target duration
        """
        if len(beat) <= 0:
            return beat

        if len(beat) >= target_duration_ms:
            return beat[:target_duration_ms]

        # Loop by repeating until we exceed target
        looped = beat
        while len(looped) < target_duration_ms:
            looped = looped + beat

        # Trim to exact target duration
        return looped[:target_duration_ms]

    def _normalize_lufs(self, audio: AudioSegment, target_lufs: float) -> AudioSegment:
        """Normalize audio to target integrated loudness (LUFS).

        Uses pyloudnorm to measure integrated loudness and adjusts gain
        to reach the target LUFS value (±1 LU tolerance).

        Args:
            audio: Audio as pydub AudioSegment
            target_lufs: Target loudness in LUFS (e.g., -14.0)

        Returns:
            Loudness-normalized AudioSegment
        """
        import pyloudnorm

        # Convert AudioSegment to numpy for LUFS measurement
        audio_array = self._audiosegment_to_numpy(audio)

        # pyloudnorm expects shape (samples, channels) for multi-channel
        # or (samples,) for mono
        sample_rate = audio.frame_rate

        # If the array is (channels, samples), transpose to (samples, channels)
        if audio_array.ndim == 2 and audio_array.shape[0] <= 2:
            measurement_array = audio_array.T
        else:
            measurement_array = audio_array

        meter = pyloudnorm.Meter(sample_rate)
        current_loudness = meter.integrated_loudness(measurement_array)

        # If the audio is silent or loudness can't be measured, return as-is
        if np.isinf(current_loudness) or np.isnan(current_loudness):
            logger.warning("Cannot measure LUFS (silent audio?), skipping normalization")
            return audio

        # Calculate gain adjustment needed
        gain_db = target_lufs - current_loudness

        logger.info(
            "LUFS normalization: current=%.1f, target=%.1f, adjustment=%.1f dB",
            current_loudness,
            target_lufs,
            gain_db,
        )

        # Apply gain via pydub
        normalized = audio + gain_db
        return normalized

    def _load_audio(self, file_path: Path, track_name: str) -> AudioSegment:
        """Load an audio file into a pydub AudioSegment.

        Supports WAV and MP3 formats.

        Args:
            file_path: Path to the audio file
            track_name: Name for error reporting (e.g., "vocals" or "beat")

        Returns:
            AudioSegment loaded from the file

        Raises:
            AudioInputError: If the file cannot be loaded or is invalid
        """
        if not file_path.exists():
            raise AudioInputError(
                "audio_mixer", str(file_path), f"{track_name} file does not exist"
            )

        try:
            suffix = file_path.suffix.lower()
            if suffix == ".mp3":
                segment = AudioSegment.from_mp3(str(file_path))
            elif suffix == ".wav":
                segment = AudioSegment.from_wav(str(file_path))
            else:
                # Try generic loading
                segment = AudioSegment.from_file(str(file_path))
        except Exception as e:
            raise AudioInputError(
                "audio_mixer",
                str(file_path),
                f"Cannot load {track_name} audio: {e}",
            )

        # Validate that the loaded audio has content
        if len(segment) == 0:
            raise AudioInputError(
                "audio_mixer",
                str(file_path),
                f"{track_name} audio file contains no audio data",
            )

        return segment

    def _audiosegment_to_numpy(self, segment: AudioSegment) -> np.ndarray:
        """Convert a pydub AudioSegment to a float32 numpy array.

        The output is shaped for Pedalboard compatibility:
        - Mono: shape (1, samples)
        - Stereo: shape (2, samples)

        Args:
            segment: pydub AudioSegment

        Returns:
            Float32 numpy array shaped (channels, samples)
        """
        # Get raw samples as numpy array
        samples = np.array(segment.get_array_of_samples(), dtype=np.float32)

        # Normalize to [-1, 1] range
        max_val = float(2 ** (segment.sample_width * 8 - 1))
        samples = samples / max_val

        # Reshape to (channels, samples) for Pedalboard
        channels = segment.channels
        if channels > 1:
            # Interleaved samples → (samples, channels) → (channels, samples)
            samples = samples.reshape(-1, channels).T
        else:
            # Mono: (1, samples)
            samples = samples.reshape(1, -1)

        return samples

    def _numpy_to_audiosegment(
        self, audio: np.ndarray, sample_rate: int, channels: int = 1
    ) -> AudioSegment:
        """Convert a float32 numpy array back to a pydub AudioSegment.

        Args:
            audio: Float32 numpy array shaped (channels, samples) or (1, samples)
            sample_rate: Sample rate in Hz
            channels: Number of audio channels

        Returns:
            pydub AudioSegment (16-bit PCM)
        """
        # Ensure 2D
        if audio.ndim == 1:
            audio = audio.reshape(1, -1)

        # Clip to [-1, 1] and convert to 16-bit PCM
        audio_clipped = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio_clipped * 32767).astype(np.int16)

        # Interleave channels: (channels, samples) → (samples, channels) → flat
        if audio_int16.shape[0] > 1:
            audio_int16 = audio_int16.T.flatten()
        else:
            audio_int16 = audio_int16.flatten()

        # Create AudioSegment from raw PCM data
        segment = AudioSegment(
            data=audio_int16.tobytes(),
            sample_width=2,  # 16-bit
            frame_rate=sample_rate,
            channels=channels,
        )

        return segment
