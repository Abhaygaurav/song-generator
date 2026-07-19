"""Beat generation module using MusicGen-MLX.

Generates instrumental Bollywood background music from mood descriptions.
Uses the facebook/musicgen-small model optimized for Apple Silicon via MLX.
Constructs text prompts with Bollywood-appropriate instruments and style descriptors.
"""

import logging
import random
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.exceptions import BeatGenerationError
from src.utils import save_wav

logger = logging.getLogger("bollywood_pipeline")

# Bollywood instrument set for prompt construction
BOLLYWOOD_INSTRUMENTS = [
    "tabla",
    "sitar",
    "dholak",
    "harmonium",
    "flute",
    "strings",
    "tanpura",
    "sarangi",
    "shehnai",
]

# Mood-to-style descriptor mapping
MOOD_DESCRIPTORS = {
    "romantic": ["gentle", "warm", "tender", "lush"],
    "melancholic": ["sorrowful", "reflective", "haunting", "emotional"],
    "sad": ["sorrowful", "reflective", "haunting", "emotional"],
    "heartbreak": ["sorrowful", "painful", "emotional", "intense"],
    "celebratory": ["energetic", "vibrant", "joyful", "uplifting"],
    "celebration": ["energetic", "vibrant", "joyful", "uplifting"],
    "happy": ["bright", "cheerful", "uplifting", "lively"],
    "energetic": ["powerful", "driving", "intense", "dynamic"],
    "devotional": ["serene", "spiritual", "peaceful", "divine"],
    "monsoon": ["atmospheric", "flowing", "lush", "dreamy"],
}


class BeatGenerator:
    """MusicGen-MLX based instrumental beat generator."""

    def __init__(self, model_name: str = "facebook/musicgen-small"):
        """
        Load MusicGen-MLX model optimized for Apple Silicon.

        Args:
            model_name: HuggingFace model identifier

        Raises:
            BeatGenerationError: If model fails to load
        """
        self._model_name = model_name
        self._model = None
        self._sample_rate = 32000  # Default MusicGen sample rate

        try:
            from audiocraft_mlx.models.musicgen import MusicGen

            self._model = MusicGen.get_pretrained(model_name)
            self._sample_rate = self._model.sample_rate
            logger.info(
                "MusicGen-MLX model '%s' loaded successfully (sample rate: %d Hz)",
                model_name,
                self._sample_rate,
            )
        except ImportError as e:
            raise BeatGenerationError(
                stage_name="beat_generation",
                message=(
                    f"audiocraft_mlx is not installed. Please install it with: "
                    f"pip install audiocraft-mlx. Original error: {e}"
                ),
                cause=e,
            )
        except Exception as e:
            raise BeatGenerationError(
                stage_name="beat_generation",
                message=(
                    f"Failed to load MusicGen-MLX model '{model_name}': {e}. "
                    f"Verify the MusicGen-MLX installation and model availability."
                ),
                cause=e,
            )

    def generate(
        self,
        mood: str,
        vocal_duration: Optional[float] = None,
        tempo_bpm: Optional[int] = None,
        key_signature: Optional[str] = None,
        instruments: Optional[List[str]] = None,
    ) -> Path:
        """
        Generate an instrumental beat track.

        Args:
            mood: Mood description for prompt construction
            vocal_duration: If provided, beat duration = vocal_duration + 5s (clamped 10-120)
            tempo_bpm: Optional BPM override
            key_signature: Optional key (e.g., "C minor")
            instruments: Optional instrument list override

        Returns:
            Path to the output beat WAV file (32kHz)

        Raises:
            BeatGenerationError: If MusicGen fails
        """
        # Build the text prompt
        prompt = self._build_music_prompt(mood, tempo_bpm, key_signature, instruments)
        logger.info("Beat generation prompt: %s", prompt)

        # Calculate duration
        duration = self._calculate_duration(vocal_duration)
        logger.info("Beat duration: %.1f seconds", duration)

        # Generate audio using MusicGen-MLX
        try:
            self._model.set_generation_params(
                use_sampling=True,
                top_k=250,
                top_p=0.0,
                temperature=1.0,
                duration=duration,
                cfg_coef=3.0,
            )

            descriptions = [prompt]
            audio_output = self._model.generate(descriptions, progress=True)

            # Convert mlx array to numpy
            audio_np = np.array(audio_output)

            # MusicGen output shape is typically (batch, channels, samples)
            # We want a 1D mono array
            if audio_np.ndim == 3:
                # Take first batch, first channel
                audio_np = audio_np[0, 0, :]
            elif audio_np.ndim == 2:
                # Take first channel or first batch
                audio_np = audio_np[0, :]

            audio_np = audio_np.astype(np.float32)

        except Exception as e:
            raise BeatGenerationError(
                stage_name="beat_generation",
                message=(
                    f"MusicGen-MLX generation failed: {e}. "
                    f"Verify the MusicGen-MLX installation and model availability."
                ),
                cause=e,
            )

        # Normalize audio
        audio_np = self._normalize_audio(audio_np)

        # Save to WAV file
        output_path = Path("output") / "beat.wav"
        save_wav(output_path, audio_np, self._sample_rate)
        logger.info("Beat saved to: %s", output_path)

        return output_path

    def _build_music_prompt(
        self,
        mood: str,
        tempo_bpm: Optional[int] = None,
        key_signature: Optional[str] = None,
        instruments: Optional[List[str]] = None,
    ) -> str:
        """
        Construct a text prompt for MusicGen with Bollywood instruments and style.

        The prompt always includes at least 2 Bollywood instruments from the set:
        {tabla, sitar, dholak, harmonium, flute, strings, tanpura, sarangi, shehnai}

        Args:
            mood: Mood description string
            tempo_bpm: Optional BPM value
            key_signature: Optional musical key
            instruments: Optional list of specific instruments to use

        Returns:
            Descriptive text prompt for MusicGen
        """
        prompt_parts = ["Bollywood instrumental"]

        # Select instruments - ensure at least 2 from the Bollywood set
        if instruments:
            # Use provided instruments but ensure at least 2 unique Bollywood ones
            bollywood_in_list = list(set(
                i.lower() for i in instruments if i.lower() in BOLLYWOOD_INSTRUMENTS
            ))
            if len(bollywood_in_list) < 2:
                # Add Bollywood instruments to meet the minimum
                available = [
                    i
                    for i in BOLLYWOOD_INSTRUMENTS
                    if i not in [x.lower() for x in instruments]
                ]
                needed = 2 - len(bollywood_in_list)
                extra = available[:needed]
                selected_instruments = instruments + extra
            else:
                selected_instruments = instruments
        else:
            # Default: pick 3-4 random Bollywood instruments, always including tabla
            selected_instruments = ["tabla"]
            remaining = [i for i in BOLLYWOOD_INSTRUMENTS if i != "tabla"]
            random.shuffle(remaining)
            selected_instruments.extend(remaining[: random.randint(2, 3)])

        # Add instruments to prompt
        instrument_str = ", ".join(selected_instruments)
        prompt_parts.append(instrument_str)

        # Add mood descriptors
        mood_lower = mood.lower()
        descriptors_added = False
        for key, descriptors in MOOD_DESCRIPTORS.items():
            if key in mood_lower:
                selected_descriptor = random.choice(descriptors)
                prompt_parts.append(f"{selected_descriptor} mood")
                descriptors_added = True
                break

        if not descriptors_added:
            # Use the mood directly as a descriptor
            prompt_parts.append(f"{mood_lower} mood")

        # Add tempo if provided
        if tempo_bpm is not None:
            prompt_parts.append(f"{tempo_bpm} BPM")

        # Add key signature if provided
        if key_signature is not None:
            prompt_parts.append(key_signature)

        # Add style keywords
        prompt_parts.append("cinematic")

        return ", ".join(prompt_parts)

    def _calculate_duration(
        self, vocal_duration: Optional[float], config_duration: float = 30.0
    ) -> float:
        """
        Calculate beat duration with clamping to [10, 120] seconds.

        If vocal_duration is provided: clamp(vocal_duration + 5, 10, 120)
        If not provided: clamp(config_duration, 10, 120)

        Logs a warning if clamping occurs.

        Args:
            vocal_duration: Duration of the vocal track in seconds, or None
            config_duration: Default configured duration in seconds

        Returns:
            Calculated duration clamped to [10, 120] seconds
        """
        if vocal_duration is not None:
            raw_duration = vocal_duration + 5.0
        else:
            raw_duration = config_duration

        # Clamp to [10, 120]
        clamped = max(10.0, min(120.0, raw_duration))

        if clamped != raw_duration:
            logger.warning(
                "Beat duration %.1f seconds was clamped to %.1f seconds "
                "(allowed range: 10-120 seconds)",
                raw_duration,
                clamped,
            )

        return clamped

    def _normalize_audio(
        self, audio: np.ndarray, target_peak_dbfs: float = -1.0
    ) -> np.ndarray:
        """
        Normalize audio so peak amplitude is at or below target_peak_dbfs.

        The target is -1 dBFS by default, meaning the peak sample value
        after normalization satisfies: 20 * log10(max(abs(audio))) <= -1

        Args:
            audio: Audio data as numpy float32 array
            target_peak_dbfs: Target peak in dBFS (default -1.0)

        Returns:
            Normalized audio array
        """
        # Find current peak
        peak = np.max(np.abs(audio))

        if peak == 0.0:
            # Silent audio, nothing to normalize
            return audio

        # Convert target dBFS to linear scale
        # target_peak_dbfs = 20 * log10(target_linear)
        # target_linear = 10^(target_peak_dbfs / 20)
        target_linear = 10.0 ** (target_peak_dbfs / 20.0)

        # Calculate current peak in dBFS
        current_peak_dbfs = 20.0 * np.log10(peak)

        if current_peak_dbfs <= target_peak_dbfs:
            # Already at or below target, no normalization needed
            return audio

        # Scale audio so peak matches target
        scale_factor = target_linear / peak
        normalized = audio * scale_factor

        return normalized
