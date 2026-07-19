"""Input and output validation utilities for the Bollywood Song Pipeline.

Provides validation functions for:
- Mood input strings (non-empty, ≤200 chars)
- Intermediate audio files (valid WAV, sample_rate > 0, duration > 0)
- Singer name lookup (case-insensitive matching)

Each validator raises specific exceptions with error messages identifying
the exact validation rule that was violated.
"""
import wave
from pathlib import Path
from typing import Any, Dict

from src.exceptions import AudioInputError, ValidationError
from src.voice_synthesizer import SingerProfile


def validate_mood(mood: Any) -> None:
    """
    Validate mood input string.

    Rules:
    - Must be a string type
    - Must be non-empty
    - Must be 200 characters or fewer

    Args:
        mood: The mood input to validate

    Raises:
        ValidationError: If the mood fails any validation rule.
            The error message identifies the specific rule violated:
            - wrong type if not a string
            - empty if string is empty
            - too long if exceeds 200 characters
    """
    if not isinstance(mood, str):
        raise ValidationError(
            field="mood",
            rule="must be a string (wrong type)",
            value=mood,
        )
    if len(mood) == 0:
        raise ValidationError(
            field="mood",
            rule="must not be empty (empty)",
            value=mood,
        )
    if len(mood) > 200:
        raise ValidationError(
            field="mood",
            rule="must be 200 characters or fewer (too long)",
            value=mood,
        )


def validate_audio_file(file_path: Path, stage_name: str) -> None:
    """
    Validate an intermediate audio file.

    Checks:
    - File exists and is readable
    - File is parseable as WAV
    - Sample rate > 0
    - Audio duration > 0 seconds

    Args:
        file_path: Path to the audio file to validate
        stage_name: Name of the pipeline stage that produced this file

    Raises:
        AudioInputError: If the file fails any validation check.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise AudioInputError(
            stage_name=stage_name,
            file_path=str(file_path),
            reason="file does not exist",
        )

    try:
        with wave.open(str(file_path), "rb") as wf:
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()

            if sample_rate <= 0:
                raise AudioInputError(
                    stage_name=stage_name,
                    file_path=str(file_path),
                    reason=f"sample rate must be > 0 (got {sample_rate})",
                )

            duration = n_frames / sample_rate
            if duration <= 0:
                raise AudioInputError(
                    stage_name=stage_name,
                    file_path=str(file_path),
                    reason=f"audio duration must be > 0 seconds (got {duration:.3f}s)",
                )
    except wave.Error as e:
        raise AudioInputError(
            stage_name=stage_name,
            file_path=str(file_path),
            reason=f"not a valid WAV file: {e}",
        )
    except EOFError:
        raise AudioInputError(
            stage_name=stage_name,
            file_path=str(file_path),
            reason="not a valid WAV file: unexpected end of file",
        )
    except Exception as e:
        if isinstance(e, AudioInputError):
            raise
        raise AudioInputError(
            stage_name=stage_name,
            file_path=str(file_path),
            reason=f"cannot read audio file: {e}",
        )


def lookup_singer(
    singer_name: str, profiles: Dict[str, SingerProfile]
) -> SingerProfile:
    """
    Look up a singer profile by name (case-insensitive).

    Matches if and only if singer_name.lower() == profile_key.lower()
    for any key in the profiles dict.

    Args:
        singer_name: Name to look up
        profiles: Dict of singer profiles (keys are singer names)

    Returns:
        The matching SingerProfile

    Raises:
        ValidationError: If no matching profile is found. The error message
            lists all available singer names.
    """
    for profile_key, profile in profiles.items():
        if singer_name.lower() == profile_key.lower():
            return profile

    available = sorted(profiles.keys())
    available_str = ", ".join(available)
    raise ValidationError(
        field="singer_name",
        rule=f"singer not found. Available singers: {available_str}",
        value=singer_name,
    )
