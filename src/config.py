"""Configuration loading and validation for the Bollywood Song Pipeline.

Loads pipeline settings and singer profiles from pipeline_config.yaml.
Handles YAML parse errors with location info and validates singer profiles
(reference audio existence, format, and duration).
"""
import logging
import os
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.exceptions import ConfigParseError

logger = logging.getLogger(__name__)


@dataclass
class MixConfig:
    """Audio mixing and mastering configuration."""

    instrumental_gain_db: float = -6.0
    intro_offset_ms: int = 2000
    outro_duration_s: float = 3.0
    fade_in_ms: int = 500
    fade_out_ms: int = 3000
    target_lufs: float = -14.0
    output_format: str = "wav"
    mp3_bitrate: int = 320


@dataclass
class SingerProfile:
    """Configuration for a target singer voice."""

    name: str
    reference_audio_path: Path
    model_version: str  # "v3" or "v4"
    custom_weights_path: Optional[Path] = None
    reference_text: str = ""


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""

    singers: Dict[str, SingerProfile]
    default_singer: str = "arijit singh"
    output_dir: Path = field(default_factory=lambda: Path("output"))
    beat_duration: int = 30
    mix_config: MixConfig = field(default_factory=MixConfig)
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    ollama_timeout: int = 60
    gpt_sovits_root: Path = field(
        default_factory=lambda: Path(
            os.environ.get("GPT_SOVITS_ROOT", "../GPT-SoVITS")
        )
    )
    gpt_sovits_device: str = "mps"
    beat_model: str = "facebook/musicgen-small"


def _get_hardcoded_defaults() -> PipelineConfig:
    """Return hardcoded default configuration when config file is missing."""
    default_singer = SingerProfile(
        name="Arijit Singh",
        reference_audio_path=Path("reference_audio/arijit_singh_ref.wav"),
        model_version="v4",
        custom_weights_path=None,
        reference_text="Tum hi ho, ab tum hi ho",
    )
    return PipelineConfig(
        singers={"arijit singh": default_singer},
        default_singer="arijit singh",
    )


def load_config(config_path: Path) -> PipelineConfig:
    """
    Load and validate pipeline configuration from YAML.

    If the config file does not exist, returns hardcoded defaults with a
    warning log. If the file contains invalid YAML, raises ConfigParseError
    with line/column information.

    Args:
        config_path: Path to the pipeline_config.yaml file

    Returns:
        PipelineConfig with all settings loaded

    Raises:
        ConfigParseError: If YAML is malformed (with parse location)
    """
    config_path = Path(config_path)

    if not config_path.exists():
        logger.warning(
            f"Configuration file not found at '{config_path}'. "
            "Using hardcoded defaults."
        )
        return _get_hardcoded_defaults()

    # Parse YAML - raise ConfigParseError on syntax errors
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError as e:
        # Extract line/column from YAML error
        line = 0
        column = 0
        message = str(e)
        if hasattr(e, "problem_mark") and e.problem_mark is not None:
            mark = e.problem_mark
            line = mark.line + 1  # YAML uses 0-based lines
            column = mark.column + 1
        if hasattr(e, "problem") and e.problem:
            message = e.problem
        raise ConfigParseError(
            path=str(config_path),
            line=line,
            column=column,
            message=message,
        )

    if raw is None:
        raw = {}

    # Parse pipeline section
    pipeline_section = raw.get("pipeline", {})

    # Parse mix config
    mix_raw = pipeline_section.get("mix", {})
    mix_config = MixConfig(
        instrumental_gain_db=float(mix_raw.get("instrumental_gain_db", -6.0)),
        intro_offset_ms=int(mix_raw.get("intro_offset_ms", 2000)),
        outro_duration_s=float(mix_raw.get("outro_duration_s", 3.0)),
        fade_in_ms=int(mix_raw.get("fade_in_ms", 500)),
        fade_out_ms=int(mix_raw.get("fade_out_ms", 3000)),
        target_lufs=float(mix_raw.get("target_lufs", -14.0)),
        output_format=str(mix_raw.get("output_format", "wav")),
        mp3_bitrate=int(mix_raw.get("mp3_bitrate", 320)),
    )

    # Parse singer profiles
    singers_raw = raw.get("singers", [])
    singers: Dict[str, SingerProfile] = {}
    for singer_data in singers_raw:
        name = singer_data.get("name", "")
        profile = SingerProfile(
            name=name,
            reference_audio_path=Path(singer_data.get("reference_audio", "")),
            model_version=singer_data.get("model_version", "v4"),
            custom_weights_path=(
                Path(singer_data["custom_weights"])
                if singer_data.get("custom_weights")
                else None
            ),
            reference_text=singer_data.get("reference_text", ""),
        )
        singers[name.lower()] = profile

    # Parse ollama settings
    ollama_section = pipeline_section.get("ollama", {})
    ollama_host = ollama_section.get("host", "http://localhost:11434")
    ollama_model = ollama_section.get("model", "qwen2.5:7b-instruct")
    ollama_timeout = int(ollama_section.get("timeout_seconds", 60))

    # Parse gpt_sovits settings
    gpt_sovits_section = pipeline_section.get("gpt_sovits", {})
    gpt_sovits_root = Path(
        gpt_sovits_section.get(
            "root", os.environ.get("GPT_SOVITS_ROOT", "../GPT-SoVITS")
        )
    )
    gpt_sovits_device = gpt_sovits_section.get("device", "mps")

    # Parse beat settings
    beat_section = pipeline_section.get("beat", {})
    beat_model = beat_section.get("model", "facebook/musicgen-small")
    beat_duration = int(beat_section.get("default_duration", 30))

    # Build config
    config = PipelineConfig(
        singers=singers,
        default_singer=pipeline_section.get("default_singer", "arijit singh"),
        output_dir=Path(pipeline_section.get("output_dir", "output")),
        beat_duration=beat_duration,
        mix_config=mix_config,
        ollama_host=ollama_host,
        ollama_model=ollama_model,
        ollama_timeout=ollama_timeout,
        gpt_sovits_root=gpt_sovits_root,
        gpt_sovits_device=gpt_sovits_device,
        beat_model=beat_model,
    )

    return config


def _has_valid_wav_header(file_path: Path) -> bool:
    """Check if a file has a valid WAV (RIFF) header."""
    try:
        with open(file_path, "rb") as f:
            header = f.read(12)
            if len(header) < 12:
                return False
            # WAV files start with "RIFF" and contain "WAVE"
            return header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except (OSError, IOError):
        return False


def _has_valid_mp3_header(file_path: Path) -> bool:
    """Check if a file has a valid MP3 header (ID3 tag or MPEG frame sync)."""
    try:
        with open(file_path, "rb") as f:
            header = f.read(3)
            if len(header) < 3:
                return False
            # ID3 tag
            if header[:3] == b"ID3":
                return True
            # MPEG frame sync (0xFF 0xFB, 0xFF 0xFA, 0xFF 0xF3, 0xFF 0xF2, etc.)
            if header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
                return True
            return False
    except (OSError, IOError):
        return False


def _get_audio_duration(file_path: Path) -> Optional[float]:
    """
    Get the duration of an audio file in seconds.

    Supports WAV files via the wave module. For MP3 files, attempts
    a simple frame-based estimate.

    Returns:
        Duration in seconds, or None if unable to determine.
    """
    suffix = file_path.suffix.lower()

    if suffix == ".wav":
        try:
            with wave.open(str(file_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate <= 0:
                    return None
                return frames / rate
        except (wave.Error, EOFError, struct.error):
            return None

    elif suffix == ".mp3":
        # Simple MP3 duration estimate using file size and assumed bitrate
        # This is a rough estimate; for production use, a library like mutagen
        # would be better. But for validation purposes this works.
        try:
            import mutagen.mp3

            audio = mutagen.mp3.MP3(str(file_path))
            return audio.info.length
        except Exception:
            # Fallback: rough estimate based on file size assuming 128kbps
            try:
                file_size = file_path.stat().st_size
                # Assume 128kbps = 16000 bytes/sec
                return file_size / 16000.0
            except OSError:
                return None

    return None


def validate_singer_profiles(config: PipelineConfig) -> List[str]:
    """
    Validate all singer profiles at startup.

    Checks that reference audio files exist, have valid WAV or MP3 headers,
    and have duration between 3-10 seconds.

    Args:
        config: The pipeline configuration to validate

    Returns:
        List of validation error messages (empty if all valid)
    """
    errors: List[str] = []

    for singer_key, profile in config.singers.items():
        audio_path = profile.reference_audio_path

        # Check file existence
        if not audio_path.exists():
            errors.append(
                f"Singer '{profile.name}': reference audio not found at "
                f"'{audio_path}'"
            )
            continue

        # Check valid header
        has_valid_header = _has_valid_wav_header(audio_path) or _has_valid_mp3_header(
            audio_path
        )
        if not has_valid_header:
            errors.append(
                f"Singer '{profile.name}': reference audio at '{audio_path}' "
                f"does not have a valid WAV or MP3 header"
            )
            continue

        # Check duration
        duration = _get_audio_duration(audio_path)
        if duration is None:
            errors.append(
                f"Singer '{profile.name}': unable to determine duration of "
                f"reference audio at '{audio_path}'"
            )
        elif duration < 3.0:
            errors.append(
                f"Singer '{profile.name}': reference audio duration is "
                f"{duration:.1f}s (minimum 3s required)"
            )
        elif duration > 10.0:
            errors.append(
                f"Singer '{profile.name}': reference audio duration is "
                f"{duration:.1f}s (maximum 10s allowed)"
            )

    return errors
