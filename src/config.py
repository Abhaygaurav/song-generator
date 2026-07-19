"""Configuration loading and validation for the Bollywood Song Pipeline.

Loads pipeline settings and singer profiles from pipeline_config.yaml.
Handles YAML parse errors with location info and validates singer profiles.
"""
import logging
import struct
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
    """Configuration for a target singer voice (DiffSinger backend)."""

    name: str
    speaker_embedding_path: Optional[Path] = None
    vocal_range: Tuple[int, int] = (48, 72)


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
    diffsinger_model_path: Path = field(default_factory=lambda: Path("models/diffsinger"))
    diffsinger_device: str = "mps"
    diffsinger_hop_size: int = 512
    diffsinger_sample_rate: int = 44100
    beat_model: str = "facebook/musicgen-melody"
    beat_fallback_model: str = "facebook/musicgen-small"
    alignment_bpm_tolerance: int = 5
    alignment_pitch_correction: bool = True


def _get_hardcoded_defaults() -> PipelineConfig:
    """Return hardcoded default configuration when config file is missing."""
    default_singer = SingerProfile(
        name="Arijit Singh",
        speaker_embedding_path=Path("models/embeddings/arijit_singh.npy"),
        vocal_range=(48, 72),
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

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError as e:
        line = 0
        column = 0
        message = str(e)
        if hasattr(e, "problem_mark") and e.problem_mark is not None:
            mark = e.problem_mark
            line = mark.line + 1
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
        vocal_range = tuple(singer_data.get("vocal_range", [48, 72]))
        embedding_path = singer_data.get("speaker_embedding")
        profile = SingerProfile(
            name=name,
            speaker_embedding_path=Path(embedding_path) if embedding_path else None,
            vocal_range=vocal_range,
        )
        singers[name.lower()] = profile

    # Parse ollama settings
    ollama_section = pipeline_section.get("ollama", {})
    ollama_host = ollama_section.get("host", "http://localhost:11434")
    ollama_model = ollama_section.get("model", "qwen2.5:7b-instruct")
    ollama_timeout = int(ollama_section.get("timeout_seconds", 60))

    # Parse diffsinger settings
    diffsinger_section = pipeline_section.get("diffsinger", {})
    diffsinger_model_path = Path(diffsinger_section.get("model_path", "models/diffsinger"))
    diffsinger_device = diffsinger_section.get("device", "mps")
    diffsinger_hop_size = int(diffsinger_section.get("hop_size", 512))
    diffsinger_sample_rate = int(diffsinger_section.get("sample_rate", 44100))

    # Parse beat settings
    beat_section = pipeline_section.get("beat", {})
    beat_model = beat_section.get("model", "facebook/musicgen-melody")
    beat_fallback_model = beat_section.get("fallback_model", "facebook/musicgen-small")
    beat_duration = int(beat_section.get("default_duration", 30))

    # Parse alignment settings
    alignment_section = pipeline_section.get("alignment", {})
    alignment_bpm_tolerance = int(alignment_section.get("bpm_tolerance", 5))
    alignment_pitch_correction = bool(alignment_section.get("enable_pitch_correction", True))

    config = PipelineConfig(
        singers=singers,
        default_singer=pipeline_section.get("default_singer", "arijit singh"),
        output_dir=Path(pipeline_section.get("output_dir", "output")),
        beat_duration=beat_duration,
        mix_config=mix_config,
        ollama_host=ollama_host,
        ollama_model=ollama_model,
        ollama_timeout=ollama_timeout,
        diffsinger_model_path=diffsinger_model_path,
        diffsinger_device=diffsinger_device,
        diffsinger_hop_size=diffsinger_hop_size,
        diffsinger_sample_rate=diffsinger_sample_rate,
        beat_model=beat_model,
        beat_fallback_model=beat_fallback_model,
        alignment_bpm_tolerance=alignment_bpm_tolerance,
        alignment_pitch_correction=alignment_pitch_correction,
    )

    return config


def validate_singer_profiles(config: PipelineConfig) -> List[str]:
    """
    Validate all singer profiles at startup.

    Checks that speaker embedding files exist.

    Args:
        config: The pipeline configuration to validate

    Returns:
        List of validation error messages (empty if all valid)
    """
    errors: List[str] = []

    for singer_key, profile in config.singers.items():
        if profile.speaker_embedding_path and not profile.speaker_embedding_path.exists():
            errors.append(
                f"Singer '{profile.name}': speaker embedding not found at "
                f"'{profile.speaker_embedding_path}'"
            )

    return errors
