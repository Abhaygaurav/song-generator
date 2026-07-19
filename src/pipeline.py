"""Pipeline orchestrator for the Bollywood Song Pipeline.

Coordinates the sequential execution of all pipeline stages:
Musical Grid → Lyrics Generation (+ Meter Enforcement) → MIDI Melody →
DiffSinger Voice Synthesis → MusicGen-Melody Beat → Alignment → Audio Mixing

Handles input validation, health checks, output directory management,
stage timing, and error propagation.
"""

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from src.audio_mixer import AudioMixer, MixConfig
from src.beat_generator import BeatGenerator
from src.config import PipelineConfig, SingerProfile, load_config
from src.exceptions import (
    HealthCheckError,
    PipelineError,
    ValidationError,
)
from src.lyrics_generator import LyricsGenerator
from src.utils import create_output_dir, get_audio_duration, setup_logging, stage_timer
from src.validators import lookup_singer, validate_mood

logger = logging.getLogger("bollywood_pipeline")


@dataclass
class PipelineResult:
    """Result of a complete pipeline run."""

    output_path: Path
    lyrics_path: Path
    vocals_path: Path
    beat_path: Path
    duration_seconds: float


class Pipeline:
    """End-to-end Bollywood song generation pipeline."""

    def __init__(self, config_path: str = "pipeline_config.yaml"):
        self._config_dir = Path(config_path).resolve().parent
        self.config: PipelineConfig = load_config(Path(config_path))
        self.logger = setup_logging()

    def run(
        self,
        mood: str,
        singer_name: Optional[str] = None,
        duration: Optional[int] = None,
        output_format: str = "wav",
    ) -> Path:
        """
        Execute the full pipeline.

        Args:
            mood: Mood description string (1-200 chars)
            singer_name: Override singer (case-insensitive match)
            duration: Target beat duration in seconds (10-120)
            output_format: "wav" or "mp3"

        Returns:
            Path to the final mixed audio file

        Raises:
            ValidationError: If inputs fail validation
            HealthCheckError: If startup checks fail
            PipelineError: If any stage fails
        """
        pipeline_start = time.time()

        # Step 1: Validate inputs
        with stage_timer("Input Validation"):
            self._validate_inputs(mood, singer_name, duration)

        # Step 2: Health check
        with stage_timer("Health Check"):
            self._health_check()

        # Step 3: Create output directory
        output_dir = self._create_output_dir(mood)

        # Resolve singer profile
        if singer_name:
            singer_profile = lookup_singer(singer_name, self.config.singers)
        else:
            singer_profile = self.config.singers.get(self.config.default_singer)
            if singer_profile is None:
                if self.config.singers:
                    singer_profile = next(iter(self.config.singers.values()))
                else:
                    raise PipelineError(
                        "No singer profiles configured. Please add at least one "
                        "singer to pipeline_config.yaml."
                    )

        # Step 4: Musical Grid (TODO: implement src/musical_grid.py)
        # grid = MusicalGrid.from_mood(mood)

        # Step 5: Generate lyrics (TODO: integrate meter enforcement)
        try:
            with stage_timer("Lyrics Generation"):
                lyrics_gen = LyricsGenerator(
                    ollama_host=self.config.ollama_host,
                    model=self.config.ollama_model,
                    timeout=self.config.ollama_timeout,
                )
                structured_lyrics = lyrics_gen.generate(mood)

                lyrics_path = output_dir / "lyrics.txt"
                lyrics_path.write_text(
                    structured_lyrics.raw_text, encoding="utf-8"
                )
                logger.info("Lyrics saved to: %s", lyrics_path)
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Stage 'Lyrics Generation' failed: %s", e)
            raise PipelineError(f"Lyrics Generation failed: {e}") from e

        # Step 6: MIDI Melody Generation (TODO: implement src/midi_melody_generator.py)
        # midi_sequence = MidiMelodyGenerator(grid, singer_profile.vocal_range).generate_melody(...)

        # Step 7: DiffSinger Voice Synthesis (TODO: implement src/diffsinger_synthesizer.py)
        # vocals_path = DiffSingerSynthesizer(...).synthesize(lyrics, midi_sequence, ...)
        raise PipelineError(
            "Voice synthesis stage not yet implemented. "
            "DiffSinger integration is in progress (see .kiro/specs/musical-sync-upgrade/tasks.md)."
        )

    def _validate_inputs(
        self, mood: str, singer_name: Optional[str], duration: Optional[int]
    ) -> None:
        validate_mood(mood)

        if singer_name is not None:
            lookup_singer(singer_name, self.config.singers)

        if duration is not None:
            if not isinstance(duration, int):
                raise ValidationError(
                    field="duration",
                    rule="must be an integer",
                    value=duration,
                )
            if duration < 10 or duration > 120:
                raise ValidationError(
                    field="duration",
                    rule="must be between 10 and 120 seconds",
                    value=duration,
                )

    def _health_check(self) -> None:
        """
        Verify all external services and dependencies are available.

        Checks:
        - Ollama connectivity
        - DiffSinger model files exist
        - MusicGen importable
        """
        failures = []

        # Check 1: Ollama connectivity
        ollama_url = f"{self.config.ollama_host}/api/tags"
        try:
            response = requests.get(ollama_url, timeout=5)
            response.raise_for_status()
        except requests.ConnectionError:
            failures.append((
                "Ollama",
                f"Cannot connect to Ollama at {self.config.ollama_host}",
                "Ensure Ollama is running: 'ollama serve'",
            ))
        except requests.Timeout:
            failures.append((
                "Ollama",
                f"Ollama health check timed out (5s) at {ollama_url}",
                "Ollama may be overloaded. Restart with: 'ollama serve'",
            ))
        except requests.HTTPError as e:
            failures.append((
                "Ollama",
                f"Ollama returned an error: {e}",
                "Verify Ollama is running correctly: 'ollama serve'",
            ))
        except requests.RequestException as e:
            failures.append((
                "Ollama",
                f"Ollama health check failed: {e}",
                "Ensure Ollama is running: 'ollama serve'",
            ))

        # Check 2: DiffSinger model path
        if not self.config.diffsinger_model_path.exists():
            failures.append((
                "DiffSinger",
                f"Model not found at {self.config.diffsinger_model_path}",
                "Download DiffSinger model weights and place them at the configured path",
            ))

        # Check 3: MusicGen importability
        try:
            import audiocraft_mlx  # noqa: F401
        except ImportError as e:
            failures.append((
                "MusicGen-MLX",
                f"Cannot import audiocraft_mlx: {e}",
                "Install MusicGen-MLX with: pip install audiocraft-mlx",
            ))

        if failures:
            raise HealthCheckError(failures=failures)

    def _create_output_dir(self, mood: str) -> Path:
        return create_output_dir(self.config.output_dir, mood)
