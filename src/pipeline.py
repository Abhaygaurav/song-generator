"""Pipeline orchestrator for the Bollywood Song Pipeline.

Coordinates the sequential execution of all pipeline stages:
Lyrics Generation → Voice Synthesis → Beat Generation → Audio Mixing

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
from src.config import PipelineConfig, load_config
from src.exceptions import (
    HealthCheckError,
    PipelineError,
    ValidationError,
)
from src.lyrics_generator import LyricsGenerator
from src.utils import create_output_dir, get_audio_duration, setup_logging, stage_timer
from src.validators import lookup_singer, validate_mood
from src.voice_synthesizer import SingerProfile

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
        """
        Load configuration and initialize all stage modules.

        Args:
            config_path: Path to the pipeline_config.yaml file
        """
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
                # Fallback to first available singer
                if self.config.singers:
                    singer_profile = next(iter(self.config.singers.values()))
                else:
                    raise PipelineError(
                        "No singer profiles configured. Please add at least one "
                        "singer to pipeline_config.yaml."
                    )

        # Convert config SingerProfile to voice_synthesizer SingerProfile
        # Resolve relative reference_audio_path against the config file directory
        ref_audio_path = singer_profile.reference_audio_path
        if not ref_audio_path.is_absolute():
            ref_audio_path = self._config_dir / ref_audio_path
        vs_singer = SingerProfile(
            name=singer_profile.name,
            reference_audio_path=ref_audio_path,
            model_version=singer_profile.model_version,
            custom_weights_path=singer_profile.custom_weights_path,
            reference_text=singer_profile.reference_text,
        )

        # Step 4: Generate lyrics
        try:
            with stage_timer("Lyrics Generation"):
                lyrics_gen = LyricsGenerator(
                    ollama_host=self.config.ollama_host,
                    model=self.config.ollama_model,
                    timeout=self.config.ollama_timeout,
                )
                structured_lyrics = lyrics_gen.generate(mood)

                # Save lyrics to output directory
                lyrics_path = output_dir / "lyrics.txt"
                lyrics_path.write_text(
                    structured_lyrics.raw_text, encoding="utf-8"
                )
                logger.info("Lyrics saved to: %s", lyrics_path)
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Stage 'Lyrics Generation' failed: %s", e)
            raise PipelineError(
                f"Lyrics Generation failed: {e}"
            ) from e

        # Step 5: Synthesize vocals
        try:
            with stage_timer("Voice Synthesis"):
                from src.voice_synthesizer import VoiceSynthesizer

                voice_synth = VoiceSynthesizer(
                    gpt_sovits_root=self.config.gpt_sovits_root,
                    device=self.config.gpt_sovits_device,
                )
                vocals_temp_path = voice_synth.synthesize(
                    structured_lyrics, vs_singer
                )

                # Move vocals to output directory
                vocals_path = output_dir / "vocals.wav"
                shutil.copy2(str(vocals_temp_path), str(vocals_path))
                logger.info("Vocals saved to: %s", vocals_path)
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Stage 'Voice Synthesis' failed: %s", e)
            raise PipelineError(
                f"Voice Synthesis failed: {e}"
            ) from e

        # Step 6: Generate beat
        try:
            with stage_timer("Beat Generation"):
                beat_gen = BeatGenerator(model_name=self.config.beat_model)

                # Get vocal duration for beat length calculation
                vocal_duration = get_audio_duration(vocals_path)

                beat_temp_path = beat_gen.generate(
                    mood=mood,
                    vocal_duration=vocal_duration,
                )

                # Move beat to output directory
                beat_path = output_dir / "beat.wav"
                shutil.copy2(str(beat_temp_path), str(beat_path))
                logger.info("Beat saved to: %s", beat_path)
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Stage 'Beat Generation' failed: %s", e)
            raise PipelineError(
                f"Beat Generation failed: {e}"
            ) from e

        # Step 7: Mix audio
        try:
            with stage_timer("Audio Mixing"):
                # Build MixConfig from pipeline config, overriding output format
                mix_cfg = MixConfig(
                    instrumental_gain_db=self.config.mix_config.instrumental_gain_db,
                    intro_offset_ms=self.config.mix_config.intro_offset_ms,
                    outro_duration_s=self.config.mix_config.outro_duration_s,
                    fade_in_ms=self.config.mix_config.fade_in_ms,
                    fade_out_ms=self.config.mix_config.fade_out_ms,
                    target_lufs=self.config.mix_config.target_lufs,
                    output_format=output_format,
                    mp3_bitrate=self.config.mix_config.mp3_bitrate,
                )

                mixer = AudioMixer(mix_config=mix_cfg)

                # Determine output extension
                ext = ".mp3" if output_format == "mp3" else ".wav"
                final_output_path = output_dir / f"final_mix{ext}"

                final_path = mixer.mix(
                    vocals_path=vocals_path,
                    beat_path=beat_path,
                    output_path=final_output_path,
                )
                logger.info("Final mix saved to: %s", final_path)
        except PipelineError:
            raise
        except Exception as e:
            logger.error("Stage 'Audio Mixing' failed: %s", e)
            raise PipelineError(
                f"Audio Mixing failed: {e}"
            ) from e

        pipeline_duration = time.time() - pipeline_start
        logger.info(
            "Pipeline completed successfully in %.2f seconds. Output: %s",
            pipeline_duration,
            final_path,
        )

        return final_path

    def _validate_inputs(
        self, mood: str, singer_name: Optional[str], duration: Optional[int]
    ) -> None:
        """
        Validate all pipeline inputs before execution.

        Args:
            mood: Mood description string
            singer_name: Optional singer name override
            duration: Optional beat duration override

        Raises:
            ValidationError: If any input fails validation
        """
        # Validate mood using the validators module
        validate_mood(mood)

        # Validate singer name if provided
        if singer_name is not None:
            lookup_singer(singer_name, self.config.singers)

        # Validate duration if provided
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
        - Ollama: GET request to {ollama_host}/api/tags with 5s timeout
        - GPT-SoVITS: pretrained model files exist
        - MusicGen-MLX: audiocraft_mlx is importable

        Collects ALL failures and reports them together with remediation steps.

        Raises:
            HealthCheckError: If any check fails, with all failures listed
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
                "Ensure Ollama is running: 'ollama serve' or check if the service is active",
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

        # Check 2: GPT-SoVITS pretrained model files
        gpt_sovits_root = self.config.gpt_sovits_root
        required_model_files = [
            gpt_sovits_root / "GPT_SoVITS" / "pretrained_models" / "s1v3.ckpt",
            gpt_sovits_root / "GPT_SoVITS" / "pretrained_models" / "gsv-v4-pretrained" / "s2Gv4.pth",
        ]
        required_model_dirs = [
            gpt_sovits_root / "GPT_SoVITS" / "pretrained_models" / "chinese-hubert-base",
            gpt_sovits_root / "GPT_SoVITS" / "pretrained_models" / "chinese-roberta-wwm-ext-large",
        ]

        missing_files = []
        for model_path in required_model_files:
            if not model_path.exists():
                missing_files.append(str(model_path))
        for model_dir in required_model_dirs:
            if not model_dir.exists():
                missing_files.append(str(model_dir))

        if missing_files:
            missing_list = ", ".join(missing_files)
            failures.append((
                "GPT-SoVITS",
                f"Missing pretrained model files: {missing_list}",
                (
                    "Download the required GPT-SoVITS pretrained models. "
                    "See GPT-SoVITS documentation for download instructions: "
                    "https://github.com/RVC-Boss/GPT-SoVITS"
                ),
            ))

        # Check 3: MusicGen-MLX importability
        try:
            import audiocraft_mlx  # noqa: F401
        except ImportError as e:
            failures.append((
                "MusicGen-MLX",
                f"Cannot import audiocraft_mlx: {e}",
                "Install MusicGen-MLX with: pip install audiocraft-mlx",
            ))

        # Report all failures
        if failures:
            raise HealthCheckError(failures=failures)

    def _create_output_dir(self, mood: str) -> Path:
        """
        Create timestamped output directory for this run.

        Uses the create_output_dir utility from src.utils.

        Args:
            mood: Mood string used to generate the directory slug

        Returns:
            Path to the created output directory
        """
        return create_output_dir(self.config.output_dir, mood)
