"""Pipeline orchestrator for the Bollywood Song Pipeline.

Coordinates the sequential execution of all pipeline stages:
Musical Grid → Lyrics Generation (+ Meter Enforcement) → MIDI Melody →
DiffSinger Voice Synthesis → MusicGen-Melody Beat → Alignment → Audio Mixing
"""

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

from src.alignment_layer import AlignmentLayer
from src.audio_mixer import AudioMixer, MixConfig
from src.beat_generator import BeatGenerator
from src.config import PipelineConfig, SingerProfile, load_config
from src.diffsinger_synthesizer import DiffSingerProfile, DiffSingerSynthesizer
from src.exceptions import HealthCheckError, PipelineError, ValidationError
from src.hindi_phonemizer import HindiPhonemizer
from src.lyrics_generator import LyricsGenerator
from src.meter_validator import MeterValidator
from src.midi_melody_generator import MidiMelodyGenerator
from src.musical_grid import MusicalGrid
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
        self.phonemizer = HindiPhonemizer()

    def run(
        self,
        mood: str,
        singer_name: Optional[str] = None,
        duration: Optional[int] = None,
        output_format: str = "wav",
    ) -> Path:
        """Execute the full pipeline: mood → final mixed song."""
        pipeline_start = time.time()

        # Validate inputs
        with stage_timer("Input Validation"):
            self._validate_inputs(mood, singer_name, duration)

        # Health check
        with stage_timer("Health Check"):
            self._health_check()

        # Create output directory
        output_dir = self._create_output_dir(mood)

        # Resolve singer profile
        singer_profile = self._resolve_singer(singer_name)

        # Stage 1: Musical Grid
        with stage_timer("Musical Grid"):
            grid = MusicalGrid.from_mood(mood)
            logger.info("Grid: BPM=%d, Key=%s %s", grid.bpm, grid.key_root, grid.scale_type)

        # Stage 2: Lyrics Generation with Meter Enforcement
        try:
            with stage_timer("Lyrics Generation"):
                lyrics_gen = LyricsGenerator(
                    ollama_host=self.config.ollama_host,
                    model=self.config.ollama_model,
                    timeout=self.config.ollama_timeout,
                )
                structured_lyrics = lyrics_gen.generate(mood)

                # Meter enforcement: count syllables per line
                target_syllables = MeterValidator.get_target_for_bpm(grid.bpm)
                meter = MeterValidator(self.phonemizer, target_syllables)

                syllable_counts = []
                for section in structured_lyrics.sections:
                    section_counts = meter.count_all_lines(section.lines)
                    syllable_counts.append(section_counts)

                # Save lyrics
                lyrics_path = output_dir / "lyrics.txt"
                lyrics_path.write_text(structured_lyrics.raw_text, encoding="utf-8")
                logger.info("Lyrics saved: %s", lyrics_path)
        except PipelineError:
            raise
        except Exception as e:
            raise PipelineError(f"Lyrics Generation failed: {e}") from e

        # Stage 3: MIDI Melody Generation
        try:
            with stage_timer("MIDI Melody"):
                midi_gen = MidiMelodyGenerator(
                    grid=grid,
                    vocal_range=singer_profile.vocal_range,
                )
                midi_sequence = midi_gen.generate_melody(syllable_counts)

                # Save MIDI
                midi_path = output_dir / "melody.mid"
                midi_gen.save_midi(midi_sequence, midi_path)
                logger.info("MIDI saved: %s (%d notes)", midi_path, len(midi_sequence.notes))
        except Exception as e:
            raise PipelineError(f"MIDI Melody Generation failed: {e}") from e

        # Stage 4: DiffSinger Voice Synthesis
        try:
            with stage_timer("Voice Synthesis"):
                synth = DiffSingerSynthesizer(
                    model_path=self.config.diffsinger_model_path,
                    device=self.config.diffsinger_device,
                    hop_size=self.config.diffsinger_hop_size,
                )

                # Prepare phoneme lines (per-section, per-line)
                phoneme_lines = []
                for section in structured_lyrics.sections:
                    section_phonemes = [
                        self.phonemizer.phonemize(line) for line in section.lines
                    ]
                    phoneme_lines.append(section_phonemes)

                ds_profile = DiffSingerProfile(
                    name=singer_profile.name,
                    speaker_embedding_path=singer_profile.speaker_embedding_path,
                    vocal_range=singer_profile.vocal_range,
                )

                vocals_temp = synth.synthesize(
                    phoneme_lines=phoneme_lines,
                    midi_sequence=midi_sequence,
                    syllable_counts=syllable_counts,
                    speaker=ds_profile,
                )

                vocals_path = output_dir / "vocals.wav"
                shutil.copy2(str(vocals_temp), str(vocals_path))
                logger.info("Vocals saved: %s", vocals_path)
        except PipelineError:
            raise
        except Exception as e:
            raise PipelineError(f"Voice Synthesis failed: {e}") from e

        # Stage 5: Beat Generation (with BPM/key in prompt)
        try:
            with stage_timer("Beat Generation"):
                beat_gen = BeatGenerator(model_name=self.config.beat_model)

                vocal_duration = get_audio_duration(vocals_path)
                beat_temp = beat_gen.generate(
                    mood=mood,
                    vocal_duration=vocal_duration,
                    tempo_bpm=grid.bpm,
                    key_signature=f"{grid.key_root} {grid.scale_type.replace('_', ' ')}",
                )

                beat_path = output_dir / "beat.wav"
                shutil.copy2(str(beat_temp), str(beat_path))
                logger.info("Beat saved: %s", beat_path)
        except PipelineError:
            raise
        except Exception as e:
            raise PipelineError(f"Beat Generation failed: {e}") from e

        # Stage 6: Alignment (BPM/key correction)
        try:
            with stage_timer("Alignment"):
                aligner = AlignmentLayer(
                    grid=grid,
                    bpm_tolerance=self.config.alignment_bpm_tolerance,
                )
                aligned_beat_path = aligner.align(vocals_path, beat_path)

                if aligned_beat_path != beat_path:
                    aligned_dest = output_dir / "beat_aligned.wav"
                    shutil.copy2(str(aligned_beat_path), str(aligned_dest))
                    beat_path = aligned_dest
                    logger.info("Aligned beat saved: %s", beat_path)
        except Exception as e:
            logger.warning("Alignment failed (non-fatal): %s", e)
            # Continue with unaligned beat

        # Stage 7: Audio Mixing
        try:
            with stage_timer("Audio Mixing"):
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

                ext = ".mp3" if output_format == "mp3" else ".wav"
                final_output_path = output_dir / f"final_mix{ext}"

                final_path = mixer.mix(
                    vocals_path=vocals_path,
                    beat_path=beat_path,
                    output_path=final_output_path,
                )
                logger.info("Final mix: %s", final_path)
        except PipelineError:
            raise
        except Exception as e:
            raise PipelineError(f"Audio Mixing failed: {e}") from e

        pipeline_duration = time.time() - pipeline_start
        logger.info("Pipeline completed in %.2fs. Output: %s", pipeline_duration, final_path)
        return final_path

    def _resolve_singer(self, singer_name: Optional[str]) -> SingerProfile:
        """Resolve singer profile from name or default."""
        if singer_name:
            return lookup_singer(singer_name, self.config.singers)

        profile = self.config.singers.get(self.config.default_singer)
        if profile is None:
            if self.config.singers:
                return next(iter(self.config.singers.values()))
            raise PipelineError("No singer profiles configured.")
        return profile

    def _validate_inputs(
        self, mood: str, singer_name: Optional[str], duration: Optional[int]
    ) -> None:
        validate_mood(mood)
        if singer_name is not None:
            lookup_singer(singer_name, self.config.singers)
        if duration is not None:
            if not isinstance(duration, int):
                raise ValidationError(field="duration", rule="must be an integer", value=duration)
            if duration < 10 or duration > 120:
                raise ValidationError(field="duration", rule="must be between 10 and 120 seconds", value=duration)

    def _health_check(self) -> None:
        """Verify Ollama and MusicGen are available."""
        failures = []

        ollama_url = f"{self.config.ollama_host}/api/tags"
        try:
            response = requests.get(ollama_url, timeout=5)
            response.raise_for_status()
        except requests.RequestException as e:
            failures.append((
                "Ollama",
                f"Cannot connect to Ollama at {self.config.ollama_host}: {e}",
                "Ensure Ollama is running: 'ollama serve'",
            ))

        try:
            import audiocraft_mlx  # noqa: F401
        except ImportError as e:
            failures.append((
                "MusicGen-MLX",
                f"Cannot import audiocraft_mlx: {e}",
                "Install with: pip install audiocraft-mlx",
            ))

        if failures:
            raise HealthCheckError(failures=failures)

    def _create_output_dir(self, mood: str) -> Path:
        return create_output_dir(self.config.output_dir, mood)
