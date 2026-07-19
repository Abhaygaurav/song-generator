"""Integration tests for module wiring and import resolution.

Verifies that all module imports resolve correctly, MusicGen-MLX is
importable, and the config → pipeline → stages data flow is complete.
"""
from pathlib import Path

import pytest


class TestModuleImports:
    """Verify all module imports resolve correctly."""

    def test_import_exceptions(self):
        from src.exceptions import (
            AudioInputError,
            BeatGenerationError,
            ConfigError,
            ConfigParseError,
            HealthCheckError,
            LyricsStructureError,
            MixingError,
            OllamaConnectionError,
            PipelineError,
            StageError,
            SynthesisError,
            ValidationError,
        )

    def test_import_config(self):
        from src.config import (
            MixConfig,
            PipelineConfig,
            SingerProfile,
            load_config,
            validate_singer_profiles,
        )

    def test_import_utils(self):
        from src.utils import (
            create_output_dir,
            get_audio_duration,
            load_wav,
            save_wav,
            setup_logging,
            stage_timer,
        )

    def test_import_validators(self):
        from src.validators import lookup_singer, validate_audio_file, validate_mood

    def test_import_hindi_phonemizer(self):
        from src.hindi_phonemizer import HindiPhonemizer

    def test_import_lyrics_generator(self):
        from src.lyrics_generator import (
            LyricsGenerator,
            LyricsSection,
            StructuredLyrics,
        )

    def test_import_beat_generator(self):
        from src.beat_generator import BeatGenerator

    def test_import_audio_mixer(self):
        from src.audio_mixer import AudioMixer, MixConfig

    def test_import_pipeline(self):
        from src.pipeline import Pipeline, PipelineResult

    def test_import_run_pipeline(self):
        import run_pipeline
        assert hasattr(run_pipeline, "main")

    def test_import_src_package(self):
        import src
        assert hasattr(src, "PipelineError")
        assert hasattr(src, "ValidationError")
        assert hasattr(src, "HealthCheckError")


class TestMusicGenMLXImport:
    """Verify MusicGen-MLX import and model loading capability."""

    def test_audiocraft_mlx_importable(self):
        import audiocraft_mlx
        assert audiocraft_mlx is not None

    def test_musicgen_class_importable(self):
        from audiocraft_mlx.models.musicgen import MusicGen
        assert MusicGen is not None
        assert hasattr(MusicGen, "get_pretrained")


class TestConfigPipelineDataFlow:
    """Verify config → pipeline → stages data flow."""

    def test_config_loads_from_yaml(self):
        from src.config import load_config
        config = load_config(Path("pipeline_config.yaml"))
        assert config is not None
        assert config.singers
        assert config.default_singer == "arijit singh"

    def test_pipeline_constructs_from_config(self):
        from src.pipeline import Pipeline
        pipeline = Pipeline(config_path="pipeline_config.yaml")
        assert pipeline.config is not None
        assert pipeline.config.singers

    def test_singer_profile_has_embedding_and_range(self):
        from src.config import SingerProfile
        sp = SingerProfile(
            name="Test",
            speaker_embedding_path=Path("test.npy"),
            vocal_range=(48, 72),
        )
        assert sp.name == "Test"
        assert sp.vocal_range == (48, 72)

    def test_validator_lookup_singer(self):
        from src.config import SingerProfile
        from src.validators import lookup_singer

        profiles = {
            "test singer": SingerProfile(
                name="Test Singer",
                speaker_embedding_path=None,
                vocal_range=(48, 72),
            )
        }
        result = lookup_singer("Test Singer", profiles)
        assert result.name == "Test Singer"

    def test_pipeline_input_validation_flow(self):
        from src.pipeline import Pipeline
        pipeline = Pipeline(config_path="pipeline_config.yaml")
        pipeline._validate_inputs("romantic monsoon", None, None)

    def test_lyrics_generator_constructible(self):
        from src.config import load_config
        from src.lyrics_generator import LyricsGenerator

        config = load_config(Path("pipeline_config.yaml"))
        lg = LyricsGenerator(
            ollama_host=config.ollama_host,
            model=config.ollama_model,
            timeout=config.ollama_timeout,
        )
        assert lg.ollama_host == config.ollama_host
        assert lg.model == config.ollama_model

    def test_audio_mixer_constructible_from_config(self):
        from src.audio_mixer import MixConfig as AudioMixConfig
        from src.config import load_config

        config = load_config(Path("pipeline_config.yaml"))
        mix_cfg = AudioMixConfig(
            instrumental_gain_db=config.mix_config.instrumental_gain_db,
            intro_offset_ms=config.mix_config.intro_offset_ms,
            outro_duration_s=config.mix_config.outro_duration_s,
            fade_in_ms=config.mix_config.fade_in_ms,
            fade_out_ms=config.mix_config.fade_out_ms,
            target_lufs=config.mix_config.target_lufs,
            output_format="wav",
            mp3_bitrate=config.mix_config.mp3_bitrate,
        )

        from src.audio_mixer import AudioMixer
        mixer = AudioMixer(mix_config=mix_cfg)
        assert mixer.config.instrumental_gain_db == config.mix_config.instrumental_gain_db
