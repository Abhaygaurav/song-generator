"""Integration tests for module wiring and import resolution.

Verifies that all module imports resolve correctly, GPT-SoVITS path
integration works, MusicGen-MLX is importable, and the config → pipeline
→ stages data flow is complete.

Validates: Requirements 5.2, 5.3, 7.1, 7.6
"""
import sys
from pathlib import Path

import pytest


class TestModuleImports:
    """Verify all module imports resolve correctly."""

    def test_import_exceptions(self):
        """src.exceptions imports without error."""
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
        """src.config imports without error."""
        from src.config import (
            MixConfig,
            PipelineConfig,
            SingerProfile,
            load_config,
            validate_singer_profiles,
        )

    def test_import_utils(self):
        """src.utils imports without error."""
        from src.utils import (
            create_output_dir,
            get_audio_duration,
            load_wav,
            save_wav,
            setup_logging,
            stage_timer,
        )

    def test_import_validators(self):
        """src.validators imports without error."""
        from src.validators import lookup_singer, validate_audio_file, validate_mood

    def test_import_hindi_phonemizer(self):
        """src.hindi_phonemizer imports without error."""
        from src.hindi_phonemizer import HindiPhonemizer

    def test_import_lyrics_generator(self):
        """src.lyrics_generator imports without error."""
        from src.lyrics_generator import (
            LyricsGenerator,
            LyricsSection,
            StructuredLyrics,
        )

    def test_import_voice_synthesizer(self):
        """src.voice_synthesizer imports SingerProfile and VoiceSynthesizer."""
        from src.voice_synthesizer import SingerProfile, VoiceSynthesizer

    def test_import_beat_generator(self):
        """src.beat_generator imports without error."""
        from src.beat_generator import BeatGenerator

    def test_import_audio_mixer(self):
        """src.audio_mixer imports without error."""
        from src.audio_mixer import AudioMixer, MixConfig

    def test_import_pipeline(self):
        """src.pipeline imports without error."""
        from src.pipeline import Pipeline, PipelineResult

    def test_import_run_pipeline(self):
        """run_pipeline module imports without error."""
        import run_pipeline

        assert hasattr(run_pipeline, "main")

    def test_import_src_package(self):
        """src package __init__.py exports exception classes."""
        import src

        assert hasattr(src, "PipelineError")
        assert hasattr(src, "ValidationError")
        assert hasattr(src, "HealthCheckError")


class TestGPTSoVITSPathIntegration:
    """Verify GPT-SoVITS path integration works."""

    def test_gpt_sovits_root_exists(self):
        """GPT-SoVITS installation directory exists."""
        gpt_sovits_root = Path(__file__).resolve().parent.parent / ".." / "GPT-SoVITS"
        assert gpt_sovits_root.exists(), f"GPT-SoVITS root not found at {gpt_sovits_root}"

    def test_gpt_sovits_tts_importable(self):
        """GPT-SoVITS TTS class can be imported via sys.path manipulation."""
        gpt_sovits_root = Path(__file__).resolve().parent.parent / ".." / "GPT-SoVITS"
        paths_to_add = [
            str(gpt_sovits_root),
            str(gpt_sovits_root / "GPT_SoVITS"),
            str(gpt_sovits_root / "GPT_SoVITS" / "eres2net"),
        ]
        original_path = sys.path[:]
        try:
            for p in paths_to_add:
                if p not in sys.path:
                    sys.path.insert(0, p)
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS

            assert TTS is not None
        finally:
            sys.path[:] = original_path

    def test_voice_synthesizer_adds_correct_paths(self):
        """VoiceSynthesizer.__init__ adds required GPT-SoVITS paths to sys.path."""
        from src.voice_synthesizer import VoiceSynthesizer

        # Check the source code contains the path additions
        import inspect

        source = inspect.getsource(VoiceSynthesizer.__init__)
        assert "GPT_SoVITS" in source
        assert "eres2net" in source


class TestMusicGenMLXImport:
    """Verify MusicGen-MLX import and model loading capability."""

    def test_audiocraft_mlx_importable(self):
        """audiocraft_mlx package is importable."""
        import audiocraft_mlx

        assert audiocraft_mlx is not None

    def test_musicgen_class_importable(self):
        """MusicGen class is importable from audiocraft_mlx."""
        from audiocraft_mlx.models.musicgen import MusicGen

        assert MusicGen is not None
        assert hasattr(MusicGen, "get_pretrained")


class TestConfigPipelineDataFlow:
    """Verify config → pipeline → stages data flow."""

    def test_config_loads_from_yaml(self):
        """Pipeline config loads successfully from pipeline_config.yaml."""
        from src.config import load_config

        config = load_config(Path("pipeline_config.yaml"))
        assert config is not None
        assert config.singers
        assert config.default_singer == "arijit singh"

    def test_pipeline_constructs_from_config(self):
        """Pipeline can be constructed from config file."""
        from src.pipeline import Pipeline

        pipeline = Pipeline(config_path="pipeline_config.yaml")
        assert pipeline.config is not None
        assert pipeline.config.singers

    def test_singer_profile_conversion(self):
        """Config SingerProfile converts to voice_synthesizer SingerProfile."""
        from src.config import SingerProfile as ConfigSP
        from src.config import load_config
        from src.voice_synthesizer import SingerProfile as VSSP

        config = load_config(Path("pipeline_config.yaml"))
        config_singer = next(iter(config.singers.values()))

        # Convert to voice_synthesizer SingerProfile
        vs_singer = VSSP(
            name=config_singer.name,
            reference_audio_path=config_singer.reference_audio_path,
            model_version=config_singer.model_version,
            custom_weights_path=config_singer.custom_weights_path,
            reference_text=config_singer.reference_text,
        )

        assert vs_singer.name == config_singer.name
        assert vs_singer.reference_audio_path == config_singer.reference_audio_path
        assert vs_singer.model_version == config_singer.model_version

    def test_singer_profiles_have_matching_fields(self):
        """Both SingerProfile dataclasses have compatible fields."""
        from src.config import SingerProfile as ConfigSP
        from src.voice_synthesizer import SingerProfile as VSSP

        # Both should accept the same constructor arguments
        config_sp = ConfigSP(
            name="Test",
            reference_audio_path=Path("test.wav"),
            model_version="v4",
            custom_weights_path=None,
            reference_text="test",
        )
        vs_sp = VSSP(
            name="Test",
            reference_audio_path=Path("test.wav"),
            model_version="v4",
            custom_weights_path=None,
            reference_text="test",
        )

        assert config_sp.name == vs_sp.name
        assert config_sp.reference_audio_path == vs_sp.reference_audio_path
        assert config_sp.model_version == vs_sp.model_version
        assert config_sp.custom_weights_path == vs_sp.custom_weights_path
        assert config_sp.reference_text == vs_sp.reference_text

    def test_validator_uses_voice_synthesizer_singer_profile(self):
        """validators.lookup_singer works with voice_synthesizer.SingerProfile."""
        from src.validators import lookup_singer
        from src.voice_synthesizer import SingerProfile

        profiles = {
            "test singer": SingerProfile(
                name="Test Singer",
                reference_audio_path=Path("test.wav"),
                model_version="v4",
                reference_text="hello",
            )
        }

        result = lookup_singer("Test Singer", profiles)
        assert result.name == "Test Singer"

    def test_pipeline_input_validation_flow(self):
        """Pipeline _validate_inputs works with loaded config."""
        from src.pipeline import Pipeline

        pipeline = Pipeline(config_path="pipeline_config.yaml")
        # Should not raise
        pipeline._validate_inputs("romantic monsoon", None, None)

    def test_lyrics_generator_constructible(self):
        """LyricsGenerator can be constructed with pipeline config values."""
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
        """AudioMixer can be constructed from pipeline config mix settings."""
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
