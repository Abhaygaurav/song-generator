"""Tests for the configuration loading and validation module."""
import struct
import tempfile
import wave
from pathlib import Path

import pytest
import yaml

from src.config import (
    MixConfig,
    PipelineConfig,
    SingerProfile,
    load_config,
    validate_singer_profiles,
)
from src.exceptions import ConfigParseError


class TestLoadConfig:
    """Tests for load_config function."""

    def test_missing_config_returns_defaults(self, tmp_path):
        """Missing config file should return hardcoded defaults with warning."""
        config = load_config(tmp_path / "nonexistent.yaml")
        assert config.default_singer == "arijit singh"
        assert "arijit singh" in config.singers
        assert config.singers["arijit singh"].name == "Arijit Singh"
        assert config.singers["arijit singh"].model_version == "v4"

    def test_invalid_yaml_raises_config_parse_error(self, tmp_path):
        """Invalid YAML should raise ConfigParseError with location info."""
        config_file = tmp_path / "bad_config.yaml"
        config_file.write_text("pipeline:\n  output_dir: [\n  invalid")
        with pytest.raises(ConfigParseError) as exc_info:
            load_config(config_file)
        err = exc_info.value
        assert err.path == str(config_file)
        assert err.line > 0
        assert err.column > 0

    def test_valid_yaml_parses_pipeline_section(self, tmp_path):
        """Valid YAML should correctly parse pipeline section fields."""
        config_data = {
            "pipeline": {
                "output_dir": "my_output",
                "default_singer": "shreya ghoshal",
                "ollama": {
                    "host": "http://localhost:9999",
                    "model": "test-model",
                    "timeout_seconds": 30,
                },
                "gpt_sovits": {
                    "root": "/tmp/gpt-sovits",
                    "device": "cpu",
                },
                "beat": {
                    "model": "facebook/musicgen-large",
                    "default_duration": 45,
                },
                "mix": {
                    "instrumental_gain_db": -8,
                    "intro_offset_ms": 3000,
                    "target_lufs": -16,
                },
            },
            "singers": [
                {
                    "name": "Test Singer",
                    "reference_audio": "ref/test.wav",
                    "reference_text": "hello world",
                    "model_version": "v3",
                    "custom_weights": None,
                }
            ],
        }
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump(config_data))

        config = load_config(config_file)
        assert config.output_dir == Path("my_output")
        assert config.default_singer == "shreya ghoshal"
        assert config.ollama_host == "http://localhost:9999"
        assert config.ollama_model == "test-model"
        assert config.ollama_timeout == 30
        assert config.gpt_sovits_root == Path("/tmp/gpt-sovits")
        assert config.gpt_sovits_device == "cpu"
        assert config.beat_model == "facebook/musicgen-large"
        assert config.beat_duration == 45
        assert config.mix_config.instrumental_gain_db == -8.0
        assert config.mix_config.intro_offset_ms == 3000
        assert config.mix_config.target_lufs == -16.0

    def test_valid_yaml_parses_singer_profiles(self, tmp_path):
        """Singer profiles should be keyed by lowercase name."""
        config_data = {
            "pipeline": {},
            "singers": [
                {
                    "name": "Arijit Singh",
                    "reference_audio": "ref/arijit.wav",
                    "reference_text": "test text",
                    "model_version": "v4",
                    "custom_weights": "/path/to/weights",
                },
                {
                    "name": "Shreya Ghoshal",
                    "reference_audio": "ref/shreya.wav",
                    "reference_text": "another text",
                    "model_version": "v4",
                },
            ],
        }
        config_file = tmp_path / "config.yaml"
        config_file.write_text(yaml.dump(config_data))

        config = load_config(config_file)
        assert "arijit singh" in config.singers
        assert "shreya ghoshal" in config.singers
        assert config.singers["arijit singh"].name == "Arijit Singh"
        assert config.singers["arijit singh"].custom_weights_path == Path(
            "/path/to/weights"
        )
        assert config.singers["shreya ghoshal"].custom_weights_path is None

    def test_empty_yaml_uses_defaults(self, tmp_path):
        """An empty YAML file should result in a config with default values."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("")

        config = load_config(config_file)
        assert config.default_singer == "arijit singh"
        assert config.singers == {}
        assert config.ollama_host == "http://localhost:11434"

    def test_no_fallback_on_parse_error(self, tmp_path):
        """Config parse errors must NOT fall back to defaults."""
        config_file = tmp_path / "bad.yaml"
        # Deliberately invalid YAML with tab characters causing issues
        config_file.write_text("key: value\n  bad_indent:\n\t- mixed")
        with pytest.raises(ConfigParseError):
            load_config(config_file)


class TestValidateSingerProfiles:
    """Tests for validate_singer_profiles function."""

    def _create_wav_file(self, path: Path, duration_s: float = 5.0, rate: int = 16000):
        """Helper: create a minimal valid WAV file."""
        n_frames = int(duration_s * rate)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            # Write silence
            wf.writeframes(b"\x00\x00" * n_frames)

    def test_valid_profile_returns_no_errors(self, tmp_path):
        """A valid singer profile with proper WAV reference produces no errors."""
        audio_path = tmp_path / "ref.wav"
        self._create_wav_file(audio_path, duration_s=5.0)

        config = PipelineConfig(
            singers={
                "test singer": SingerProfile(
                    name="Test Singer",
                    reference_audio_path=audio_path,
                    model_version="v4",
                    reference_text="hello",
                )
            }
        )
        errors = validate_singer_profiles(config)
        assert errors == []

    def test_missing_reference_audio(self, tmp_path):
        """Missing reference audio should produce an error."""
        config = PipelineConfig(
            singers={
                "test": SingerProfile(
                    name="Test",
                    reference_audio_path=tmp_path / "nonexistent.wav",
                    model_version="v4",
                )
            }
        )
        errors = validate_singer_profiles(config)
        assert len(errors) == 1
        assert "not found" in errors[0]

    def test_invalid_header(self, tmp_path):
        """File with invalid header should produce an error."""
        audio_path = tmp_path / "bad.wav"
        audio_path.write_bytes(b"not a valid audio file at all")

        config = PipelineConfig(
            singers={
                "test": SingerProfile(
                    name="Test",
                    reference_audio_path=audio_path,
                    model_version="v4",
                )
            }
        )
        errors = validate_singer_profiles(config)
        assert len(errors) == 1
        assert "valid WAV or MP3 header" in errors[0]

    def test_duration_too_short(self, tmp_path):
        """Reference audio shorter than 3s should produce an error."""
        audio_path = tmp_path / "short.wav"
        self._create_wav_file(audio_path, duration_s=2.0)

        config = PipelineConfig(
            singers={
                "test": SingerProfile(
                    name="Test",
                    reference_audio_path=audio_path,
                    model_version="v4",
                )
            }
        )
        errors = validate_singer_profiles(config)
        assert len(errors) == 1
        assert "minimum 3s" in errors[0]

    def test_duration_too_long(self, tmp_path):
        """Reference audio longer than 10s should produce an error."""
        audio_path = tmp_path / "long.wav"
        self._create_wav_file(audio_path, duration_s=12.0)

        config = PipelineConfig(
            singers={
                "test": SingerProfile(
                    name="Test",
                    reference_audio_path=audio_path,
                    model_version="v4",
                )
            }
        )
        errors = validate_singer_profiles(config)
        assert len(errors) == 1
        assert "maximum 10s" in errors[0]

    def test_duration_at_boundaries(self, tmp_path):
        """Durations exactly at 3s and 10s should be valid."""
        audio_3s = tmp_path / "three.wav"
        self._create_wav_file(audio_3s, duration_s=3.0)
        audio_10s = tmp_path / "ten.wav"
        self._create_wav_file(audio_10s, duration_s=10.0)

        config = PipelineConfig(
            singers={
                "singer1": SingerProfile(
                    name="Singer1",
                    reference_audio_path=audio_3s,
                    model_version="v4",
                ),
                "singer2": SingerProfile(
                    name="Singer2",
                    reference_audio_path=audio_10s,
                    model_version="v4",
                ),
            }
        )
        errors = validate_singer_profiles(config)
        assert errors == []

    def test_multiple_profiles_multiple_errors(self, tmp_path):
        """Multiple invalid profiles should each produce their own error."""
        config = PipelineConfig(
            singers={
                "singer1": SingerProfile(
                    name="Singer1",
                    reference_audio_path=tmp_path / "missing1.wav",
                    model_version="v4",
                ),
                "singer2": SingerProfile(
                    name="Singer2",
                    reference_audio_path=tmp_path / "missing2.wav",
                    model_version="v4",
                ),
            }
        )
        errors = validate_singer_profiles(config)
        assert len(errors) == 2
