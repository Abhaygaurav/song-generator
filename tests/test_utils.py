"""Unit tests for src/utils.py shared utilities.

Tests cover:
- Logging setup with stage timing pattern (Requirement 5.5)
- Audio I/O helpers: load WAV, save WAV, get duration
- Output directory creation with YYYYMMDD_HHMMSS_<slug> naming (Requirement 5.4)
"""

import logging
import re
import struct
import tempfile
import time
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.exceptions import AudioInputError
from src.utils import (
    create_output_dir,
    get_audio_duration,
    load_wav,
    save_wav,
    setup_logging,
    stage_timer,
)


# --- Logging Tests ---


class TestSetupLogging:
    """Tests for setup_logging function."""

    def test_returns_logger_instance(self):
        logger = setup_logging()
        assert isinstance(logger, logging.Logger)
        assert logger.name == "bollywood_pipeline"

    def test_logger_level_is_info_by_default(self):
        logger = setup_logging()
        assert logger.level == logging.INFO

    def test_logger_level_can_be_customized(self):
        logger = setup_logging(level=logging.DEBUG)
        assert logger.level == logging.DEBUG

    def test_has_stream_handler(self):
        logger = setup_logging()
        assert len(logger.handlers) >= 1
        assert any(
            isinstance(h, logging.StreamHandler) for h in logger.handlers
        )

    def test_no_duplicate_handlers_on_repeated_calls(self):
        logger = setup_logging()
        handler_count = len(logger.handlers)
        setup_logging()  # Call again
        assert len(logger.handlers) == handler_count

    def test_formatter_includes_timestamp_and_level(self):
        logger = setup_logging()
        handler = logger.handlers[0]
        fmt = handler.formatter._fmt
        assert "%(asctime)s" in fmt
        assert "%(levelname)s" in fmt
        assert "%(message)s" in fmt


class TestStageTimer:
    """Tests for the stage_timer context manager."""

    def test_logs_stage_start(self, caplog):
        with caplog.at_level(logging.INFO, logger="bollywood_pipeline"):
            with stage_timer("Test Stage"):
                pass
        assert any("Stage 'Test Stage' started" in msg for msg in caplog.messages)

    def test_logs_stage_completion_with_duration(self, caplog):
        with caplog.at_level(logging.INFO, logger="bollywood_pipeline"):
            with stage_timer("Test Stage"):
                time.sleep(0.05)
        assert any(
            "Stage 'Test Stage' completed in" in msg for msg in caplog.messages
        )

    def test_logs_even_on_exception(self, caplog):
        with caplog.at_level(logging.INFO, logger="bollywood_pipeline"):
            try:
                with stage_timer("Failing Stage"):
                    raise ValueError("test error")
            except ValueError:
                pass
        assert any(
            "Stage 'Failing Stage' completed in" in msg for msg in caplog.messages
        )


# --- Audio I/O Tests ---


def _create_wav_file(
    path: Path,
    duration_s: float = 1.0,
    sample_rate: int = 44100,
    n_channels: int = 1,
    sample_width: int = 2,
) -> None:
    """Helper: create a valid WAV file with silence."""
    n_frames = int(duration_s * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00" * n_frames * n_channels * sample_width)


class TestLoadWav:
    """Tests for load_wav function."""

    def test_loads_valid_mono_16bit_wav(self, tmp_path):
        wav_path = tmp_path / "test.wav"
        _create_wav_file(wav_path, duration_s=0.5, sample_rate=44100)
        audio, sr = load_wav(wav_path)
        assert sr == 44100
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        assert len(audio) == int(0.5 * 44100)

    def test_loads_stereo_and_converts_to_mono(self, tmp_path):
        wav_path = tmp_path / "stereo.wav"
        _create_wav_file(wav_path, duration_s=0.5, sample_rate=22050, n_channels=2)
        audio, sr = load_wav(wav_path)
        assert sr == 22050
        # Mono: should have half the samples vs total
        assert len(audio) == int(0.5 * 22050)

    def test_audio_values_normalized_to_range(self, tmp_path):
        wav_path = tmp_path / "test.wav"
        # Create a WAV with known data
        sample_rate = 44100
        n_frames = 100
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            # Write max amplitude values
            data = struct.pack("<" + "h" * n_frames, *([32767] * n_frames))
            wf.writeframes(data)

        audio, sr = load_wav(wav_path)
        assert np.all(audio >= -1.0)
        assert np.all(audio <= 1.0)
        # Max amplitude should be close to 1.0
        assert np.max(audio) > 0.99

    def test_raises_on_nonexistent_file(self, tmp_path):
        with pytest.raises(AudioInputError, match="does not exist"):
            load_wav(tmp_path / "nonexistent.wav")

    def test_raises_on_empty_wav(self, tmp_path):
        wav_path = tmp_path / "empty.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(b"")

        with pytest.raises(AudioInputError, match="no audio frames"):
            load_wav(wav_path)

    def test_raises_on_invalid_file(self, tmp_path):
        invalid_path = tmp_path / "not_a_wav.wav"
        invalid_path.write_bytes(b"not a wav file at all")
        with pytest.raises(AudioInputError):
            load_wav(invalid_path)


class TestSaveWav:
    """Tests for save_wav function."""

    def test_creates_valid_wav_file(self, tmp_path):
        wav_path = tmp_path / "output.wav"
        audio = np.zeros(44100, dtype=np.float32)
        save_wav(wav_path, audio, 44100)
        assert wav_path.exists()

        # Verify it's a valid WAV
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 44100
            assert wf.getnframes() == 44100

    def test_creates_parent_directories(self, tmp_path):
        wav_path = tmp_path / "nested" / "dir" / "output.wav"
        audio = np.zeros(1000, dtype=np.float32)
        save_wav(wav_path, audio, 22050)
        assert wav_path.exists()

    def test_clips_values_outside_range(self, tmp_path):
        wav_path = tmp_path / "clipped.wav"
        # Audio with values > 1.0 and < -1.0
        audio = np.array([2.0, -2.0, 0.5], dtype=np.float32)
        save_wav(wav_path, audio, 44100)

        # Load back and verify clipping
        loaded, sr = load_wav(wav_path)
        assert np.max(loaded) <= 1.0
        assert np.min(loaded) >= -1.0

    def test_roundtrip_preserves_audio(self, tmp_path):
        wav_path = tmp_path / "roundtrip.wav"
        # Create a sine wave
        t = np.linspace(0, 1, 44100, dtype=np.float32)
        original = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)

        save_wav(wav_path, original, 44100)
        loaded, sr = load_wav(wav_path)

        assert sr == 44100
        # 16-bit quantization introduces errors up to ~1/32768 per sample
        # Use a tolerance of 2/32768 to account for rounding in both directions
        assert np.allclose(original, loaded, atol=2.0 / 32768)


class TestGetAudioDuration:
    """Tests for get_audio_duration function."""

    def test_correct_duration_for_known_file(self, tmp_path):
        wav_path = tmp_path / "test.wav"
        _create_wav_file(wav_path, duration_s=2.5, sample_rate=44100)
        duration = get_audio_duration(wav_path)
        assert abs(duration - 2.5) < 0.01

    def test_raises_on_nonexistent_file(self, tmp_path):
        with pytest.raises(AudioInputError, match="does not exist"):
            get_audio_duration(tmp_path / "missing.wav")

    def test_raises_on_invalid_file(self, tmp_path):
        invalid_path = tmp_path / "bad.wav"
        invalid_path.write_bytes(b"garbage data")
        with pytest.raises(AudioInputError):
            get_audio_duration(invalid_path)


# --- Output Directory Tests ---


class TestCreateOutputDir:
    """Tests for create_output_dir function (Requirement 5.4)."""

    def test_creates_directory(self, tmp_path):
        output_dir = create_output_dir(tmp_path, "romantic monsoon")
        assert output_dir.exists()
        assert output_dir.is_dir()

    def test_directory_name_matches_pattern(self, tmp_path):
        output_dir = create_output_dir(tmp_path, "romantic monsoon")
        name = output_dir.name
        # Pattern: YYYYMMDD_HHMMSS_<slug>
        pattern = r"^\d{8}_\d{6}_[a-z0-9_]+$"
        assert re.match(pattern, name), f"Directory name '{name}' doesn't match expected pattern"

    def test_slug_is_lowercase_with_underscores(self, tmp_path):
        output_dir = create_output_dir(tmp_path, "Romantic Monsoon Night")
        name = output_dir.name
        # Extract slug (everything after the timestamp)
        slug = name[16:]  # Skip YYYYMMDD_HHMMSS_
        assert slug == "romantic_monsoon_night"

    def test_slug_truncated_to_30_chars(self, tmp_path):
        long_mood = "this is a very long mood description that exceeds thirty characters by far"
        output_dir = create_output_dir(tmp_path, long_mood)
        name = output_dir.name
        slug = name[16:]  # Skip YYYYMMDD_HHMMSS_
        assert len(slug) <= 30

    def test_slug_strips_special_characters(self, tmp_path):
        output_dir = create_output_dir(tmp_path, "happy! mood @#$ feeling")
        name = output_dir.name
        slug = name[16:]
        # Should only contain lowercase alphanumeric and underscores
        assert re.match(r"^[a-z0-9_]+$", slug)

    def test_creates_nested_base_directory(self, tmp_path):
        base = tmp_path / "nested" / "output"
        output_dir = create_output_dir(base, "test mood")
        assert output_dir.exists()

    def test_timestamp_portion_is_valid(self, tmp_path):
        output_dir = create_output_dir(tmp_path, "test")
        name = output_dir.name
        # Extract timestamp parts
        date_part = name[:8]
        time_part = name[9:15]
        # Validate they're numeric
        assert date_part.isdigit()
        assert time_part.isdigit()
        # Validate date is reasonable
        year = int(date_part[:4])
        month = int(date_part[4:6])
        day = int(date_part[6:8])
        assert 2020 <= year <= 2030
        assert 1 <= month <= 12
        assert 1 <= day <= 31

    def test_spaces_replaced_by_underscores(self, tmp_path):
        output_dir = create_output_dir(tmp_path, "happy birthday song")
        name = output_dir.name
        slug = name[16:]
        assert " " not in slug
        assert "happy_birthday_song" == slug
