"""Unit tests and property-based tests for src/validators.py.

Tests mood validation, audio file validation, and singer name lookup.
Property-based tests validate universal correctness properties using Hypothesis.
"""
import struct
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings, assume, HealthCheck
from hypothesis import strategies as st

from src.exceptions import AudioInputError, ValidationError
from src.validators import lookup_singer, validate_audio_file, validate_mood
from src.voice_synthesizer import SingerProfile


# --- validate_mood tests ---


class TestValidateMood:
    """Tests for validate_mood function."""

    def test_valid_mood_short(self):
        """A simple short mood string passes validation."""
        validate_mood("happy")

    def test_valid_mood_max_length(self):
        """A mood string at exactly 200 characters passes."""
        validate_mood("a" * 200)

    def test_invalid_mood_none(self):
        """None raises ValidationError with 'wrong type' in message."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood(None)
        assert "wrong type" in str(exc_info.value)
        assert exc_info.value.field == "mood"

    def test_invalid_mood_integer(self):
        """An integer raises ValidationError with 'wrong type' in message."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood(42)
        assert "wrong type" in str(exc_info.value)

    def test_invalid_mood_list(self):
        """A list raises ValidationError with 'wrong type' in message."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood(["romantic"])
        assert "wrong type" in str(exc_info.value)

    def test_invalid_mood_empty(self):
        """An empty string raises ValidationError with 'empty' in message."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood("")
        assert "empty" in str(exc_info.value)
        assert exc_info.value.field == "mood"

    def test_invalid_mood_too_long(self):
        """A string over 200 chars raises ValidationError with 'too long' in message."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood("a" * 201)
        assert "too long" in str(exc_info.value)
        assert exc_info.value.field == "mood"

    def test_valid_mood_with_spaces(self):
        """A mood with spaces passes."""
        validate_mood("romantic monsoon evening")

    def test_valid_mood_unicode(self):
        """A mood with unicode characters passes."""
        validate_mood("रोमांटिक")


# --- validate_audio_file tests ---


class TestValidateAudioFile:
    """Tests for validate_audio_file function."""

    def _create_wav(self, path: Path, sample_rate: int = 44100, duration_s: float = 1.0):
        """Helper to create a valid WAV file."""
        n_frames = int(sample_rate * duration_s)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            # Write silence frames
            wf.writeframes(b"\x00\x00" * n_frames)

    def test_valid_wav_file(self, tmp_path):
        """A valid WAV file passes validation."""
        wav_path = tmp_path / "test.wav"
        self._create_wav(wav_path)
        validate_audio_file(wav_path, "test_stage")

    def test_file_does_not_exist(self, tmp_path):
        """Non-existent file raises AudioInputError."""
        wav_path = tmp_path / "nonexistent.wav"
        with pytest.raises(AudioInputError) as exc_info:
            validate_audio_file(wav_path, "test_stage")
        assert "does not exist" in str(exc_info.value)

    def test_not_a_wav_file(self, tmp_path):
        """A non-WAV file raises AudioInputError."""
        bad_file = tmp_path / "not_audio.wav"
        bad_file.write_text("this is not a wav file")
        with pytest.raises(AudioInputError) as exc_info:
            validate_audio_file(bad_file, "test_stage")
        assert "not a valid WAV" in str(exc_info.value)

    def test_zero_duration_wav(self, tmp_path):
        """A WAV with zero frames raises AudioInputError."""
        wav_path = tmp_path / "empty.wav"
        self._create_wav(wav_path, duration_s=0.0)
        with pytest.raises(AudioInputError) as exc_info:
            validate_audio_file(wav_path, "test_stage")
        assert "duration" in str(exc_info.value)

    def test_valid_wav_various_sample_rates(self, tmp_path):
        """WAV files with different sample rates pass."""
        for sr in [8000, 16000, 22050, 44100, 48000]:
            wav_path = tmp_path / f"test_{sr}.wav"
            self._create_wav(wav_path, sample_rate=sr, duration_s=0.5)
            validate_audio_file(wav_path, "test_stage")

    def test_stage_name_in_error(self, tmp_path):
        """The stage name is included in the AudioInputError."""
        wav_path = tmp_path / "missing.wav"
        with pytest.raises(AudioInputError) as exc_info:
            validate_audio_file(wav_path, "vocals")
        assert exc_info.value.stage_name == "vocals"


# --- lookup_singer tests ---


class TestLookupSinger:
    """Tests for lookup_singer function."""

    @pytest.fixture
    def sample_profiles(self):
        """Create sample singer profiles for testing."""
        return {
            "Arijit Singh": SingerProfile(
                name="Arijit Singh",
                reference_audio_path=Path("ref/arijit.wav"),
                model_version="v4",
            ),
            "Shreya Ghoshal": SingerProfile(
                name="Shreya Ghoshal",
                reference_audio_path=Path("ref/shreya.wav"),
                model_version="v4",
            ),
        }

    def test_exact_match(self, sample_profiles):
        """Exact case match returns the correct profile."""
        result = lookup_singer("Arijit Singh", sample_profiles)
        assert result.name == "Arijit Singh"

    def test_case_insensitive_lowercase(self, sample_profiles):
        """Lowercase input matches correctly."""
        result = lookup_singer("arijit singh", sample_profiles)
        assert result.name == "Arijit Singh"

    def test_case_insensitive_uppercase(self, sample_profiles):
        """Uppercase input matches correctly."""
        result = lookup_singer("SHREYA GHOSHAL", sample_profiles)
        assert result.name == "Shreya Ghoshal"

    def test_case_insensitive_mixed(self, sample_profiles):
        """Mixed case input matches correctly."""
        result = lookup_singer("aRiJiT sInGh", sample_profiles)
        assert result.name == "Arijit Singh"

    def test_no_match_raises_error(self, sample_profiles):
        """Unknown singer raises ValidationError listing available singers."""
        with pytest.raises(ValidationError) as exc_info:
            lookup_singer("Unknown Singer", sample_profiles)
        assert "singer not found" in str(exc_info.value)
        assert "Arijit Singh" in str(exc_info.value)
        assert "Shreya Ghoshal" in str(exc_info.value)

    def test_no_match_field_is_singer_name(self, sample_profiles):
        """ValidationError has field='singer_name'."""
        with pytest.raises(ValidationError) as exc_info:
            lookup_singer("Nobody", sample_profiles)
        assert exc_info.value.field == "singer_name"

    def test_empty_profiles_raises_error(self):
        """Empty profiles dict raises ValidationError."""
        with pytest.raises(ValidationError):
            lookup_singer("anyone", {})

    def test_partial_match_does_not_work(self, sample_profiles):
        """Partial name does not match (must be exact case-insensitive)."""
        with pytest.raises(ValidationError):
            lookup_singer("Arijit", sample_profiles)


# --- Property-based tests ---


# Strategy for valid singer names (non-empty text)
singer_name_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("L", "Nd", "Zs"),
        min_codepoint=32,
    ),
    min_size=1,
    max_size=50,
).filter(lambda s: s.strip() != "")


class TestProperty18CaseInsensitiveSingerNameMatching:
    """Property 18: Case-insensitive singer name matching.

    Match iff S.lower() == P.lower()

    **Validates: Requirements 6.8**
    """

    @pytest.mark.property
    @given(
        profile_name=singer_name_strategy,
        search_name=singer_name_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_match_iff_lowered_equal(self, profile_name, search_name):
        """For any S and P, lookup matches iff S.lower() == P.lower()."""
        profiles = {
            profile_name: SingerProfile(
                name=profile_name,
                reference_audio_path=Path("ref/test.wav"),
                model_version="v4",
            )
        }
        should_match = search_name.lower() == profile_name.lower()

        if should_match:
            result = lookup_singer(search_name, profiles)
            assert result.name == profile_name
        else:
            with pytest.raises(ValidationError) as exc_info:
                lookup_singer(search_name, profiles)
            assert exc_info.value.field == "singer_name"

    @pytest.mark.property
    @given(
        profile_name=singer_name_strategy,
        search_name=singer_name_strategy,
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_no_match_when_lowered_names_differ(self, profile_name, search_name):
        """For any S and P where S.lower() != P.lower(), lookup_singer raises ValidationError."""
        assume(search_name.lower() != profile_name.lower())
        profiles = {
            profile_name: SingerProfile(
                name=profile_name,
                reference_audio_path=Path("ref/test.wav"),
                model_version="v4",
            )
        }
        with pytest.raises(ValidationError) as exc_info:
            lookup_singer(search_name, profiles)
        assert exc_info.value.field == "singer_name"


class TestProperty19MoodInputValidation:
    """Property 19: Mood input validation.

    Accept iff non-empty string ≤200 chars; error message identifies specific rule.

    **Validates: Requirements 8.1, 8.2**
    """

    @pytest.mark.property
    @given(mood=st.text(min_size=1, max_size=200))
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_valid_mood_accepted(self, mood):
        """Any non-empty string of ≤200 chars is accepted by validate_mood."""
        # Should not raise
        validate_mood(mood)

    @pytest.mark.property
    @given(mood=st.text(min_size=201, max_size=500))
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_too_long_mood_rejected_with_rule(self, mood):
        """Any string >200 chars is rejected with 'too long' in the error rule."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood(mood)
        assert exc_info.value.field == "mood"
        assert "too long" in exc_info.value.rule

    @pytest.mark.property
    @given(
        value=st.one_of(
            st.integers(),
            st.floats(allow_nan=False),
            st.lists(st.text()),
            st.dictionaries(st.text(), st.text()),
            st.none(),
            st.booleans(),
        )
    )
    @settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_non_string_rejected_with_wrong_type(self, value):
        """Any non-string value is rejected with 'wrong type' in the error rule."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood(value)
        assert exc_info.value.field == "mood"
        assert "wrong type" in exc_info.value.rule

    @pytest.mark.property
    @settings(max_examples=1, suppress_health_check=[HealthCheck.function_scoped_fixture])
    @given(st.just(""))
    def test_empty_string_rejected_with_empty_rule(self, mood):
        """An empty string is rejected with 'empty' in the error rule."""
        with pytest.raises(ValidationError) as exc_info:
            validate_mood(mood)
        assert exc_info.value.field == "mood"
        assert "empty" in exc_info.value.rule


class TestProperty20IntermediateAudioValidation:
    """Property 20: Intermediate audio validation.

    Accept iff parseable WAV with sample_rate > 0 and duration > 0.

    **Validates: Requirements 8.5**
    """

    @pytest.mark.property
    @given(
        sample_rate=st.integers(min_value=1, max_value=192000),
        duration_frames=st.integers(min_value=1, max_value=48000),
    )
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_valid_wav_accepted(self, tmp_path, sample_rate, duration_frames):
        """Any parseable WAV with sample_rate > 0 and duration > 0 is accepted."""
        wav_path = tmp_path / "test.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * duration_frames)

        # Should not raise
        validate_audio_file(wav_path, "test_stage")

    @pytest.mark.property
    @given(data=st.binary(min_size=0, max_size=100))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_non_wav_bytes_rejected(self, tmp_path, data):
        """Any non-parseable WAV byte sequence is rejected."""
        # Filter out data that happens to be a valid WAV header
        # (extremely unlikely but let's be safe)
        file_path = tmp_path / "test.wav"
        file_path.write_bytes(data)

        # Try to parse - if it's actually valid WAV we skip
        try:
            with wave.open(str(file_path), "rb") as wf:
                sr = wf.getframerate()
                n = wf.getnframes()
                if sr > 0 and n > 0 and (n / sr) > 0:
                    assume(False)  # Skip valid WAV cases
        except Exception:
            pass  # Expected - not a valid WAV

        with pytest.raises(AudioInputError):
            validate_audio_file(file_path, "test_stage")

    @pytest.mark.property
    @given(sample_rate=st.integers(min_value=1, max_value=192000))
    @settings(max_examples=50, suppress_health_check=[HealthCheck.function_scoped_fixture])
    def test_zero_duration_wav_rejected(self, tmp_path, sample_rate):
        """A WAV with zero frames (duration=0) is rejected."""
        wav_path = tmp_path / "empty.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"")  # Zero frames

        with pytest.raises(AudioInputError):
            validate_audio_file(wav_path, "test_stage")
