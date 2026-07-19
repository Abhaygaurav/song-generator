"""Unit tests and property-based tests for the BeatGenerator module.

Tests the core logic (prompt building, duration calculation, normalization)
without requiring the MusicGen-MLX model to be installed.
"""

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st


class TestBuildMusicPrompt:
    """Tests for BeatGenerator._build_music_prompt."""

    def _make_generator(self):
        """Create a BeatGenerator instance with mocked model loading."""
        with patch("src.beat_generator.BeatGenerator.__init__", return_value=None):
            from src.beat_generator import BeatGenerator

            gen = BeatGenerator.__new__(BeatGenerator)
            gen._model_name = "facebook/musicgen-small"
            gen._model = MagicMock()
            gen._sample_rate = 32000
            return gen

    def test_prompt_contains_bollywood_instrumental(self):
        gen = self._make_generator()
        prompt = gen._build_music_prompt("romantic")
        assert "Bollywood instrumental" in prompt

    def test_prompt_contains_at_least_two_bollywood_instruments(self):
        from src.beat_generator import BOLLYWOOD_INSTRUMENTS

        gen = self._make_generator()
        # Run multiple times due to randomness
        for _ in range(10):
            prompt = gen._build_music_prompt("happy")
            found = [i for i in BOLLYWOOD_INSTRUMENTS if i in prompt.lower()]
            assert len(found) >= 2, f"Prompt '{prompt}' has fewer than 2 Bollywood instruments"

    def test_prompt_includes_mood_descriptor(self):
        gen = self._make_generator()
        prompt = gen._build_music_prompt("romantic")
        # Should contain a mood-related word
        assert "mood" in prompt.lower()

    def test_prompt_includes_tempo_when_provided(self):
        gen = self._make_generator()
        prompt = gen._build_music_prompt("romantic", tempo_bpm=120)
        assert "120 BPM" in prompt

    def test_prompt_includes_key_signature_when_provided(self):
        gen = self._make_generator()
        prompt = gen._build_music_prompt("romantic", key_signature="C minor")
        assert "C minor" in prompt

    def test_prompt_with_custom_instruments_includes_bollywood(self):
        from src.beat_generator import BOLLYWOOD_INSTRUMENTS

        gen = self._make_generator()
        # Provide custom instruments with no Bollywood ones
        prompt = gen._build_music_prompt("romantic", instruments=["piano", "guitar"])
        found = [i for i in BOLLYWOOD_INSTRUMENTS if i in prompt.lower()]
        assert len(found) >= 2

    def test_prompt_with_bollywood_custom_instruments(self):
        gen = self._make_generator()
        prompt = gen._build_music_prompt(
            "romantic", instruments=["tabla", "sitar", "violin"]
        )
        assert "tabla" in prompt.lower()
        assert "sitar" in prompt.lower()

    def test_prompt_includes_cinematic_keyword(self):
        gen = self._make_generator()
        prompt = gen._build_music_prompt("energetic")
        assert "cinematic" in prompt.lower()


class TestCalculateDuration:
    """Tests for BeatGenerator._calculate_duration."""

    def _make_generator(self):
        """Create a BeatGenerator instance with mocked model loading."""
        with patch("src.beat_generator.BeatGenerator.__init__", return_value=None):
            from src.beat_generator import BeatGenerator

            gen = BeatGenerator.__new__(BeatGenerator)
            gen._model_name = "facebook/musicgen-small"
            gen._model = MagicMock()
            gen._sample_rate = 32000
            return gen

    def test_vocal_duration_adds_five_seconds(self):
        gen = self._make_generator()
        result = gen._calculate_duration(vocal_duration=25.0)
        assert result == 30.0

    def test_vocal_duration_clamped_minimum(self):
        gen = self._make_generator()
        # 2 + 5 = 7, should clamp to 10
        result = gen._calculate_duration(vocal_duration=2.0)
        assert result == 10.0

    def test_vocal_duration_clamped_maximum(self):
        gen = self._make_generator()
        # 200 + 5 = 205, should clamp to 120
        result = gen._calculate_duration(vocal_duration=200.0)
        assert result == 120.0

    def test_no_vocal_uses_config_duration(self):
        gen = self._make_generator()
        result = gen._calculate_duration(vocal_duration=None, config_duration=45.0)
        assert result == 45.0

    def test_config_duration_clamped_minimum(self):
        gen = self._make_generator()
        result = gen._calculate_duration(vocal_duration=None, config_duration=5.0)
        assert result == 10.0

    def test_config_duration_clamped_maximum(self):
        gen = self._make_generator()
        result = gen._calculate_duration(vocal_duration=None, config_duration=200.0)
        assert result == 120.0

    def test_default_config_duration(self):
        gen = self._make_generator()
        # Default config_duration is 30.0
        result = gen._calculate_duration(vocal_duration=None)
        assert result == 30.0

    def test_vocal_duration_boundary_10(self):
        gen = self._make_generator()
        # 5 + 5 = 10, exactly at boundary
        result = gen._calculate_duration(vocal_duration=5.0)
        assert result == 10.0

    def test_vocal_duration_boundary_120(self):
        gen = self._make_generator()
        # 115 + 5 = 120, exactly at boundary
        result = gen._calculate_duration(vocal_duration=115.0)
        assert result == 120.0


class TestNormalizeAudio:
    """Tests for BeatGenerator._normalize_audio."""

    def _make_generator(self):
        """Create a BeatGenerator instance with mocked model loading."""
        with patch("src.beat_generator.BeatGenerator.__init__", return_value=None):
            from src.beat_generator import BeatGenerator

            gen = BeatGenerator.__new__(BeatGenerator)
            gen._model_name = "facebook/musicgen-small"
            gen._model = MagicMock()
            gen._sample_rate = 32000
            return gen

    def test_loud_audio_normalized_below_minus_1_dbfs(self):
        gen = self._make_generator()
        # Audio with peak at 1.0 (0 dBFS) should be brought down to -1 dBFS
        audio = np.array([1.0, -0.5, 0.3, -1.0, 0.8], dtype=np.float32)
        normalized = gen._normalize_audio(audio)
        peak = np.max(np.abs(normalized))
        peak_dbfs = 20.0 * math.log10(peak)
        assert peak_dbfs <= -1.0

    def test_quiet_audio_unchanged(self):
        gen = self._make_generator()
        # Audio already below -1 dBFS should remain unchanged
        target_linear = 10.0 ** (-2.0 / 20.0)  # -2 dBFS
        audio = np.array([target_linear, -target_linear / 2, 0.1], dtype=np.float32)
        normalized = gen._normalize_audio(audio)
        np.testing.assert_array_almost_equal(audio, normalized)

    def test_silent_audio_unchanged(self):
        gen = self._make_generator()
        audio = np.zeros(100, dtype=np.float32)
        normalized = gen._normalize_audio(audio)
        np.testing.assert_array_equal(audio, normalized)

    def test_normalized_peak_at_target(self):
        gen = self._make_generator()
        # Create audio with peak at 0.9 (about -0.9 dBFS, above -1 dBFS)
        audio = np.array([0.9, -0.4, 0.2], dtype=np.float32)
        normalized = gen._normalize_audio(audio)
        peak = np.max(np.abs(normalized))
        peak_dbfs = 20.0 * math.log10(peak)
        # Should be at or below -1 dBFS
        assert peak_dbfs <= -1.0
        # Should be close to -1 dBFS (not much quieter)
        assert peak_dbfs >= -1.01

    def test_custom_target_peak(self):
        gen = self._make_generator()
        audio = np.array([1.0, -0.5, 0.3], dtype=np.float32)
        normalized = gen._normalize_audio(audio, target_peak_dbfs=-3.0)
        peak = np.max(np.abs(normalized))
        peak_dbfs = 20.0 * math.log10(peak)
        assert peak_dbfs <= -3.0
        assert peak_dbfs >= -3.01


class TestBeatGeneratorInit:
    """Tests for BeatGenerator initialization error handling."""

    def test_import_error_raises_beat_generation_error(self):
        from src.exceptions import BeatGenerationError
        from src.beat_generator import BeatGenerator

        # Patch the import inside __init__ to simulate audiocraft_mlx not installed
        with patch(
            "src.beat_generator.BeatGenerator.__init__",
            wraps=None,
        ) as mock_init:
            # Directly test that our init logic handles ImportError properly
            # by using a fresh instance that simulates the import failure
            pass

        # More direct approach: call __init__ with mocked import
        import sys
        import importlib

        # Remove audiocraft_mlx from modules if present
        modules_to_remove = [k for k in sys.modules if k.startswith("audiocraft_mlx")]
        saved_modules = {k: sys.modules.pop(k) for k in modules_to_remove}

        try:
            # Patch the import mechanism for audiocraft_mlx
            original_import = __builtins__.__import__ if hasattr(__builtins__, '__import__') else __import__

            def mock_import(name, *args, **kwargs):
                if "audiocraft_mlx" in name:
                    raise ImportError("No module named 'audiocraft_mlx'")
                return original_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=mock_import):
                with pytest.raises(BeatGenerationError) as exc_info:
                    BeatGenerator("facebook/musicgen-small")

            assert "audiocraft_mlx" in str(exc_info.value).lower() or "not installed" in str(exc_info.value).lower()
        finally:
            # Restore modules
            sys.modules.update(saved_modules)

    def test_model_load_failure_raises_beat_generation_error(self):
        from src.exceptions import BeatGenerationError
        from src.beat_generator import BeatGenerator

        # Create a mock module for audiocraft_mlx
        mock_musicgen_module = MagicMock()
        mock_musicgen_module.MusicGen.get_pretrained.side_effect = RuntimeError(
            "Model not found"
        )

        with patch.dict(
            "sys.modules",
            {
                "audiocraft_mlx": MagicMock(),
                "audiocraft_mlx.models": MagicMock(),
                "audiocraft_mlx.models.musicgen": mock_musicgen_module,
            },
        ):
            with pytest.raises(BeatGenerationError) as exc_info:
                BeatGenerator("facebook/musicgen-small")

            assert "Failed to load" in str(exc_info.value) or "Model not found" in str(
                exc_info.value
            )


# ============================================================================
# Property-Based Tests (Hypothesis)
# ============================================================================


def _make_beat_generator():
    """Create a BeatGenerator instance with mocked model loading."""
    with patch("src.beat_generator.BeatGenerator.__init__", return_value=None):
        from src.beat_generator import BeatGenerator

        gen = BeatGenerator.__new__(BeatGenerator)
        gen._model_name = "facebook/musicgen-small"
        gen._model = MagicMock()
        gen._sample_rate = 32000
        return gen


@pytest.mark.property
class TestBeatPromptBollywoodInstrumentsProperty:
    """Property 7: Beat prompt contains Bollywood instruments.

    For any mood input string, the constructed MusicGen prompt SHALL contain
    at least two instrument names from the set {tabla, sitar, dholak, harmonium,
    flute, strings, tanpura, sarangi, shehnai}.

    **Validates: Requirements 3.2**
    """

    @given(
        mood=st.text(
            alphabet=st.characters(whitelist_categories=("L", "N", "Z")),
            min_size=1,
            max_size=200,
        ),
        tempo_bpm=st.one_of(st.none(), st.integers(min_value=40, max_value=240)),
        key_signature=st.one_of(
            st.none(),
            st.sampled_from(["C major", "C minor", "D major", "A minor", "G major"]),
        ),
        instruments=st.one_of(
            st.none(),
            st.lists(
                st.sampled_from(
                    ["piano", "guitar", "violin", "drums", "bass", "tabla", "sitar"]
                ),
                min_size=0,
                max_size=5,
            ),
        ),
    )
    @settings(max_examples=100)
    def test_prompt_always_contains_at_least_two_bollywood_instruments(
        self, mood, tempo_bpm, key_signature, instruments
    ):
        """Any mood input produces a prompt with ≥2 Bollywood instruments."""
        from src.beat_generator import BOLLYWOOD_INSTRUMENTS

        gen = _make_beat_generator()
        prompt = gen._build_music_prompt(
            mood, tempo_bpm=tempo_bpm, key_signature=key_signature, instruments=instruments
        )
        prompt_lower = prompt.lower()

        found_instruments = [i for i in BOLLYWOOD_INSTRUMENTS if i in prompt_lower]
        assert len(found_instruments) >= 2, (
            f"Prompt '{prompt}' contains only {len(found_instruments)} Bollywood "
            f"instruments ({found_instruments}), expected ≥2"
        )


@pytest.mark.property
class TestBeatDurationCalculationProperty:
    """Property 8: Beat duration calculation.

    Duration equals clamp(V+5, 10, 120) when V provided,
    else clamp(D, 10, 120).

    **Validates: Requirements 3.3, 3.9**
    """

    @given(vocal_duration=st.floats(min_value=-100.0, max_value=500.0, allow_nan=False, allow_infinity=False))
    @settings(max_examples=200)
    def test_duration_with_vocal_equals_clamped_v_plus_5(self, vocal_duration):
        """When vocal_duration is provided, result == clamp(V+5, 10, 120)."""
        gen = _make_beat_generator()
        result = gen._calculate_duration(vocal_duration=vocal_duration)

        expected = max(10.0, min(120.0, vocal_duration + 5.0))
        assert result == pytest.approx(expected, abs=1e-9), (
            f"For V={vocal_duration}: got {result}, expected clamp({vocal_duration}+5, 10, 120) = {expected}"
        )

    @given(config_duration=st.floats(min_value=-100.0, max_value=500.0, allow_nan=False, allow_infinity=False))
    @settings(max_examples=200)
    def test_duration_without_vocal_equals_clamped_config(self, config_duration):
        """When vocal_duration is None, result == clamp(D, 10, 120)."""
        gen = _make_beat_generator()
        result = gen._calculate_duration(vocal_duration=None, config_duration=config_duration)

        expected = max(10.0, min(120.0, config_duration))
        assert result == pytest.approx(expected, abs=1e-9), (
            f"For D={config_duration}: got {result}, expected clamp({config_duration}, 10, 120) = {expected}"
        )

    @given(
        vocal_duration=st.one_of(
            st.none(),
            st.floats(min_value=-50.0, max_value=300.0, allow_nan=False, allow_infinity=False),
        ),
        config_duration=st.floats(min_value=0.1, max_value=300.0, allow_nan=False, allow_infinity=False),
    )
    @settings(max_examples=100)
    def test_duration_always_within_bounds(self, vocal_duration, config_duration):
        """Result is always in [10, 120] regardless of inputs."""
        gen = _make_beat_generator()
        result = gen._calculate_duration(
            vocal_duration=vocal_duration, config_duration=config_duration
        )
        assert 10.0 <= result <= 120.0, (
            f"Duration {result} is outside [10, 120] for V={vocal_duration}, D={config_duration}"
        )


@pytest.mark.property
class TestAudioPeakNormalizationProperty:
    """Property 9: Audio peak normalization.

    After normalization, peak ≤ -1 dBFS.
    i.e., 20 * log10(max(abs(audio))) <= -1

    **Validates: Requirements 3.5**
    """

    @given(
        audio_data=st.lists(
            st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            min_size=10,
            max_size=1000,
        )
    )
    @settings(max_examples=200)
    def test_normalized_peak_at_or_below_minus_1_dbfs(self, audio_data):
        """For any non-silent audio, after normalization peak ≤ -1 dBFS."""
        audio = np.array(audio_data, dtype=np.float32)

        # Skip all-zero (silent) arrays since normalization returns them as-is
        peak_before = np.max(np.abs(audio))
        assume(peak_before > 0.0)

        gen = _make_beat_generator()
        normalized = gen._normalize_audio(audio)

        peak_after = np.max(np.abs(normalized))
        # Guard against numerical zero after normalization
        if peak_after == 0.0:
            return  # Silent output is acceptable

        peak_dbfs = 20.0 * math.log10(peak_after)
        assert peak_dbfs <= -1.0 + 1e-6, (
            f"Normalized peak is {peak_dbfs:.4f} dBFS, expected ≤ -1 dBFS. "
            f"Input peak was {peak_before:.4f}"
        )

    @given(
        audio_data=st.lists(
            st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
            min_size=10,
            max_size=500,
        )
    )
    @settings(max_examples=100)
    def test_quiet_audio_not_amplified(self, audio_data):
        """Audio already below -1 dBFS should not be amplified."""
        audio = np.array(audio_data, dtype=np.float32)

        peak_before = np.max(np.abs(audio))
        assume(peak_before > 0.0)

        # Only test when audio is already below target
        peak_dbfs_before = 20.0 * math.log10(peak_before)
        assume(peak_dbfs_before <= -1.0)

        gen = _make_beat_generator()
        normalized = gen._normalize_audio(audio)

        # Should remain unchanged
        np.testing.assert_array_almost_equal(
            audio, normalized, decimal=6,
            err_msg="Quiet audio was modified when it should have been left unchanged"
        )

    @given(
        target_peak_dbfs=st.floats(min_value=-20.0, max_value=-0.1, allow_nan=False, allow_infinity=False),
        audio_data=st.lists(
            st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            min_size=10,
            max_size=500,
        ),
    )
    @settings(max_examples=100)
    def test_custom_target_peak_respected(self, target_peak_dbfs, audio_data):
        """Normalization with custom target maintains peak ≤ target_peak_dbfs."""
        audio = np.array(audio_data, dtype=np.float32)

        peak_before = np.max(np.abs(audio))
        assume(peak_before > 0.0)

        gen = _make_beat_generator()
        normalized = gen._normalize_audio(audio, target_peak_dbfs=target_peak_dbfs)

        peak_after = np.max(np.abs(normalized))
        if peak_after == 0.0:
            return  # Silent is fine

        peak_dbfs_after = 20.0 * math.log10(peak_after)
        assert peak_dbfs_after <= target_peak_dbfs + 1e-6, (
            f"Peak after normalization is {peak_dbfs_after:.4f} dBFS, "
            f"expected ≤ {target_peak_dbfs:.4f} dBFS"
        )
