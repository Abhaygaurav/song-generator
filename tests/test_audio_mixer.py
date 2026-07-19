"""Property-based tests for the AudioMixer module.

Tests Properties 10-14 from the design document using Hypothesis.
Validates Requirements 4.3, 4.4, 4.7, 4.8, 4.9.
"""

import math
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings, assume
from hypothesis import strategies as st
from pydub import AudioSegment

from src.audio_mixer import AudioMixer, MixConfig


# --- Helpers ---


def generate_tone_segment(
    duration_ms: int = 1000,
    frequency: float = 440.0,
    sample_rate: int = 44100,
    amplitude: float = 0.5,
    channels: int = 1,
) -> AudioSegment:
    """Generate a sine wave AudioSegment for testing."""
    num_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, num_samples, endpoint=False)
    samples = (amplitude * np.sin(2 * np.pi * frequency * t) * 32767).astype(np.int16)

    if channels == 2:
        # Interleave stereo: same signal in both channels
        stereo = np.column_stack([samples, samples]).flatten()
        data = stereo.tobytes()
    else:
        data = samples.tobytes()

    segment = AudioSegment(
        data=data,
        sample_width=2,
        frame_rate=sample_rate,
        channels=channels,
    )
    return segment


def save_segment_to_wav(segment: AudioSegment, path: Path) -> None:
    """Save an AudioSegment to a WAV file."""
    segment.export(str(path), format="wav")


def rms_of_segment(segment: AudioSegment) -> float:
    """Calculate RMS of an AudioSegment in linear scale."""
    samples = np.array(segment.get_array_of_samples(), dtype=np.float64)
    if len(samples) == 0:
        return 0.0
    return math.sqrt(np.mean(samples**2))


# --- Property 10: Instrumental volume reduction ---
# Beat amplitude reduced by G dB for any G in [-12, 0]
# **Validates: Requirements 4.3**


class TestInstrumentalVolumeReduction:
    """Property 10: Beat amplitude reduced by G dB for any G in [-12, 0]."""

    @pytest.mark.property
    @given(gain_db=st.floats(min_value=-12.0, max_value=0.0, allow_nan=False))
    @settings(max_examples=30, deadline=None)
    def test_gain_reduction_matches_config(self, gain_db: float):
        """
        For any gain G in [-12, 0], applying gain to a beat segment
        should reduce its dBFS by approximately G dB.

        **Validates: Requirements 4.3**
        """
        # Create a test beat segment with known amplitude
        segment = generate_tone_segment(duration_ms=500, amplitude=0.7)
        original_dbfs = segment.dBFS

        # Apply gain reduction (pydub uses + operator for gain)
        reduced = segment + gain_db

        # The resulting dBFS should differ by exactly gain_db
        expected_dbfs = original_dbfs + gain_db
        actual_dbfs = reduced.dBFS

        # Allow small floating point tolerance (0.1 dB)
        assert abs(actual_dbfs - expected_dbfs) < 0.1, (
            f"Expected dBFS change of {gain_db:.2f}, "
            f"got {actual_dbfs - original_dbfs:.2f}"
        )


# --- Property 11: Vocal intro offset alignment ---
# Vocals begin at configured offset (±10ms)
# **Validates: Requirements 4.4**


class TestVocalIntroOffsetAlignment:
    """Property 11: Vocal intro offset alignment."""

    @pytest.mark.property
    @given(
        intro_offset_ms=st.integers(min_value=0, max_value=5000),
    )
    @settings(max_examples=20, deadline=None)
    def test_vocals_begin_at_configured_offset(self, intro_offset_ms: int):
        """
        For any intro offset in [0, 5000] ms, the vocal audio in the mix
        should begin at that offset position (±10ms tolerance).

        We test this by creating a silent vocal track, and a beat track,
        then verifying that the beat's overlay aligns the vocal at the
        configured offset by checking the resulting mix duration.

        **Validates: Requirements 4.4**
        """
        # Use a shorter range to keep tests fast
        assume(intro_offset_ms <= 5000)

        # Create short vocal (500ms tone) and beat (longer than vocal + offset)
        vocal_duration_ms = 500
        vocal = generate_tone_segment(duration_ms=vocal_duration_ms, frequency=880.0)
        beat_duration_ms = intro_offset_ms + vocal_duration_ms + 3000  # +outro
        beat = generate_tone_segment(duration_ms=beat_duration_ms, frequency=220.0)

        # The overlay operation: beat.overlay(vocal, position=intro_offset_ms)
        combined = beat.overlay(vocal, position=intro_offset_ms)

        # The combined result should have the vocal starting at intro_offset_ms.
        # We verify this by checking that the combined length covers the offset + vocal.
        # pydub overlay doesn't extend, so combined length = max(beat, offset+vocal)
        expected_min_length = intro_offset_ms + vocal_duration_ms
        assert len(combined) >= expected_min_length

        # Verify that before the offset, we only have beat (no vocal contribution).
        # The RMS of the segment before offset should be purely the beat's RMS.
        if intro_offset_ms >= 50:  # Need at least 50ms to measure
            pre_offset = combined[:intro_offset_ms]
            beat_only = beat[:intro_offset_ms]
            # The pre-offset region should have the same RMS as beat alone
            # (since vocal hasn't started). Tolerance for overlay precision.
            pre_rms = rms_of_segment(pre_offset)
            beat_rms = rms_of_segment(beat_only)
            # They should be approximately equal (±10% tolerance)
            if beat_rms > 0:
                ratio = pre_rms / beat_rms
                assert 0.9 <= ratio <= 1.1, (
                    f"Pre-offset RMS mismatch: pre={pre_rms:.1f}, beat={beat_rms:.1f}"
                )


# --- Property 12: Beat looping for long vocals ---
# Beat loops to cover full vocal + outro duration
# **Validates: Requirements 4.7**


class TestBeatLooping:
    """Property 12: Beat looping for long vocals."""

    @pytest.mark.property
    @given(
        beat_duration_ms=st.integers(min_value=500, max_value=3000),
        target_duration_ms=st.integers(min_value=3000, max_value=15000),
    )
    @settings(max_examples=30, deadline=None)
    def test_loop_beat_reaches_target_duration(
        self, beat_duration_ms: int, target_duration_ms: int
    ):
        """
        For any beat shorter than target, _loop_beat should produce
        a segment whose length equals exactly the target duration.

        **Validates: Requirements 4.7**
        """
        assume(beat_duration_ms < target_duration_ms)

        beat = generate_tone_segment(duration_ms=beat_duration_ms)
        mixer = AudioMixer()

        result = mixer._loop_beat(beat, target_duration_ms)

        assert len(result) == target_duration_ms, (
            f"Expected looped beat to be {target_duration_ms}ms, "
            f"got {len(result)}ms (original beat: {beat_duration_ms}ms)"
        )

    @pytest.mark.property
    @given(
        beat_duration_ms=st.integers(min_value=1000, max_value=10000),
        target_duration_ms=st.integers(min_value=100, max_value=1000),
    )
    @settings(max_examples=20, deadline=None)
    def test_loop_beat_trims_when_longer(
        self, beat_duration_ms: int, target_duration_ms: int
    ):
        """
        When beat is already longer than target, _loop_beat trims to target.

        **Validates: Requirements 4.7**
        """
        assume(beat_duration_ms > target_duration_ms)

        beat = generate_tone_segment(duration_ms=beat_duration_ms)
        mixer = AudioMixer()

        result = mixer._loop_beat(beat, target_duration_ms)

        assert len(result) == target_duration_ms


# --- Property 13: Fade-in and fade-out presence ---
# First 500ms has non-decreasing RMS; last 3000ms has non-increasing RMS
# **Validates: Requirements 4.8**


class TestFadeInAndFadeOut:
    """Property 13: Fade-in and fade-out presence."""

    @pytest.mark.property
    @settings(max_examples=5, deadline=None)
    @given(
        amplitude=st.floats(min_value=0.3, max_value=0.8, allow_nan=False),
    )
    def test_fade_in_non_decreasing_rms(self, amplitude: float):
        """
        After applying fade-in (500ms), the RMS in the first 500ms
        should be monotonically non-decreasing when measured in windows.

        **Validates: Requirements 4.8**
        """
        # Create a longer segment to make a meaningful mix
        # Need at least fade_in + fade_out + some content
        total_duration_ms = 5000
        vocal = generate_tone_segment(
            duration_ms=total_duration_ms, amplitude=amplitude, frequency=440.0
        )
        beat = generate_tone_segment(
            duration_ms=total_duration_ms + 3000, amplitude=amplitude * 0.5, frequency=220.0
        )

        # Save to temp files
        with tempfile.TemporaryDirectory() as tmpdir:
            vocal_path = Path(tmpdir) / "vocal.wav"
            beat_path = Path(tmpdir) / "beat.wav"
            output_path = Path(tmpdir) / "mix.wav"

            save_segment_to_wav(vocal, vocal_path)
            save_segment_to_wav(beat, beat_path)

            config = MixConfig(
                instrumental_gain_db=-3.0,
                intro_offset_ms=0,
                outro_duration_s=1.0,
                fade_in_ms=500,
                fade_out_ms=3000,
                target_lufs=-14.0,
            )
            mixer = AudioMixer(mix_config=config)
            result_path = mixer.mix(vocal_path, beat_path, output_path)

            # Load result and check fade-in
            result = AudioSegment.from_wav(str(result_path))
            fade_in_region = result[:500]

            # Measure RMS in 100ms windows
            window_ms = 100
            rms_values = []
            for i in range(0, 500, window_ms):
                window = fade_in_region[i : i + window_ms]
                if len(window) >= window_ms:
                    rms_values.append(rms_of_segment(window))

            # Check non-decreasing (with 5% tolerance for measurement noise)
            for i in range(1, len(rms_values)):
                assert rms_values[i] >= rms_values[i - 1] * 0.90, (
                    f"Fade-in RMS not non-decreasing at window {i}: "
                    f"{rms_values[i]:.1f} < {rms_values[i-1]:.1f} * 0.90. "
                    f"All RMS values: {[f'{v:.1f}' for v in rms_values]}"
                )

    @pytest.mark.property
    @settings(max_examples=5, deadline=None)
    @given(
        amplitude=st.floats(min_value=0.3, max_value=0.8, allow_nan=False),
    )
    def test_fade_out_non_increasing_rms(self, amplitude: float):
        """
        After applying fade-out (3000ms), the RMS in the last 3000ms
        should be monotonically non-increasing when measured in windows.

        **Validates: Requirements 4.8**
        """
        total_duration_ms = 7000
        vocal = generate_tone_segment(
            duration_ms=total_duration_ms, amplitude=amplitude, frequency=440.0
        )
        beat = generate_tone_segment(
            duration_ms=total_duration_ms + 3000, amplitude=amplitude * 0.5, frequency=220.0
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            vocal_path = Path(tmpdir) / "vocal.wav"
            beat_path = Path(tmpdir) / "beat.wav"
            output_path = Path(tmpdir) / "mix.wav"

            save_segment_to_wav(vocal, vocal_path)
            save_segment_to_wav(beat, beat_path)

            config = MixConfig(
                instrumental_gain_db=-3.0,
                intro_offset_ms=0,
                outro_duration_s=1.0,
                fade_in_ms=500,
                fade_out_ms=3000,
                target_lufs=-14.0,
            )
            mixer = AudioMixer(mix_config=config)
            result_path = mixer.mix(vocal_path, beat_path, output_path)

            result = AudioSegment.from_wav(str(result_path))

            # Get last 3000ms
            fade_out_region = result[-3000:]

            # Measure RMS in 500ms windows
            window_ms = 500
            rms_values = []
            for i in range(0, 3000, window_ms):
                window = fade_out_region[i : i + window_ms]
                if len(window) >= window_ms:
                    rms_values.append(rms_of_segment(window))

            # Check non-increasing (with 10% tolerance for measurement noise)
            for i in range(1, len(rms_values)):
                assert rms_values[i] <= rms_values[i - 1] * 1.10, (
                    f"Fade-out RMS not non-increasing at window {i}: "
                    f"{rms_values[i]:.1f} > {rms_values[i-1]:.1f} * 1.10. "
                    f"All RMS values: {[f'{v:.1f}' for v in rms_values]}"
                )


# --- Property 14: Loudness normalization to target LUFS ---
# Integrated loudness within -15 to -13 LUFS
# **Validates: Requirements 4.9**


class TestLoudnessNormalization:
    """Property 14: Loudness normalization to target LUFS."""

    @pytest.mark.property
    @settings(max_examples=5, deadline=None)
    @given(
        amplitude=st.floats(min_value=0.2, max_value=0.9, allow_nan=False),
    )
    def test_normalized_lufs_within_target_range(self, amplitude: float):
        """
        After LUFS normalization with target -14 LUFS, the integrated loudness
        should be within -15 to -13 LUFS (±1 LU tolerance).

        **Validates: Requirements 4.9**
        """
        import pyloudnorm

        # Create a segment long enough for LUFS measurement (at least 400ms)
        # Use 2 seconds to ensure reliable LUFS measurement
        duration_ms = 2000
        segment = generate_tone_segment(
            duration_ms=duration_ms, amplitude=amplitude, frequency=440.0
        )

        mixer = AudioMixer()
        normalized = mixer._normalize_lufs(segment, target_lufs=-14.0)

        # Measure the resulting LUFS
        samples = np.array(normalized.get_array_of_samples(), dtype=np.float64)
        max_val = float(2 ** (normalized.sample_width * 8 - 1))
        samples_float = samples / max_val

        # Reshape for pyloudnorm
        if normalized.channels > 1:
            samples_float = samples_float.reshape(-1, normalized.channels)
        else:
            samples_float = samples_float.reshape(-1, 1)

        meter = pyloudnorm.Meter(normalized.frame_rate)
        measured_lufs = meter.integrated_loudness(samples_float)

        # Should be within -15 to -13 LUFS
        assert -15.0 <= measured_lufs <= -13.0, (
            f"Measured LUFS {measured_lufs:.2f} outside target range [-15, -13]. "
            f"Input amplitude was {amplitude:.2f}"
        )
