"""Shared utilities for the Bollywood Song Pipeline.

Provides common functionality used across pipeline stages:
- Logging setup with stage timing patterns
- Audio I/O helpers (load WAV, save WAV, get duration)
- Output directory creation with timestamped naming convention
"""

import logging
import re
import struct
import time
import wave
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional, Tuple

import numpy as np

from src.exceptions import AudioInputError

# Module-level logger
logger = logging.getLogger("bollywood_pipeline")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Configure logging for the pipeline with stage timing format.

    Sets up the 'bollywood_pipeline' logger with a console handler
    that includes timestamps, level, and message for performance monitoring.

    Args:
        level: Logging level (default INFO)

    Returns:
        Configured logger instance
    """
    pipeline_logger = logging.getLogger("bollywood_pipeline")
    pipeline_logger.setLevel(level)

    # Avoid adding duplicate handlers if called multiple times
    if not pipeline_logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        pipeline_logger.addHandler(handler)

    return pipeline_logger


@contextmanager
def stage_timer(stage_name: str) -> Generator[None, None, None]:
    """
    Context manager that logs the start time, end time, and duration of a stage.

    Usage:
        with stage_timer("Lyrics Generation"):
            # ... stage code ...

    Args:
        stage_name: Name of the pipeline stage being timed
    """
    start_time = time.time()
    logger.info("Stage '%s' started", stage_name)
    try:
        yield
    finally:
        end_time = time.time()
        duration = end_time - start_time
        logger.info(
            "Stage '%s' completed in %.2f seconds", stage_name, duration
        )


def load_wav(file_path: Path) -> Tuple[np.ndarray, int]:
    """
    Load a WAV file and return audio data with sample rate.

    Reads the WAV file using the stdlib wave module and converts
    the raw PCM data to a float32 numpy array normalized to [-1.0, 1.0].

    Args:
        file_path: Path to WAV file

    Returns:
        Tuple of (audio_data as float32 numpy array normalized to [-1, 1], sample_rate)

    Raises:
        AudioInputError: If file cannot be read or parsed
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise AudioInputError("audio_io", str(file_path), "File does not exist")

    try:
        with wave.open(str(file_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()

            if n_frames == 0:
                raise AudioInputError(
                    "audio_io", str(file_path), "WAV file contains no audio frames"
                )

            if sample_rate <= 0:
                raise AudioInputError(
                    "audio_io", str(file_path), "Invalid sample rate"
                )

            raw_data = wf.readframes(n_frames)

    except wave.Error as e:
        raise AudioInputError(
            "audio_io", str(file_path), f"Cannot parse WAV file: {e}"
        )
    except OSError as e:
        raise AudioInputError(
            "audio_io", str(file_path), f"Cannot read file: {e}"
        )

    # Convert raw bytes to numpy array based on sample width
    if sample_width == 1:
        # 8-bit unsigned
        audio = np.frombuffer(raw_data, dtype=np.uint8).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        # 16-bit signed
        audio = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32)
        audio = audio / 32768.0
    elif sample_width == 3:
        # 24-bit signed - need manual unpacking
        n_samples = len(raw_data) // 3
        audio = np.zeros(n_samples, dtype=np.float32)
        for i in range(n_samples):
            # Unpack 3 bytes as little-endian signed 24-bit
            b = raw_data[i * 3 : i * 3 + 3]
            value = struct.unpack("<i", b + (b"\xff" if b[2] & 0x80 else b"\x00"))[0]
            audio[i] = value / 8388608.0
    elif sample_width == 4:
        # 32-bit signed
        audio = np.frombuffer(raw_data, dtype=np.int32).astype(np.float32)
        audio = audio / 2147483648.0
    else:
        raise AudioInputError(
            "audio_io",
            str(file_path),
            f"Unsupported sample width: {sample_width} bytes",
        )

    # Convert to mono by averaging channels if stereo
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    return audio, sample_rate


def save_wav(file_path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """
    Save audio data to a WAV file (16-bit PCM).

    Converts the float32 numpy array (expected range [-1.0, 1.0]) to
    16-bit signed PCM and writes it as a mono WAV file.

    Args:
        file_path: Output file path
        audio: Audio data as numpy array (float32, range [-1, 1])
        sample_rate: Sample rate in Hz
    """
    file_path = Path(file_path)

    # Ensure parent directory exists
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # Clip to [-1, 1] range and convert to 16-bit PCM
    audio_clipped = np.clip(audio, -1.0, 1.0)
    audio_int16 = (audio_clipped * 32767).astype(np.int16)

    with wave.open(str(file_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


def get_audio_duration(file_path: Path) -> float:
    """
    Get the duration of a WAV audio file in seconds.

    Args:
        file_path: Path to WAV audio file

    Returns:
        Duration in seconds

    Raises:
        AudioInputError: If file cannot be read or is not a valid WAV
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise AudioInputError("audio_io", str(file_path), "File does not exist")

    try:
        with wave.open(str(file_path), "rb") as wf:
            n_frames = wf.getnframes()
            sample_rate = wf.getframerate()

            if sample_rate <= 0:
                raise AudioInputError(
                    "audio_io", str(file_path), "Invalid sample rate"
                )

            return n_frames / sample_rate

    except wave.Error as e:
        raise AudioInputError(
            "audio_io", str(file_path), f"Cannot parse WAV file: {e}"
        )
    except OSError as e:
        raise AudioInputError(
            "audio_io", str(file_path), f"Cannot read file: {e}"
        )


def create_output_dir(base_dir: Path, mood: str) -> Path:
    """
    Create a timestamped output directory for a pipeline run.

    Directory name format: YYYYMMDD_HHMMSS_<slug>
    where slug is the first 30 characters of the mood lowercased
    with non-alphanumeric/non-space characters stripped, then
    spaces replaced by underscores.

    Args:
        base_dir: Base output directory
        mood: Mood string used to generate the slug

    Returns:
        Path to the created output directory
    """
    base_dir = Path(base_dir)

    # Generate timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Generate slug: strip non-alphanumeric/non-space chars, lowercase,
    # take first 30 chars, replace spaces with underscores
    cleaned = re.sub(r"[^a-zA-Z0-9 ]", "", mood)
    slug = cleaned.lower().replace(" ", "_")[:30]

    # Remove trailing underscores from truncation
    slug = slug.rstrip("_")

    dir_name = f"{timestamp}_{slug}"
    output_dir = base_dir / dir_name

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Created output directory: %s", output_dir)

    return output_dir
