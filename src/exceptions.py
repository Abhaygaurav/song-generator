"""Custom exception hierarchy for the Bollywood Song Pipeline.

Provides structured error classes for validation failures, configuration errors,
stage-specific failures, and health check issues. Each exception includes relevant
context fields to aid debugging and error reporting.
"""

from typing import List, Tuple


class PipelineError(Exception):
    """Base exception for all pipeline errors."""

    pass


class ValidationError(PipelineError):
    """Input validation failures."""

    def __init__(self, field: str, rule: str, value: any):
        self.field = field
        self.rule = rule
        self.value = value
        super().__init__(
            f"Validation failed for '{field}': {rule} (got: {repr(value)[:50]})"
        )


class ConfigError(PipelineError):
    """Configuration loading/parsing failures."""

    pass


class ConfigParseError(ConfigError):
    """YAML syntax error with location info."""

    def __init__(self, path: str, line: int, column: int, message: str):
        self.path = path
        self.line = line
        self.column = column
        super().__init__(
            f"YAML parse error in {path} at line {line}, col {column}: {message}"
        )


class StageError(PipelineError):
    """Base for stage-specific failures."""

    def __init__(self, stage_name: str, message: str, cause: Exception = None):
        self.stage_name = stage_name
        self.cause = cause
        super().__init__(f"[{stage_name}] {message}")


class OllamaConnectionError(StageError):
    """Ollama service unreachable."""

    pass


class LyricsStructureError(StageError):
    """Generated lyrics don't match expected structure after retries."""

    pass


class SynthesisError(StageError):
    """Voice synthesis failure (legacy)."""

    pass


class DiffSingerError(StageError):
    """DiffSinger inference failure."""

    pass


class MidiGenerationError(StageError):
    """MIDI melody generation failure."""

    pass


class AlignmentError(StageError):
    """BPM/key alignment failure."""

    pass


class BeatGenerationError(StageError):
    """MusicGen-MLX failure."""

    pass


class AudioInputError(StageError):
    """Invalid audio input file."""

    def __init__(self, stage_name: str, file_path: str, reason: str):
        self.file_path = file_path
        self.reason = reason
        super().__init__(stage_name, f"Invalid audio at {file_path}: {reason}")


class MixingError(StageError):
    """Pedalboard/pydub processing failure."""

    pass


class HealthCheckError(PipelineError):
    """Startup health check failures."""

    def __init__(self, failures: List[Tuple[str, str, str]]):
        """Initialize with a list of failures.

        Args:
            failures: list of (check_name, error, remediation) tuples
        """
        self.failures = failures
        msg = "Startup checks failed:\n"
        for name, error, fix in failures:
            msg += f"  - {name}: {error}\n    Fix: {fix}\n"
        super().__init__(msg)
