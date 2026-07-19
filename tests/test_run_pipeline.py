"""Unit tests for the CLI entry point (run_pipeline.py).

Tests argument parsing, duration validation, singer error handling,
and proper exit codes.
"""
import sys
from unittest.mock import MagicMock, patch

import pytest

# We need to import main from run_pipeline
sys.path.insert(0, "/Users/abhaygaurav/New_random_stufff/bollywood-song-generator")
from run_pipeline import main


class TestCLIDurationValidation:
    """Tests for --duration flag validation at CLI level."""

    @patch("run_pipeline.Pipeline")
    def test_duration_below_minimum_exits_nonzero(self, mock_pipeline, capsys):
        """Duration < 10 should print error and exit 1."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "5"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Duration must be between 10 and 120 seconds" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_duration_above_maximum_exits_nonzero(self, mock_pipeline, capsys):
        """Duration > 120 should print error and exit 1."""
        with patch("sys.argv", ["run_pipeline.py", "sad", "--duration", "200"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Duration must be between 10 and 120 seconds" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_duration_at_minimum_boundary_accepted(self, mock_pipeline):
        """Duration = 10 should be accepted."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.wav"
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "calm", "--duration", "10"]):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="calm", singer_name=None, duration=10, output_format="wav"
        )

    @patch("run_pipeline.Pipeline")
    def test_duration_at_maximum_boundary_accepted(self, mock_pipeline):
        """Duration = 120 should be accepted."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.wav"
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "calm", "--duration", "120"]):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="calm", singer_name=None, duration=120, output_format="wav"
        )

    @patch("run_pipeline.Pipeline")
    def test_duration_zero_exits_nonzero(self, mock_pipeline, capsys):
        """Duration = 0 should be rejected."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "0"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Duration must be between 10 and 120 seconds" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_duration_negative_exits_nonzero(self, mock_pipeline, capsys):
        """Negative duration should be rejected."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "-5"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Duration must be between 10 and 120 seconds" in captured.err


class TestCLISingerFlag:
    """Tests for --singer flag and error handling."""

    @patch("run_pipeline.Pipeline")
    def test_singer_passed_to_pipeline(self, mock_pipeline):
        """Singer flag value should be forwarded to pipeline.run()."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.wav"
        mock_pipeline.return_value = mock_instance

        with patch(
            "sys.argv",
            ["run_pipeline.py", "romantic", "--singer", "Shreya Ghoshal"],
        ):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="romantic",
            singer_name="Shreya Ghoshal",
            duration=None,
            output_format="wav",
        )

    @patch("run_pipeline.Pipeline")
    def test_unknown_singer_shows_available_singers(self, mock_pipeline, capsys):
        """Unknown singer should display error listing available singers."""
        from src.exceptions import ValidationError

        mock_instance = MagicMock()
        mock_instance.run.side_effect = ValidationError(
            field="singer_name",
            rule="singer not found. Available singers: Arijit Singh, Shreya Ghoshal",
            value="Unknown Singer",
        )
        mock_pipeline.return_value = mock_instance

        with patch(
            "sys.argv",
            ["run_pipeline.py", "romantic", "--singer", "Unknown Singer"],
        ):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Available singers" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_singer_case_insensitive(self, mock_pipeline):
        """Singer name should be passed as-is (pipeline handles case)."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.wav"
        mock_pipeline.return_value = mock_instance

        with patch(
            "sys.argv",
            ["run_pipeline.py", "happy", "--singer", "ARIJIT SINGH"],
        ):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="happy",
            singer_name="ARIJIT SINGH",
            duration=None,
            output_format="wav",
        )


class TestCLIOutputFormat:
    """Tests for --output-format flag."""

    @patch("run_pipeline.Pipeline")
    def test_output_format_wav_default(self, mock_pipeline):
        """Default output format should be wav."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.wav"
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "romantic"]):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="romantic",
            singer_name=None,
            duration=None,
            output_format="wav",
        )

    @patch("run_pipeline.Pipeline")
    def test_output_format_mp3(self, mock_pipeline):
        """--output-format mp3 should be passed to pipeline."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.mp3"
        mock_pipeline.return_value = mock_instance

        with patch(
            "sys.argv", ["run_pipeline.py", "happy", "--output-format", "mp3"]
        ):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="happy",
            singer_name=None,
            duration=None,
            output_format="mp3",
        )


class TestCLIExitCodes:
    """Tests for exit code behavior."""

    @patch("run_pipeline.Pipeline")
    def test_success_exits_zero(self, mock_pipeline, capsys):
        """Successful run should exit 0 and print output path."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/20240115_143022_romantic/final_mix.wav"
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "romantic monsoon"]):
            result = main()
        assert result == 0
        captured = capsys.readouterr()
        assert "Song generated:" in captured.out

    @patch("run_pipeline.Pipeline")
    def test_pipeline_error_exits_nonzero(self, mock_pipeline, capsys):
        """PipelineError should exit 1 with descriptive message."""
        from src.exceptions import PipelineError

        mock_instance = MagicMock()
        mock_instance.run.side_effect = PipelineError(
            "Lyrics Generation failed: Ollama connection refused"
        )
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "romantic"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Lyrics Generation failed" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_unexpected_error_exits_nonzero(self, mock_pipeline, capsys):
        """Unexpected exceptions should exit 1 with message."""
        mock_instance = MagicMock()
        mock_instance.run.side_effect = RuntimeError("something went wrong")
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "romantic"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "unexpected error" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_validation_error_exits_nonzero(self, mock_pipeline, capsys):
        """ValidationError should exit 1 with descriptive message."""
        from src.exceptions import ValidationError

        mock_instance = MagicMock()
        mock_instance.run.side_effect = ValidationError(
            field="mood",
            rule="must not be empty (empty)",
            value="",
        )
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", ""]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "Validation failed" in captured.err


class TestCLIPositionalArgument:
    """Tests for the positional mood argument."""

    @patch("run_pipeline.Pipeline")
    def test_mood_passed_correctly(self, mock_pipeline):
        """Positional mood argument is passed to pipeline.run()."""
        mock_instance = MagicMock()
        mock_instance.run.return_value = "/output/song.wav"
        mock_pipeline.return_value = mock_instance

        with patch("sys.argv", ["run_pipeline.py", "romantic monsoon"]):
            result = main()
        assert result == 0
        mock_instance.run.assert_called_once_with(
            mood="romantic monsoon",
            singer_name=None,
            duration=None,
            output_format="wav",
        )
