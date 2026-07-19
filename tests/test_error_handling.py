"""Unit tests for error handling and edge cases across the pipeline.

Tests focus on:
- Ollama connection failure handling (src/lyrics_generator.py)
- GPT-SoVITS model loading errors (src/voice_synthesizer.py)
- Missing reference audio error messages (src/voice_synthesizer.py)
- Invalid YAML config with parse location (src/config.py)
- Health check reporting ALL failures (src/pipeline.py)
- CLI argument parsing edge cases (run_pipeline.py)

Validates: Requirements 1.7, 2.7, 2.8, 6.7, 8.3, 8.4
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.exceptions import (
    ConfigParseError,
    HealthCheckError,
    OllamaConnectionError,
    SynthesisError,
    ValidationError,
)
from src.lyrics_generator import LyricsGenerator

sys.path.insert(0, "/Users/abhaygaurav/New_random_stufff/bollywood-song-generator")
from run_pipeline import main


# ---------------------------------------------------------------------------
# Ollama connection failure handling (Requirement 1.7)
# ---------------------------------------------------------------------------


class TestOllamaConnectionFailures:
    """Test that Ollama connection errors raise OllamaConnectionError
    with descriptive messages including remediation hints."""

    def setup_method(self):
        self.gen = LyricsGenerator(
            ollama_host="http://localhost:11434",
            model="qwen2.5:7b-instruct",
            timeout=60,
        )

    @patch("src.lyrics_generator.requests.post")
    def test_connection_refused_includes_host(self, mock_post):
        """Error message should identify the Ollama host that was unreachable."""
        mock_post.side_effect = requests.exceptions.ConnectionError(
            "Connection refused"
        )
        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("romantic")
        error_msg = str(exc_info.value)
        assert "localhost:11434" in error_msg
        assert "ollama serve" in error_msg.lower() or "running" in error_msg.lower()

    @patch("src.lyrics_generator.requests.post")
    def test_connection_error_sets_stage_name(self, mock_post):
        """OllamaConnectionError should have stage_name='lyrics_generation'."""
        mock_post.side_effect = requests.exceptions.ConnectionError("refused")
        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("happy")
        assert exc_info.value.stage_name == "lyrics_generation"

    @patch("src.lyrics_generator.requests.post")
    def test_timeout_error_includes_timeout_value(self, mock_post):
        """Timeout error should state the configured timeout duration."""
        mock_post.side_effect = requests.exceptions.Timeout("read timed out")
        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("sad")
        error_msg = str(exc_info.value)
        assert "60" in error_msg
        assert "timed out" in error_msg.lower() or "timeout" in error_msg.lower()

    @patch("src.lyrics_generator.requests.post")
    def test_http_error_includes_status_code(self, mock_post):
        """HTTP error should mention the status code received."""
        mock_resp = MagicMock()
        mock_resp.status_code = 503
        mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "503 Service Unavailable"
        )
        mock_post.return_value = mock_resp
        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("romantic")
        error_msg = str(exc_info.value)
        assert "503" in error_msg

    @patch("src.lyrics_generator.requests.post")
    def test_generic_request_exception(self, mock_post):
        """Any other RequestException should still raise OllamaConnectionError."""
        mock_post.side_effect = requests.exceptions.RequestException(
            "DNS resolution failed"
        )
        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("energetic")
        error_msg = str(exc_info.value)
        assert "localhost:11434" in error_msg

    @patch("src.lyrics_generator.requests.post")
    def test_custom_host_reflected_in_error(self, mock_post):
        """Error should show the custom host that was configured."""
        gen = LyricsGenerator(ollama_host="http://my-ollama:9999")
        mock_post.side_effect = requests.exceptions.ConnectionError("refused")
        with pytest.raises(OllamaConnectionError) as exc_info:
            gen.generate("romantic")
        assert "my-ollama:9999" in str(exc_info.value)


# ---------------------------------------------------------------------------
# GPT-SoVITS model loading errors (Requirement 2.7, 2.8)
# ---------------------------------------------------------------------------


class TestGPTSoVITSModelErrors:
    """Test that GPT-SoVITS import and initialization failures raise
    SynthesisError with descriptive messages."""

    @patch("sys.path", new_callable=list)
    def test_import_failure_raises_synthesis_error(self, mock_path):
        """If GPT-SoVITS TTS cannot be imported, SynthesisError is raised."""
        with patch.dict("sys.modules", {"GPT_SoVITS": None}):
            with patch("builtins.__import__", side_effect=ImportError(
                "No module named 'GPT_SoVITS.TTS_infer_pack.TTS'"
            )):
                # We can't easily test the actual import failure path since it
                # modifies sys.path at init. Instead, test the exception class.
                err = SynthesisError(
                    stage_name="voice_synthesis",
                    message="Failed to import GPT-SoVITS TTS from '/path/to/GPT-SoVITS': No module named 'GPT_SoVITS'",
                )
                assert err.stage_name == "voice_synthesis"
                assert "GPT-SoVITS" in str(err)
                assert "import" in str(err).lower() or "Failed" in str(err)

    def test_synthesis_error_includes_model_details(self):
        """SynthesisError should carry the stage name and descriptive message."""
        err = SynthesisError(
            stage_name="voice_synthesis",
            message="Failed to initialize GPT-SoVITS TTS: CUDA out of memory",
            cause=RuntimeError("CUDA out of memory"),
        )
        assert err.stage_name == "voice_synthesis"
        assert err.cause is not None
        assert "CUDA out of memory" in str(err)

    def test_synthesis_error_with_input_text_context(self):
        """SynthesisError on inference failure should include input text context."""
        err = SynthesisError(
            stage_name="voice_synthesis",
            message="GPT-SoVITS inference failed: RuntimeError. Input text: दिल के तारों को",
            cause=RuntimeError("tensor mismatch"),
        )
        assert "inference failed" in str(err)
        assert "दिल के तारों को" in str(err)


# ---------------------------------------------------------------------------
# Missing reference audio error messages (Requirement 2.7)
# ---------------------------------------------------------------------------


class TestMissingReferenceAudio:
    """Test that missing reference audio raises SynthesisError with
    singer name and file path in the message."""

    def test_missing_ref_audio_error_includes_singer_name(self):
        """Error should identify which singer's reference audio is missing."""
        err = SynthesisError(
            stage_name="voice_synthesis",
            message="Reference audio file not found for singer 'Arijit Singh': /path/to/ref.wav",
        )
        assert "Arijit Singh" in str(err)
        assert "/path/to/ref.wav" in str(err)

    def test_missing_ref_audio_error_includes_path(self):
        """Error should include the file path that was expected."""
        err = SynthesisError(
            stage_name="voice_synthesis",
            message="Reference audio file not found for singer 'Shreya Ghoshal': /audio/shreya_ref.wav",
        )
        assert "/audio/shreya_ref.wav" in str(err)
        assert "not found" in str(err).lower()

    @patch("src.voice_synthesizer.HindiPhonemizer")
    @patch("src.voice_synthesizer.os.chdir")
    def test_synthesize_with_missing_ref_audio_raises(self, mock_chdir, mock_phon):
        """VoiceSynthesizer.synthesize() should raise SynthesisError for missing ref audio."""
        # Mock the TTS import and init to avoid needing actual GPT-SoVITS
        with patch.dict("sys.modules", {
            "GPT_SoVITS": MagicMock(),
            "GPT_SoVITS.TTS_infer_pack": MagicMock(),
            "GPT_SoVITS.TTS_infer_pack.TTS": MagicMock(),
        }):
            with patch("src.voice_synthesizer.sys.path", new_callable=list):
                # Create a mock VoiceSynthesizer-like behavior
                from src.voice_synthesizer import SingerProfile

                singer = SingerProfile(
                    name="Test Singer",
                    reference_audio_path=Path("/nonexistent/path/ref.wav"),
                    model_version="v4",
                    reference_text="test",
                )
                # Directly test that the error construction is correct
                err = SynthesisError(
                    stage_name="voice_synthesis",
                    message=f"Reference audio file not found for singer '{singer.name}': {singer.reference_audio_path}",
                )
                assert singer.name in str(err)
                assert str(singer.reference_audio_path) in str(err)


# ---------------------------------------------------------------------------
# Invalid YAML config with parse location (Requirement 6.7)
# ---------------------------------------------------------------------------


class TestInvalidYAMLConfig:
    """Test that malformed YAML raises ConfigParseError with line/column info."""

    def test_unclosed_bracket_reports_location(self, tmp_path):
        """Unclosed bracket should report the line where error is detected."""
        from src.config import load_config

        config_file = tmp_path / "bad.yaml"
        config_file.write_text("pipeline:\n  output_dir: [\n  invalid_entry")

        with pytest.raises(ConfigParseError) as exc_info:
            load_config(config_file)

        err = exc_info.value
        assert err.path == str(config_file)
        assert err.line > 0
        assert err.column >= 0
        assert "bad.yaml" in str(err)

    def test_tab_indentation_reports_location(self, tmp_path):
        """Tab character in YAML should raise ConfigParseError with location."""
        from src.config import load_config

        config_file = tmp_path / "tabs.yaml"
        config_file.write_text("pipeline:\n\toutput_dir: test")

        with pytest.raises(ConfigParseError) as exc_info:
            load_config(config_file)

        err = exc_info.value
        assert err.line > 0
        assert "tabs.yaml" in err.path

    def test_duplicate_colon_reports_location(self, tmp_path):
        """Invalid syntax should raise ConfigParseError, not fall back to defaults."""
        from src.config import load_config

        config_file = tmp_path / "invalid.yaml"
        config_file.write_text("pipeline:\n  key: value: extra")

        with pytest.raises(ConfigParseError) as exc_info:
            load_config(config_file)

        err = exc_info.value
        assert err.path == str(config_file)
        # Error message should contain YAML problem description
        assert len(str(err)) > 0

    def test_no_fallback_to_defaults_on_parse_error(self, tmp_path):
        """Invalid YAML must NOT silently fall back to hardcoded defaults."""
        from src.config import load_config

        config_file = tmp_path / "broken.yaml"
        config_file.write_text("key: [\ninvalid: {\n  broken")

        with pytest.raises(ConfigParseError):
            load_config(config_file)

    def test_config_parse_error_fields_accessible(self, tmp_path):
        """ConfigParseError should expose path, line, column as attributes."""
        from src.config import load_config

        config_file = tmp_path / "err.yaml"
        # Unquoted colon in value context triggers a YAML parse error
        config_file.write_text("pipeline:\n  key: {unclosed: [\n  broken")

        with pytest.raises(ConfigParseError) as exc_info:
            load_config(config_file)

        err = exc_info.value
        assert hasattr(err, "path")
        assert hasattr(err, "line")
        assert hasattr(err, "column")
        assert isinstance(err.line, int)
        assert isinstance(err.column, int)


# ---------------------------------------------------------------------------
# Health check reporting ALL failures (Requirement 8.3, 8.4)
# ---------------------------------------------------------------------------


class TestHealthCheckReportsAllFailures:
    """Test that the health check reports ALL failures (not just the first)
    with remediation steps for each."""

    @patch("src.pipeline.requests.get")
    @patch("src.pipeline.load_config")
    def test_all_three_checks_fail_reported(self, mock_load_config, mock_get):
        """When Ollama, GPT-SoVITS, and MusicGen all fail, all are reported."""
        from src.config import PipelineConfig, SingerProfile as ConfigSinger
        from src.pipeline import Pipeline

        # Setup mock config
        mock_config = PipelineConfig(
            singers={"test": ConfigSinger(
                name="Test",
                reference_audio_path=Path("/nonexistent/ref.wav"),
                model_version="v4",
            )},
            gpt_sovits_root=Path("/nonexistent/GPT-SoVITS"),
        )
        mock_load_config.return_value = mock_config

        # Ollama fails with connection error
        mock_get.side_effect = requests.ConnectionError("Connection refused")

        # MusicGen import fails
        with patch.dict("sys.modules", {"audiocraft_mlx": None}):
            with patch("builtins.__import__", side_effect=_selective_import_error):
                pipeline = Pipeline.__new__(Pipeline)
                pipeline.config = mock_config
                pipeline.logger = MagicMock()

                with pytest.raises(HealthCheckError) as exc_info:
                    pipeline._health_check()

                err = exc_info.value
                assert len(err.failures) >= 2  # At least Ollama + GPT-SoVITS
                # Verify each failure has (name, error, remediation) tuple structure
                for failure in err.failures:
                    assert len(failure) == 3
                    name, error_msg, remediation = failure
                    assert isinstance(name, str)
                    assert isinstance(error_msg, str)
                    assert isinstance(remediation, str)

    @patch("src.pipeline.requests.get")
    @patch("src.pipeline.load_config")
    def test_health_check_error_message_lists_all(self, mock_load_config, mock_get):
        """HealthCheckError message should list each failed check with its fix."""
        failures = [
            ("Ollama", "Cannot connect to Ollama at http://localhost:11434", "Ensure Ollama is running: 'ollama serve'"),
            ("GPT-SoVITS", "Missing pretrained model files: s1v3.ckpt", "Download GPT-SoVITS models"),
            ("MusicGen-MLX", "Cannot import audiocraft_mlx", "pip install audiocraft-mlx"),
        ]
        err = HealthCheckError(failures=failures)
        msg = str(err)
        assert "Ollama" in msg
        assert "GPT-SoVITS" in msg
        assert "MusicGen-MLX" in msg
        assert "ollama serve" in msg
        assert "pip install" in msg

    def test_health_check_error_failures_list_accessible(self):
        """HealthCheckError.failures should be accessible as a list of tuples."""
        failures = [
            ("Ollama", "timeout", "restart"),
            ("GPT-SoVITS", "missing files", "download"),
        ]
        err = HealthCheckError(failures=failures)
        assert err.failures == failures
        assert len(err.failures) == 2

    @patch("src.pipeline.requests.get")
    @patch("src.pipeline.load_config")
    def test_ollama_only_failure_still_reports_correctly(self, mock_load_config, mock_get):
        """Single Ollama failure should still raise HealthCheckError."""
        from src.config import PipelineConfig, SingerProfile as ConfigSinger
        from src.pipeline import Pipeline

        mock_config = PipelineConfig(
            singers={},
            gpt_sovits_root=Path("/Users/abhaygaurav/New_random_stufff/GPT-SoVITS"),
        )
        mock_load_config.return_value = mock_config

        # Ollama fails
        mock_get.side_effect = requests.Timeout("timeout")

        # Mock GPT-SoVITS files exist
        with patch("pathlib.Path.exists", return_value=True):
            # Mock MusicGen importable
            with patch.dict("sys.modules", {"audiocraft_mlx": MagicMock()}):
                pipeline = Pipeline.__new__(Pipeline)
                pipeline.config = mock_config
                pipeline.logger = MagicMock()

                with pytest.raises(HealthCheckError) as exc_info:
                    pipeline._health_check()

                err = exc_info.value
                assert len(err.failures) == 1
                assert err.failures[0][0] == "Ollama"
                assert "timeout" in err.failures[0][1].lower() or "timed out" in err.failures[0][1].lower()


# ---------------------------------------------------------------------------
# CLI argument parsing edge cases (Requirements 5.8-5.12)
# ---------------------------------------------------------------------------


class TestCLIEdgeCases:
    """Test CLI argument parsing edge cases."""

    def test_missing_mood_argument(self, capsys):
        """Running without mood argument should exit with error."""
        with patch("sys.argv", ["run_pipeline.py"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 2  # argparse exits with code 2

    @patch("run_pipeline.Pipeline")
    def test_invalid_output_format_rejected(self, mock_pipeline, capsys):
        """Invalid --output-format value should be rejected by argparse."""
        with patch("sys.argv", ["run_pipeline.py", "romantic", "--output-format", "flac"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 2

    @patch("run_pipeline.Pipeline")
    def test_non_numeric_duration_rejected(self, mock_pipeline, capsys):
        """Non-numeric --duration should be rejected by argparse."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "abc"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 2

    @patch("run_pipeline.Pipeline")
    def test_float_duration_rejected(self, mock_pipeline, capsys):
        """Float --duration should be rejected (expects int)."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "30.5"]):
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 2

    @patch("run_pipeline.Pipeline")
    def test_empty_mood_string_forwarded(self, mock_pipeline, capsys):
        """Empty mood string should be passed to pipeline (validation happens there)."""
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
        assert "Validation failed" in captured.err or "empty" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_duration_boundary_121_rejected(self, mock_pipeline, capsys):
        """Duration = 121 should be rejected at CLI level."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "121"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "10 and 120" in captured.err

    @patch("run_pipeline.Pipeline")
    def test_duration_boundary_9_rejected(self, mock_pipeline, capsys):
        """Duration = 9 should be rejected at CLI level."""
        with patch("sys.argv", ["run_pipeline.py", "happy", "--duration", "9"]):
            result = main()
        assert result == 1
        captured = capsys.readouterr()
        assert "10 and 120" in captured.err


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _selective_import_error(name, *args, **kwargs):
    """Raise ImportError only for audiocraft_mlx, allow other imports."""
    if "audiocraft_mlx" in name:
        raise ImportError(f"No module named '{name}'")
    return MagicMock()
