"""Voice synthesis module using GPT-SoVITS.

Synthesizes singing vocals from structured Hindi/Devanagari lyrics using
GPT-SoVITS voice cloning. Supports multiple singer profiles, processes
each song section independently with silence separation, and handles
Hindi text preprocessing via the phonemizer.
"""
import logging
import os
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.exceptions import SynthesisError, ValidationError
from src.hindi_phonemizer import HindiPhonemizer
from src.utils import save_wav

logger = logging.getLogger("bollywood_pipeline")


@dataclass
class SingerProfile:
    """Configuration for a target singer voice."""

    name: str
    reference_audio_path: Path
    model_version: str  # "v3" or "v4"
    custom_weights_path: Optional[Path] = None
    reference_text: str = ""


class VoiceSynthesizer:
    """GPT-SoVITS based singing voice synthesizer."""

    # Sample rates by model version
    SAMPLE_RATES = {"v3": 24000, "v4": 48000}

    # Timeout for single section synthesis (seconds)
    SECTION_TIMEOUT = 120

    def __init__(
        self,
        gpt_sovits_root: Path = Path(
            os.environ.get("GPT_SOVITS_ROOT", "../GPT-SoVITS")
        ),
        device: str = "mps",
    ):
        """
        Initialize GPT-SoVITS for programmatic inference.

        Adds GPT-SoVITS to sys.path, imports TTS class, loads pretrained models.

        Args:
            gpt_sovits_root: Path to GPT-SoVITS installation
            device: Compute device ("mps" for Apple Silicon)
        """
        self.gpt_sovits_root = Path(gpt_sovits_root)
        self.device = device
        self.phonemizer = HindiPhonemizer()

        # Add GPT-SoVITS to sys.path for imports.
        # The root allows `from GPT_SoVITS.TTS_infer_pack.TTS import TTS`.
        # The GPT_SoVITS subdirectory is needed because internal modules use
        # imports like `from AR.xxx` and `from TTS_infer_pack.xxx`.
        # The eres2net subdirectory is needed for `from ERes2NetV2 import ...`.
        gpt_sovits_str = str(self.gpt_sovits_root)
        gpt_sovits_subdir = str(self.gpt_sovits_root / "GPT_SoVITS")
        gpt_sovits_eres2net = str(self.gpt_sovits_root / "GPT_SoVITS" / "eres2net")
        for path_entry in [gpt_sovits_str, gpt_sovits_subdir, gpt_sovits_eres2net]:
            if path_entry not in sys.path:
                sys.path.insert(0, path_entry)

        # CRITICAL: GPT-SoVITS captures os.getcwd() at import time into a
        # module-level `now_dir` variable, which it uses to resolve model paths
        # like vocoder.pth. We MUST chdir BEFORE importing the TTS module.
        original_cwd = os.getcwd()
        os.chdir(str(self.gpt_sovits_root))

        # Import TTS class from GPT-SoVITS
        try:
            from GPT_SoVITS.TTS_infer_pack.TTS import TTS
        except ImportError as e:
            os.chdir(original_cwd)
            raise SynthesisError(
                stage_name="voice_synthesis",
                message=(
                    f"Failed to import GPT-SoVITS TTS from "
                    f"'{self.gpt_sovits_root}': {e}"
                ),
                cause=e,
            )

        # Configure TTS for MPS/Apple Silicon (is_half=False required for MPS)
        config = {
            "custom": {
                "device": self.device,
                "is_half": False,
                "version": "v4",
                "t2s_weights_path": str(
                    self.gpt_sovits_root
                    / "GPT_SoVITS/pretrained_models/s1v3.ckpt"
                ),
                "vits_weights_path": str(
                    self.gpt_sovits_root
                    / "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"
                ),
                "cnhuhbert_base_path": str(
                    self.gpt_sovits_root
                    / "GPT_SoVITS/pretrained_models/chinese-hubert-base"
                ),
                "bert_base_path": str(
                    self.gpt_sovits_root
                    / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
                ),
            }
        }

        try:
            # cwd is already set to gpt_sovits_root (done before import)
            self.tts = TTS(config)
        except Exception as e:
            raise SynthesisError(
                stage_name="voice_synthesis",
                message=f"Failed to initialize GPT-SoVITS TTS: {e}",
                cause=e,
            )
        finally:
            # Restore original working directory after import + init
            os.chdir(original_cwd)

        logger.info(
            "VoiceSynthesizer initialized (device=%s, root=%s)",
            self.device,
            self.gpt_sovits_root,
        )

    def synthesize(self, lyrics: "StructuredLyrics", singer: SingerProfile) -> Path:
        """
        Synthesize singing vocals from structured lyrics.

        Processes each section separately, inserts 500ms silence between sections,
        concatenates in order.

        Args:
            lyrics: Parsed lyrics with section markers
            singer: Singer profile with reference audio and model config

        Returns:
            Path to the output vocal WAV file

        Raises:
            ValidationError: If lyrics contain no Devanagari text
            SynthesisError: If GPT-SoVITS inference fails or reference audio missing
        """
        # Validate reference audio exists
        ref_audio_path = Path(singer.reference_audio_path)
        if not ref_audio_path.exists():
            raise SynthesisError(
                stage_name="voice_synthesis",
                message=(
                    f"Reference audio file not found for singer "
                    f"'{singer.name}': {ref_audio_path}"
                ),
            )

        # Collect all section texts and validate they contain Devanagari
        section_texts = []
        for section in lyrics.sections:
            section_text = "\n".join(section.lines)
            section_texts.append(section_text)

        # Validate that at least some text contains Devanagari
        full_text = "\n".join(section_texts)
        if not self._validate_hindi_text(full_text):
            raise ValidationError(
                field="lyrics",
                rule="lyrics must contain Hindi/Devanagari characters for synthesis",
                value=full_text[:50],
            )

        # Synthesize each section separately (line-by-line for reliability)
        logger.info(
            "Synthesizing %d sections for singer '%s'",
            len(section_texts),
            singer.name,
        )
        audio_sections: List[np.ndarray] = []

        for i, section_text in enumerate(section_texts):
            section_label = (
                f"{lyrics.sections[i].section_type} "
                f"{lyrics.sections[i].section_number}"
            )
            logger.info(
                "Synthesizing section %d/%d: %s",
                i + 1,
                len(section_texts),
                section_label,
            )

            # Synthesize each line individually for better reliability and speed
            lines = [l.strip() for l in section_text.split("\n") if l.strip()]
            line_audios: List[np.ndarray] = []

            for j, line in enumerate(lines):
                try:
                    logger.info("  Line %d/%d: %s", j + 1, len(lines), line[:40])
                    line_audio = self._synthesize_section(line, singer)
                    line_audios.append(line_audio)
                except TimeoutError:
                    logger.warning(
                        "  Line %d timed out after %ds, skipping: %s",
                        j + 1, self.SECTION_TIMEOUT, line[:40]
                    )
                    continue  # Skip lines that hang
                except SynthesisError as e:
                    logger.warning(
                        "  Line %d failed, skipping: %s", j + 1, str(e)[:80]
                    )
                    continue  # Skip lines that fail
                except Exception as e:
                    logger.warning(
                        "  Line %d error, skipping: %s", j + 1, str(e)[:80]
                    )
                    continue  # Skip lines that error

            # Concatenate lines within a section with a short 200ms pause
            if line_audios:
                sample_rate = self.SAMPLE_RATES.get(singer.model_version, 48000)
                section_audio = self._concatenate_sections(
                    line_audios, silence_ms=200, sample_rate=sample_rate
                )
                audio_sections.append(section_audio)

        # Concatenate sections with 500ms silence between them
        sample_rate = self.SAMPLE_RATES.get(singer.model_version, 48000)
        final_audio = self._concatenate_sections(
            audio_sections, silence_ms=500, sample_rate=sample_rate
        )

        # Save to temporary WAV file
        output_path = Path(tempfile.mktemp(suffix=".wav", prefix="vocals_"))
        save_wav(output_path, final_audio, sample_rate)

        logger.info(
            "Voice synthesis complete: %s (%.1fs at %dHz)",
            output_path,
            len(final_audio) / sample_rate,
            sample_rate,
        )

        return output_path

    def _synthesize_section(self, text: str, singer: SingerProfile) -> np.ndarray:
        """
        Synthesize a single section of lyrics via GPT-SoVITS.

        Preprocesses the Hindi text, invokes GPT-SoVITS TTS with a 120s timeout,
        and collects the resulting audio chunks.

        Args:
            text: Section lyrics text (Devanagari)
            singer: Singer profile for voice cloning

        Returns:
            Audio data as float32 numpy array

        Raises:
            TimeoutError: If synthesis exceeds 120 seconds
            SynthesisError: If GPT-SoVITS inference fails
        """
        # Preprocess Hindi text to romanized phonemes
        romanized_text = self._preprocess_hindi(text)

        if not romanized_text.strip():
            raise SynthesisError(
                stage_name="voice_synthesis",
                message=f"Preprocessing produced empty text from input: {text[:50]}",
            )

        # Build TTS input parameters
        inputs = {
            "text": romanized_text,
            "text_lang": "en",
            "ref_audio_path": str(singer.reference_audio_path),
            "prompt_text": singer.reference_text,
            "prompt_lang": "en",
            "top_k": 15,
            "top_p": 1.0,
            "temperature": 1.0,
            "speed_factor": 0.9,
            "sample_steps": 32,
        }

        # Run synthesis with timeout
        audio_chunks: List[np.ndarray] = []
        synthesis_error: List[Optional[Exception]] = [None]
        timed_out = threading.Event()

        def _run_inference():
            try:
                # GPT-SoVITS may resolve relative paths during inference
                original_cwd = os.getcwd()
                os.chdir(str(self.gpt_sovits_root))
                try:
                    for sample_rate, audio_chunk in self.tts.run(inputs):
                        if timed_out.is_set():
                            return
                        if audio_chunk is not None:
                            # Convert to float32 numpy array if needed
                            chunk = np.asarray(audio_chunk, dtype=np.float32)
                            # Normalize if int16
                            if chunk.dtype == np.int16:
                                chunk = chunk.astype(np.float32) / 32768.0
                            elif chunk.max() > 1.0 or chunk.min() < -1.0:
                                # Assume int16 range
                                max_val = max(abs(chunk.max()), abs(chunk.min()))
                                if max_val > 0:
                                    chunk = chunk / max_val
                            audio_chunks.append(chunk.flatten())
                finally:
                    os.chdir(original_cwd)
            except Exception as e:
                synthesis_error[0] = e

        thread = threading.Thread(target=_run_inference, daemon=True)
        thread.start()
        thread.join(timeout=self.SECTION_TIMEOUT)

        if thread.is_alive():
            timed_out.set()
            raise TimeoutError(
                f"Section synthesis exceeded {self.SECTION_TIMEOUT}s timeout"
            )

        if synthesis_error[0] is not None:
            raise SynthesisError(
                stage_name="voice_synthesis",
                message=(
                    f"GPT-SoVITS inference failed: {synthesis_error[0]}. "
                    f"Input text: {text[:80]}"
                ),
                cause=synthesis_error[0],
            )

        if not audio_chunks:
            raise SynthesisError(
                stage_name="voice_synthesis",
                message=f"GPT-SoVITS produced no audio output for text: {text[:80]}",
            )

        # Concatenate all chunks from this section
        return np.concatenate(audio_chunks)

    def _preprocess_hindi(self, text: str) -> str:
        """
        Convert Hindi/Devanagari text to phonemes using HindiPhonemizer.

        Uses the HindiPhonemizer to transliterate Devanagari characters to
        romanized phoneme representation compatible with GPT-SoVITS's English
        text frontend.

        Args:
            text: Hindi text in Devanagari script

        Returns:
            Romanized/phonemized text suitable for GPT-SoVITS
        """
        return self.phonemizer.phonemize(text)

    def _validate_hindi_text(self, text: str) -> bool:
        """
        Check if text contains Devanagari characters.

        Uses HindiPhonemizer.contains_devanagari() to verify that the input
        text has at least one character in the Devanagari Unicode range
        (U+0900-U+097F).

        Args:
            text: Input text to validate

        Returns:
            True if text contains at least one Devanagari character
        """
        return self.phonemizer.contains_devanagari(text)

    def _concatenate_sections(
        self, sections: List[np.ndarray], silence_ms: int = 500, sample_rate: int = 48000
    ) -> np.ndarray:
        """
        Concatenate audio sections with silence gaps between them.

        Inserts silence_ms milliseconds of silence (zeros) between each
        consecutive section.

        Args:
            sections: List of audio arrays (float32) to concatenate
            silence_ms: Milliseconds of silence to insert between sections
            sample_rate: Audio sample rate in Hz (used to calculate silence length)

        Returns:
            Concatenated audio array with silence separators
        """
        if not sections:
            return np.array([], dtype=np.float32)

        if len(sections) == 1:
            return sections[0]

        # Calculate silence samples
        silence_samples = int(sample_rate * silence_ms / 1000)
        silence = np.zeros(silence_samples, dtype=np.float32)

        # Build concatenated array with silence between sections
        parts: List[np.ndarray] = []
        for i, section in enumerate(sections):
            parts.append(section)
            if i < len(sections) - 1:
                parts.append(silence)

        return np.concatenate(parts)
