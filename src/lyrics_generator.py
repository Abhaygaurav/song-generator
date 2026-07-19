"""Lyrics generation module using Ollama with qwen2.5:7b-instruct.

Generates structured Hindi/Urdu Bollywood song lyrics from a mood description.
Produces lyrics with proper song structure (mukhda + antaras), rhyming patterns,
and syllable count constraints. Includes tempo guidance derived from the mood.
"""

import re
from dataclasses import dataclass
from typing import List

import requests

from src.exceptions import LyricsStructureError, OllamaConnectionError


@dataclass
class LyricsSection:
    """A single section of the song lyrics."""

    section_type: str  # "mukhda" or "antara"
    section_number: int  # 1 for mukhda, 1/2/... for antara
    lines: List[str]  # Lines of lyrics in Devanagari


@dataclass
class StructuredLyrics:
    """Complete structured lyrics output."""

    sections: List[LyricsSection]
    raw_text: str  # Full text with section headers
    mood: str  # Original mood input
    tempo: str  # Derived tempo (slow/moderate/fast)


class LyricsGenerator:
    """Generates Bollywood song lyrics via Ollama/Qwen."""

    # Keywords mapping mood descriptions to tempo categories
    SLOW_KEYWORDS = [
        "sad", "melancholic", "lonely", "heartbreak", "pain", "dard",
        "grief", "sorrow", "tragic", "crying", "tears", "separation",
        "judai", "alvida", "broken", "lost", "despair", "gloomy",
    ]

    MODERATE_KEYWORDS = [
        "romantic", "love", "pyaar", "monsoon", "rain", "dreamy",
        "tender", "gentle", "longing", "desire", "ishq", "mohabbat",
        "baarish", "soothing", "calm", "peaceful", "beautiful",
        "nazuk", "soft", "sweet",
    ]

    FAST_KEYWORDS = [
        "happy", "celebration", "dance", "party", "energetic", "joy",
        "festive", "exciting", "upbeat", "wedding", "shaadi", "masti",
        "dhamaal", "dhoom", "khushi", "celebration", "fun", "lively",
        "peppy", "groovy",
    ]

    def __init__(
        self,
        ollama_host: str = "http://localhost:11434",
        model: str = "qwen2.5:7b-instruct",
        timeout: int = 60,
    ):
        """Initialize the lyrics generator with Ollama connection settings.

        Args:
            ollama_host: Base URL of the Ollama server.
            model: Model name to use for generation.
            timeout: Request timeout in seconds.
        """
        self.ollama_host = ollama_host.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, mood: str) -> StructuredLyrics:
        """
        Generate structured Bollywood lyrics from a mood description.

        Args:
            mood: Natural language mood description

        Returns:
            StructuredLyrics with parsed sections

        Raises:
            OllamaConnectionError: If Ollama is unreachable
            LyricsStructureError: If output doesn't match expected format after retries
        """
        prompt = self._build_prompt(mood)
        tempo = self._derive_tempo(mood)

        max_attempts = 3  # 1 initial + 2 retries
        last_raw_text = ""

        for attempt in range(max_attempts):
            raw_text = self._call_ollama(prompt)
            last_raw_text = raw_text
            sections = self._parse_lyrics(raw_text)

            if self._validate_structure(sections):
                return StructuredLyrics(
                    sections=sections,
                    raw_text=raw_text,
                    mood=mood,
                    tempo=tempo,
                )

        raise LyricsStructureError(
            stage_name="lyrics_generation",
            message=(
                f"Generated lyrics do not match the expected structure after "
                f"{max_attempts} attempts. Expected at least 1 Mukhda (≥4 lines) "
                f"and 2 Antaras (≥4 lines each). Last output:\n{last_raw_text[:200]}"
            ),
        )

    def _call_ollama(self, prompt: str) -> str:
        """Make HTTP request to Ollama's generate endpoint.

        Args:
            prompt: The full prompt to send.

        Returns:
            The generated text response.

        Raises:
            OllamaConnectionError: If Ollama is unreachable or returns an error.
        """
        url = f"{self.ollama_host}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            raise OllamaConnectionError(
                stage_name="lyrics_generation",
                message=(
                    f"Cannot connect to Ollama at {self.ollama_host}. "
                    f"Please verify that Ollama is running locally "
                    f"(try: 'ollama serve' or check if the service is active). "
                    f"Error: {e}"
                ),
            ) from e
        except requests.exceptions.Timeout as e:
            raise OllamaConnectionError(
                stage_name="lyrics_generation",
                message=(
                    f"Request to Ollama timed out after {self.timeout} seconds. "
                    f"The model may be overloaded or the server may be unresponsive. "
                    f"Please verify that Ollama is running at {self.ollama_host}."
                ),
            ) from e
        except requests.exceptions.HTTPError as e:
            raise OllamaConnectionError(
                stage_name="lyrics_generation",
                message=(
                    f"Ollama returned an error (HTTP {response.status_code}). "
                    f"Please verify that Ollama is running and the model "
                    f"'{self.model}' is available. Error: {e}"
                ),
            ) from e
        except requests.exceptions.RequestException as e:
            raise OllamaConnectionError(
                stage_name="lyrics_generation",
                message=(
                    f"Failed to communicate with Ollama at {self.ollama_host}. "
                    f"Please verify that Ollama is running locally. Error: {e}"
                ),
            ) from e

        data = response.json()
        return data.get("response", "")

    def _build_prompt(self, mood: str) -> str:
        """Construct the LLM prompt with mood, tempo guidance, and structure instructions.

        Args:
            mood: Natural language mood description.

        Returns:
            Complete prompt string for Ollama.
        """
        tempo = self._derive_tempo(mood)

        tempo_guidance = {
            "slow": (
                "This is a slow, melancholic song. Use longer, drawn-out phrases "
                "with pauses. Lines should feel heavy with emotion and longing. "
                "Repeat key emotional phrases for emphasis."
            ),
            "moderate": (
                "This is a moderate tempo, romantic song. Use flowing, lyrical "
                "phrases that feel gentle and tender. Lines should have a natural "
                "rhythmic cadence suitable for a romantic melody."
            ),
            "fast": (
                "This is a fast, celebratory/energetic song. Use short, punchy "
                "phrases with high energy. Lines should feel lively and danceable "
                "with rhythmic repetition."
            ),
        }

        guidance = tempo_guidance.get(tempo, tempo_guidance["moderate"])

        prompt = f"""You are an expert Bollywood lyricist. Write a complete Hindi/Urdu Bollywood song in Devanagari script based on the following mood:

Mood: {mood}
Tempo: {tempo}

{guidance}

STRICT FORMAT REQUIREMENTS:
1. Write the lyrics in Devanagari script (Hindi/Urdu).
2. Structure the song with section headers on their own line:
   - [Mukhda] - The opening refrain/chorus (at least 4 lines)
   - [Antara 1] - First verse (at least 4 lines)
   - [Antara 2] - Second verse (at least 4 lines)
   You may add more Antara sections if desired.
3. Each line should be 8-16 syllables long.
4. The last two lines of each section should rhyme (matching final vowel sound or syllable).
5. Do NOT include any English text, translations, or explanations.
6. Do NOT include any text outside of the section headers and lyrics lines.

Write the complete song now:"""

        return prompt

    def _derive_tempo(self, mood: str) -> str:
        """Map mood keywords to tempo category (slow/moderate/fast).

        Checks the mood string (case-insensitive) against keyword lists.
        Returns "slow", "moderate", or "fast". Defaults to "moderate"
        if no keywords match.

        Args:
            mood: Natural language mood description.

        Returns:
            One of "slow", "moderate", or "fast".
        """
        mood_lower = mood.lower()

        for keyword in self.SLOW_KEYWORDS:
            if keyword in mood_lower:
                return "slow"

        for keyword in self.FAST_KEYWORDS:
            if keyword in mood_lower:
                return "fast"

        for keyword in self.MODERATE_KEYWORDS:
            if keyword in mood_lower:
                return "moderate"

        return "moderate"

    def _parse_lyrics(self, raw_text: str) -> List[LyricsSection]:
        """Parse raw text with section headers into structured sections.

        Expects text formatted with [Mukhda] and [Antara N] headers,
        each followed by lines of lyrics.

        Args:
            raw_text: Raw text output from Ollama with section headers.

        Returns:
            List of LyricsSection objects parsed from the text.
        """
        sections: List[LyricsSection] = []

        # Pattern to match section headers: [Mukhda] or [Antara N]
        header_pattern = re.compile(
            r"^\s*\[(Mukhda|Antara\s*(\d+))\]\s*$", re.IGNORECASE | re.MULTILINE
        )

        matches = list(header_pattern.finditer(raw_text))

        if not matches:
            return sections

        for i, match in enumerate(matches):
            # Determine section type and number
            header_text = match.group(1).strip()

            if header_text.lower() == "mukhda":
                section_type = "mukhda"
                section_number = 1
            else:
                section_type = "antara"
                # Extract the number from "Antara N"
                num_match = match.group(2)
                section_number = int(num_match) if num_match else 1

            # Extract lines between this header and the next (or end of text)
            start_pos = match.end()
            end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(raw_text)

            section_text = raw_text[start_pos:end_pos].strip()

            # Split into individual lines, filter out empty lines
            lines = [
                line.strip()
                for line in section_text.split("\n")
                if line.strip()
            ]

            sections.append(
                LyricsSection(
                    section_type=section_type,
                    section_number=section_number,
                    lines=lines,
                )
            )

        return sections

    def _validate_structure(self, sections: List[LyricsSection]) -> bool:
        """Check that lyrics have minimum required sections and line counts.

        Validation rules:
        - At least 1 mukhda section with ≥4 lines
        - At least 2 antara sections each with ≥4 lines

        Args:
            sections: List of parsed LyricsSection objects.

        Returns:
            True if structure is valid, False otherwise.
        """
        mukhda_sections = [s for s in sections if s.section_type == "mukhda"]
        antara_sections = [s for s in sections if s.section_type == "antara"]

        # Need at least 1 mukhda with ≥4 lines
        valid_mukhda = any(len(s.lines) >= 4 for s in mukhda_sections)
        if not valid_mukhda:
            return False

        # Need at least 2 antaras each with ≥4 lines
        valid_antaras = [s for s in antara_sections if len(s.lines) >= 4]
        if len(valid_antaras) < 2:
            return False

        return True
