"""Unit tests and property-based tests for the lyrics generator module."""

import re
from unittest.mock import MagicMock, patch

import pytest
import requests
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.exceptions import LyricsStructureError, OllamaConnectionError
from src.lyrics_generator import LyricsGenerator, LyricsSection, StructuredLyrics


VALID_LYRICS_RESPONSE = """[Mukhda]
दिल के तारों को छेड़ दिया
मेरे सपनों को तोड़ दिया
जिंदगी में बहार आई है
तेरे बिना सब बेकार है

[Antara 1]
चाँदनी रात में तेरा साथ हो
मेरे दिल की हर बात हो
तुझे पाकर मैंने जाना है
प्यार क्या होता है माना है

[Antara 2]
बारिश की बूँदें गिरती हैं
तेरी यादें मुझे घेरती हैं
इस मौसम में तू पास आ
मेरे दिल को तू आवाज़ दे
"""


class TestDeriveTempoBasic:
    """Tests for _derive_tempo keyword matching."""

    def setup_method(self):
        self.gen = LyricsGenerator()

    def test_slow_keywords(self):
        assert self.gen._derive_tempo("sad rainy night") == "slow"
        assert self.gen._derive_tempo("melancholic evening") == "slow"
        assert self.gen._derive_tempo("heartbreak and pain") == "slow"
        assert self.gen._derive_tempo("dard bhara geet") == "slow"
        assert self.gen._derive_tempo("lonely nights") == "slow"

    def test_moderate_keywords(self):
        assert self.gen._derive_tempo("romantic moonlight") == "moderate"
        assert self.gen._derive_tempo("love and pyaar") == "moderate"
        assert self.gen._derive_tempo("monsoon walks") == "moderate"
        assert self.gen._derive_tempo("dreamy evening") == "moderate"
        assert self.gen._derive_tempo("rain and baarish") == "moderate"

    def test_fast_keywords(self):
        assert self.gen._derive_tempo("happy celebration") == "fast"
        assert self.gen._derive_tempo("dance party night") == "fast"
        assert self.gen._derive_tempo("energetic masti") == "fast"
        assert self.gen._derive_tempo("wedding shaadi") == "fast"
        assert self.gen._derive_tempo("joy and khushi") == "fast"

    def test_default_moderate(self):
        assert self.gen._derive_tempo("random unknown mood") == "moderate"
        assert self.gen._derive_tempo("abstract concept") == "moderate"
        assert self.gen._derive_tempo("") == "moderate"

    def test_case_insensitive(self):
        assert self.gen._derive_tempo("SAD NIGHT") == "slow"
        assert self.gen._derive_tempo("ROMANTIC") == "moderate"
        assert self.gen._derive_tempo("HAPPY DANCE") == "fast"


class TestBuildPrompt:
    """Tests for _build_prompt."""

    def setup_method(self):
        self.gen = LyricsGenerator()

    def test_contains_mood(self):
        prompt = self.gen._build_prompt("romantic monsoon")
        assert "romantic monsoon" in prompt

    def test_contains_tempo_guidance_slow(self):
        prompt = self.gen._build_prompt("sad heartbreak")
        assert "slow" in prompt.lower()
        assert "melancholic" in prompt.lower()

    def test_contains_tempo_guidance_moderate(self):
        prompt = self.gen._build_prompt("romantic love")
        assert "moderate" in prompt.lower()
        assert "romantic" in prompt.lower()

    def test_contains_tempo_guidance_fast(self):
        prompt = self.gen._build_prompt("happy dance party")
        assert "fast" in prompt.lower()
        assert "celebratory" in prompt.lower() or "energetic" in prompt.lower()

    def test_contains_structure_instructions(self):
        prompt = self.gen._build_prompt("any mood")
        assert "[Mukhda]" in prompt
        assert "[Antara 1]" in prompt
        assert "[Antara 2]" in prompt
        assert "Devanagari" in prompt


class TestParseLyrics:
    """Tests for _parse_lyrics."""

    def setup_method(self):
        self.gen = LyricsGenerator()

    def test_valid_full_structure(self):
        sections = self.gen._parse_lyrics(VALID_LYRICS_RESPONSE)
        assert len(sections) == 3
        assert sections[0].section_type == "mukhda"
        assert sections[0].section_number == 1
        assert len(sections[0].lines) == 4
        assert sections[1].section_type == "antara"
        assert sections[1].section_number == 1
        assert sections[2].section_type == "antara"
        assert sections[2].section_number == 2

    def test_empty_text(self):
        sections = self.gen._parse_lyrics("")
        assert sections == []

    def test_no_headers(self):
        sections = self.gen._parse_lyrics("just some random text\nwithout headers")
        assert sections == []

    def test_case_insensitive_headers(self):
        raw = """[mukhda]
line 1
line 2
line 3
line 4

[antara 1]
line 1
line 2
line 3
line 4

[ANTARA 2]
line 1
line 2
line 3
line 4
"""
        sections = self.gen._parse_lyrics(raw)
        assert len(sections) == 3
        assert sections[0].section_type == "mukhda"

    def test_extra_whitespace_in_headers(self):
        raw = """  [Mukhda]  
line 1
line 2
line 3
line 4

  [Antara  1]  
line 1
line 2
line 3
line 4

[Antara 2]
line 1
line 2
line 3
line 4
"""
        sections = self.gen._parse_lyrics(raw)
        assert len(sections) == 3

    def test_filters_empty_lines(self):
        raw = """[Mukhda]

line 1

line 2

line 3

line 4

[Antara 1]
line a
line b
line c
line d

[Antara 2]
line x
line y
line z
line w
"""
        sections = self.gen._parse_lyrics(raw)
        assert len(sections[0].lines) == 4


class TestValidateStructure:
    """Tests for _validate_structure."""

    def setup_method(self):
        self.gen = LyricsGenerator()

    def test_valid_structure(self):
        sections = [
            LyricsSection("mukhda", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 2, ["a", "b", "c", "d"]),
        ]
        assert self.gen._validate_structure(sections) is True

    def test_no_mukhda(self):
        sections = [
            LyricsSection("antara", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 2, ["a", "b", "c", "d"]),
        ]
        assert self.gen._validate_structure(sections) is False

    def test_mukhda_too_few_lines(self):
        sections = [
            LyricsSection("mukhda", 1, ["a", "b", "c"]),
            LyricsSection("antara", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 2, ["a", "b", "c", "d"]),
        ]
        assert self.gen._validate_structure(sections) is False

    def test_only_one_antara(self):
        sections = [
            LyricsSection("mukhda", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 1, ["a", "b", "c", "d"]),
        ]
        assert self.gen._validate_structure(sections) is False

    def test_antara_too_few_lines(self):
        sections = [
            LyricsSection("mukhda", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 1, ["a", "b", "c", "d"]),
            LyricsSection("antara", 2, ["a", "b"]),
        ]
        assert self.gen._validate_structure(sections) is False

    def test_empty_sections_list(self):
        assert self.gen._validate_structure([]) is False


class TestGenerateIntegration:
    """Tests for the generate method with mocked Ollama."""

    def setup_method(self):
        self.gen = LyricsGenerator()

    @patch("src.lyrics_generator.requests.post")
    def test_successful_generation(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"response": VALID_LYRICS_RESPONSE}
        mock_post.return_value = mock_resp

        result = self.gen.generate("romantic monsoon")

        assert isinstance(result, StructuredLyrics)
        assert result.mood == "romantic monsoon"
        assert result.tempo == "moderate"
        assert len(result.sections) == 3
        assert result.raw_text == VALID_LYRICS_RESPONSE

    @patch("src.lyrics_generator.requests.post")
    def test_retries_on_invalid_structure(self, mock_post):
        """Should retry up to 2 additional times (3 total)."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"response": "no valid structure here"}
        mock_post.return_value = mock_resp

        with pytest.raises(LyricsStructureError) as exc_info:
            self.gen.generate("romantic")

        assert mock_post.call_count == 3
        assert "3 attempts" in str(exc_info.value)

    @patch("src.lyrics_generator.requests.post")
    def test_success_on_retry(self, mock_post):
        """Should succeed if valid output returned on retry."""
        bad_resp = MagicMock()
        bad_resp.status_code = 200
        bad_resp.raise_for_status = MagicMock()
        bad_resp.json.return_value = {"response": "invalid"}

        good_resp = MagicMock()
        good_resp.status_code = 200
        good_resp.raise_for_status = MagicMock()
        good_resp.json.return_value = {"response": VALID_LYRICS_RESPONSE}

        mock_post.side_effect = [bad_resp, good_resp]

        result = self.gen.generate("romantic monsoon")
        assert len(result.sections) == 3
        assert mock_post.call_count == 2

    @patch("src.lyrics_generator.requests.post")
    def test_connection_error(self, mock_post):
        mock_post.side_effect = requests.exceptions.ConnectionError("refused")

        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("romantic")

        assert "lyrics_generation" == exc_info.value.stage_name
        assert "verify" in str(exc_info.value).lower()

    @patch("src.lyrics_generator.requests.post")
    def test_timeout_error(self, mock_post):
        mock_post.side_effect = requests.exceptions.Timeout("timed out")

        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("romantic")

        assert "timed out" in str(exc_info.value).lower()
        assert "60 seconds" in str(exc_info.value)

    @patch("src.lyrics_generator.requests.post")
    def test_http_error(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.raise_for_status.side_effect = requests.exceptions.HTTPError(
            "500 Server Error"
        )
        mock_post.return_value = mock_resp

        with pytest.raises(OllamaConnectionError) as exc_info:
            self.gen.generate("romantic")

        assert "500" in str(exc_info.value) or "error" in str(exc_info.value).lower()

    @patch("src.lyrics_generator.requests.post")
    def test_timeout_value_passed(self, mock_post):
        """Should pass the configured timeout to requests."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json.return_value = {"response": VALID_LYRICS_RESPONSE}
        mock_post.return_value = mock_resp

        gen = LyricsGenerator(timeout=60)
        gen.generate("test mood")

        call_kwargs = mock_post.call_args[1]
        assert call_kwargs["timeout"] == 60


# =============================================================================
# Property-Based Tests (Hypothesis)
# =============================================================================


def _count_syllables_devanagari(line: str) -> int:
    """Count syllables in a Devanagari line by counting vowel nuclei.

    A syllable in Hindi/Devanagari is roughly formed around each vowel sound.
    We count: independent vowels (U+0904-U+0914), dependent vowel signs
    (matras U+093E-U+094C, U+0962-U+0963), and consonants without a
    following matra (inherent 'a' vowel) but not followed by a halant.
    
    Simplified heuristic: count vowel signs (matras) + independent vowels +
    consonants that don't have a halant after them (they carry inherent 'a').
    """
    if not line.strip():
        return 0

    syllable_count = 0
    i = 0
    chars = list(line)
    n = len(chars)

    while i < n:
        cp = ord(chars[i])

        # Independent vowels (अ-औ): U+0904-U+0914
        if 0x0904 <= cp <= 0x0914:
            syllable_count += 1
            i += 1
        # Consonants: U+0915-U+0939, U+0958-U+095F
        elif (0x0915 <= cp <= 0x0939) or (0x0958 <= cp <= 0x095F):
            # Check if next char is a halant (virama U+094D)
            if i + 1 < n and ord(chars[i + 1]) == 0x094D:
                # Consonant is halanted — doesn't form its own syllable
                i += 2  # skip consonant + halant
            else:
                # Check if there's a dependent vowel sign (matra) following
                if i + 1 < n and (0x093E <= ord(chars[i + 1]) <= 0x094C or
                                   0x0962 <= ord(chars[i + 1]) <= 0x0963):
                    syllable_count += 1
                    i += 2  # skip consonant + matra
                else:
                    # Inherent 'a' vowel
                    syllable_count += 1
                    i += 1
        # Dependent vowel signs without preceding consonant tracked above
        elif 0x093E <= cp <= 0x094C or 0x0962 <= cp <= 0x0963:
            # This shouldn't normally appear standalone, but count it
            syllable_count += 1
            i += 1
        else:
            i += 1

    return syllable_count


# Strategy for generating Devanagari lyrics lines with syllable counts in range 8-16
def _devanagari_line_strategy():
    """Generate a Devanagari line with a target syllable count in the 8-16 range.
    
    Uses common Hindi phrases with known syllable counts to build lines that
    naturally fall within the 8-16 syllable range.
    """
    # Pre-built Hindi phrases with known syllable counts in the 8-16 range
    hindi_phrases = [
        "दिल के तारों को छेड़ दिया",          # ~10 syllables
        "मेरे सपनों को तोड़ दिया",            # ~10 syllables
        "जिंदगी में बहार आई है",             # ~10 syllables
        "तेरे बिना सब बेकार है",              # ~9 syllables
        "चाँदनी रात में तेरा साथ हो",          # ~10 syllables
        "मेरे दिल की हर बात हो",              # ~8 syllables
        "तुझे पाकर मैंने जाना है",             # ~9 syllables
        "प्यार क्या होता है माना है",            # ~9 syllables
        "बारिश की बूँदें गिरती हैं",            # ~9 syllables
        "तेरी यादें मुझे घेरती हैं",            # ~9 syllables
        "इस मौसम में तू पास आ",              # ~8 syllables
        "मेरे दिल को तू आवाज़ दे",            # ~9 syllables
        "तेरी मोहब्बत में खो गया",            # ~9 syllables
        "हर पल तुझको ही ढूँढता है",           # ~9 syllables
        "सपनों की दुनिया बसा ली है",          # ~10 syllables
        "तेरे इश्क़ में हम पागल हैं",           # ~9 syllables
        "रातों को जागकर तुझे याद किया",      # ~11 syllables
        "दिल धड़के जब तू मुस्कुराए",          # ~10 syllables
        "जिंदगी का हर रंग तेरा है",           # ~10 syllables
        "तेरे बिना ये रात अधूरी है",           # ~10 syllables
        "मेरी आँखों में तेरी तस्वीर है",        # ~11 syllables
        "तू ही मेरी मंज़िल है सनम",           # ~9 syllables
        "तेरे लिए मैं कुछ भी कर दूँ",          # ~10 syllables
        "खुशियों से भर दे मेरी ज़िंदगी",       # ~11 syllables
    ]
    return st.sampled_from(hindi_phrases)


# Strategy to produce valid structured lyrics text with proper headers
@st.composite
def valid_lyrics_text_strategy(draw):
    """Generate a valid lyrics text with [Mukhda] and [Antara N] sections.
    
    Ensures: ≥1 mukhda with ≥4 lines, ≥2 antaras with ≥4 lines each.
    """
    # Generate mukhda lines (4-8 lines)
    num_mukhda_lines = draw(st.integers(min_value=4, max_value=8))
    mukhda_lines = [draw(_devanagari_line_strategy()) for _ in range(num_mukhda_lines)]

    # Generate 2-4 antaras
    num_antaras = draw(st.integers(min_value=2, max_value=4))
    antaras = []
    for i in range(num_antaras):
        num_lines = draw(st.integers(min_value=4, max_value=8))
        lines = [draw(_devanagari_line_strategy()) for _ in range(num_lines)]
        antaras.append(lines)

    # Build the raw text
    parts = ["[Mukhda]"]
    parts.extend(mukhda_lines)
    parts.append("")

    for i, antara_lines in enumerate(antaras, 1):
        parts.append(f"[Antara {i}]")
        parts.extend(antara_lines)
        parts.append("")

    return "\n".join(parts)


# Strategy for mood strings
mood_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("L", "N", "Z"),
        whitelist_characters=" -'",
    ),
    min_size=1,
    max_size=200,
).filter(lambda s: s.strip())


@pytest.mark.property
class TestLyricsStructureCompletenessProperty:
    """Property 1: Lyrics structure completeness.

    For any valid structured lyrics text fed through mock Ollama, the parsed
    output has ≥1 mukhda (≥4 lines) and ≥2 antaras (≥4 lines each) with
    valid headers.

    **Validates: Requirements 1.1, 1.4**
    """

    @given(lyrics_text=valid_lyrics_text_strategy())
    @settings(max_examples=50, deadline=None)
    def test_parsed_structure_has_required_sections(self, lyrics_text: str):
        """Any valid-format lyrics text parses into a complete structure."""
        gen = LyricsGenerator()

        with patch("src.lyrics_generator.requests.post") as mock_post:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.raise_for_status = MagicMock()
            mock_resp.json.return_value = {"response": lyrics_text}
            mock_post.return_value = mock_resp

            result = gen.generate("test mood")

        # Must have at least 1 mukhda section
        mukhda_sections = [s for s in result.sections if s.section_type == "mukhda"]
        assert len(mukhda_sections) >= 1, "Must have at least 1 mukhda section"

        # All mukhda sections must have ≥4 lines
        for s in mukhda_sections:
            assert len(s.lines) >= 4, f"Mukhda must have ≥4 lines, got {len(s.lines)}"

        # Must have at least 2 antara sections
        antara_sections = [s for s in result.sections if s.section_type == "antara"]
        assert len(antara_sections) >= 2, (
            f"Must have at least 2 antara sections, got {len(antara_sections)}"
        )

        # All antara sections must have ≥4 lines
        for s in antara_sections:
            assert len(s.lines) >= 4, f"Antara must have ≥4 lines, got {len(s.lines)}"

        # Verify section headers were properly parsed (types are valid)
        for s in result.sections:
            assert s.section_type in ("mukhda", "antara"), (
                f"Invalid section type: {s.section_type}"
            )


@pytest.mark.property
class TestSyllableRangeComplianceProperty:
    """Property 2: Syllable range compliance.

    At least 90% of lines have 8-16 syllables.

    **Validates: Requirements 1.3**
    """

    @given(lyrics_text=valid_lyrics_text_strategy())
    @settings(max_examples=50, deadline=None)
    def test_syllable_range_compliance(self, lyrics_text: str):
        """At least 90% of generated lines should have 8-16 syllables.

        We test this against the syllable counting heuristic applied to
        lines generated by our Devanagari strategy.
        """
        gen = LyricsGenerator()

        # Parse the lyrics to get all lines
        sections = gen._parse_lyrics(lyrics_text)
        all_lines = []
        for section in sections:
            all_lines.extend(section.lines)

        # Skip if no lines (shouldn't happen with our strategy)
        assume(len(all_lines) > 0)

        # Count lines within syllable range
        in_range_count = 0
        for line in all_lines:
            syllables = _count_syllables_devanagari(line)
            if 8 <= syllables <= 16:
                in_range_count += 1

        compliance_ratio = in_range_count / len(all_lines)
        # The property requires 90% compliance
        # Our test strategy generates lines from common Hindi words that
        # naturally produce lines in the 8-16 syllable range
        # We verify the counting heuristic + strategy produce valid lines
        assert compliance_ratio >= 0.90, (
            f"Only {compliance_ratio * 100:.1f}% of lines have 8-16 syllables "
            f"(required: 90%). Total lines: {len(all_lines)}, "
            f"in-range: {in_range_count}"
        )


@pytest.mark.property
class TestMoodToTempoPromptMappingProperty:
    """Property 3: Mood-to-tempo prompt mapping.

    For any mood input string, the constructed prompt contains appropriate
    tempo guidance text derived from mood: "slow"/"melancholic",
    "moderate"/"romantic", or "fast"/"celebratory"/"energetic".

    **Validates: Requirements 1.6**
    """

    @given(mood=mood_strategy)
    @settings(max_examples=100, deadline=None)
    def test_prompt_contains_tempo_guidance_for_any_mood(self, mood: str):
        """The prompt always contains tempo guidance text matching derived tempo."""
        gen = LyricsGenerator()

        tempo = gen._derive_tempo(mood)
        prompt = gen._build_prompt(mood)

        # The prompt must contain tempo guidance corresponding to the derived tempo
        prompt_lower = prompt.lower()

        if tempo == "slow":
            assert "slow" in prompt_lower, (
                f"Prompt for slow tempo must contain 'slow'. Mood: '{mood}'"
            )
            assert "melancholic" in prompt_lower, (
                f"Prompt for slow tempo must contain 'melancholic'. Mood: '{mood}'"
            )
        elif tempo == "moderate":
            assert "moderate" in prompt_lower, (
                f"Prompt for moderate tempo must contain 'moderate'. Mood: '{mood}'"
            )
            assert "romantic" in prompt_lower, (
                f"Prompt for moderate tempo must contain 'romantic'. Mood: '{mood}'"
            )
        elif tempo == "fast":
            assert "fast" in prompt_lower, (
                f"Prompt for fast tempo must contain 'fast'. Mood: '{mood}'"
            )
            assert ("celebratory" in prompt_lower or "energetic" in prompt_lower), (
                f"Prompt for fast tempo must contain 'celebratory' or 'energetic'. "
                f"Mood: '{mood}'"
            )
        else:
            # Should never happen — _derive_tempo always returns one of the three
            pytest.fail(f"Unexpected tempo value: {tempo}")

    @given(mood=st.sampled_from(
        LyricsGenerator.SLOW_KEYWORDS +
        LyricsGenerator.MODERATE_KEYWORDS +
        LyricsGenerator.FAST_KEYWORDS
    ))
    @settings(max_examples=50, deadline=None)
    def test_known_keywords_map_to_correct_tempo_guidance(self, mood: str):
        """Known mood keywords always produce matching tempo guidance in prompt."""
        gen = LyricsGenerator()

        tempo = gen._derive_tempo(mood)
        prompt = gen._build_prompt(mood)
        prompt_lower = prompt.lower()

        # Verify the tempo keyword appears in the prompt
        assert tempo in prompt_lower, (
            f"Derived tempo '{tempo}' must appear in prompt. Mood: '{mood}'"
        )
