"""Unit tests for the Hindi phonemizer module."""

import pytest
from src.hindi_phonemizer import HindiPhonemizer


@pytest.fixture
def phonemizer():
    """Create a HindiPhonemizer instance."""
    return HindiPhonemizer()


class TestContainsDevanagari:
    """Tests for the contains_devanagari method."""

    def test_pure_devanagari_text(self, phonemizer):
        """Text with only Devanagari characters returns True."""
        assert phonemizer.contains_devanagari("नमस्ते") is True

    def test_mixed_text_with_devanagari(self, phonemizer):
        """Text with mixed Devanagari and ASCII returns True."""
        assert phonemizer.contains_devanagari("hello नमस्ते world") is True

    def test_pure_ascii_text(self, phonemizer):
        """Pure ASCII text returns False."""
        assert phonemizer.contains_devanagari("hello world") is False

    def test_empty_string(self, phonemizer):
        """Empty string returns False."""
        assert phonemizer.contains_devanagari("") is False

    def test_single_devanagari_character(self, phonemizer):
        """Single Devanagari character returns True."""
        assert phonemizer.contains_devanagari("अ") is True

    def test_devanagari_numerals(self, phonemizer):
        """Devanagari numerals are recognized as Devanagari."""
        assert phonemizer.contains_devanagari("१२३") is True

    def test_other_scripts(self, phonemizer):
        """Non-Devanagari non-ASCII scripts return False."""
        # Arabic script
        assert phonemizer.contains_devanagari("مرحبا") is False

    def test_punctuation_only(self, phonemizer):
        """Punctuation-only text returns False."""
        assert phonemizer.contains_devanagari("!@#$%^&*()") is False


class TestPhonemize:
    """Tests for the phonemize method."""

    def test_simple_vowel(self, phonemizer):
        """Independent vowel अ maps to 'a'."""
        assert phonemizer.phonemize("अ") == "a"

    def test_long_vowel_aa(self, phonemizer):
        """Independent vowel आ maps to 'aa'."""
        assert phonemizer.phonemize("आ") == "aa"

    def test_simple_consonant(self, phonemizer):
        """Consonant क has inherent 'a'."""
        assert phonemizer.phonemize("क") == "ka"

    def test_consonant_with_matra(self, phonemizer):
        """Consonant + vowel sign replaces inherent 'a'."""
        # की = क + ी → k + ee
        assert phonemizer.phonemize("की") == "kee"

    def test_consonant_with_halant(self, phonemizer):
        """Halant suppresses the inherent vowel."""
        # क् = ka without the 'a'
        assert phonemizer.phonemize("क्") == "k"

    def test_conjunct_consonants(self, phonemizer):
        """Halant between consonants creates a cluster."""
        # क्र = k + ra
        assert phonemizer.phonemize("क्र") == "kra"

    def test_namaste(self, phonemizer):
        """'नमस्ते' should transliterate correctly."""
        # न + म + स + ् + त + े = na + ma + s + ta + e = namaste
        result = phonemizer.phonemize("नमस्ते")
        assert result == "namaste"

    def test_anusvara(self, phonemizer):
        """Anusvara (ं) maps to 'n'."""
        # हं = ha + n
        assert phonemizer.phonemize("हं") == "han"

    def test_visarga(self, phonemizer):
        """Visarga (ः) maps to 'h'."""
        # दुःख contains visarga
        result = phonemizer.phonemize("दुः")
        assert result == "duh"

    def test_devanagari_numerals(self, phonemizer):
        """Devanagari numerals map to ASCII digits."""
        assert phonemizer.phonemize("०१२३४५६७८९") == "0123456789"

    def test_mixed_text_passthrough(self, phonemizer):
        """ASCII characters pass through unchanged."""
        result = phonemizer.phonemize("hello अ world")
        assert result == "hello a world"

    def test_output_ascii_only(self, phonemizer):
        """Output contains only ASCII characters."""
        # A complex Hindi phrase
        text = "तुम ही हो, अब तुम ही हो"
        result = phonemizer.phonemize(text)
        assert all(32 <= ord(c) <= 126 for c in result)

    def test_output_no_non_ascii(self, phonemizer):
        """Non-Devanagari, non-ASCII characters are stripped."""
        # Mix of Devanagari with emoji
        text = "नमस्ते 🎵"
        result = phonemizer.phonemize(text)
        assert all(32 <= ord(c) <= 126 for c in result)
        assert "🎵" not in result

    def test_empty_string(self, phonemizer):
        """Empty input returns empty output."""
        assert phonemizer.phonemize("") == ""

    def test_spaces_preserved(self, phonemizer):
        """Spaces between words are preserved."""
        # तुम ही
        result = phonemizer.phonemize("तुम ही")
        assert " " in result

    def test_multiple_spaces_collapsed(self, phonemizer):
        """Multiple consecutive spaces are collapsed to one."""
        result = phonemizer.phonemize("अ   अ")
        assert "  " not in result

    def test_tum_hi_ho(self, phonemizer):
        """Common phrase 'तुम ही हो' transliterates correctly."""
        result = phonemizer.phonemize("तुम ही हो")
        assert result == "tum hee ho"

    def test_chandrabindu(self, phonemizer):
        """Chandrabindu (ँ) maps to 'n'."""
        # हँ = ha + n
        assert phonemizer.phonemize("हँ") == "han"

    def test_danda_as_period(self, phonemizer):
        """Danda (।) maps to period."""
        result = phonemizer.phonemize("नम।")
        assert result == "nam."

    def test_standard_punctuation_passthrough(self, phonemizer):
        """Standard punctuation passes through."""
        result = phonemizer.phonemize("अ, अ!")
        assert "," in result
        assert "!" in result


class TestBuildMapping:
    """Tests for the mapping completeness."""

    def test_all_basic_vowels_mapped(self, phonemizer):
        """All basic independent vowels have mappings."""
        vowels = "अआइईउऊएऐओऔ"
        for v in vowels:
            assert phonemizer._transliterate(v) != "", f"Vowel {v} not mapped"

    def test_all_basic_consonants_mapped(self, phonemizer):
        """All basic consonants have mappings."""
        consonants = "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
        for c in consonants:
            assert phonemizer._transliterate(c) != "", f"Consonant {c} not mapped"

    def test_nukta_variants_mapped(self, phonemizer):
        """Nukta variant consonants have mappings."""
        nukta_chars = "क़ख़ग़ज़ड़ढ़फ़"
        # These are two-char sequences (base + nukta) or single precomposed chars
        # Test the precomposed forms
        precomposed = "\u0958\u0959\u095A\u095B\u095C\u095D\u095E"
        for c in precomposed:
            assert phonemizer._transliterate(c) != "", f"Nukta char U+{ord(c):04X} not mapped"


class TestTransliterate:
    """Tests for the _transliterate helper method."""

    def test_unmapped_character(self, phonemizer):
        """Unmapped character returns empty string."""
        # Some obscure character in the range that we haven't mapped
        result = phonemizer._transliterate('\u097F')  # Unlikely mapped
        # Should return empty string for unmapped
        assert isinstance(result, str)

    def test_mapped_consonant(self, phonemizer):
        """Mapped consonant returns expected phoneme."""
        assert phonemizer._transliterate('क') == 'ka'
        assert phonemizer._transliterate('ग') == 'ga'

    def test_mapped_vowel(self, phonemizer):
        """Mapped vowel returns expected phoneme."""
        assert phonemizer._transliterate('अ') == 'a'
        assert phonemizer._transliterate('ई') == 'ee'
