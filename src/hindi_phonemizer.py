"""Hindi/Devanagari to phoneme conversion for GPT-SoVITS.

Converts Hindi text in Devanagari script to a Romanized phoneme representation
compatible with GPT-SoVITS's text frontend. Uses ITRANS/ISO 15919 based
transliteration to bridge between Devanagari and the supported phoneme set.

Since GPT-SoVITS doesn't include a native Hindi text frontend, this module
maps Devanagari characters (U+0900-U+097F) to their closest ASCII phoneme
equivalents for use with the English frontend.
"""

import re


class HindiPhonemizer:
    """Converts Hindi/Devanagari text to phonemes for GPT-SoVITS.

    Strategy: Map Devanagari characters to their closest Romanized phonemes,
    then pass through GPT-SoVITS's English phoneme pipeline.
    Uses transliteration (ITRANS/ISO 15919 based) to bridge the gap.
    """

    # Devanagari Unicode range: U+0900 to U+097F
    DEVANAGARI_RANGE = range(0x0900, 0x0980)

    # Halant/Virama character suppresses inherent vowel
    HALANT = '\u094D'

    def __init__(self):
        """Initialize the phonemizer with Devanagari-to-phoneme mapping."""
        self._mapping = {}
        self._vowel_signs = {}
        self._build_mapping()

    def phonemize(self, text: str) -> str:
        """
        Convert Devanagari text to phoneme string for GPT-SoVITS.

        Uses a two-pass approach:
        1. Transliterate all characters (halant removes 'a', matras replace 'a')
        2. Apply schwa deletion at word-final positions for multi-syllable words

        Args:
            text: Hindi text in Devanagari script

        Returns:
            Romanized/phonemized text suitable for GPT-SoVITS.
            Output contains only ASCII alphanumeric, spaces, and standard punctuation.
        """
        # We process "words" — sequences of Devanagari characters between
        # non-Devanagari characters. Each word is transliterated then schwa-deleted.
        result = []
        i = 0

        # Track per-word: list of (transliterated_piece, is_consonant_with_inherent_a, has_vowel_sound)
        # has_vowel_sound: True if this piece contributes a syllable nucleus
        word_pieces = []

        while i < len(text):
            char = text[i]
            code_point = ord(char)

            if code_point in self.DEVANAGARI_RANGE:
                # Handle halant (virama) - suppresses inherent vowel of preceding consonant
                if char == self.HALANT:
                    # Remove trailing inherent 'a' from last piece if it was a consonant
                    if word_pieces and word_pieces[-1][1]:
                        piece = word_pieces[-1][0]
                        if piece.endswith('a'):
                            # Mark as no longer having a vowel sound
                            word_pieces[-1] = (piece[:-1], False, False)
                    i += 1
                    continue

                # Check if it's a vowel sign (matra)
                if char in self._vowel_signs:
                    # Matra replaces the inherent 'a' of the preceding consonant
                    if word_pieces and word_pieces[-1][1]:
                        piece = word_pieces[-1][0]
                        if piece.endswith('a'):
                            word_pieces[-1] = (piece[:-1], False, False)
                    # Matra is a vowel sound
                    word_pieces.append((self._vowel_signs[char], False, True))
                    i += 1
                    continue

                # Regular mapped character (consonant or vowel or numeral or punctuation)
                transliterated = self._transliterate(char)
                is_consonant = self._is_consonant(char)

                # Treat Devanagari punctuation (danda, double danda, etc.) as word boundary
                if char in ('\u0964', '\u0965', '\u0970'):
                    # Flush word before punctuation
                    if word_pieces:
                        result.append(self._flush_word(word_pieces))
                        word_pieces = []
                    result.append(transliterated)
                else:
                    # Consonants have inherent 'a' (vowel sound)
                    # Independent vowels are vowel sounds
                    # Numerals and other marks are not vowel sounds
                    is_vowel = is_consonant or self._is_independent_vowel(char)
                    word_pieces.append((transliterated, is_consonant, is_vowel))
            else:
                # Non-Devanagari character: flush current word with schwa deletion
                if word_pieces:
                    result.append(self._flush_word(word_pieces))
                    word_pieces = []

                # Pass through if valid ASCII, strip otherwise
                if 32 <= code_point <= 126:
                    result.append(char)
                # else: strip non-ASCII, non-Devanagari characters

            i += 1

        # Flush remaining word
        if word_pieces:
            result.append(self._flush_word(word_pieces))

        output = ''.join(result)

        # Clean up: collapse multiple spaces, strip leading/trailing whitespace
        output = re.sub(r' +', ' ', output).strip()

        # Final safety: ensure only ASCII alphanumeric, spaces, and standard punctuation
        output = re.sub(r'[^\x20-\x7E]', '', output)

        return output

    def _flush_word(self, pieces: list) -> str:
        """Apply schwa deletion to a transliterated word and return the string.

        Hindi schwa deletion rule: The inherent 'a' of the last consonant in a
        word is dropped when the word has more than one syllable nucleus (vowel sound).
        Single-syllable words (like 'क' = 'ka') keep the inherent vowel.

        Args:
            pieces: List of (transliterated_str, is_consonant_with_inherent_a, has_vowel_sound) tuples

        Returns:
            The joined word string with appropriate schwa deletion applied.
        """
        if not pieces:
            return ''

        # Count vowel sounds (syllable nuclei) in the word
        vowel_count = sum(1 for _, _, has_vowel in pieces if has_vowel)

        # Apply schwa deletion: drop final consonant's inherent 'a' if word is multi-syllable
        if vowel_count > 1 and pieces[-1][1]:
            piece_str = pieces[-1][0]
            if piece_str.endswith('a'):
                pieces[-1] = (piece_str[:-1], False, False)

        return ''.join(p[0] for p in pieces)

    def _is_consonant(self, char: str) -> bool:
        """Check if a Devanagari character is a consonant (has inherent 'a').

        Consonants are in the range U+0915 to U+0939, plus nukta variants
        U+0958 to U+095F.
        """
        cp = ord(char)
        return (0x0915 <= cp <= 0x0939) or (0x0958 <= cp <= 0x095F)

    def _is_independent_vowel(self, char: str) -> bool:
        """Check if a Devanagari character is an independent vowel.

        Independent vowels are in the range U+0904 to U+0914.
        """
        cp = ord(char)
        return 0x0904 <= cp <= 0x0914

    def contains_devanagari(self, text: str) -> bool:
        """
        Check if text contains any Devanagari characters.

        Args:
            text: Input text to check

        Returns:
            True if text contains at least one Devanagari character
        """
        return any(ord(ch) in self.DEVANAGARI_RANGE for ch in text)

    def _build_mapping(self) -> None:
        """Build the Devanagari character to phoneme mapping table.

        Covers:
        - Independent vowels (अ-औ, etc.)
        - Consonants (क-ह) with inherent 'a'
        - Vowel signs / matras (ा-ौ, etc.)
        - Anusvara, Visarga, Chandrabindu
        - Devanagari numerals (०-९)
        - Nukta variants
        """
        # Independent vowels
        self._mapping.update({
            '\u0901': 'n',      # Chandrabindu (nasalization)
            '\u0902': 'n',      # Anusvara
            '\u0903': 'h',      # Visarga
            '\u0904': 'a',      # Short A (rare)
            '\u0905': 'a',      # अ
            '\u0906': 'aa',     # आ
            '\u0907': 'i',      # इ
            '\u0908': 'ee',     # ई
            '\u0909': 'u',      # उ
            '\u090A': 'oo',     # ऊ
            '\u090B': 'ri',     # ऋ
            '\u090C': 'lri',    # ऌ (rare)
            '\u090D': 'e',      # ऍ (candra E)
            '\u090E': 'e',      # ऎ (short E, rare)
            '\u090F': 'e',      # ए
            '\u0910': 'ai',     # ऐ
            '\u0911': 'o',      # ऑ (candra O)
            '\u0912': 'o',      # ऒ (short O, rare)
            '\u0913': 'o',      # ओ
            '\u0914': 'au',     # औ
        })

        # Consonants (with inherent 'a' vowel)
        self._mapping.update({
            '\u0915': 'ka',     # क
            '\u0916': 'kha',    # ख
            '\u0917': 'ga',     # ग
            '\u0918': 'gha',    # घ
            '\u0919': 'nga',    # ङ
            '\u091A': 'cha',    # च
            '\u091B': 'chha',   # छ
            '\u091C': 'ja',     # ज
            '\u091D': 'jha',    # झ
            '\u091E': 'nya',    # ञ
            '\u091F': 'ta',     # ट (retroflex)
            '\u0920': 'tha',    # ठ (retroflex)
            '\u0921': 'da',     # ड (retroflex)
            '\u0922': 'dha',    # ढ (retroflex)
            '\u0923': 'na',     # ण (retroflex)
            '\u0924': 'ta',     # त (dental)
            '\u0925': 'tha',    # थ (dental)
            '\u0926': 'da',     # द (dental)
            '\u0927': 'dha',    # ध (dental)
            '\u0928': 'na',     # न
            '\u0929': 'na',     # ऩ (nukta n, rare)
            '\u092A': 'pa',     # प
            '\u092B': 'pha',    # फ
            '\u092C': 'ba',     # ब
            '\u092D': 'bha',    # भ
            '\u092E': 'ma',     # म
            '\u092F': 'ya',     # य
            '\u0930': 'ra',     # र
            '\u0931': 'ra',     # ऱ (nukta r, rare)
            '\u0932': 'la',     # ल
            '\u0933': 'la',     # ळ
            '\u0934': 'la',     # ऴ (rare)
            '\u0935': 'va',     # व
            '\u0936': 'sha',    # श
            '\u0937': 'sha',    # ष (retroflex sh)
            '\u0938': 'sa',     # स
            '\u0939': 'ha',     # ह
        })

        # Nukta variants (Urdu/Persian sounds used in Hindi)
        self._mapping.update({
            '\u0958': 'qa',     # क़
            '\u0959': 'kha',    # ख़
            '\u095A': 'ga',     # ग़
            '\u095B': 'za',     # ज़
            '\u095C': 'da',     # ड़
            '\u095D': 'dha',    # ढ़
            '\u095E': 'fa',     # फ़
            '\u095F': 'ya',     # य़
        })

        # Vowel signs (matras) - replace the inherent 'a'
        self._vowel_signs = {
            '\u093A': 'e',      # ऺ (rare)
            '\u093B': 'u',      # ऻ (rare)
            '\u093E': 'aa',     # ा
            '\u093F': 'i',      # ि
            '\u0940': 'ee',     # ी
            '\u0941': 'u',      # ु
            '\u0942': 'oo',     # ू
            '\u0943': 'ri',     # ृ
            '\u0944': 'ree',    # ॄ
            '\u0945': 'e',      # ॅ (candra E sign)
            '\u0946': 'e',      # ॆ (short E sign, rare)
            '\u0947': 'e',      # े
            '\u0948': 'ai',     # ै
            '\u0949': 'o',      # ॉ (candra O sign)
            '\u094A': 'o',      # ॊ (short O sign, rare)
            '\u094B': 'o',      # ो
            '\u094C': 'au',     # ौ
        }

        # Devanagari numerals
        self._mapping.update({
            '\u0966': '0',      # ०
            '\u0967': '1',      # १
            '\u0968': '2',      # २
            '\u0969': '3',      # ३
            '\u096A': '4',      # ४
            '\u096B': '5',      # ५
            '\u096C': '6',      # ६
            '\u096D': '7',      # ७
            '\u096E': '8',      # ८
            '\u096F': '9',      # ९
        })

        # Other marks and punctuation
        self._mapping.update({
            '\u0964': '.',      # Danda (full stop)
            '\u0965': '.',      # Double danda
            '\u0970': '.',      # Abbreviation sign
            '\u0971': '',       # High spacing dot (rare)
            '\u093C': '',       # Nukta (modifies preceding consonant, handled via nukta variants)
            '\u093D': '',       # Avagraha (rare, elision marker)
        })

    def _transliterate(self, char: str) -> str:
        """Convert a single Devanagari character to its phoneme representation.

        Args:
            char: A single Devanagari character

        Returns:
            The romanized phoneme string for the character,
            or empty string if not mapped.
        """
        return self._mapping.get(char, '')
