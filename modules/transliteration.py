
import re
import unicodedata
from functools import lru_cache

import numpy as np


# =========================================================
# 1. SUPPORTED LANGUAGES
# =========================================================

SUPPORTED_LANGUAGES = {
    "te": "Telugu",
    "hi": "Hindi",
    "kn": "Kannada"
}


# =========================================================
# 2. ARPABET TO ITRANS MAPPING
# =========================================================

ARPABET_ITRANS = {

    # Vowels
    "AA": "aa",
    "AE": "a",
    "AH": "a",
    "AO": "aa",
    "AW": "au",
    "AY": "ai",
    "EH": "e",
    "ER": "ar",
    "EY": "e",
    "IH": "i",
    "IY": "ii",
    "OW": "o",
    "OY": "oi",
    "UH": "u",
    "UW": "uu",

    # Consonants
    "B": "b",
    "CH": "ch",
    "D": "d",
    "DH": "dh",
    "F": "ph",
    "G": "g",
    "HH": "h",
    "JH": "jh",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ng",
    "P": "p",
    "R": "r",
    "S": "s",
    "SH": "sh",
    "T": "t",
    "TH": "th",
    "V": "v",
    "W": "v",
    "Y": "y",
    "Z": "z",
    "ZH": "j",

    # Additional ARPABET symbols
    "DX": "d",
    "EL": "l",
    "EM": "m",
    "EN": "n",
    "NX": "n",
    "Q": ""
}


# =========================================================
# 3. PUNCTUATION
# =========================================================

PUNCTUATION = set(
    ".,!?;:'\"-()[]{}…/\\"
)


# =========================================================
# 4. LOAD ENGLISH G2P MODEL
# =========================================================

@lru_cache(maxsize=1)
def _get_g2p():
    """
    Load and cache English Grapheme-to-Phoneme model.
    """

    try:
        from g2p_en import G2p

        return G2p()

    except ImportError as exc:
        raise RuntimeError(
            "Missing G2P dependency. Install using:\n"
            "pip install g2p_en indic-transliteration"
        ) from exc

    except Exception as exc:
        raise RuntimeError(
            "Could not initialize G2P model. "
            "Check g2p_en and its NLTK dependencies."
        ) from exc


# =========================================================
# 5. LOAD INDIC SCRIPT
# =========================================================

@lru_cache(maxsize=3)
def _get_script(target):
    """
    Return the selected Indic script.
    """

    try:
        from indic_transliteration import sanscript

    except ImportError as exc:
        raise RuntimeError(
            "Install indic-transliteration using:\n"
            "pip install indic-transliteration"
        ) from exc

    scripts = {
        "te": sanscript.TELUGU,
        "hi": sanscript.DEVANAGARI,
        "kn": sanscript.KANNADA
    }

    if target not in scripts:
        raise ValueError(
            "Supported languages: Telugu (te), Hindi (hi), Kannada (kn)."
        )

    return scripts[target]


# =========================================================
# 6. PHONEME CONVERSION
# =========================================================

def _convert_phonemes(phones):
    """
    Convert ARPABET phonemes into ITRANS notation.
    """

    if not isinstance(phones, (list, tuple)):
        raise TypeError("Phonemes must be a list or tuple.")

    output = []

    for phone in phones:

        if not isinstance(phone, str):
            raise ValueError(
                "Invalid phoneme returned by G2P."
            )

        if phone == " ":
            output.append(" ")
            continue

        if phone in PUNCTUATION:
            output.append(phone)
            continue

        # Remove ARPABET stress markers.
        symbol = re.sub(r"[012]$", "", phone.upper())

        if not symbol:
            continue

        if symbol not in ARPABET_ITRANS:
            raise ValueError(
                f"Unsupported ARPABET phoneme: {phone}"
            )

        output.append(ARPABET_ITRANS[symbol])

    return "".join(output)


# =========================================================
# 7. INDIC SCRIPT CONVERSION
# =========================================================

def script_transliterate(text, script):
    """
    Convert ITRANS notation into the selected Indic script.
    """

    from indic_transliteration import sanscript

    return sanscript.transliterate(
        text,
        sanscript.ITRANS,
        script
    )


# =========================================================
# 8. MAIN TRANSLITERATION FUNCTION
# =========================================================

def transliterate_english(text: str, target: str) -> str:
    """
    Convert English pronunciation into Telugu, Hindi or Kannada script.

    This is phonetic transliteration, NOT translation.

    Args:
        text: English input text.
        target: 'te', 'hi' or 'kn'.

    Returns:
        Transliterated text in the selected Indic script.
    """

    # Validate text
    if not isinstance(text, str):
        raise TypeError(
            "Input text must be a string."
        )

    # Validate target language
    if not isinstance(target, str):
        raise TypeError(
            "Target language must be a string."
        )

    target = target.lower().strip()

    if target not in SUPPORTED_LANGUAGES:
        raise ValueError(
            "Supported targets: te (Telugu), "
            "hi (Hindi), kn (Kannada)."
        )

    # Normalize input
    text = unicodedata.normalize(
        "NFKC",
        text
    ).strip()

    if not text:
        return ""

    # Prevent excessively large inputs.
    if len(text) > 5000:
        raise ValueError(
            "Input text is too long. Maximum length is 5000 characters."
        )

    # Preserve non-English whitespace-only input.
    if not text.strip():
        return ""

    # Load cached models
    g2p = _get_g2p()
    script = _get_script(target)

    try:

        # Step 1: English text to ARPABET
        phones = g2p(text)

        if not phones:
            raise RuntimeError(
                "G2P returned no pronunciation information."
            )

        # Step 2: ARPABET to ITRANS
        itrans_text = _convert_phonemes(phones)

        if not itrans_text.strip():
            raise RuntimeError(
                "Could not generate phonetic representation."
            )

        # Step 3: ITRANS to Indic script
        result = script_transliterate(
            itrans_text,
            script
        )

        # Step 4: Unicode normalization
        result = unicodedata.normalize(
            "NFC",
            result
        )

        # Step 5: Clean punctuation spacing
        result = re.sub(
            r"\s+([.,!?;:])",
            r"\1",
            result
        )

        # Remove repeated spaces
        result = re.sub(
            r"[ \t]+",
            " ",
            result
        )

        return result.strip()

    except Exception as exc:

        raise RuntimeError(
            f"{SUPPORTED_LANGUAGES[target]} transliteration failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


# =========================================================
# 9. LANGUAGE INFORMATION
# =========================================================

def get_supported_languages():
    """
    Return supported transliteration languages.
    """

    return SUPPORTED_LANGUAGES.copy()
