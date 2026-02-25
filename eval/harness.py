#!/usr/bin/env python3
"""Gurmukhi-safe WER/CER evaluation harness.

Uses jiwer 4.0 with a custom normalization pipeline that preserves
all Gurmukhi Unicode characters (U+0A00-U+0A7F) while stripping
ASCII punctuation and Latin characters.

IMPORTANT: Never use jiwer.RemovePunctuation() for Punjabi text --
it strips Gurmukhi vowel marks (matras, category Mn).
Use SubstituteRegexes with a Gurmukhi whitelist instead.
"""
import re
import unicodedata
import jiwer


def _normalize_gurmukhi(text: str) -> str:
    """NFC-normalize and strip non-Gurmukhi content from a Punjabi string.

    Preserves all characters in U+0A00-U+0A7F (Gurmukhi Unicode block),
    including vowel marks (matras), bindis, and virama.
    Strips ASCII punctuation, digits, and Latin characters.

    Args:
        text: Raw Punjabi string (reference or hypothesis transcript)

    Returns:
        Normalized Gurmukhi string, whitespace-trimmed.
    """
    text = unicodedata.normalize("NFC", text)
    # Whitelist: keep only Gurmukhi block characters and whitespace
    text = re.sub(r"[^\u0A00-\u0A7F\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# jiwer Compose transforms for word-level WER
gurmukhi_transform = jiwer.Compose([
    jiwer.SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

# jiwer Compose transforms for character-level CER
gurmukhi_char_transform = jiwer.Compose([
    jiwer.SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfChars(),
])


def compute_wer_cer(references: list[str], hypotheses: list[str]) -> dict:
    """Compute WER and CER with Gurmukhi-safe normalization.

    Args:
        references: List of ground-truth Punjabi sentences.
        hypotheses: List of model-predicted Punjabi sentences.
                    Must be same length as references.

    Returns:
        dict with keys:
            "wer" (float): Word Error Rate [0.0, inf)
            "cer" (float): Character Error Rate [0.0, inf)
    """
    wer_result = jiwer.process_words(
        references,
        hypotheses,
        reference_transform=gurmukhi_transform,
        hypothesis_transform=gurmukhi_transform,
    )
    cer_result = jiwer.process_characters(
        references,
        hypotheses,
        reference_transform=gurmukhi_char_transform,
        hypothesis_transform=gurmukhi_char_transform,
    )
    return {
        "wer": float(wer_result.wer),
        "cer": float(cer_result.cer),
    }
