"""Tests for Gurmukhi-safe normalization in eval/harness.py.
Run: pytest tests/test_normalize_text.py -v
"""
import pytest
from eval.harness import _normalize_gurmukhi, compute_wer_cer


def test_gurmukhi_vowel_matra_preserved():
    """The matra ੀ (U+0A40) must survive normalization."""
    sample = "ਪੰਜਾਬੀ"
    result = _normalize_gurmukhi(sample)
    assert "\u0A40" in result, f"Matra U+0A40 was stripped: {repr(result)}"


def test_gurmukhi_bindi_preserved():
    """The bindi ਂ (U+0A02) must survive normalization."""
    # ਸਾਂਝ contains GURMUKHI SIGN BINDI (U+0A02)
    sample = "ਸਾਂਝ"
    result = _normalize_gurmukhi(sample)
    assert "\u0A02" in result, f"Bindi U+0A02 was stripped: {repr(result)}"


def test_ascii_punctuation_stripped():
    """Commas, periods, exclamation marks are stripped."""
    sample = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਜੀ!"
    result = _normalize_gurmukhi(sample)
    assert "," not in result
    assert "!" not in result


def test_latin_characters_stripped():
    """Latin ASCII letters are removed, Gurmukhi preserved."""
    sample = "hello ਸਤਿ"
    result = _normalize_gurmukhi(sample)
    assert "h" not in result and "e" not in result
    # Gurmukhi characters must still be present
    assert any("\u0A00" <= ch <= "\u0A7F" for ch in result)


def test_empty_string_returns_empty():
    """Empty string input returns empty string without error."""
    result = _normalize_gurmukhi("")
    assert result == ""


def test_whitespace_stripped():
    """Leading and trailing whitespace is removed."""
    result = _normalize_gurmukhi("  ਸਤਿ  ")
    assert result == result.strip()


def test_multiple_spaces_collapsed():
    """Multiple interior spaces are collapsed to a single space."""
    result = _normalize_gurmukhi("ਸਤ   ਸ੍ਰੀ")
    assert "  " not in result


def test_nfc_normalization_applied():
    """NFC normalization is applied — canonical composed form."""
    import unicodedata
    # Construct NFD form of a Gurmukhi character (decomposed)
    nfc_sample = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ"
    nfd_sample = unicodedata.normalize("NFD", nfc_sample)
    result_nfc = _normalize_gurmukhi(nfc_sample)
    result_nfd = _normalize_gurmukhi(nfd_sample)
    # Both inputs produce the same NFC output
    assert result_nfc == result_nfd


def test_compute_wer_cer_identical():
    """Identical reference and hypothesis → WER=0.0, CER=0.0."""
    refs = ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"]
    hyps = ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"]
    out = compute_wer_cer(refs, hyps)
    assert out["wer"] == 0.0, f"Expected WER=0.0, got {out['wer']}"
    assert out["cer"] == 0.0, f"Expected CER=0.0, got {out['cer']}"


def test_compute_wer_cer_partial_miss():
    """Partial hypothesis → WER and CER both > 0."""
    refs = ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"]
    hyps = ["ਸਤ ਸ੍ਰੀ"]
    out = compute_wer_cer(refs, hyps)
    assert out["wer"] > 0.0
    assert out["cer"] > 0.0


def test_compute_wer_cer_returns_dict_keys():
    """Return value has exactly 'wer' and 'cer' float keys."""
    out = compute_wer_cer(["ਸਤਿ"], ["ਸਤਿ"])
    assert "wer" in out
    assert "cer" in out
    assert isinstance(out["wer"], float)
    assert isinstance(out["cer"], float)
