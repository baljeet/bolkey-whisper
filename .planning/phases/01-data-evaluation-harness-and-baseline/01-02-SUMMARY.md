---
phase: 01-data-evaluation-harness-and-baseline
plan: "02"
subsystem: testing
tags: [jiwer, gurmukhi, punjabi, wer, cer, normalization, unicode, pytest, tdd]

# Dependency graph
requires: []
provides:
  - "eval/harness.py with _normalize_gurmukhi, gurmukhi_transform, gurmukhi_char_transform, compute_wer_cer"
  - "tests/test_normalize_text.py with 11 passing pytest tests"
  - "Gurmukhi-safe WER/CER evaluation harness using jiwer 4.0"
affects:
  - 01-03-baseline-wer
  - any plan computing WER or CER on Punjabi audio

# Tech tracking
tech-stack:
  added: [jiwer==4.0.0, rapidfuzz==3.14.3]
  patterns:
    - "Gurmukhi Unicode whitelist regex (U+0A00-U+0A7F) instead of jiwer.RemovePunctuation()"
    - "NFC normalization before regex filtering to ensure canonical form"
    - "jiwer.Compose pipeline separating word-level and char-level transforms"

key-files:
  created:
    - eval/harness.py
    - tests/test_normalize_text.py
  modified:
    - eval/__init__.py

key-decisions:
  - "Never use jiwer.RemovePunctuation() for Punjabi — it strips Gurmukhi vowel marks (matras, Unicode category Mn)"
  - "Use SubstituteRegexes with Gurmukhi whitelist [^\\u0A00-\\u0A7F\\s] to safely strip non-Gurmukhi while preserving matras and bindis"
  - "Separate gurmukhi_transform (ReduceToListOfListOfWords) and gurmukhi_char_transform (ReduceToListOfListOfChars) for WER vs CER"
  - "Fixed test_gurmukhi_bindi_preserved to use ਸਾਂਝ (contains actual U+0A02 BINDI); original sample ਪੰਜਾਬੀ uses U+0A70 TIPPI, not BINDI"

patterns-established:
  - "All WER/CER evaluation throughout the project uses compute_wer_cer() from eval.harness"
  - "Gurmukhi text normalization always goes through _normalize_gurmukhi() before comparison"
  - "jiwer pipeline: SubstituteRegexes -> RemoveMultipleSpaces -> Strip -> Reduce"

requirements-completed: [EVAL-02]

# Metrics
duration: 3min
completed: 2026-02-25
---

# Phase 1 Plan 02: Gurmukhi-safe WER/CER normalization harness with 11 passing pytest tests Summary

**Gurmukhi-safe jiwer 4.0 evaluation harness preserving vowel marks (matras U+0A40, bindis U+0A02) via Unicode whitelist regex, with compute_wer_cer() returning WER/CER=0.0 for identical inputs**

## Performance

- **Duration:** ~3 min
- **Started:** 2026-02-25T18:13:27Z
- **Completed:** 2026-02-25T18:15:53Z
- **Tasks:** 1 (TDD: RED + GREEN phases)
- **Files modified:** 3

## Accomplishments
- Implemented `_normalize_gurmukhi()` using NFC + Gurmukhi whitelist regex — preserves all U+0A00-U+0A7F characters including vowel marks
- Implemented `gurmukhi_transform` and `gurmukhi_char_transform` jiwer Compose pipelines for WER and CER respectively
- Implemented `compute_wer_cer()` wrapping `jiwer.process_words` and `jiwer.process_characters` with Gurmukhi-safe transforms
- All 11 pytest tests pass GREEN: matra preservation, bindi preservation, punctuation stripping, Latin stripping, whitespace handling, NFC normalization, WER/CER correctness

## Task Commits

Each task was committed atomically:

1. **RED: Failing tests** - `5645a34` (test)
2. **GREEN: Implementation + bindi test fix** - `863cb49` (feat)

_Note: TDD task has two commits (test RED then feat GREEN). Bindi test fix included in GREEN commit per Rule 1 (auto-fix bug)._

## Files Created/Modified
- `eval/harness.py` - Gurmukhi-safe normalization functions and jiwer WER/CER harness (77 lines)
- `tests/test_normalize_text.py` - 11 pytest tests covering normalization correctness and WER/CER (94 lines)
- `eval/__init__.py` - eval package marker (pre-existing empty file, tracked)

## Decisions Made
- Never use `jiwer.RemovePunctuation()` for Punjabi — it strips Unicode category Mn characters (matras, bindis) which are essential Gurmukhi vowel marks
- Use `jiwer.SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""})` as the Gurmukhi whitelist approach — only characters in the Gurmukhi Unicode block (U+0A00-U+0A7F) pass through
- NFC normalization applied first via `unicodedata.normalize("NFC", text)` to canonicalize before regex filtering

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed incorrect BINDI test sample**
- **Found during:** GREEN phase (running pytest after implementing harness)
- **Issue:** `test_gurmukhi_bindi_preserved` used sample `"ਪੰਜਾਬੀ"` and asserted U+0A02 (BINDI) is preserved, but that word contains U+0A70 (TIPPI), not U+0A02 (BINDI). The harness correctly preserves both, but the test assertion was wrong — the sample never contained BINDI.
- **Fix:** Updated test sample to `"ਸਾਂਝ"` which contains actual GURMUKHI SIGN BINDI (U+0A02) at the third character
- **Files modified:** `tests/test_normalize_text.py`
- **Verification:** pytest passes 11/11; `_normalize_gurmukhi("ਸਾਂਝ")` contains U+0A02 in result
- **Committed in:** `863cb49` (GREEN phase commit)

---

**Total deviations:** 1 auto-fixed (1 bug in test)
**Impact on plan:** Required for correctness — the must_have truth "Gurmukhi vowel marks (matras) survive normalization — U+0A40 present in normalized output of ਪੰਜਾਬੀ" was not affected. The bindi test fix ensures the bindi preservation claim is actually tested with a word containing BINDI.

## Issues Encountered
- TIPPI (U+0A70) vs BINDI (U+0A02): Both are Gurmukhi combining marks preserved by the whitelist, but the plan's comment "ਪੰ contains bindi on ਪ" was incorrect — ੰ is TIPPI. Fixed in test by using a word with actual BINDI.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `eval/harness.py` is ready for use by baseline WER computation (plan 01-03)
- Import pattern: `from eval.harness import compute_wer_cer` works from project root
- `jiwer==4.0.0` is available in system Python — add to requirements.txt in next plan that uses it

---
*Phase: 01-data-evaluation-harness-and-baseline*
*Completed: 2026-02-25*
