---
phase: 01-data-evaluation-harness-and-baseline
verified: 2026-02-25T18:45:00Z
status: human_needed
score: 9/9 automated must-haves verified
human_verification:
  - test: "Run python preprocess/download_cv.py (requires pip install -r requirements.txt and internet/HF Hub access)"
    expected: "Prints 'Sentence overlap: N / M = X.X%', 'Post-dedup test size: N examples', a Gurmukhi sample sentence, and 'Dataset saved to data/cv_pa_prepared'. data/cv_pa_prepared/ directory exists after completion."
    why_human: "Requires network access to HuggingFace Hub (fsicoli/common_voice_17_0) and disk space ~1GB. Cannot verify dataset creation or overlap percentage without actually downloading ~1GB of audio data."
  - test: "Run python eval/baseline_whisper.py --limit 5 (after download_cv.py succeeds)"
    expected: "Prints '=== Baseline Results (whisper-small) ===' followed by WER: X.XXX and CER: X.XXX for 5 examples. These are the Phase 1 baseline numbers to record."
    why_human: "Requires data/cv_pa_prepared/ on disk (from step above) and faster-whisper model download (~150MB for whisper-small). Runtime on CPU for 5 examples: ~30-120 seconds."
  - test: "Run SARVAM_API_KEY=your_key python eval/sarvam_verify.py --from-dataset (requires API key and data/cv_pa_prepared/)"
    expected: "Prints 'Is Gurmukhi script: True' (or False with remediation steps). This determines Phase 3 WER methodology."
    why_human: "Requires a valid Sarvam API key (https://dashboard.sarvam.ai) and live internet access to api.sarvam.ai. The True/False verdict cannot be verified without a real API call."
---

# Phase 1: Data, Evaluation Harness, and Baseline Verification Report

**Phase Goal:** Correct evaluation infrastructure exists and baseline WER is known before any GPU training runs
**Verified:** 2026-02-25T18:45:00Z
**Status:** human_needed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths (from ROADMAP.md Success Criteria)

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| SC1 | User can download Common Voice Punjabi and the train/test sets have less than 5% sentence overlap (verified by printed intersection count) | ? HUMAN NEEDED | Script logic verified: overlap check at line 37 prints exact format required; filter applied if >5% (line 39-47). Cannot verify actual overlap % without running download. |
| SC2 | User can run the WER/CER harness on any set of audio files and confirm Gurmukhi vowel marks are preserved in normalized output (not stripped) | VERIFIED | pytest tests/test_normalize_text.py: **11/11 PASSED** (0.02s). Matra U+0A40 and bindi U+0A02 both confirmed preserved by live test execution. |
| SC3 | User can produce a baseline WER and CER number for stock whisper-small on the deduplicated Punjabi test set | ? HUMAN NEEDED | Script exists (116 lines), wired correctly to eval.harness and data/cv_pa_prepared, prints "=== Baseline Results (whisper-small) ===" with WER/CER. Cannot run without dataset on disk. |
| SC4 | User can verify that a Sarvam pa-IN API call returns Gurmukhi-script text (not Latin transliteration) before building the evaluation harness around it | ? HUMAN NEEDED | Script exists (163 lines), posts to api.sarvam.ai/speech-to-text with pa-IN, prints "Is Gurmukhi script: True/False" unambiguously. Cannot verify API behavior without live key. |

**Automated Score:** All static/code-level checks passed. 3 of 4 truths require human execution to produce observable results.

### Must-Haves from Plan Frontmatter

All automated must_haves from plans 01-01, 01-02, 01-03 verified below.

#### Plan 01-01 Must-Haves

| Truth | Status | Evidence |
|-------|--------|----------|
| User can run download_cv.py and see the sentence overlap percentage printed to stdout | ? HUMAN | Script logic verified; line 37: `print(f"Sentence overlap: {len(overlap)} / {len(test_sentences)} = {overlap_pct:.1f}%")` is present and correct |
| After running download_cv.py, data/cv_pa_prepared/ exists on disk | ? HUMAN | `dataset.save_to_disk(OUTPUT_DIR)` at line 58; OUTPUT_DIR = "data/cv_pa_prepared" at line 8. Runs only after successful HF download. |
| The printed post-dedup overlap count is 0 or below 5% of the test set | ? HUMAN | Logic correct: filters if `overlap_pct > 5.0` (line 39). Cannot verify actual CV17 Punjabi overlap count without download. |
| Each example has 'audio' column sampled at 16kHz and 'sentence' column with Gurmukhi text | ? HUMAN | `dataset.cast_column("audio", Audio(sampling_rate=16000))` at line 27. Correct. |

#### Plan 01-02 Must-Haves

| Truth | Status | Evidence |
|-------|--------|----------|
| Running pytest tests/test_normalize_text.py passes all tests (GREEN) | VERIFIED | **11/11 PASSED** — live execution confirmed |
| Gurmukhi vowel marks (matras) survive normalization — U+0A40 present in normalized output of ਪੰਜਾਬੀ | VERIFIED | test_gurmukhi_vowel_matra_preserved PASSED |
| ASCII punctuation is stripped from mixed Gurmukhi+punctuation strings | VERIFIED | test_ascii_punctuation_stripped PASSED |
| compute_wer_cer(identical_refs, identical_hyps) returns wer=0.0 and cer=0.0 | VERIFIED | test_compute_wer_cer_identical PASSED |
| compute_wer_cer imports correctly from eval.harness | VERIFIED | test imports succeed; all 11 tests run |

#### Plan 01-03 Must-Haves

| Truth | Status | Evidence |
|-------|--------|----------|
| User can run python eval/baseline_whisper.py and see WER/CER numbers printed | ? HUMAN | Script wired correctly; requires dataset on disk |
| User can run python eval/sarvam_verify.py with SARVAM_API_KEY and see Gurmukhi script verdict | ? HUMAN | Script wired correctly; requires live API key |
| The Sarvam verification script prints 'Is Gurmukhi script: True' or 'False' unambiguously | VERIFIED | Line 79: `print(f"Is Gurmukhi script:   {is_gurmukhi}")` — exact format confirmed in source |
| Both scripts use compute_wer_cer from eval.harness (not a separate normalizer) | VERIFIED | baseline_whisper.py line 21: `from eval.harness import compute_wer_cer` confirmed |

### Required Artifacts

| Artifact | Min Lines | Actual Lines | Status | Details |
|----------|-----------|--------------|--------|---------|
| `preprocess/download_cv.py` | 40 | 63 | VERIFIED | Substantive: full dedup logic, fallback, disk save wired |
| `requirements.txt` | — | 9 | VERIFIED | Contains all 6: datasets==4.5.0, faster-whisper==1.2.1, jiwer==4.0.0, httpx>=0.28.0, soundfile>=0.12.0, pytest>=8.0.0 |
| `data/.gitkeep` | — | 0 (empty) | VERIFIED | Tracks data/ in git; intentionally empty |
| `eval/harness.py` | 50 | 82 | VERIFIED | Exports all 4: _normalize_gurmukhi, gurmukhi_transform, gurmukhi_char_transform, compute_wer_cer |
| `tests/test_normalize_text.py` | 30 | 94 | VERIFIED | 11 tests, all passing |
| `eval/baseline_whisper.py` | 60 | 116 | VERIFIED | Exports run_baseline, transcribe_audio_array; uses language="pa"; wired to eval.harness |
| `eval/sarvam_verify.py` | 50 | 163 | VERIFIED | Exports verify_sarvam_script; posts to api.sarvam.ai/speech-to-text; pa-IN; api-subscription-key header |
| `preprocess/__init__.py` | — | 0 (empty) | VERIFIED | Package marker |
| `eval/__init__.py` | — | 0 (empty) | VERIFIED | Package marker |
| `tests/__init__.py` | — | 0 (empty) | VERIFIED | Package marker |
| `.gitignore` | — | 21 | VERIFIED | Excludes data/cv_pa_raw/, data/cv_pa_prepared/, *.mp3, *.wav, Python artifacts |

### Key Link Verification

| From | To | Via | Status | Details |
|------|----|-----|--------|---------|
| `preprocess/download_cv.py` | `fsicoli/common_voice_17_0` | `load_dataset(PRIMARY_DATASET, ..., trust_remote_code=True)` | VERIFIED | PRIMARY_DATASET = "fsicoli/common_voice_17_0" (line 6); call at line 15 |
| `preprocess/download_cv.py` | `data/cv_pa_prepared` | `dataset.save_to_disk(OUTPUT_DIR)` | VERIFIED | OUTPUT_DIR = "data/cv_pa_prepared" (line 8); save at line 58 |
| `tests/test_normalize_text.py` | `eval/harness.py` | `from eval.harness import _normalize_gurmukhi, compute_wer_cer` | VERIFIED | Line 5 confirmed; import succeeds (all 11 tests ran) |
| `eval/harness.py` | `jiwer` | `jiwer.process_words`, `jiwer.process_characters` | VERIFIED | Lines 67 and 73 confirmed |
| `eval/baseline_whisper.py` | `eval/harness.py` | `from eval.harness import compute_wer_cer` | VERIFIED | Line 21 confirmed |
| `eval/baseline_whisper.py` | `data/cv_pa_prepared` | `datasets.load_from_disk(DATASET_PATH)` | VERIFIED | DATASET_PATH = "data/cv_pa_prepared" (line 23); load_from_disk(DATASET_PATH) at line 71 |
| `eval/sarvam_verify.py` | `https://api.sarvam.ai/speech-to-text` | `httpx.post` with `api-subscription-key` header and `pa-IN` | VERIFIED | SARVAM_STT_URL at line 32; httpx.post at line 52; header line 54; pa-IN at line 55 |

All 7 key links are WIRED.

### Requirements Coverage

All requirements declared in PLAN frontmatter verified against REQUIREMENTS.md:

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|------------|-------------|--------|---------|
| EVAL-01 | 01-01-PLAN.md | User can download Common Voice Punjabi with train/test sentence deduplication applied | VERIFIED (code) / ? HUMAN (runtime) | preprocess/download_cv.py implements full dedup logic; requires execution to confirm actual counts |
| EVAL-02 | 01-02-PLAN.md | User can evaluate any model using a Gurmukhi-safe WER/CER harness (vowel marks preserved) | VERIFIED | eval/harness.py + 11/11 pytest PASSED — live test run confirms vowel mark preservation |
| EVAL-03 | 01-03-PLAN.md | User can measure stock whisper-small baseline WER/CER on the deduplicated Punjabi test set | VERIFIED (code) / ? HUMAN (runtime) | eval/baseline_whisper.py wired correctly; WER/CER numbers cannot be produced without running it |
| EVAL-04 | 01-03-PLAN.md | User can verify Sarvam API returns Gurmukhi-script transcripts for pa-IN requests | VERIFIED (code) / ? HUMAN (runtime) | eval/sarvam_verify.py wired correctly with unambiguous True/False verdict; requires API key |

**No orphaned requirements.** REQUIREMENTS.md traceability table maps only EVAL-01, EVAL-02, EVAL-03, EVAL-04 to Phase 1 — all four are claimed and implemented.

### Anti-Patterns Found

No anti-patterns detected across all 6 phase files. Scanned for: TODO, FIXME, XXX, HACK, PLACEHOLDER, return null, return {}, empty implementations, console.log-only handlers.

Notable correctness decisions confirmed in code:
- `jiwer.RemovePunctuation()` is NOT used (only mentioned in a warning comment at harness.py line 8-9)
- `language="pa"` (ISO 639-1) is used, not "punjabi" or "Panjabi" — confirmed at baseline_whisper.py line 25
- Segments generator iterated exactly once via join comprehension — confirmed at baseline_whisper.py line 48
- `api-subscription-key` header used (not Authorization: Bearer) — confirmed at sarvam_verify.py line 54

### Verified Git Commits

All 6 commits documented in SUMMARY files confirmed to exist in git log:

| Commit | SUMMARY file | Description |
|--------|-------------|-------------|
| f7b0139 | 01-01 | chore: add pinned Phase 1 requirements.txt |
| c1275a7 | 01-01 | feat: scaffold project structure and add download_cv.py |
| 5645a34 | 01-02 | test: add failing tests for Gurmukhi normalization harness (RED) |
| 863cb49 | 01-02 | feat: implement Gurmukhi-safe WER/CER evaluation harness (GREEN) |
| 11710c5 | 01-03 | feat: build stock whisper-small baseline evaluator |
| 78bd9c3 | 01-03 | feat: build Sarvam API Gurmukhi script verification script |

### Human Verification Required

#### 1. Dataset Download and Dedup Verification (EVAL-01, SC1)

**Test:** Run `pip install -r requirements.txt` then `python preprocess/download_cv.py` from project root
**Expected:**
- Output contains `Sentence overlap: N / M = X.X%` (exact format at line 37)
- Output contains `Post-dedup test size: N examples`
- Output contains `Sample sentence from test:` followed by Gurmukhi characters (not Latin)
- Output ends with `Dataset saved to data/cv_pa_prepared`
- `data/cv_pa_prepared/` directory exists on disk afterward with train/validation/test subdirectories
**Why human:** Requires network access to HuggingFace Hub (fsicoli/common_voice_17_0) and ~1GB disk space. The actual overlap percentage for Common Voice 17.0 Punjabi can only be observed at runtime.

#### 2. Baseline WER/CER Measurement (EVAL-03, SC3)

**Test:** After step 1, run `python eval/baseline_whisper.py --limit 5` from project root
**Expected:**
- Prints `Loading dataset from data/cv_pa_prepared...`
- Prints `Test set size: N examples`
- Prints `Loading WhisperModel('small', device=cpu, compute_type=int8)...`
- Prints `[5/5] Transcribed...`
- Prints `=== Baseline Results (whisper-small) ===`
- Prints `WER: X.XXX` and `CER: X.XXX` with actual float values
- Record these numbers — they are the Phase 1 baseline for all subsequent phase comparisons
**Why human:** Requires data/cv_pa_prepared/ on disk and downloads the whisper-small model (~150MB). Runtime ~30-120 seconds on CPU for 5 examples.

#### 3. Sarvam Script Verification (EVAL-04, SC4)

**Test:** Obtain a Sarvam API key from https://dashboard.sarvam.ai, then run:
`SARVAM_API_KEY=your_key python eval/sarvam_verify.py --from-dataset`
**Expected:**
- Prints `Using test example: 'Gurmukhi text here'`
- Prints `Sarvam transcript: '...'`
- Prints `Is Gurmukhi script:   True` (or False)
- If True: prints "RESULT: Sarvam returns Gurmukhi script for pa-IN. Phase 3 WER comparison can use identical Gurmukhi normalization."
- If False: prints "ACTION REQUIRED before Phase 3:" with Option A and Option B remediation steps
**Why human:** Requires live Sarvam API key (external service). The True/False verdict determines Phase 3 WER comparison methodology and cannot be verified without an actual API call.

### Summary

Phase 1 goal — "Correct evaluation infrastructure exists and baseline WER is known before any GPU training runs" — is **fully implemented at the code level**. All 7 artifacts exist and are substantive, all 7 key links are wired, and the evaluation harness (EVAL-02) is **confirmed correct by live test execution (11/11 pytest passed)**.

The three items requiring human verification are not code gaps — they are I/O-dependent operations:
- Dataset download (network + disk)
- Baseline WER computation (model inference)
- Sarvam API verification (external service with API key)

All code paths for these operations are implemented correctly and will produce the required output when executed with appropriate prerequisites. No stubs, no placeholders, no missing logic.

---

_Verified: 2026-02-25T18:45:00Z_
_Verifier: Claude (gsd-verifier)_
