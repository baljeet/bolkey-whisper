---
phase: 02-fine-tuning-pipeline
plan: "01"
subsystem: training
tags: [whisper, transformers, peft, datasets, log-mel, feature-extraction, kaggle, colab]

# Dependency graph
requires:
  - phase: 01-data-evaluation-harness-and-baseline
    provides: data/cv_pa_prepared/ (Common Voice Punjabi deduplicated HF Dataset)
provides:
  - train/training-requirements.txt — pinned Kaggle/Colab fine-tuning dependencies
  - train/preprocess_features.py — one-shot log-mel feature cache script
  - train/__init__.py — package marker for module imports
affects:
  - 02-02 (fine-tuning script depends on data/cv_pa_features_cached/ produced by preprocess_features.py)
  - 02-03 (WebSocket server indirectly depends on fine-tuned model produced by training pipeline)

# Tech tracking
tech-stack:
  added:
    - transformers>=4.36.0 (WhisperProcessor, Seq2SeqTrainer — training env only)
    - peft>=0.7.0 (LoraConfig with TaskType.SEQ_2_SEQ_LM — training env only)
    - accelerate>=0.24.0 (Trainer mixed precision, device placement)
    - evaluate (compute_metrics callback via evaluate.load("wer"))
    - torchaudio (audio backend for training env)
  patterns:
    - Defer heavy training imports inside main() so module is importable in dev env without training deps
    - Idempotency guard on output path before running expensive dataset.map() operations
    - Input guard with actionable error message before any processing begins
    - Use LANGUAGE="Panjabi" (Whisper internal name) not "Punjabi" for correct <|pa|> decoder token
    - num_proc=1 for Kaggle/Colab safety (multiprocessing restrictions on restricted compute environments)

key-files:
  created:
    - train/__init__.py
    - train/training-requirements.txt
    - train/preprocess_features.py
  modified: []

key-decisions:
  - "LANGUAGE='Panjabi' (not 'Punjabi') in WhisperProcessor — Whisper's internal language name maps to <|pa|> decoder token; using 'Punjabi' would default to English tokenization"
  - "Heavy imports (transformers, datasets) deferred inside main() — module importable without training deps in local dev env; training deps only needed on Kaggle/Colab"
  - "datasets==4.5.0 pinned exactly in training-requirements.txt — inherited Phase 1 constraint for Audio(decode=False) compatibility"
  - "torch/torchaudio unpinned in training-requirements.txt — Kaggle/Colab pre-installs compatible version; pinning causes conflicts"
  - "num_proc=1 for dataset.map() — Kaggle/Colab multiprocessing restrictions; single-process is safe and sufficient for ~1300 examples"

patterns-established:
  - "Pattern: Guard-first scripts — check input exists, check output exists (idempotency), then process"
  - "Pattern: Deferred heavy imports inside main() — enables module importability check without full dep install"
  - "Pattern: training-requirements.txt separate from requirements.txt — training env (GPU/Colab) vs dev/eval env (CPU/local)"

requirements-completed: [TUNE-01]

# Metrics
duration: 2min
completed: 2026-02-26
---

# Phase 2 Plan 01: Training Environment Setup Summary

**WhisperProcessor log-mel feature caching pipeline for Punjabi fine-tuning on Kaggle/Colab, with pinned training deps and idempotent one-shot preprocessing script**

## Performance

- **Duration:** ~2 min
- **Started:** 2026-02-26T18:00:42Z
- **Completed:** 2026-02-26T18:02:09Z
- **Tasks:** 2
- **Files modified:** 3

## Accomplishments

- Created `train/training-requirements.txt` with 10 pinned/unpinned deps for reproducible Kaggle/Colab runs (datasets==4.5.0 and jiwer==4.0.0 exactly pinned as Phase 1 constraints)
- Created `train/preprocess_features.py` — loads cv_pa_prepared/ dataset, runs WhisperProcessor with LANGUAGE="Panjabi" to extract log-mel spectrograms and tokenize Gurmukhi labels, saves to cv_pa_features_cached/
- Script is idempotent (skips if output exists), input-guarded (exits with actionable error if cv_pa_prepared/ missing), and importable without training deps installed locally

## Task Commits

Each task was committed atomically:

1. **Task 1: Create training-requirements.txt with pinned Kaggle/Colab dependencies** - `fcbd7d3` (chore)
2. **Task 2: Implement preprocess_features.py — one-shot log-mel feature cache** - `267dcca` (feat)

**Plan metadata:** _(pending final docs commit)_

## Files Created/Modified

- `train/__init__.py` — empty package marker, consistent with preprocess/, eval/ pattern
- `train/training-requirements.txt` — pinned training deps; datasets==4.5.0, jiwer==4.0.0 exact; torch/torchaudio unpinned for Kaggle compat
- `train/preprocess_features.py` — one-shot audio-to-log-mel feature cache; idempotent; handles missing input gracefully

## Decisions Made

- **LANGUAGE="Panjabi"**: Whisper's internal language registry uses "Panjabi" (not "Punjabi") to generate the `<|pa|>` language token. Using "Punjabi" would default to English tokenization, producing incorrect decoder prompts during fine-tuning.
- **Deferred heavy imports**: `transformers` and `datasets` imported inside `main()` so the module is importable (for syntax/structure checks) in the local dev environment that only has eval dependencies. Training deps are only installed on Kaggle/Colab.
- **Separate training-requirements.txt**: Training environment (GPU/Colab: transformers, peft, torch) stays separate from base requirements.txt (CPU/local: eval/inference only). Avoids pulling 2GB+ torch into dev setup.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Deferred heavy imports inside main() to enable module importability without training deps**
- **Found during:** Task 2 (preprocess_features.py implementation)
- **Issue:** Plan verification requires `python -c "from train.preprocess_features import main; print('import ok')"` to succeed. Initial implementation had top-level `from transformers import WhisperProcessor` which fails import if `transformers` not installed (it's in training-requirements.txt, not base requirements.txt).
- **Fix:** Moved `from datasets import ...` and `from transformers import ...` inside `main()`. Constants (LANGUAGE, TASK, etc.) kept at module level as they are pure Python.
- **Files modified:** train/preprocess_features.py
- **Verification:** `python -c "from train.preprocess_features import main; print('import ok')"` prints "import ok"
- **Committed in:** `267dcca` (Task 2 commit)

---

**Total deviations:** 1 auto-fixed (Rule 1 — bug)
**Impact on plan:** Fix required for plan verification criterion to pass. No scope creep — behavior on Kaggle/Colab unchanged.

## Issues Encountered

None beyond the auto-fixed import issue above.

## User Setup Required

This plan has Kaggle user setup defined in frontmatter (`user_setup`), but no USER-SETUP.md was generated because the setup is documented in the plan and is performed by the user outside this execution scope (uploading cv_pa_prepared/ to Kaggle via kagglehub). The next plan (02-02) will reference the dataset.

## Next Phase Readiness

- `train/training-requirements.txt` is pip-installable verbatim on Kaggle/Colab: `pip install -r training-requirements.txt`
- `train/preprocess_features.py` is ready to run on Kaggle once cv_pa_prepared/ is uploaded as a dataset
- Plan 02-02 can now implement the LoRA fine-tuning script using the feature-cached dataset produced by this script
- Blocker: User must upload `data/cv_pa_prepared/` to Kaggle (via kagglehub) before running training session

---
*Phase: 02-fine-tuning-pipeline*
*Completed: 2026-02-26*

## Self-Check: PASSED

- FOUND: train/__init__.py
- FOUND: train/training-requirements.txt
- FOUND: train/preprocess_features.py
- FOUND: .planning/phases/02-fine-tuning-pipeline/02-01-SUMMARY.md
- FOUND commit: fcbd7d3 (Task 1)
- FOUND commit: 267dcca (Task 2)
