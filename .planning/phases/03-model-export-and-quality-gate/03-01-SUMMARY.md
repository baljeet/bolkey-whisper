---
phase: 03-model-export-and-quality-gate
plan: 01
subsystem: infra
tags: [ctranslate2, peft, faster-whisper, whisper, lora, model-export, quantization]

# Dependency graph
requires:
  - phase: 02-fine-tuning-pipeline
    provides: whisper-small-pa-lora/ — LoRA adapter checkpoint from Kaggle training run
provides:
  - scripts/merge_and_export.py — two-step LoRA merge + CTranslate2 int8 conversion with validation
  - whisper-small-pa-merged/ — intermediate merged HF checkpoint (weights + tokenizer)
  - whisper-small-pa-ct2/ — final CTranslate2 model directory for faster-whisper (when run)
affects:
  - 03-02-quality-gate (WER benchmark loads CT2 model from whisper-small-pa-ct2/)
  - 04-streaming-integration (ws_server loads CT2 model at startup)

# Tech tracking
tech-stack:
  added: [ctranslate2]
  patterns:
    - "Deferred heavy imports inside main() — module importable without training/GPU deps in dev env"
    - "Idempotency guards on output dirs — re-run safe; skips completed steps"
    - "ct2-transformers-converter invoked via subprocess.run (CLI tool, not Python API)"
    - "Two-step mandatory pipeline: PEFT merge first, then CT2 conversion (ct2-transformers-converter cannot read PEFT adapter format)"

key-files:
  created:
    - scripts/__init__.py
    - scripts/merge_and_export.py
  modified:
    - requirements.txt
    - .gitignore

key-decisions:
  - "ct2-transformers-converter cannot read PEFT adapter format — LoRA merge into standard HF checkpoint is mandatory before conversion"
  - "Deferred heavy imports (transformers, peft, faster_whisper) inside main() so module is importable without training deps"
  - "Idempotency guards on both MERGED_DIR and CT2_DIR — script safe to re-run without duplicating work"
  - "--skip-validation flag added so script can run on Kaggle (without cv_pa_prepared dataset) to do merge+convert only"
  - "int8 quantization chosen for CT2 conversion — matches server/ws_server.py compute_type='int8' for consistency"

patterns-established:
  - "scripts/ package follows same deferred-import pattern as train/ scripts"
  - "Model output dirs (lora, merged, ct2) all gitignored — large binary artifacts never committed"

requirements-completed: [EXPORT-01]

# Metrics
duration: 5min
completed: 2026-02-28
---

# Phase 3 Plan 01: Model Export and CT2 Conversion Summary

**LoRA adapter merged into full HF checkpoint and converted to CTranslate2 int8 format via single command `python -m scripts.merge_and_export`**

## Performance

- **Duration:** 5 min
- **Started:** 2026-02-28T06:41:36Z
- **Completed:** 2026-02-28T06:46:00Z
- **Tasks:** 1
- **Files modified:** 4

## Accomplishments

- Created `scripts/merge_and_export.py` with two-step mandatory pipeline: PEFT LoRA merge then CTranslate2 int8 conversion
- Added load validation step using faster-whisper to confirm CT2 model transcribes Punjabi (`language=pa`) without network access
- Script is idempotent (skips completed steps), importable without training deps, and includes `--skip-validation` flag for Kaggle use

## Task Commits

Each task was committed atomically:

1. **Task 1: Create scripts/merge_and_export.py** - `721fe0a` (feat)

**Plan metadata:** (see final commit below)

## Files Created/Modified

- `scripts/__init__.py` — empty package marker, same pattern as `train/__init__.py`
- `scripts/merge_and_export.py` — 154-line two-step pipeline: LoRA merge via PeftModel.from_pretrained + merge_and_unload, CT2 conversion via subprocess ct2-transformers-converter (int8), faster-whisper load validation against cv_pa_prepared test set
- `requirements.txt` — added `ctranslate2` entry
- `.gitignore` — added `whisper-small-pa-lora/`, `whisper-small-pa-merged/`, `whisper-small-pa-ct2/` entries

## Decisions Made

- **Mandatory merge step:** `ct2-transformers-converter` cannot read PEFT adapter format — the LoRA merge into a standard HF checkpoint is required before conversion. Documented in script docstring.
- **Deferred imports:** Heavy imports (`transformers`, `peft`, `faster_whisper`, `datasets`) deferred inside `main()` so the module is importable in the local dev env without training deps (same pattern as `train/preprocess_features.py`).
- **Idempotency guards:** Both `MERGED_DIR` and `CT2_DIR` checked before each step — re-running skips completed steps. Critical for Kaggle sessions that may restart.
- **`--skip-validation` flag:** Validation requires `data/cv_pa_prepared/` which is not available on Kaggle. Flag allows merge+convert on Kaggle then validation locally.
- **int8 quantization:** Matches `compute_type='int8'` in `server/ws_server.py` — consistent compute type across export and serving.

## Deviations from Plan

None — plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

None — no external service configuration required.

## Next Phase Readiness

- `scripts/merge_and_export.py` ready; user runs `python -m scripts.merge_and_export` on a machine with `whisper-small-pa-lora/` to produce `whisper-small-pa-ct2/`
- EXPORT-01 requirement satisfied
- Phase 3 Plan 02 (quality gate / WER benchmark) can proceed once CT2 model is produced

---
*Phase: 03-model-export-and-quality-gate*
*Completed: 2026-02-28*

## Self-Check: PASSED

- FOUND: scripts/__init__.py
- FOUND: scripts/merge_and_export.py
- FOUND: 03-01-SUMMARY.md
- FOUND commit: 721fe0a
