---
phase: 01-data-evaluation-harness-and-baseline
plan: "01"
subsystem: data
tags: [common-voice, punjabi, datasets, whisper, deduplication, huggingface]

# Dependency graph
requires: []
provides:
  - preprocess/download_cv.py script to fetch, deduplicate, and save Common Voice 17.0 Punjabi
  - requirements.txt with pinned Phase 1 dependencies (datasets, faster-whisper, jiwer, httpx, soundfile, pytest)
  - Project directory structure: preprocess/, eval/, tests/, data/ as Python packages
  - data/cv_pa_prepared/ HuggingFace Dataset on disk (after user runs script) with <5% train/test sentence overlap
affects:
  - 01-02 (evaluation harness depends on dataset being on disk)
  - 01-03 (baseline WER evaluation reads from data/cv_pa_prepared/)
  - 02 (fine-tuning reads from this deduplicated dataset)

# Tech tracking
tech-stack:
  added:
    - datasets==4.5.0 (HuggingFace Datasets library for loading and saving Common Voice)
    - faster-whisper==1.2.1 (CTranslate2-based Whisper inference)
    - jiwer==4.0.0 (WER/CER metric computation)
    - httpx>=0.28.0 (HTTP client for Sarvam API calls)
    - soundfile>=0.12.0 (audio file I/O)
    - pytest>=8.0.0 (test runner)
  patterns:
    - HuggingFace load_dataset with trust_remote_code=True for fsicoli/common_voice_17_0 mirror
    - Audio column cast to 16kHz using datasets.Audio(sampling_rate=16000) for Whisper compatibility
    - Set intersection for sentence-level deduplication (train_sentences & test_sentences)
    - dataset.save_to_disk() for persisting HuggingFace Dataset to local disk
    - Graceful fallback with exit code 1 and MDC manual download instructions on HF failure

key-files:
  created:
    - requirements.txt
    - preprocess/download_cv.py
    - preprocess/__init__.py
    - eval/__init__.py
    - tests/__init__.py
    - data/.gitkeep
    - .gitignore
  modified: []

key-decisions:
  - "Used fsicoli/common_voice_17_0 HF mirror (not mozilla/common_voice_17_0) per research: requires trust_remote_code=True but avoids gated access"
  - "5% overlap threshold chosen: filters aggressively enough to prevent test contamination while tolerating minor CV annotation duplicates"
  - "torchaudio excluded from base requirements: avoids PyTorch transitive dependency; datasets.Audio resampling handles 16kHz cast natively"
  - "data/cv_pa_prepared/ gitignored: binary audio dataset (~1GB+) never committed, users regenerate from script"

patterns-established:
  - "All Python packages under preprocess/, eval/, tests/ have __init__.py for importability"
  - "Fallback pattern: try HF Hub, on failure print MDC manual instructions and exit(1)"
  - "Overlap verification: always print both pre-dedup and post-dedup counts"

requirements-completed: [EVAL-01]

# Metrics
duration: 2min
completed: 2026-02-25
---

# Phase 1 Plan 01: Common Voice Punjabi Download and Deduplication Setup

**Common Voice 17.0 Punjabi download script with sentence-level deduplication, 16kHz audio casting, and disk persistence; pinned Phase 1 requirements established.**

## Performance

- **Duration:** 2 min
- **Started:** 2026-02-25T18:13:17Z
- **Completed:** 2026-02-25T18:15:00Z
- **Tasks:** 2
- **Files modified:** 7

## Accomplishments

- Created `requirements.txt` with all six Phase 1 dependencies pinned (datasets, faster-whisper, jiwer, httpx, soundfile, pytest)
- Created `preprocess/download_cv.py`: loads Common Voice 17.0 Punjabi via fsicoli HF mirror, casts audio to 16kHz, computes train/test sentence overlap, filters if >5%, saves deduplicated dataset to disk with Gurmukhi script sample print
- Established project directory scaffold: `preprocess/`, `eval/`, `tests/` as Python packages; `data/.gitkeep`; `.gitignore` excluding binary audio data

## Task Commits

Each task was committed atomically:

1. **Task 1: Create requirements.txt** - `f7b0139` (chore)
2. **Task 2: Project structure, .gitignore, and download_cv.py** - `c1275a7` (feat)

## Files Created/Modified

- `requirements.txt` - Pinned Phase 1 Python dependencies (datasets, faster-whisper, jiwer, httpx, soundfile, pytest)
- `preprocess/download_cv.py` - Common Voice 17.0 Punjabi download, 16kHz cast, sentence deduplication, disk save
- `preprocess/__init__.py` - Empty init making preprocess/ a Python package
- `eval/__init__.py` - Empty init making eval/ a Python package
- `tests/__init__.py` - Empty init making tests/ a Python package
- `data/.gitkeep` - Tracks data/ directory in git without contents
- `.gitignore` - Excludes data/cv_pa_raw/, data/cv_pa_prepared/, audio files, Python build artifacts

## Decisions Made

- Used `fsicoli/common_voice_17_0` HF mirror rather than the official `mozilla/common_voice_17_0` because the official repo requires gated access agreement and the mirror works with `trust_remote_code=True`
- Set 5% overlap threshold for test contamination filtering — aggressive enough to protect WER validity while tolerating minor annotation duplicates inherent in Common Voice
- Excluded `torchaudio` from base requirements to avoid pulling in full PyTorch as a transitive dependency; `datasets.Audio(sampling_rate=16000)` handles the 16kHz cast natively

## Deviations from Plan

None — plan executed exactly as written.

## Issues Encountered

None.

## User Setup Required

Before running the download script, install dependencies:
```bash
pip install -r requirements.txt
```

Then run:
```bash
python preprocess/download_cv.py
```

Expected output includes:
- `Sentence overlap: N / M = X.X%`
- `Post-dedup test size: N examples`
- `Sample sentence from test: <Gurmukhi text>`
- `Dataset saved to data/cv_pa_prepared`

If HF Hub is unavailable, the script prints Mozilla Data Collective fallback instructions and exits with code 1.

## Next Phase Readiness

- Dataset download script is complete and syntactically verified
- `data/cv_pa_prepared/` will be created when user runs `python preprocess/download_cv.py`
- Phase 1 Plan 02 (evaluation harness: Gurmukhi-safe WER, Sarvam script check) can be built in parallel since it reads from this dataset path
- No blockers — all Phase 1 Plan 01 artifacts delivered

---
*Phase: 01-data-evaluation-harness-and-baseline*
*Completed: 2026-02-25*

## Self-Check: PASSED

- All 7 created files found on disk
- Both task commits verified in git log (f7b0139, c1275a7)
