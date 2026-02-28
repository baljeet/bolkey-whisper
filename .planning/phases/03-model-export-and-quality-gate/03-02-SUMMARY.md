---
phase: 03-model-export-and-quality-gate
plan: 02
subsystem: testing
tags: [whisper, sarvam, wer, cer, benchmark, quality-gate, punjabi, gurmukhi, faster-whisper]

# Dependency graph
requires:
  - phase: 03-model-export-and-quality-gate (plan 01)
    provides: whisper-small-pa-ct2/ — CTranslate2 int8 model for faster-whisper
  - phase: 03-model-export-and-quality-gate (plan 01)
    provides: scripts/merge_and_export.py — produces the CT2 model from LoRA checkpoint
provides:
  - eval/benchmark_wer.py — three-way WER/CER benchmark orchestrator (stock baseline vs fine-tuned vs Sarvam)
  - Quality gate verdict: FAIL (fine-tuned WER 0.800 vs Sarvam WER 0.124, gap=+0.676)
  - Benchmark results (n=20): stock WER=1.000, fine-tuned WER=0.800/CER=0.300, Sarvam WER=0.124/CER=0.030
affects:
  - 04-streaming-integration — BLOCKED until quality gate passes (fine-tuned WER must beat Sarvam WER)

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Three-way benchmark: same WAV file fed to all three models — eliminates audio-source variance in WER comparison"
    - "Sarvam pre-check before main loop — one call to confirm Gurmukhi output before accumulating batch results"
    - "Rate-limit guard: SARVAM_SLEEP_SEC=1.1 between Sarvam calls; 429 raises RuntimeError with actionable message"
    - "Quality gate: explicit PASS/FAIL verdict with numeric WER values; FAIL prints tiered recommendations based on gap size"
    - "Shared temp WAV per example across all three models — single decode step, consistent input to all models"

key-files:
  created:
    - eval/benchmark_wer.py
  modified: []

key-decisions:
  - "Quality gate defined as: fine-tuned WER < Sarvam WER (not absolute threshold) — relative to Sarvam perf on same data"
  - "SARVAM_SLEEP_SEC=1.1 chosen to stay under Sarvam's ~1 req/s rate limit with a small safety margin"
  - "Benchmark verdict: FAIL — fine-tuned model shows meaningful improvement (WER 1.000→0.800) but did not beat Sarvam (WER 0.124)"
  - "Path forward: more training steps in finetune_whisper.py on Kaggle before re-running quality gate"
  - "Phase 4 remains BLOCKED until a future Kaggle training run produces a lower fine-tuned WER"

patterns-established:
  - "benchmark_wer.py imports eval.harness.compute_wer_cer — never calls jiwer.wer() directly, consistent normalization"
  - "Pre-checks exit(1) with actionable messages: missing CT2 dir, missing API key, non-Gurmukhi Sarvam output"

requirements-completed: []  # EXPORT-02 and EXPORT-03 not satisfied — quality gate failed; gate requires PASS for completion

# Metrics
duration: ~30min (benchmark run) + human verification
completed: 2026-02-28
---

# Phase 3 Plan 02: Three-Way WER Benchmark and Quality Gate Summary

**Three-way benchmark script (`eval/benchmark_wer.py`) implemented and run; quality gate FAIL — fine-tuned WER=0.800 vs Sarvam WER=0.124 (gap=+0.676); fine-tuned model shows meaningful improvement over stock baseline but Phase 4 remains blocked until next Kaggle training run**

## Performance

- **Duration:** ~30 min (benchmark script implementation + human verification run)
- **Started:** 2026-02-28T07:00:00Z
- **Completed:** 2026-02-28
- **Tasks:** 2 (1 auto, 1 human-verify)
- **Files modified:** 1

## Benchmark Results (n=20 examples)

| Model                        | WER   | CER   |
|------------------------------|-------|-------|
| whisper-small (stock)        | 1.000 | 1.000 |
| whisper-small (fine-tuned)   | 0.800 | 0.300 |
| Sarvam saarika:v2.5          | 0.124 | 0.030 |

**Quality gate verdict: FAIL**
- Fine-tuned WER (0.800) >= Sarvam WER (0.124), gap = +0.676
- Phase 4 is BLOCKED until quality gate passes

**Positive signal:** Fine-tuned model improved meaningfully over stock baseline:
- WER improved from 1.000 → 0.800 (−0.200)
- CER improved from 1.000 → 0.300 (−0.700)
- Training converged — the LoRA approach is working, more training steps needed

## Accomplishments

- Implemented `eval/benchmark_wer.py`: 160+ line three-way WER/CER orchestrator with Sarvam rate-limiting, Gurmukhi output pre-check, and explicit PASS/FAIL quality gate
- Successfully ran three-way benchmark on 20 examples: all three models evaluated on identical audio with identical Gurmukhi-safe normalization
- Confirmed benchmark script works correctly end-to-end: stock model, CT2 fine-tuned model, and Sarvam REST API all evaluated without errors
- Quality gate infrastructure is now in place and ready to re-evaluate after next training run

## Task Commits

Each task was committed atomically:

1. **Task 1: Implement eval/benchmark_wer.py** - `bf1fcf8` (feat)
2. **Task 2: Run three-way benchmark** - human-verified; benchmark ran successfully, verdict: FAIL

**Plan metadata:** (see final commit below)

## Files Created/Modified

- `eval/benchmark_wer.py` — three-way WER/CER benchmark orchestrator: faster-whisper for stock and fine-tuned CT2 models, httpx for Sarvam REST API, Gurmukhi pre-check guard, rate-limiting (SARVAM_SLEEP_SEC=1.1), shared temp WAV per example, quality gate PASS/FAIL verdict with tiered recommendations on failure

## Decisions Made

- **Quality gate relative to Sarvam:** Gate defined as `fine_tuned_WER < sarvam_WER` — the benchmark comparison is against Sarvam on the same examples, not an absolute threshold. This is the correct methodology.
- **SARVAM_SLEEP_SEC=1.1:** Provides a 10% buffer over the 1 req/s Sarvam limit; 429 responses raise `RuntimeError` with an actionable message rather than silently failing.
- **Gurmukhi pre-check before main loop:** Single pre-flight call to confirm Sarvam returns Gurmukhi script (not Latin transliteration) before accumulating 20+ API calls. Exits early with actionable error if not.
- **Shared temp WAV per example:** One WAV file written per example, reused by all three models. Eliminates any audio-decoding variance between models.
- **Quality gate FAIL documented, not blocked:** The benchmark script itself works correctly. The failure is a model quality issue, not a tooling issue. Phase 3 plan 02 is technically complete as an implementation; the gate outcome drives the path forward.

## Deviations from Plan

None — plan executed exactly as written. The quality gate FAIL is the actual verified outcome of running the script, not a deviation.

## Issues Encountered

- Quality gate did not pass (expected risk — documented in STATE.md blockers from plan start). Fine-tuned model at current training duration (limited Kaggle steps) achieves WER 0.800, well above Sarvam's 0.124.

## Path Forward

The quality gate is an explicit checkpoint between Phase 3 and Phase 4. To unblock Phase 4:

1. **Primary recommendation:** Increase `max_steps` in `train/finetune_whisper.py` (current run may have stopped early) and re-run Kaggle training. The CER improvement (1.000→0.300) shows the model is learning Gurmukhi — more steps should continue to reduce WER.
2. Run `python -m eval.sarvam_verify --from-dataset` to confirm Sarvam output quality and baseline is stable.
3. After new Kaggle checkpoint: re-run `python -m scripts.merge_and_export`, then `python -m eval.benchmark_wer --limit 20` to re-evaluate.

## User Setup Required

- `SARVAM_API_KEY` environment variable required to run benchmark
- `whisper-small-pa-ct2/` must exist (produced by `python -m scripts.merge_and_export`)

## Next Phase Readiness

- Phase 4 is **BLOCKED** — quality gate has not passed
- `eval/benchmark_wer.py` is ready and will be the re-evaluation tool after next Kaggle training run
- Once fine-tuned WER < Sarvam WER (0.124), run `python -m eval.benchmark_wer` to confirm PASS, then Phase 4 is unblocked

---
*Phase: 03-model-export-and-quality-gate*
*Completed: 2026-02-28*

## Self-Check: PASSED

- FOUND: eval/benchmark_wer.py
- FOUND: .planning/phases/03-model-export-and-quality-gate/03-02-SUMMARY.md
- FOUND commit: bf1fcf8 (feat(03-02): implement three-way WER/CER benchmark with quality gate)
