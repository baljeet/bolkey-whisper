# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-02-25)

**Core value:** A fine-tuned Whisper model that transcribes Punjabi speech accurately in near-real-time, without dependency on a third-party API, enabling BolKey to own its STT quality and cost.
**Current focus:** Phase 1 — Data, Evaluation Harness, and Baseline

## Current Position

Phase: 1 of 4 (Data, Evaluation Harness, and Baseline)
Plan: 0 of 3 in current phase
Status: Ready to plan
Last activity: 2026-02-25 — Roadmap created, traceability updated

Progress: [░░░░░░░░░░] 0%

## Performance Metrics

**Velocity:**
- Total plans completed: 0
- Average duration: -
- Total execution time: 0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**
- Last 5 plans: -
- Trend: -

*Updated after each plan completion*

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Roadmap: Phase 1 must establish evaluation harness (Gurmukhi-safe WER, sentence overlap check, Sarvam script verification) before any GPU training runs — prevents silent metric failures
- Roadmap: STREAM-01 (WebSocket scaffold with stock model) assigned to Phase 2 to parallelize server architecture development with fine-tuning
- Roadmap: EXPORT-03 (quality gate) is an explicit checkpoint between Phase 3 and Phase 4; streaming integration is blocked until fine-tuned model beats Sarvam WER

### Pending Todos

None yet.

### Blockers/Concerns

- [Phase 1]: Sarvam may return Latin transliteration for pa-IN requests — EVAL-04 must verify before harness is built around Gurmukhi output
- [Phase 2]: Common Voice Punjabi data volume uncertain (may be under 50 hours) — check actual size before finalizing LoRA hyperparameters
- [Phase 3]: No public Punjabi WER benchmark for Sarvam exists — quality gate outcome is unknown; risk that whisper-small cannot beat Sarvam

## Session Continuity

Last session: 2026-02-25
Stopped at: Roadmap created and files written; ready to plan Phase 1
Resume file: None
