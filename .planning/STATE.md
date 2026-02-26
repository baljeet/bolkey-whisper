# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-02-25)

**Core value:** A fine-tuned Whisper model that transcribes Punjabi speech accurately in near-real-time, without dependency on a third-party API, enabling BolKey to own its STT quality and cost.
**Current focus:** Phase 2 — Model Fine-Tuning

## Current Position

Phase: 2 of 4 (Fine-Tuning Pipeline) — IN PROGRESS
Plan: 1 of N in Phase 2 — COMPLETE (02-01 training env setup done)
Status: Plan 02-01 complete; train/ package with training-requirements.txt and preprocess_features.py created; Plan 02-03 previously paused at checkpoint:human-verify
Last activity: 2026-02-26 — Plan 02-01 complete (train/__init__.py, train/training-requirements.txt, train/preprocess_features.py)

Progress: [███░░░░░░░] 30%

## Performance Metrics

**Velocity:**
- Total plans completed: 3
- Average duration: 3 min
- Total execution time: 0.15 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| Phase 1 | 3/3 | 9 min | 3 min |
| Phase 2 | 1/N | 2 min | 2 min |

**Recent Trend:**
- Last 5 plans: 2 min (01-01), 3 min (01-02), 4 min (01-03), 2 min (02-01)
- Trend: stable

*Updated after each plan completion*
| Phase 01-data-evaluation-harness-and-baseline P01 | 2 | 2 tasks | 7 files |
| Phase 01-data-evaluation-harness-and-baseline P02 | 3 | 1 task | 3 files |
| Phase 01-data-evaluation-harness-and-baseline P03 | 4 | 2 tasks | 2 files |
| Phase 02-fine-tuning-pipeline P01 | 2 | 2 tasks | 3 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- Roadmap: Phase 1 must establish evaluation harness (Gurmukhi-safe WER, sentence overlap check, Sarvam script verification) before any GPU training runs — prevents silent metric failures
- Roadmap: STREAM-01 (WebSocket scaffold with stock model) assigned to Phase 2 to parallelize server architecture development with fine-tuning
- Roadmap: EXPORT-03 (quality gate) is an explicit checkpoint between Phase 3 and Phase 4; streaming integration is blocked until fine-tuned model beats Sarvam WER
- Plan 01-01: Used fsicoli/common_voice_17_0 HF mirror (not mozilla/common_voice_17_0); requires trust_remote_code=True but avoids gated access
- Plan 01-01: 5% sentence overlap threshold chosen for test deduplication — protects WER validity while tolerating minor CV annotation duplicates
- Plan 01-01: torchaudio excluded from base requirements; datasets.Audio(sampling_rate=16000) handles 16kHz cast natively
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-01: Used fsicoli/common_voice_17_0 HF mirror with trust_remote_code=True to avoid gated access
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-01: 5% overlap threshold for test deduplication; torchaudio excluded from base requirements
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-02: Never use jiwer.RemovePunctuation() for Punjabi — strips matras (Unicode Mn). Use SubstituteRegexes with Gurmukhi whitelist [^\u0A00-\u0A7F\s] instead
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-02: Separate gurmukhi_transform (word WER) and gurmukhi_char_transform (char CER) jiwer pipelines
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-03: Use language=pa (ISO 639-1) for faster-whisper — whisper-small misdetects Punjabi as Urdu ~99% without explicit language code
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-03: Write audio to temp WAV before faster-whisper transcription — cross-version safe pattern vs direct numpy array passing
- [Phase 01-data-evaluation-harness-and-baseline]: Plan 01-03: Sarvam uses api-subscription-key header not Authorization Bearer; language_code=pa-IN, model=saarika:v2.5
- [Phase 02-fine-tuning-pipeline]: Plan 02-01: LANGUAGE="Panjabi" (not "Punjabi") in WhisperProcessor — Whisper's internal name maps to <|pa|> decoder token
- [Phase 02-fine-tuning-pipeline]: Plan 02-01: Deferred heavy imports (transformers, datasets) inside main() — module importable without training deps in dev env
- [Phase 02-fine-tuning-pipeline]: Plan 02-01: training-requirements.txt separate from requirements.txt — GPU/Colab training env vs CPU/local eval env

### Pending Todos

None.

### Blockers/Concerns

- [Phase 3]: Sarvam may return Latin transliteration for pa-IN requests — user must run SARVAM_API_KEY=key python eval/sarvam_verify.py --from-dataset to confirm before Phase 3 WER methodology is finalized
- [Phase 2]: Common Voice Punjabi data volume uncertain (may be under 50 hours) — check actual size before finalizing LoRA hyperparameters
- [Phase 3]: No public Punjabi WER benchmark for Sarvam exists — quality gate outcome is unknown; risk that whisper-small cannot beat Sarvam

## Session Continuity

Last session: 2026-02-26
Stopped at: Completed 02-01-PLAN.md — train/ package with training-requirements.txt, preprocess_features.py; 02-01-SUMMARY.md created
Resume file: None
