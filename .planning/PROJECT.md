# BolKey Whisper — Punjabi Streaming ASR Research

## What This Is

A research and ML engineering project to fine-tune OpenAI's Whisper model for Punjabi (Gurmukhi script) speech recognition and adapt it for streaming/real-time inference. The goal is to produce a model that can eventually replace or augment Sarvam's cloud STT in BolKey — running either on-device or on a self-hosted backend — with better Punjabi accuracy and streaming support.

## Core Value

A fine-tuned Whisper model that transcribes Punjabi speech accurately in near-real-time, without dependency on a third-party API, enabling BolKey to own its STT quality and cost.

## Current Milestone: v1.0 End-to-End Streaming Prototype

**Goal:** Prove a fine-tuned Whisper model beats Sarvam on Punjabi WER and streams transcripts via WebSocket server locally.

**Target features:**
- Baseline evaluation + dataset assembly
- Fine-tuning pipeline (HuggingFace Transformers on Punjabi data)
- Quality evaluation: fine-tuned vs baseline vs Sarvam (beat Sarvam WER)
- Self-hosted faster-whisper + WebSocket streaming endpoint
- Python streaming test client
- Latency measurement (time-to-first-partial, time-to-final)

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] Baseline evaluation: measure current `whisper-small` WER on Punjabi test set
- [ ] Dataset assembly: Common Voice Punjabi + any additional Punjabi audio sources
- [ ] Fine-tuning pipeline: HuggingFace `transformers` Whisper fine-tuning on Punjabi data
- [ ] Evaluate fine-tuned model WER vs baseline and vs Sarvam REST (must beat Sarvam offline benchmark)
- [ ] Self-hosted inference server: faster-whisper + streaming WebSocket endpoint
- [ ] Streaming test client: Python client that streams audio and receives Punjabi transcripts
- [ ] Latency measurement: time-to-first-partial and time-to-final on target hardware

### Out of Scope

- Production Android integration — that lives in `bolkey-android-codespaces`
- Hindi or English fine-tuning — Punjabi is the primary gap; base Whisper handles Hindi/English adequately
- Real-time training / online learning — offline fine-tune and deploy only
- Android feasibility assessment — deferred to v1.1
- ONNX/TFLite export — deferred to v1.1 (after quality is validated in v1.0)

## Context

- **Why Whisper:** State-of-the-art multilingual STT, open weights, fine-tunable, can run on-device or self-hosted
- **Why fine-tune:** Base Whisper handles Punjabi but accuracy on conversational Punjabi / Gurmukhi script is inconsistent; fine-tuning on domain-specific data should close the gap
- **Streaming challenge:** Whisper is a batch encoder-decoder model. Streaming requires chunking audio with VAD (silero-vad or webrtcvad) and running inference on overlapping windows. `faster-whisper` + `whisper-streaming` library implements this pattern.
- **Target use case:** IME dictation — short utterances (2-15 seconds), casual Punjabi, possibly mixed with Hindi/English
- **Dataset starting point:** Mozilla Common Voice Punjabi (cv-corpus), OpenSLR Punjabi datasets
- **Companion projects:** `bolkey-android-codespaces` (Android IME), `bolkey-backend` (Sarvam WebSocket proxy)

## Constraints

- **Language:** Python (PyTorch, HuggingFace Transformers, faster-whisper)
- **Training compute:** GPU required for fine-tuning (Google Colab, Kaggle, or cloud GPU)
- **Base model:** Start with `openai/whisper-small` (244MB) — large enough for quality, small enough to iterate fast
- **Streaming latency target:** < 2s time-to-first-partial for utterances > 1s
- **On-device target:** `whisper-tiny` (~39MB) if on-device path is pursued; `whisper-base` (~74MB) if self-hosted

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Start with `whisper-small` for fine-tuning | Better base quality for Punjabi than `tiny`; faster iteration than `medium` | — Pending |
| VAD-based chunking for streaming | Only viable streaming approach for encoder-decoder Whisper | — Pending |
| Evaluate self-hosted vs on-device last | Baseline + fine-tuning first; deployment decision after quality is validated | — Pending |

---
*Last updated: 2026-02-25 after milestone v1.0 started*
