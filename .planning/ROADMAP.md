# Roadmap: BolKey Whisper

## Overview

Four sequential phases that prove a fine-tuned Whisper model transcribes Punjabi speech better than Sarvam's cloud API and serves results over a WebSocket stream. Phase 1 establishes the evaluation harness and baseline before any GPU compute is spent. Phase 2 runs the fine-tuning pipeline (server scaffolding can overlap here using the stock model). Phase 3 converts the checkpoint to CTranslate2 format, runs the three-way WER comparison, and gates further work on beating Sarvam. Phase 4 integrates the quality-gated model into the streaming server, validates end-to-end audio flow, and measures latency against the <2s TTFP target.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Data, Evaluation Harness, and Baseline** - Establish Gurmukhi-safe WER harness and measure stock whisper-small baseline before training (completed 2026-02-25)
- [ ] **Phase 2: Fine-Tuning Pipeline** - Fine-tune whisper-small on Punjabi data with LoRA and validate WER improvement on held-out test set
- [ ] **Phase 3: Model Export and Quality Gate** - Convert to CTranslate2, run three-way WER comparison, and pass quality gate against Sarvam
- [ ] **Phase 4: Streaming Server, Client, and Latency** - Serve fine-tuned model over WebSocket with VAD gating and validate <2s TTFP

## Phase Details

### Phase 1: Data, Evaluation Harness, and Baseline
**Goal**: Correct evaluation infrastructure exists and baseline WER is known before any GPU training runs
**Depends on**: Nothing (first phase)
**Requirements**: EVAL-01, EVAL-02, EVAL-03, EVAL-04
**Success Criteria** (what must be TRUE):
  1. User can download Common Voice Punjabi and the train/test sets have less than 5% sentence overlap (verified by printed intersection count)
  2. User can run the WER/CER harness on any set of audio files and confirm Gurmukhi vowel marks are preserved in normalized output (not stripped)
  3. User can produce a baseline WER and CER number for stock whisper-small on the deduplicated Punjabi test set
  4. User can verify that a Sarvam pa-IN API call returns Gurmukhi-script text (not Latin transliteration) before building the evaluation harness around it
**Plans**: 3 plans

Plans:
- [x] 01-01-PLAN.md — Download Common Voice Punjabi and build deduplicated HuggingFace Dataset with verified train/val/test splits
- [ ] 01-02-PLAN.md — Build Gurmukhi-safe text normalization function and jiwer WER/CER harness with normalization validation tests (TDD)
- [ ] 01-03-PLAN.md — Run baseline evaluation: stock whisper-small WER/CER on test set and Sarvam API script verification

### Phase 2: Fine-Tuning Pipeline
**Goal**: A fine-tuned whisper-small checkpoint exists that improves WER on the held-out Punjabi test set, and the WebSocket server scaffold is ready for integration
**Depends on**: Phase 1
**Requirements**: TUNE-01, TUNE-02, TUNE-03, STREAM-01
**Success Criteria** (what must be TRUE):
  1. User can launch fine-tuning on Colab or Kaggle with a single script invocation and pinned requirements that reproduce the same training run
  2. Fine-tuning completes with EarlyStoppingCallback active and training/eval loss curves show no overfitting (eval loss does not climb after early stopping)
  3. Fine-tuned model WER on the held-out Punjabi test set is lower than the Phase 1 baseline WER for stock whisper-small
  4. User can start the WebSocket server scaffold against the stock whisper-small model and receive a transcript response (streaming architecture proven independent of fine-tuned model)
**Plans**: 3 plans

Plans:
- [ ] 02-01-PLAN.md — Create training environment: pinned training-requirements.txt and preprocess_features.py one-shot log-mel feature cache (Wave 1, parallel with 02-03)
- [ ] 02-02-PLAN.md — Implement LoRA fine-tuning script: finetune_whisper.py with Seq2SeqTrainer, EarlyStoppingCallback, encoder+decoder attention LoRA (Wave 2, depends on 02-01)
- [ ] 02-03-PLAN.md — Scaffold WebSocket server: ws_server.py with Silero VAD + asyncio.to_thread() + test_client.py (Wave 1, parallel with 02-01)

### Phase 3: Model Export and Quality Gate
**Goal**: Fine-tuned model is exported to CTranslate2 format and demonstrably beats Sarvam WER on identical audio with identical normalization — gating entry to streaming integration
**Depends on**: Phase 2
**Requirements**: EXPORT-01, EXPORT-02, EXPORT-03
**Success Criteria** (what must be TRUE):
  1. User can run a single conversion command and produce a valid CTranslate2 model directory that faster-whisper can load
  2. User can run benchmark_wer.py and receive a three-way comparison table (baseline vs fine-tuned vs Sarvam) on the same WAV files with the same normalization pipeline
  3. Fine-tuned model WER is lower than Sarvam WER on the Punjabi test set (quality gate passes, enabling Phase 4)
**Plans**: 2 plans

Plans:
- [ ] 03-01-PLAN.md — Merge LoRA adapters into HF checkpoint, convert to CTranslate2 int8 format, and validate faster-whisper load (Wave 1)
- [ ] 03-02-PLAN.md — Implement three-way WER/CER benchmark script and run quality gate comparison against Sarvam (Wave 2, depends on 03-01)

### Phase 4: Streaming Server, Client, and Latency Validation
**Goal**: Users can stream real mic audio to the fine-tuned model over WebSocket and receive Punjabi transcripts with TTFP under 2 seconds
**Depends on**: Phase 3
**Requirements**: STREAM-02, STREAM-03, STREAM-04
**Success Criteria** (what must be TRUE):
  1. User can start the WebSocket server with the fine-tuned CTranslate2 model and it runs without blocking the event loop during inference (Silero VAD gating and ThreadPoolExecutor active)
  2. User can run the Python test client, speak a Punjabi utterance into the microphone, and receive a partial Gurmukhi transcript on the terminal within the same utterance
  3. User can run a latency benchmark over multiple utterances and see P50 and P95 TTFP reported; P50 TTFP is under 2 seconds for utterances longer than 1 second
**Plans**: TBD

Plans:
- [ ] 04-01: Integrate fine-tuned CTranslate2 model into streaming server with Silero VAD, LocalAgreement-2 partial policy, and async ThreadPoolExecutor
- [ ] 04-02: Build Python streaming test client with PyAudio mic capture, asyncio WebSocket sender, and latency timestamping
- [ ] 04-03: Run multi-utterance latency benchmark and produce P50/P95 TTFP and time-to-final report

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Data, Evaluation Harness, and Baseline | 3/3 | Complete   | 2026-02-25 |
| 2. Fine-Tuning Pipeline | 2/3 | In Progress|  |
| 3. Model Export and Quality Gate | 2/2 | Quality Gate FAIL — Phase 4 blocked (re-train needed) | 2026-02-28 |
| 4. Streaming Server, Client, and Latency | 0/3 | Blocked (quality gate must pass first) | - |
