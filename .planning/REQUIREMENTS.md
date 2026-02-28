# Requirements: BolKey Whisper

**Defined:** 2026-02-25
**Core Value:** A fine-tuned Whisper model that transcribes Punjabi speech accurately in near-real-time, without dependency on a third-party API, enabling BolKey to own its STT quality and cost.

## v1.0 Requirements

Requirements for milestone v1.0 — End-to-End Streaming Prototype.

### Evaluation & Dataset (EVAL)

- [x] **EVAL-01**: User can download Common Voice Punjabi from Mozilla Data Collective with train/test sentence deduplication applied
- [x] **EVAL-02**: User can evaluate any model using a Gurmukhi-safe WER/CER harness (vowel marks preserved, identical normalization across all models)
- [x] **EVAL-03**: User can measure stock whisper-small baseline WER/CER on the deduplicated Punjabi test set
- [x] **EVAL-04**: User can verify Sarvam API returns Gurmukhi-script transcripts for pa-IN requests before building evaluation harness

### Fine-Tuning (TUNE)

- [x] **TUNE-01**: User can set up a reproducible fine-tuning environment on Colab/Kaggle (pinned requirements, preprocessing scripts, Punjabi language token configuration)
- [x] **TUNE-02**: User can fine-tune whisper-small on Punjabi data using LoRA/PEFT with frozen encoder and correct `<|pa|>` decoder token
- [x] **TUNE-03**: Fine-tuning runs with EarlyStoppingCallback and a held-out evaluation set to prevent overfitting on small dataset

### Export & Quality Gate (EXPORT)

- [x] **EXPORT-01**: User can convert a fine-tuned HF checkpoint to CTranslate2 format via `ct2-transformers-converter`
- [ ] **EXPORT-02**: User can run a three-way WER/CER comparison (whisper-small baseline vs fine-tuned model vs Sarvam REST) on identical audio with identical normalization
- [ ] **EXPORT-03**: Fine-tuned model must achieve lower WER than Sarvam to pass the quality gate and proceed to streaming integration

### Streaming (STREAM)

- [x] **STREAM-01**: User can scaffold the WebSocket server with stock whisper-small to develop streaming architecture in parallel with fine-tuning
- [ ] **STREAM-02**: User can run a faster-whisper WebSocket server with Silero VAD gating, LocalAgreement-2 partial transcript policy, and async ThreadPoolExecutor for inference
- [ ] **STREAM-03**: User can stream mic audio from a Python test client to the WebSocket server and receive Punjabi transcripts in real time
- [ ] **STREAM-04**: User can measure TTFP and time-to-final at P50/P95 across multiple utterances and validate the <2s TTFP target

## v2 Requirements

Deferred to v1.1 — after v1.0 quality and streaming are validated.

### Android & On-Device

- **AND-01**: Android feasibility assessment — can whisper-tiny run on-device at acceptable speed?
- **AND-02**: Export fine-tuned model to ONNX or TFLite for Android inference

## Out of Scope

| Feature | Reason |
|---------|--------|
| Production Android integration | Lives in `bolkey-android-codespaces`; deferred until streaming server is validated |
| Hindi or English fine-tuning | Base Whisper handles Hindi/English adequately; Punjabi is the primary gap |
| Real-time training / online learning | Offline fine-tune and deploy only; complexity not justified |
| Real-time web UI / dashboard | Research project; CLI + WebSocket test client is sufficient |

## Traceability

Which phases cover which requirements. Updated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| EVAL-01 | Phase 1 | Complete |
| EVAL-02 | Phase 1 | Complete |
| EVAL-03 | Phase 1 | Complete |
| EVAL-04 | Phase 1 | Complete |
| TUNE-01 | Phase 2 | Complete |
| TUNE-02 | Phase 2 | Complete |
| TUNE-03 | Phase 2 | Complete |
| STREAM-01 | Phase 2 | Complete |
| EXPORT-01 | Phase 3 | Complete |
| EXPORT-02 | Phase 3 | Pending |
| EXPORT-03 | Phase 3 | Pending |
| STREAM-02 | Phase 4 | Pending |
| STREAM-03 | Phase 4 | Pending |
| STREAM-04 | Phase 4 | Pending |

**Coverage:**
- v1.0 requirements: 14 total
- Mapped to phases: 14
- Unmapped: 0 (roadmap complete)

---
*Requirements defined: 2026-02-25*
*Last updated: 2026-02-25 after completing Plan 01-01 (EVAL-01)*
