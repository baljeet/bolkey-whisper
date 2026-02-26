# Phase 2: Fine-Tuning Pipeline - Context

**Gathered:** 2026-02-26
**Status:** Ready for planning

<domain>
## Phase Boundary

Fine-tune whisper-small on Common Voice Punjabi using LoRA, validate that WER on the held-out test set improves over the Phase 1 baseline, and scaffold a WebSocket server (using stock whisper-small) to develop the streaming architecture independently of the fine-tuned checkpoint. Evaluation comparison, CTranslate2 export, and full server integration are separate phases.

</domain>

<decisions>
## Implementation Decisions

### Dataset access in training environment
- Pre-stage the Common Voice Punjabi dataset to Google Drive (for Colab) or Kaggle Datasets (for Kaggle) — mount once, avoid re-downloading per session
- Choice of primary platform (Colab vs Kaggle) and how to structure the mount path: Claude's discretion
- Whether to preprocess audio to log-mel spectrograms and cache as a HF Dataset, or run preprocessing on-the-fly during training: Claude's discretion (optimize for free Colab GPU)
- Requirements pinning approach (install cell vs separate training-requirements.txt): Claude's discretion

### Training monitoring
- Use TensorBoard inside Colab (`%load_ext tensorboard`) for loss and eval curves — no external account needed
- Checkpoint save location, save strategy (best-only vs best+last), and whether to run a quick post-training WER sanity check before Phase 3: Claude's discretion — optimize for Colab storage constraints and fast feedback on training quality

### WebSocket server protocol
- Audio input format (binary PCM frames vs JSON/base64), transcript message schema, and whether to expose a REST `/health` endpoint alongside the WebSocket: Claude's discretion — design for Phase 4 integration (latency measurement, partial/final result handling)
- **VAD: Use Silero VAD** (not energy-threshold) — torch dependency accepted, sets up Phase 4 correctly

### LoRA configuration
- **Target layers: Decoder + encoder attention layers** — more adaptation capacity; encoder attention helps with Punjabi-specific acoustic features, not strictly frozen encoder
- LoRA rank/alpha, dropout, EarlyStoppingCallback patience, and whether to include a quick post-training WER check: Claude's discretion — tune for best WER on ~250MB dataset within free Colab T4 constraints

### Claude's Discretion
- Primary training platform (Colab vs Kaggle)
- Dataset preprocessing strategy (on-the-fly vs cached features)
- Requirements pinning mechanism
- Checkpoint save location and save strategy
- Post-training WER quick check inclusion
- WebSocket audio wire format and message schema
- REST health endpoint inclusion
- LoRA rank/alpha/dropout hyperparameters
- EarlyStoppingCallback patience value

</decisions>

<specifics>
## Specific Ideas

- Silero VAD is explicitly required for the WebSocket scaffold (not swapped in later) — torch is an acceptable dependency for the server
- LoRA should target both decoder and encoder attention layers, not just the decoder, to allow acoustic adaptation for Punjabi
- TensorBoard is the monitoring tool of choice — keep it self-contained within Colab, no WandB account needed

</specifics>

<deferred>
## Deferred Ideas

None — discussion stayed within phase scope.

</deferred>

---

*Phase: 02-fine-tuning-pipeline*
*Context gathered: 2026-02-26*
