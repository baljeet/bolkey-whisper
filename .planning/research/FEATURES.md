# Feature Research

**Domain:** Punjabi Whisper fine-tuning + streaming ASR (v1.0 end-to-end prototype)
**Researched:** 2026-02-25
**Confidence:** MEDIUM-HIGH (Core Whisper fine-tuning pipeline: HIGH; Punjabi-specific dataset/WER benchmarks: MEDIUM; Sarvam comparison baseline: LOW — no public Punjabi WER figures found)

---

## Feature Landscape

### Table Stakes (Users Expect These)

Features that any ASR fine-tuning + streaming prototype must have. Missing these means the prototype cannot answer its core research question.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| **Baseline WER measurement (whisper-small on Punjabi test set)** | Cannot claim improvement without a before-state. All fine-tuning research starts here. | LOW | Use `evaluate` + `jiwer` libraries. Normalize text before scoring (punctuation, case). WER must be computed post-normalization — raw WER for Gurmukhi script will look artificially high due to formatting variance. |
| **Punjabi Common Voice dataset loading and preprocessing** | Standard starting point for low-resource Indian language ASR. Common Voice Punjabi is the only freely available, validated, speaker-diverse Punjabi corpus. | LOW-MEDIUM | As of 2025, HuggingFace mirrors of Common Voice have been removed; data is served via Mozilla Data Collective. Must handle audio resampling to 16kHz. Whisper's `WhisperFeatureExtractor` expects 16kHz mono. |
| **HuggingFace Transformers fine-tuning pipeline** | The standard, documented approach for Whisper fine-tuning. Well-supported, version-controlled checkpoints, Hub integration. | MEDIUM | Requires: `WhisperProcessor` (feature extractor + tokenizer), `DataCollatorSpeechSeq2SeqWithPadding`, `Seq2SeqTrainer` with `compute_metrics`. Language must be set to `"Panjabi"` and task to `"transcribe"` in both tokenizer and `generation_config`. |
| **Explicit forced decoder IDs for Punjabi** | Without forced decoder IDs, base Whisper misidentifies Punjabi audio as Urdu ~99% of the time. This is not optional. | LOW | Set `model.config.forced_decoder_ids` and `model.generation_config.language` after loading. Community reports show fine-tuning without this produces identical output to base model. |
| **WER evaluation on held-out test set** | The metric used to assess all ASR models. Industry standard. Lower is better. | LOW | Use `evaluate.load("wer")`. Apply normalization pipeline: remove punctuation, lowercase, normalize numbers. For Gurmukhi: strip punctuation but preserve script characters. CER (character error rate) is a useful secondary metric for Indic scripts where word boundaries are less clean. |
| **Sarvam REST API evaluation on same test set** | The primary competitor benchmark. v1.0 goal is "beat Sarvam WER on Punjabi." Without this, the comparison is undefined. | MEDIUM | Requires a Sarvam API key. Run same audio files through Sarvam STT endpoint. Record WER on same normalized test set. Note: No public Punjabi WER for Sarvam found; this benchmark will be established empirically during v1.0. |
| **faster-whisper model conversion (CTranslate2)** | Required to use the fine-tuned HuggingFace model with the streaming server. faster-whisper uses CTranslate2 format, not PyTorch. | LOW | Use `ct2-transformers-converter --model <hf_checkpoint> --output_dir <ct2_dir> --copy_files tokenizer.json --quantization float16`. This is a one-command operation. |
| **WebSocket streaming server (faster-whisper + VAD)** | Core deliverable. Required to demonstrate streaming capability. | HIGH | See design notes in dependency section. VAD is mandatory — without it, every 30s Whisper window fires regardless of speech content. |
| **Python streaming test client** | Required to drive the server and collect latency measurements. Validates the server works end-to-end. | MEDIUM | Client sends audio bytes over WebSocket in small chunks (e.g., 100-200ms frames). Receives partial and final transcript messages. Timestamps each send and each receive for latency calculation. |
| **Latency measurement: time-to-first-partial and time-to-final** | Explicit v1.0 requirement. Validates the streaming server meets the <2s TTFP target. Without measurement, "streaming" is unproven. | MEDIUM | Tag each audio chunk with a send timestamp. Record timestamp of first partial transcript received. Record timestamp of final transcript. Report P50/P95/P99 across multiple utterances. Separate TTFP from time-to-final — they measure different things. |

---

### Differentiators (Competitive Advantage)

Features beyond the prototype baseline that meaningfully improve research quality or future usefulness of the system.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| **CER (Character Error Rate) as secondary metric** | Gurmukhi script has complex conjuncts; a substituted character may be semantically closer than WER suggests. CER provides finer-grained signal for script-heavy evaluation. | LOW | `evaluate.load("cer")` from the same library. Run alongside WER. Useful for understanding whether errors are full word misses vs. partial character errors. |
| **Data augmentation (speed perturbation + noise overlay)** | Low-resource Punjabi data may be insufficient for robust fine-tuning. Augmentation can effectively 2-3x the training set. Research shows it improves out-of-distribution generalization. | MEDIUM | Speed perturbation at 0.9x and 1.1x using `torchaudio`. Noise overlay with real-world noise (e.g., MUSAN dataset). Apply during `prepare_dataset` step. Do not apply to validation/test splits. |
| **Partial vs. final transcript differentiation in WebSocket messages** | Gives the test client (and eventually BolKey Android) visibility into hypothesis stability. Partial messages can be shown as "tentative" in UI. Matters for IME dictation UX. | LOW-MEDIUM | Use a JSON message schema: `{"type": "partial", "text": "...", "ts_ms": 1234}` and `{"type": "final", "text": "...", "ts_ms": 1234}`. Consistent schema now prevents protocol redesign later. |
| **Multi-utterance latency benchmark script** | Single-utterance latency is insufficient for characterizing real behavior. A benchmark over 20+ utterances gives P50/P95/P99 distributions, which are what streaming latency targets mean. | LOW-MEDIUM | Pre-record or use Common Voice test audio. Loop through utterances, stream each, collect metrics. Output a summary table. |
| **Hallucination suppression via VAD gating** | Whisper hallucinates on silence — it generates text where there is none. VAD prevents sending silent frames to the ASR model entirely. Critical for dictation use cases where user pauses mid-sentence. | LOW (given library support) | Silero VAD is already integrated in `whisper-streaming` and `VoiceStreamAI`. Enable it. Use faster-whisper's built-in VAD filter (`vad_filter=True`) as a baseline, then layer Silero VAD for finer control. |
| **WER broken down by utterance length** | Streaming ASR often degrades for long utterances due to context window limits. Segmenting WER by short (1-5s), medium (5-15s), long (15-30s) utterances reveals where the model struggles. | LOW | Post-process WER results with utterance length buckets. No additional model work needed. |

---

### Anti-Features (Commonly Requested, Often Problematic)

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| **Real-time training / online learning** | Sounds like the model gets better as it's used. Appealing for personalization. | Whisper is a large encoder-decoder transformer. Online fine-tuning on a CPU or small GPU during inference is prohibitively slow and risks catastrophic forgetting. The research literature on this is sparse and results are inconsistent. | Offline batch fine-tuning on accumulated data. Periodically retrain and redeploy the checkpoint. |
| **Streaming directly from HuggingFace Transformers model** | Avoiding the conversion step (HF → CTranslate2) seems simpler. | HuggingFace Transformers inference is 4x slower than faster-whisper at the same quality. The encoder-decoder attention mechanism in PyTorch is not optimized for streaming. Latency will fail the <2s TTFP target. | Convert to CTranslate2 format via `ct2-transformers-converter` once. This is a 5-minute operation and gives 4x speed improvement. |
| **ONNX or TFLite export in v1.0** | Mobile deployment is the end goal (BolKey Android). Why not start the export path now? | ONNX/TFLite export for Whisper encoder-decoder requires non-trivial operator mapping and a separate validation pass. It is its own project. Quality should be validated on the self-hosted server first; on-device export is explicitly deferred to v1.1. | Self-hosted faster-whisper server as the v1.0 deployment target. Export path tackled in v1.1 after quality is confirmed. |
| **Streaming the raw 16kHz PCM over WebSocket without compression** | Simplest client implementation — no encoding step. | 16kHz mono PCM is 256 kbps. A 10-second utterance is 320KB. Over a local network this is fine, but it trains bad habits for real-world deployment. Also bloats any logging of test sessions. | Send 16kHz PCM locally during prototype (acceptable for v1.0), but document the intent to switch to Opus codec (compression at ~32 kbps) for any remote deployment. |
| **WER evaluation without text normalization** | Seems like "raw" WER is more honest. | Gurmukhi punctuation and diacritic variance causes the reference and prediction to differ on formatting rather than semantic content. Raw WER for Indic scripts can be 20-30% higher than normalized WER, making comparisons across systems meaningless. | Always normalize before WER scoring. Strip punctuation, normalize whitespace, apply any Gurmukhi-specific normalization (zwj/zwnj handling). Document the normalization pipeline so Sarvam comparison is apples-to-apples. |
| **Training on validation split to maximize data** | Common Voice Punjabi is small; every clip counts. | Eliminates the ability to detect overfitting during training. Training loss will drop but test WER may plateau or worsen. The HuggingFace Whisper guide explicitly warns against this — use train split for training, validation for early stopping, test for final reporting only. | If data is genuinely insufficient, use augmentation (speed perturbation, noise) on the training split instead of cannibalizing the validation split. |
| **Parallelizing fine-tuning and streaming server development** | Both are independent, so why not build simultaneously? | The streaming server requires the fine-tuned CTranslate2 model as input. Building the server with the base `whisper-small` model is fine for scaffolding, but the final integration test requires the fine-tuned model. Discovering integration issues after both are "done" is costly. | Build the server scaffolding with base whisper-small during fine-tuning. Switch to fine-tuned model once the checkpoint is ready. Sequential dependency is real. |

---

## Feature Dependencies

```
[Dataset assembly (Common Voice Punjabi)]
    └──required by──> [Baseline WER measurement]
    └──required by──> [Fine-tuning pipeline]
                          └──required by──> [Post-fine-tune WER evaluation]
                          └──required by──> [faster-whisper conversion]
                                                └──required by──> [WebSocket streaming server]
                                                                      └──required by──> [Python streaming test client]
                                                                                            └──required by──> [Latency measurement]

[Sarvam REST API evaluation]
    └──requires same test set as──> [Baseline WER measurement]
    └──requires same test set as──> [Post-fine-tune WER evaluation]
    (run after fine-tune WER to enable apples-to-apples comparison)

[VAD integration (Silero VAD)]
    └──enhances──> [WebSocket streaming server] (hallucination suppression, endpointing)
    └──required by──> [Latency measurement] (TTFP is measured from VAD speech start, not from client send)

[Data augmentation]
    └──enhances──> [Fine-tuning pipeline] (more effective training data)
    └──conflicts with──> [Validation/test split data] (never augment eval data)

[Forced decoder IDs (Punjabi)]
    └──required by──> [Fine-tuning pipeline] (must be set before training)
    └──required by──> [Baseline WER measurement] (must be set during inference too)
```

### Dependency Notes

- **Dataset assembly requires Baseline WER:** The test split from Common Voice must be reserved before any training touches the data. The train/validation/test split must be committed to before any fine-tuning begins.
- **Fine-tuning requires forced decoder IDs:** Without this, the model ignores the Punjabi language token during inference. Community reports show this is the single most common failure mode for low-resource Whisper fine-tuning.
- **faster-whisper conversion requires fine-tuned checkpoint:** The CTranslate2 model is derived from the HuggingFace checkpoint. Server development can begin with base whisper-small, but integration testing requires the fine-tuned model.
- **Latency measurement requires WebSocket server and test client:** These three features must be built together and tested together. Latency numbers are meaningless without controlled end-to-end conditions.
- **Sarvam evaluation requires same normalization as fine-tuned WER:** If normalization differs, the comparison is invalid. Define and lock in the normalization function before running any evaluation.
- **Data augmentation conflicts with evaluation data:** Speed perturbation and noise overlay must never be applied to validation or test splits. Only training data is augmented.

---

## MVP Definition

### Launch With (v1.0)

Minimum set to answer v1.0's research question: "Does a fine-tuned Whisper beat Sarvam on Punjabi WER, and can it stream?"

- [ ] **Dataset assembly + train/val/test split** — Foundation. Everything else depends on this.
- [ ] **Forced decoder IDs configuration** — Non-optional. Without it, inference silently fails for Punjabi.
- [ ] **Baseline WER (whisper-small on Punjabi test set)** — Establishes the before-state for the comparison.
- [ ] **Fine-tuning pipeline (HuggingFace Transformers, Seq2SeqTrainer)** — Core ML deliverable.
- [ ] **Post-fine-tune WER on same test set** — Proves (or disproves) that fine-tuning helps.
- [ ] **Sarvam REST API WER on same test set** — Proves (or disproves) that we beat Sarvam.
- [ ] **faster-whisper CTranslate2 conversion** — Required bridge from training to serving.
- [ ] **WebSocket streaming server (faster-whisper + Silero VAD)** — Core streaming deliverable.
- [ ] **Python streaming test client** — Drives the server, validates end-to-end operation.
- [ ] **Latency measurement (TTFP + time-to-final, P50/P95)** — Validates <2s TTFP target.

### Add After Validation (v1.x)

Features to add once v1.0 research questions are answered and quality is confirmed.

- [ ] **CER as secondary metric** — Add once WER pipeline is stable. Low effort, useful signal.
- [ ] **Multi-utterance latency benchmark script** — Add once single-utterance measurement works. Needed before claiming latency targets hold in practice.
- [ ] **Partial vs. final transcript JSON schema** — Formalize the protocol once basic streaming works.
- [ ] **Data augmentation (speed perturbation + noise)** — Add if v1.0 WER is disappointing and more training signal is needed.
- [ ] **WER breakdown by utterance length** — Add as a diagnostic if the model underperforms on short or long utterances.

### Future Consideration (v2+)

Features to defer until v1.0 quality is validated and the on-device path is confirmed viable.

- [ ] **ONNX / TFLite export** — Deferred to v1.1. Requires separate validation pipeline and depends on v1.0 quality results.
- [ ] **Android WebSocket client integration** — Lives in `bolkey-android-codespaces`. Not in scope for this project until server is stable.
- [ ] **Custom tokenizer for Punjabi (additional BPE tokens)** — Research shows 35% inference speedup for Indian languages, but adds training complexity. Worth investigating after baseline quality is good.
- [ ] **Two-pass streaming decoder (Bloomberg/U2 approach)** — Promising 2025 research for native streaming Whisper without VAD chunking. Significant implementation complexity. Not practical for v1.0 prototype.

---

## Feature Prioritization Matrix

| Feature | User Value | Implementation Cost | Priority |
|---------|------------|---------------------|----------|
| Dataset assembly + train/val/test split | HIGH | LOW | P1 |
| Forced decoder IDs (Punjabi) | HIGH | LOW | P1 |
| Baseline WER measurement | HIGH | LOW | P1 |
| HuggingFace fine-tuning pipeline | HIGH | MEDIUM | P1 |
| Post-fine-tune WER evaluation | HIGH | LOW | P1 |
| Sarvam REST API WER comparison | HIGH | MEDIUM | P1 |
| faster-whisper CTranslate2 conversion | HIGH | LOW | P1 |
| WebSocket streaming server + VAD | HIGH | HIGH | P1 |
| Python streaming test client | HIGH | MEDIUM | P1 |
| Latency measurement (TTFP + time-to-final) | HIGH | MEDIUM | P1 |
| CER secondary metric | MEDIUM | LOW | P2 |
| Multi-utterance latency benchmark | MEDIUM | LOW | P2 |
| Partial vs. final transcript JSON schema | MEDIUM | LOW | P2 |
| Data augmentation (speed perturbation + noise) | MEDIUM | MEDIUM | P2 |
| WER breakdown by utterance length | LOW | LOW | P2 |
| Custom tokenizer (additional Punjabi BPE tokens) | MEDIUM | HIGH | P3 |
| Two-pass streaming decoder (Bloomberg U2) | HIGH | HIGH | P3 |
| ONNX/TFLite export | HIGH | HIGH | P3 |

**Priority key:**
- P1: Must have for v1.0 launch
- P2: Should have, add when core is stable
- P3: Future consideration, deferred to v1.1+

---

## Competitor Feature Analysis

| Feature | Sarvam Saaras V3 | whisper-streaming (ufal) | Our Approach |
|---------|------------------|--------------------------|--------------|
| Punjabi support | Yes (22 Indian languages) | Language-agnostic, model-dependent | Fine-tuned whisper-small specifically for Punjabi |
| Streaming mode | Yes (WebSocket API) | Yes (VAD + local agreement) | Yes (faster-whisper + Silero VAD over WebSocket) |
| Self-hosted | No (cloud API) | Yes | Yes (local faster-whisper server) |
| Latency | Uncharacterized (network + cloud) | ~3.3s (long-form) | Target: <2s TTFP for short utterances |
| WER on Punjabi | No public benchmark found | No public Punjabi benchmark | Will establish empirically in v1.0 |
| IME dictation use case | Designed for it | Not specifically | Primary target: 2-15s casual Punjabi utterances |
| Cost | Per-API-call pricing | Open source | Zero marginal cost once deployed |

---

## Punjabi-Specific Research Notes

**Gurmukhi script challenges (MEDIUM confidence):**
- Whisper's pre-trained tokenizer has relatively few Punjabi Gurmukhi tokens. Inference time may be slower than for Latin-script languages due to more decoder steps per word.
- Without forced decoder IDs, Whisper defaults to Urdu (same audio characteristics, shared subcontinent training data). This must be explicitly overridden in both training config and inference config.
- Text normalization for Gurmukhi should handle: zero-width joiner (ZWJ/ZWNJ) characters, punctuation differences, and diacritics (matras). A normalization function that strips punctuation and normalizes whitespace is the minimum required.

**Common Voice Punjabi dataset (LOW-MEDIUM confidence):**
- As of October 2025, HuggingFace mirrors of Common Voice are no longer maintained. Obtain directly via Mozilla Data Collective.
- Community fine-tuning experiments with 30 hours (8,000 examples) of Punjabi audio showed sufficient data for training loss improvement, but inference config issues masked the quality gains.
- The HuggingFace Whisper Hindi fine-tuning case study showed 31.5% absolute WER reduction with only 8 hours of data — Punjabi should follow a similar pattern given linguistic proximity.

**Sarvam comparison baseline (LOW confidence):**
- No public Punjabi WER for Sarvam's Saaras API was found. The v1.0 benchmark will need to measure Sarvam WER empirically using the same Common Voice Punjabi test set.
- Sarvam's blog claims top-2 performance on the "Voice of India" benchmark but does not publish Punjabi-specific numbers.

---

## Sources

- [Fine-Tune Whisper For Multilingual ASR with HuggingFace Transformers](https://huggingface.co/blog/fine-tune-whisper) — PRIMARY reference for fine-tuning pipeline
- [HuggingFace Audio Course: Evaluation Metrics](https://huggingface.co/learn/audio-course/en/chapter5/evaluation) — WER/CER methodology
- [GitHub: ufal/whisper_streaming](https://github.com/ufal/whisper_streaming) — Streaming architecture, VAD integration, local agreement policy
- [GitHub: alesaccoia/VoiceStreamAI](https://github.com/alesaccoia/VoiceStreamAI) — WebSocket server architecture with VAD chunking
- [GitHub: ScienceIO/whisper_streaming_web](https://github.com/ScienceIO/whisper_streaming_web) — FastAPI + WebSocket streaming server reference implementation
- [Openai/Whisper Discussion #2033: Fine-tuning for Punjabi/Panjabi](https://github.com/openai/whisper/discussions/2033) — Punjabi-specific gotchas (forced decoder IDs)
- [Fine-tuning Whisper on Low-Resource Languages (arxiv 2412.15726)](https://arxiv.org/html/2412.15726v1) — Data augmentation techniques, long-form training data generation
- [Enhancing Whisper for Indian Languages via Prompt-Tuning and Tokenization (arxiv 2412.19785)](https://arxiv.org/html/2412.19785v1) — Indian language tokenization issues, custom BPE approach
- [Gladia: How to Measure Latency in STT](https://www.gladia.io/blog/measuring-latency-in-stt) — TTFP/time-to-final measurement methodology, P50/P95/P99 reporting
- [Baseten: Zero to Real-Time Transcription](https://www.baseten.co/blog/zero-to-real-time-transcription-the-complete-whisper-v3-websockets-tutorial/) — WebSocket streaming tutorial
- [Medium: Converting Fine-Tuned Whisper to Faster-Whisper via CTranslate2](https://medium.com/@balaragavesh/converting-your-fine-tuned-whisper-model-to-faster-whisper-using-ctranslate2-b272063d3204) — CTranslate2 conversion process
- [Bloomberg: Two-Pass Streaming Whisper (Interspeech 2025)](https://www.bloomberg.com/company/stories/bloombergs-ai-researchers-turn-whisper-into-a-true-streaming-asr-model-at-interspeech-2025/) — Future streaming architecture reference
- [Silero VAD integration with faster-whisper](https://medium.com/@aidenkoh/how-to-implement-high-speed-voice-recognition-in-chatbot-systems-with-whisperx-silero-vad-cdd45ea30904) — VAD parameter tuning, latency tradeoffs
- [Sarvam AI Saaras V3 Blog](https://www.sarvam.ai/blogs/asr/) — Competitor reference (no Punjabi-specific WER found)

---

*Feature research for: Punjabi Whisper fine-tuning + streaming ASR (v1.0 prototype)*
*Researched: 2026-02-25*
