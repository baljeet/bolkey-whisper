# Project Research Summary

**Project:** BolKey Whisper — Punjabi ASR Fine-Tuning + WebSocket Streaming Inference
**Domain:** Low-resource Indic ASR (Whisper fine-tuning + real-time streaming server)
**Researched:** 2026-02-25
**Confidence:** MEDIUM-HIGH (stack HIGH, architecture HIGH, features MEDIUM-HIGH, pitfalls MEDIUM-HIGH)

## Executive Summary

BolKey Whisper is a research prototype with two distinct but sequentially dependent subsystems: a fine-tuning pipeline that produces a Punjabi-specialized Whisper model, and a WebSocket streaming server that serves it with sub-2-second latency. The expert approach is well-established — HuggingFace Transformers for fine-tuning (Seq2SeqTrainer, WhisperProcessor, LoRA via PEFT on Colab-class GPU), model conversion to CTranslate2 format via `ct2-transformers-converter`, and faster-whisper as the streaming inference engine with Silero VAD gating. This stack is not a matter of debate: faster-whisper is 4x faster than native PyTorch Whisper, and the HuggingFace fine-tuning guide is the definitive reference. The only meaningful design choice is LoRA vs full fine-tuning — LoRA is required on Colab T4 (16GB VRAM) and is the right default.

The primary research question for v1.0 is binary: does fine-tuning whisper-small on Punjabi Common Voice data beat Sarvam's Saarika API on the same test set? Answering this requires a strict evaluation harness built before any training begins. The most dangerous pitfalls in this project are evaluation pitfalls, not engineering pitfalls: Whisper's built-in normalizer strips Gurmukhi vowel marks and produces meaningless WER numbers, Common Voice has documented train/test sentence overlap that inflates fine-tuning gains, and comparing WER against Sarvam on non-identical audio with different normalization produces results that cannot support any conclusion. These must be addressed in Phase 1, before a single training run executes.

The streaming server is architecturally straightforward but has two non-negotiable implementation requirements that must be built in from the start: VAD gating (to prevent silence hallucinations that corrupt the transcript buffer) and asyncio thread-pool decoupling (to prevent Whisper inference from blocking the WebSocket event loop and causing client disconnects). Both are well-documented patterns with reference implementations. The sequential dependency that governs everything is: data split → baseline WER → fine-tuning → CTranslate2 export → streaming server → latency measurement. There is limited opportunity to parallelize, and attempting to do so (e.g., building the server before the fine-tuned model exists) risks integration surprises that waste GPU compute.

## Key Findings

### Recommended Stack

The fine-tuning stack centers on transformers 5.2.0 with Seq2SeqTrainer, peft 0.18.1 for LoRA adapters (targeting `q_proj`/`v_proj` attention layers), and datasets 4.5.0 for Common Voice loading. The inference stack is entirely separate: faster-whisper 1.2.1 with CTranslate2 backend, which bundles Silero VAD v6 internally. The two stacks are bridged by a one-time `ct2-transformers-converter` command that converts the HuggingFace checkpoint to CTranslate2 format. WebSocket serving uses the `websockets` 16.0 library directly (not FastAPI) for pure asyncio streaming with no framework overhead.

The only toolchain ambiguity is the datasets 4.5.0 version (PyPI page errored during research; MEDIUM confidence). All other core versions are verified against PyPI. Avoid: the original `openai/whisper` pip package (4x slower), `whisper_streaming` by ufal (explicitly deprecated by its own authors in 2025), and WhisperX (overkill for transcription-only).

**Core technologies:**
- `transformers 5.2.0`: Whisper fine-tuning via Seq2SeqTrainer — the standard, version-controlled, Hub-integrated approach
- `peft 0.18.1`: LoRA adapters — required on Colab T4 to fit whisper-small fine-tuning in 16GB VRAM
- `faster-whisper 1.2.1`: Streaming inference engine — 4x faster than native PyTorch, built-in Silero VAD, CTranslate2 backend
- `websockets 16.0`: Async WebSocket server — pure asyncio, no framework overhead for streaming-only prototype
- `jiwer 4.0.0`: WER/CER evaluation — no HuggingFace Hub dependency, safe for offline evaluation

### Expected Features

**Must have (table stakes — v1.0):**
- Baseline WER measurement (whisper-small on Punjabi test set) — establishes the before-state; without it, improvement claims are undefined
- Forced decoder IDs configured to Punjabi (`generation_config.language = "punjabi"`) — without this, Whisper outputs Devanagari Hindi instead of Gurmukhi; WER is 100%
- Dataset assembly with sentence-overlap deduplication — leaky train/test split invalidates the "beat Sarvam" claim
- Gurmukhi-safe text normalization harness — WhisperNormalizer strips vowel marks and produces meaningless WER for Indic scripts
- Fine-tuning pipeline with early stopping and encoder freezing — prevents overfitting on small Punjabi dataset
- Post-fine-tune WER on held-out test set — proves (or disproves) that fine-tuning helped
- Sarvam REST API WER on identical test set with identical normalization — the primary competitive benchmark
- CTranslate2 model conversion — mandatory bridge from HuggingFace training to faster-whisper inference
- WebSocket streaming server with VAD gating — core streaming deliverable; VAD prevents silence hallucinations
- Python streaming test client — drives the server and validates end-to-end operation
- Latency measurement (TTFP + time-to-final, P50/P95) — validates the <2s target

**Should have (v1.x, after core validated):**
- CER as secondary metric — Gurmukhi character error rate gives finer-grained signal than word-level WER
- Multi-utterance latency benchmark (P50/P95/P99 over 20+ utterances) — single-utterance latency is insufficient
- Partial vs. final transcript JSON schema — formalize `{"type": "partial"/"final", "text": "...", "ts_ms": ...}` protocol
- Data augmentation (speed perturbation 0.9x/1.1x + noise overlay) — if v1.0 WER is disappointing, augmentation can 2-3x effective training data

**Defer (v2+):**
- ONNX/TFLite export — its own project; requires separate validation pipeline; deferred to v1.1 after server quality confirmed
- Android WebSocket client integration — lives in `bolkey-android-codespaces`; not in scope until server is stable
- Custom Punjabi tokenizer (additional Gurmukhi BPE tokens) — 35% inference speedup potential but adds training complexity
- Two-pass streaming decoder (Bloomberg/U2 approach) — promising 2025 research for native streaming Whisper; v1.0 is not the place

### Architecture Approach

The system is four discrete subsystems with clean file-system boundaries: a fine-tuning pipeline (Colab notebook + Python scripts in `preprocess/` and `train/`), a model export step (`export/convert_to_ct2.sh`), a streaming inference server (`server/` — FastAPI WebSocket + AudioBuffer + WhisperModel wrapper), and a WER evaluation suite (`eval/` — runs all three systems on the same test set). The fine-tuning and inference stacks use different model formats and share nothing at runtime — the only coupling is the CTranslate2 model directory on disk. This separation means evaluation scripts can run on any machine with the CT2 model and Sarvam API key, without starting the streaming server.

**Major components:**
1. `preprocess/` — Download Common Voice Punjabi, resample to 16kHz, normalize Gurmukhi text, build HuggingFace Dataset on disk
2. `train/` + `notebooks/` — Seq2SeqTrainer fine-tuning with WhisperProcessor, DataCollator, EarlyStoppingCallback
3. `export/convert_to_ct2.sh` — One-shot conversion of HuggingFace checkpoint to CTranslate2 format
4. `server/` — FastAPI WebSocket server: per-connection AudioBuffer (deque), VAD-gated Transcriber (faster-whisper), ConnectionManager (JSON serializer), all inference in ThreadPoolExecutor
5. `client/stream_client.py` — PyAudio mic capture at 16kHz, asyncio queue, WebSocket sender + latency timestamping
6. `eval/` — benchmark_wer.py orchestrator runs baseline whisper, fine-tuned model, and Sarvam REST API on identical WAV files and compares WER/CER via jiwer

### Critical Pitfalls

1. **Gurmukhi normalization strips vowels (Pitfall 1)** — Never use `WhisperNormalizer` for Punjabi evaluation. Implement a custom normalizer that preserves Unicode range U+0A00–U+0A7F. Validate by printing normalized strings and confirming matras are present. Run both WER and CER; if WER is low but CER is high, normalization is stripping vowels.

2. **Wrong language token produces Devanagari output (Pitfall 2)** — Set `model.generation_config.language = "punjabi"` and `model.config.forced_decoder_ids = None` and `model.config.suppress_tokens = []` before training. Verify the decoder prefix decodes to `[<|pa|>, <|transcribe|>, <|notimestamps|>]`. This must be correct before any training run executes.

3. **Common Voice sentence overlap inflates WER gains (Pitfall 3)** — Run sentence set intersection before fine-tuning. If overlap > 5%, rebuild the evaluation set by partitioning on sentence text rather than speaker. A model that memorizes training sentences will appear to dramatically beat Sarvam on a leaky test set.

4. **Blocking inference in the WebSocket event loop (Pitfall 7)** — Run `model.transcribe()` in a `ThreadPoolExecutor` via `asyncio.run_in_executor`. A synchronous handler blocks all WebSocket connections during inference; clients disconnect after 10-30 seconds. The CTranslate2 backend releases the GIL, so thread-pool execution works effectively.

5. **Silence hallucinations corrupt the transcript buffer (Pitfall 6)** — Enable `vad_filter=True` in faster-whisper AND add a secondary `no_speech_prob > 0.6` discard gate. Without both layers, Whisper generates repetitive garbage text during pauses, corrupting the running transcript state in the audio buffer.

## Implications for Roadmap

Based on research, the hard dependency chain is: `data` → `evaluation harness` → `baseline WER` → `fine-tuning` → `CTranslate2 export` → `streaming server`. Each step depends on the one before it, which dictates the phase structure. The evaluation harness (normalization, overlap check, Gurmukhi-safe WER) must be built in Phase 1 because every subsequent WER number in the project depends on it being correct.

### Phase 1: Data, Evaluation Harness, and Baseline

**Rationale:** Before any training, the evaluation infrastructure must be correct and the baseline established. This phase catches data quality issues (sentence overlap, audio format problems) and evaluation issues (normalization, language token) before GPU compute is spent. It also produces the baseline WER that motivates and contextualizes fine-tuning.
**Delivers:** Common Voice Punjabi dataset on disk with verified train/val/test splits (< 5% sentence overlap), Gurmukhi-safe text normalization function, baseline WER for stock whisper-small on the test set, correct language token configuration verified.
**Addresses features:** Baseline WER measurement, dataset assembly with split, forced decoder IDs, text normalization pipeline.
**Avoids pitfalls:** Pitfall 1 (normalization strips vowels), Pitfall 2 (wrong language token), Pitfall 3 (sentence overlap in test set).

### Phase 2: Fine-Tuning Pipeline

**Rationale:** Fine-tuning depends on the Phase 1 dataset and normalization pipeline. This is the core ML deliverable but it cannot produce valid results without Phase 1 being correct. The fine-tuning must include early stopping and encoder freezing from the start to avoid overfitting on the small Punjabi dataset.
**Delivers:** Fine-tuned whisper-small checkpoint (HuggingFace format), post-fine-tune WER on held-out test set, training loss/eval loss curves confirming no overfitting.
**Uses:** transformers 5.2.0, peft 0.18.1 (LoRA), accelerate 1.12.0, Seq2SeqTrainer, EarlyStoppingCallback, Colab/Kaggle T4 GPU.
**Implements:** `train/` + `notebooks/02_finetune.ipynb` architecture component.
**Avoids pitfalls:** Pitfall 4 (overfitting — encoder freezing + early stopping required from the start).

### Phase 3: Model Export and Sarvam Comparison

**Rationale:** After the fine-tuned checkpoint is available, export to CTranslate2 format (the bridge to the streaming server) and run the Sarvam comparison on identical audio with identical normalization. The Sarvam evaluation must use the same WAV files and the same normalization pipeline as Phase 1/2 — any deviation invalidates the comparison.
**Delivers:** CTranslate2 model directory (`models/whisper-small-pa-ct2/`), Sarvam REST API WER on the same test set, three-way comparison table (baseline vs fine-tuned vs Sarvam), WER and CER for all three systems.
**Uses:** ctranslate2 4.7.1, jiwer 4.0.0, httpx (async Sarvam REST calls), eval/ scripts.
**Implements:** `export/` and `eval/` architecture components.
**Avoids pitfalls:** Pitfall 8 (Sarvam comparison on mismatched audio/normalization — same WAV files, same normalization, async batch Sarvam calls for full test set).

### Phase 4: Streaming Server and Test Client

**Rationale:** The streaming server requires the CTranslate2 model (Phase 3 output). Server scaffolding can be developed with the stock `openai/whisper-small` model during Phase 2/3, but integration testing requires the fine-tuned model. The async threading architecture and VAD gating must be built in from the start — retrofitting these after basic streaming works requires rewriting the entire message loop.
**Delivers:** FastAPI WebSocket server with per-connection AudioBuffer, VAD-gated transcription (faster-whisper + Silero VAD), inference running in ThreadPoolExecutor. Python test client with PyAudio mic capture. Latency measurements (TTFP, time-to-final) reported as P50/P95 over multiple utterances.
**Uses:** faster-whisper 1.2.1, websockets 16.0, silero-vad (bundled), asyncio ThreadPoolExecutor.
**Implements:** `server/`, `client/` architecture components.
**Avoids pitfalls:** Pitfall 5 (VAD chunk boundaries — LocalAgreement-2 policy + 200ms chunk padding), Pitfall 6 (silence hallucinations — vad_filter=True + no_speech_prob gate), Pitfall 7 (event loop blocking — run_in_executor from day one).

### Phase Ordering Rationale

- Phase 1 before Phase 2: Training on a leaky or incorrectly evaluated dataset wastes GPU compute and produces invalid results. The evaluation harness is the foundation.
- Phase 2 before Phase 3: The CTranslate2 export requires the HuggingFace checkpoint. Sarvam comparison must wait for the fine-tuned model to be available for a meaningful three-way comparison.
- Phase 3 before Phase 4 (integration, not scaffolding): Server scaffolding can run in parallel with Phase 2/3 using the stock whisper-small model. But integration testing and latency measurement require the fine-tuned CTranslate2 model.
- Streaming server (Phase 4) last: It is the demo artifact but has no bearing on the primary research question (WER comparison). Research question must be answered first.

### Research Flags

Phases likely needing deeper research during planning:
- **Phase 2 (Fine-Tuning):** LoRA hyperparameters for whisper-small on Punjabi-scale data (hundreds to a few thousand examples) are not well-documented for this exact size regime. The encoder freezing schedule (when to unfreeze) needs investigation. Also: whether Common Voice Punjabi data size warrants data augmentation in v1.0 or whether it should wait for v1.x.
- **Phase 3 (Sarvam Comparison):** No public Punjabi WER benchmark for Sarvam found anywhere. The evaluation methodology (async batch REST calls, rate limiting, audio format requirements) needs validation against Sarvam's actual API behavior. Sarvam may return Latin transliteration rather than Gurmukhi for some inputs.

Phases with standard patterns (skip research-phase):
- **Phase 1 (Data + Baseline):** Well-documented HuggingFace Common Voice loading, WhisperProcessor preprocessing, jiwer evaluation. The patterns are established; the Punjabi-specific normalization details are captured in PITFALLS.md.
- **Phase 4 (Streaming Server):** VAD-gated chunked streaming with faster-whisper is a well-documented pattern with multiple reference implementations (VoiceStreamAI, whisper_streaming_web). The asyncio thread-pool decoupling pattern is also standard.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All core versions verified against PyPI except datasets 4.5.0 (MEDIUM — PyPI page errored). Stack choices are unambiguous: faster-whisper, LoRA, websockets. |
| Features | MEDIUM-HIGH | Core fine-tuning features: HIGH. Punjabi-specific dataset quality and Common Voice Punjabi data volume: MEDIUM. Sarvam WER baseline: LOW (no public Punjabi benchmark found anywhere). |
| Architecture | HIGH | All four subsystems have direct reference implementations. Component boundaries, data flow, and file structure are well-validated against SYSTRAN/faster-whisper, VoiceStreamAI, and whisper_streaming_web. |
| Pitfalls | MEDIUM-HIGH | Core pitfalls documented from peer-reviewed sources (EMNLP 2024 normalization paper, arXiv 2412.15726, Kaldi Common Voice overlap issue). Sarvam-specific comparison pitfalls inferred from general ASR evaluation literature rather than Sarvam-specific documentation. |

**Overall confidence:** MEDIUM-HIGH

### Gaps to Address

- **Sarvam Punjabi WER baseline is unknown:** No public benchmark found. The v1.0 project will establish this empirically. The risk is that Sarvam's WER on Punjabi is already very good and fine-tuning whisper-small (a much smaller model) cannot beat it regardless of training quality. This is a project risk, not an engineering risk — validate with a small Sarvam API sample before committing to full fine-tuning.

- **Common Voice Punjabi data volume is uncertain:** Research found references to "a few hundred hours" but validated subsets may be much smaller (< 50 hours). The fine-tuning approach (full vs LoRA, augmentation in v1.0 vs v1.x) depends on actual available training data. Check data volume before finalizing training hyperparameters.

- **datasets 4.5.0 version confidence is MEDIUM:** PyPI page errored during research. Verify the exact available version before environment setup. This does not change the toolchain choice, only the pinned version.

- **Sarvam output script (Gurmukhi vs Latin):** It is unclear from available documentation whether Sarvam's API always returns Gurmukhi script for `language_code=pa-IN`. If it returns Latin transliteration, WER comparison against Gurmukhi ground truth requires a transliteration → Gurmukhi conversion step, or the evaluation methodology must change. Validate with a test API call before building the evaluation harness.

## Sources

### Primary (HIGH confidence)
- PyPI: faster-whisper 1.2.1, transformers 5.2.0, peft 0.18.1, accelerate 1.12.0, silero-vad 6.2.1, websockets 16.0, jiwer 4.0.0, ctranslate2 4.7.1 — all verified
- SYSTRAN/faster-whisper GitHub — VAD parameters, WhisperModel API, streaming generator
- HuggingFace Blog: Fine-Tune Whisper For Multilingual ASR — complete fine-tuning pipeline reference
- VoiceStreamAI (alesaccoia) — per-connection buffering pattern, VAD factory, WebSocket architecture
- whisper_streaming_web (ScienceIO) — FastAPI + WebSocket server architecture reference
- What is Lost in Normalization? Pitfalls in Multilingual ASR Evaluation (EMNLP 2024, arXiv 2409.02449) — Whisper normalization strips Indic vowel marks

### Secondary (MEDIUM confidence)
- PyPI: datasets 4.5.0 — verified via web search (PyPI page errored)
- HuggingFace Fine-Tune Whisper blog (2022) — patterns still valid in transformers 5.x
- arXiv 2412.15726: Fine-Tuning Whisper on Low-Resource Languages — data augmentation, overfitting failure modes
- whisper_streaming (ufal) — LocalAgreement policy, VAD integration (deprecated tool, valid patterns)
- Kaldi issue #2141 — Common Voice train/test sentence overlap
- CTranslate2 conversion guide (community article) — conversion process validated as well-established
- Benchmarking Whisper on Pashto, Punjabi, Urdu (ACL 2025 CHIPSAL) — Whisper-small WER >90% on Punjabi without fine-tuning
- openai/whisper Discussion #2033 — Punjabi forced decoder ID gotchas

### Tertiary (LOW confidence)
- Sarvam AI Saarika V3 Blog — no Punjabi-specific WER found; "Voice of India" benchmark claim unverified for Punjabi
- Common Voice Punjabi dataset volume — references to available data size are inconsistent across sources; actual validated hours unknown
- HuggingFace Common Voice pa-IN mirror status — as of October 2025, HF mirrors removed; Mozilla Data Collective is now the source; HF Hub access behavior unverified

---
*Research completed: 2026-02-25*
*Ready for roadmap: yes*
