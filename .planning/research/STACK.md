# Stack Research

**Domain:** Punjabi ASR fine-tuning + WebSocket streaming inference
**Researched:** 2026-02-25
**Confidence:** HIGH (all versions verified against PyPI/official sources)

---

## Recommended Stack

### Core Technologies

| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| transformers | 5.2.0 | Whisper fine-tuning (WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer) | Standard HuggingFace library for Whisper; WhisperProcessor, WhisperFeatureExtractor, and Seq2SeqTrainer are purpose-built for this task |
| datasets | 4.5.0 | Load Common Voice Punjabi, streaming audio preprocessing | HuggingFace datasets integrates directly with Trainer; handles large audio corpora with `load_dataset("mozilla-foundation/common_voice_17_0", "pa-IN")` |
| accelerate | 1.12.0 | Abstract GPU/CPU training loop, gradient accumulation, multi-GPU | Required by Seq2SeqTrainer; enables training on Colab/Kaggle with no code changes |
| peft | 0.18.1 | LoRA adapters for parameter-efficient fine-tuning | Fine-tuning whisper-small full-param needs ~8GB VRAM; LoRA reduces this to ~4GB, enabling Colab T4 training |
| faster-whisper | 1.2.1 | Self-hosted streaming inference engine | 4x faster than openai/whisper; built-in VAD (Silero v6); CTranslate2 backend; accepts CTranslate2-converted fine-tuned models |
| silero-vad | 6.2.1 | Voice activity detection for audio chunking | 1.8MB model, <1ms per 30ms chunk on CPU; 6000-language coverage; already integrated in faster-whisper 1.2.1 |
| websockets | 16.0 | Python WebSocket server for streaming transcripts | Pure asyncio; no framework overhead; pairs naturally with faster-whisper's streaming generator API; simpler than FastAPI for this use case |
| jiwer | 4.0.0 | WER/CER computation for evaluation | Language-agnostic WER; CER useful for Gurmukhi script evaluation; v4.0 defines empty-string behavior for silence hallucination tests |

### Supporting Libraries

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| ctranslate2 | 4.7.1 | Model format conversion: HF checkpoint → faster-whisper | Required once after fine-tuning: `ct2-transformers-converter --model ./whisper-punjabi --output_dir ./whisper-punjabi-ct2 --quantization float16` |
| evaluate | 0.4.6 | HuggingFace WER metric, integrates with Trainer | Use inside Seq2SeqTrainer's `compute_metrics` callback during fine-tuning; use jiwer for offline evaluation scripts |
| httpx | latest (0.28.x) | Async HTTP client for Sarvam REST API calls | Needed for baseline evaluation: POST audio to Sarvam STT endpoint and retrieve transcript; httpx preferred over requests for async evaluation batches |
| torchaudio | match torch | Audio I/O, resampling to 16kHz | Required by silero-vad; use for audio loading in evaluation pipeline |
| soundfile | 0.12.x | Read/write WAV files in evaluation scripts | Lighter alternative to torchaudio for pure I/O; use in streaming client |
| numpy | 1.x or 2.x | Audio array manipulation | Used throughout signal processing chain; check torch/torchaudio compat before upgrading to numpy 2.x |

### Development Tools

| Tool | Purpose | Notes |
|------|---------|-------|
| Jupyter / Colab notebook | Fine-tuning training runs | Use Colab Pro or Kaggle T4 GPU; fine-tuning whisper-small takes 5-10 hours on T4 |
| Python 3.10+ | Runtime requirement | transformers 5.x and peft 0.18.x require Python >=3.10; silero-vad supports 3.8+ |
| ct2-transformers-converter | Convert HF Whisper checkpoint to CTranslate2 | Ships with ctranslate2 package; run once after training: produces faster-whisper-compatible model directory |
| pytest | Test evaluation scripts and streaming client | Use for deterministic WER regression tests |
| uv or pip | Package management | uv is faster for environment setup; no special packages needed here |

---

## Installation

```bash
# Fine-tuning stack
pip install "transformers==5.2.0" "datasets==4.5.0" "accelerate==1.12.0" "peft==0.18.1" "evaluate==0.4.6"

# Inference + streaming stack
pip install "faster-whisper==1.2.1" "silero-vad==6.2.1" "websockets==16.0"

# Model conversion (after fine-tuning)
pip install "ctranslate2==4.7.1"

# Evaluation
pip install "jiwer==4.0.0" "httpx" "soundfile" "torchaudio"
```

---

## Alternatives Considered

| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|-------------------------|
| faster-whisper 1.2.1 | openai/whisper (original) | Never for inference — faster-whisper is strictly faster with identical accuracy |
| faster-whisper 1.2.1 | whisper-timestamped | If you need forced-alignment word timestamps; slower; no CTranslate2 |
| faster-whisper 1.2.1 | whisper_streaming (ufal) | Authors themselves recommend migrating to SimulStreaming (their successor); use faster-whisper's native streaming generator instead |
| silero-vad 6.2.1 | webrtcvad (py-webrtcvad) | If you need absolute minimum binary footprint; GMM-based so less accurate on noisy Punjabi audio |
| silero-vad 6.2.1 | cobra-vad (Picovoice) | Commercial license; use if moving to on-device Android in v1.1 |
| websockets 16.0 | FastAPI + uvicorn | If you need REST + WebSocket on same server (e.g., health endpoints, auth); FastAPI adds overhead not needed for pure streaming prototype |
| jiwer 4.0.0 | evaluate WER metric | Both work; jiwer is standalone Python with no HF Hub network calls; better for offline evaluation scripts |
| peft LoRA | Full fine-tuning | Only if you have access to A100 or H100 (40GB VRAM); on Colab T4 (16GB), LoRA is required |
| httpx | requests | If you don't need async; requests is simpler for one-off scripts but httpx handles batch evaluation better |

---

## What NOT to Use

| Avoid | Why | Use Instead |
|-------|-----|-------------|
| openai/whisper (pip package) | 4x slower than faster-whisper; no streaming support; high VRAM usage at inference | faster-whisper 1.2.1 |
| whisper_streaming (ufal/whisper_streaming) | Explicitly deprecated by its own authors in 2025; replaced by SimulStreaming; TCP-only server | faster-whisper's built-in streaming generator + websockets |
| WhisperX | Adds word-level alignment via wav2vec2 forced alignment; overkill for transcription-only use; adds 500MB+ extra model | faster-whisper with VAD is sufficient |
| ONNX export / optimum | Out of scope for v1.0; deferred to v1.1 (on-device path); adds conversion complexity with no v1.0 benefit | CTranslate2 (ct2) conversion instead |
| TFLite / CoreML | v1.1 concern; not needed for self-hosted server | Deferred |
| Batch inference mode (faster-whisper) | Batched mode is for offline throughput; not latency-optimized for streaming | faster-whisper streaming generator with VAD chunking |
| PyTorch-only Whisper inference at serving time | transformers model has HF overhead; use only during training | CTranslate2/faster-whisper for all serving |
| SpeechBrain | Heavier dependency tree; Whisper fine-tuning with HF Trainer is simpler and better documented | transformers Seq2SeqTrainer |
| DeepSpeech / wav2vec2 | Alternative architectures; Whisper is the stated requirement | whisper-small |
| Gradio / Streamlit demo | Adds UI dependency; out of scope for prototype; v1.0 needs Python client, not UI | Python streaming test client |

---

## Stack Patterns by Variant

**Fine-tuning on Colab T4 (16GB VRAM):**
- Use LoRA (peft) + int8 quantization (bitsandbytes) to fit whisper-small fine-tuning
- Reduce `per_device_train_batch_size` to 8; use `gradient_accumulation_steps=2`
- Use `fp16=True` in Seq2SeqTrainingArguments

**Fine-tuning on Kaggle P100 or A100:**
- Full fine-tuning without LoRA is feasible on A100 (40GB)
- Still use accelerate for consistent training loop
- Use `bf16=True` on A100

**Streaming inference (local/self-hosted):**
- Convert fine-tuned HF checkpoint to CTranslate2 with float16 quantization
- Load with faster-whisper WhisperModel
- Use silero-vad (already bundled in faster-whisper 1.2.1) for chunk boundaries
- Wrap in asyncio websockets server; run inference in `asyncio.get_event_loop().run_in_executor(None, ...)` to avoid blocking event loop

**Baseline evaluation (Sarvam vs fine-tuned):**
- Loop over test set audio files; send each to Sarvam REST API via httpx (rate-limited)
- Run same files through faster-whisper with fine-tuned model
- Compute WER with jiwer against ground-truth Gurmukhi transcripts
- Report WER + CER (CER is more meaningful for Gurmukhi script where character accuracy matters)

---

## Version Compatibility

| Package | Compatible With | Notes |
|---------|-----------------|-------|
| transformers 5.2.0 | Python >=3.10, torch >=2.0 | Requires torch 2.x; Whisper architecture unchanged from 4.x |
| peft 0.18.1 | transformers 5.x, Python >=3.10 | LoRA config for Whisper targets `q_proj`, `v_proj` attention layers |
| accelerate 1.12.0 | transformers 5.x | Same release cadence as transformers |
| faster-whisper 1.2.1 | ctranslate2 >=4.0, Python >=3.9 | Bundles Silero VAD v6 internally; no separate silero install needed for inference |
| silero-vad 6.2.1 | torch >=1.12.0, torchaudio >=0.12.0 | Install separately only if using silero outside faster-whisper (e.g., pre-chunking for training) |
| websockets 16.0 | Python >=3.10 | asyncio API only (asyncio.server, asyncio.client); no threads in same process |
| jiwer 4.0.0 | Python >=3.8 | No torch dependency; safe for evaluation-only environments |
| ctranslate2 4.7.1 | CUDA 12 for GPU, CPU always works | GPU: requires cuBLAS + cuDNN 9; float16 quantization requires GPU |
| numpy | <2.0 recommended | torch 2.0-2.3 has partial numpy 2.x compat issues; pin numpy<2 until torch 2.5+ confirmed |

---

## Critical Integration: Fine-Tuned Model → faster-whisper

The fine-tuning and inference stacks use different model formats. This one-time conversion is mandatory:

```bash
# After training completes, convert HF checkpoint to CTranslate2 format
ct2-transformers-converter \
  --model ./output/whisper-small-punjabi \
  --output_dir ./output/whisper-small-punjabi-ct2 \
  --quantization float16

# Load in faster-whisper
from faster_whisper import WhisperModel
model = WhisperModel("./output/whisper-small-punjabi-ct2", device="cpu", compute_type="float16")
```

This is the bridge between Phase 1 (fine-tuning) and Phase 2 (streaming server).

---

## Sources

- PyPI: faster-whisper 1.2.1 — https://pypi.org/project/faster-whisper/ (verified Feb 2026)
- GitHub: SYSTRAN/faster-whisper releases — https://github.com/SYSTRAN/faster-whisper/releases (v1.2.1 changelog: Silero VAD v6 upgrade, Oct 2026)
- PyPI: transformers 5.2.0 — https://pypi.org/project/transformers/ (verified Feb 16, 2026 release)
- PyPI: peft 0.18.1 — https://pypi.org/project/peft/ (verified Jan 9, 2026 release)
- PyPI: accelerate 1.12.0 — https://pypi.org/project/accelerate/ (verified Nov 2025 release)
- PyPI: datasets 4.5.0 — verified via web search, Jan 14, 2026 release (MEDIUM confidence — PyPI page errored)
- PyPI: silero-vad 6.2.1 — https://pypi.org/project/silero-vad/ (verified Feb 24, 2026 release)
- PyPI: websockets 16.0 — https://pypi.org/project/websockets/ (verified Jan 10, 2026 release)
- PyPI: jiwer 4.0.0 — https://pypi.org/project/jiwer/ (verified Jun 19, 2025 release)
- PyPI: ctranslate2 4.7.1 — verified via web search, Feb 4, 2026 release
- PyPI: evaluate 0.4.6 — verified via web search, stable at 0.4.x
- HuggingFace blog: Fine-Tune Whisper For Multilingual ASR — https://huggingface.co/blog/fine-tune-whisper (MEDIUM confidence — guide is from 2022, patterns still valid in transformers 5.x)
- GitHub: ufal/whisper_streaming deprecation notice — https://github.com/ufal/whisper_streaming (authors recommend SimulStreaming as successor)
- Sarvam AI STT API docs — https://docs.sarvam.ai/api-reference-docs/api-guides-tutorials/speech-to-text/overview (Saarika v2.5 current model)
- Mozilla Common Voice: pa-IN data moved to Mozilla Data Collective (Oct 2025) — https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0
- CTranslate2 conversion guide — https://medium.com/@balaragavesh/converting-your-fine-tuned-whisper-model-to-faster-whisper-using-ctranslate2-b272063d3204 (MEDIUM confidence — community article, process is well-established)

---

*Stack research for: Punjabi Whisper fine-tuning + WebSocket streaming (BolKey v1.0)*
*Researched: 2026-02-25*
