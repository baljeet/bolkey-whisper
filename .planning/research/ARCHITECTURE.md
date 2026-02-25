# Architecture Research

**Domain:** Punjabi ASR — fine-tuning pipeline + streaming inference server
**Researched:** 2026-02-25
**Confidence:** HIGH (core patterns verified against official docs and established repos)

## Standard Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    SUBSYSTEM A: Fine-Tuning Pipeline             │
│                  (Google Colab / Kaggle notebook)                │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐ │
│  │ Data Prep    │  │  HF Trainer  │  │   Model Export         │ │
│  │ (preprocess/ │→ │  (train/)    │→ │   (export/)            │ │
│  │  scripts)    │  │              │  │  ct2-transformers-      │ │
│  └──────────────┘  └──────────────┘  │  converter → CT2 dir   │ │
│                                      └────────────────────────┘ │
│       ↓ Common Voice Punjabi (pa)          ↓ model.bin + config │
│       ↓ 16kHz audio + Gurmukhi labels      ↓ written to disk    │
└──────────────────────────────────────────────────────────────────┘
                                    │ converted model dir (CT2)
                                    ▼
┌─────────────────────────────────────────────────────────────────┐
│                    SUBSYSTEM B: Streaming Inference Server        │
│                  (Python process, local or remote host)          │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    FastAPI Application                    │   │
│  │  ┌──────────────┐          ┌──────────────────────────┐  │   │
│  │  │  WebSocket   │          │   ConnectionManager       │  │   │
│  │  │  /ws/transcribe│◄───────│   (per-conn state)        │  │   │
│  │  └──────┬───────┘          └──────────────────────────┘  │   │
│  └─────────┼─────────────────────────────────────────────────┘  │
│            │ raw PCM bytes (16kHz, int16, mono)                  │
│            ▼                                                      │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                     AudioBuffer                           │   │
│  │  Accumulates chunks → emits speech segments via Silero   │   │
│  │  VAD (built into faster-whisper, vad_filter=True)        │   │
│  └─────────────────────────┬────────────────────────────────┘   │
│                             │ numpy float32 segment              │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              faster-whisper WhisperModel                  │   │
│  │    model.transcribe(segment, language="pa",               │   │
│  │                     task="transcribe")                    │   │
│  │    yields: (text, start_ts, end_ts, is_final)            │   │
│  └─────────────────────────┬────────────────────────────────┘   │
│                             │ JSON {"text": ..., "final": bool}  │
│                             ▼                                    │
│                     WebSocket response                           │
└─────────────────────────────────────────────────────────────────┘
                                    ▲
┌─────────────────────────────────────────────────────────────────┐
│                    SUBSYSTEM C: Test Client                       │
├─────────────────────────────────────────────────────────────────┤
│  PyAudio mic capture (16kHz, int16, mono) → chunk queue          │
│  asyncio websockets sender → server /ws/transcribe               │
│  Receiver prints partial + final transcripts + timestamps        │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    SUBSYSTEM D: WER Evaluation                   │
├─────────────────────────────────────────────────────────────────┤
│  eval/                                                           │
│  ├── benchmark_wer.py     # runs all 3 systems on test set      │
│  ├── sarvam_client.py     # calls Sarvam REST POST /speech-     │
│  │                        #   to-text, language_code=pa-IN      │
│  ├── baseline_whisper.py  # runs stock whisper-small on files   │
│  ├── finetuned_whisper.py # runs fine-tuned CT2 model on files  │
│  └── report.py            # jiwer WER/CER, prints comparison    │
└─────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| `preprocess/` | Download Common Voice pa, resample to 16kHz, normalize Gurmukhi text, build HF Dataset | Python + `datasets`, `librosa`/`soundfile` |
| `train/` | Seq2Seq fine-tuning with WhisperProcessor + Seq2SeqTrainer; checkpoint saving | HuggingFace `transformers` |
| `export/` | Convert HF checkpoint to CTranslate2 format for faster-whisper | `ct2-transformers-converter` CLI |
| `AudioBuffer` | Per-connection circular buffer; feeds raw PCM into VAD-gated transcription loop | Pure Python `collections.deque` |
| `WhisperModel` (faster-whisper) | CTranslate2-backed inference; built-in Silero VAD via `vad_filter=True`; yields segments | `faster-whisper` library |
| `ConnectionManager` | Tracks active WebSocket connections, serializes JSON responses | FastAPI/Starlette WebSocket |
| `PyAudio client` | Captures mic at 16kHz int16, pushes 100ms chunks over WebSocket async | `pyaudio` + `websockets` |
| `sarvam_client.py` | POSTs audio files to `https://api.sarvam.ai/speech-to-text` with `language_code=pa-IN` | `requests` library |
| `benchmark_wer.py` | Runs all three systems against the same test WAV files + reference transcripts | `jiwer` for WER/CER |

## Recommended Project Structure

```
bolkey-whisper/
├── notebooks/                   # Colab/Kaggle execution environment
│   ├── 01_baseline_eval.ipynb   # Whisper-small WER on pa test set (no training)
│   ├── 02_finetune.ipynb        # Full fine-tuning run, saves checkpoint
│   └── 03_export.ipynb          # ct2-transformers-converter, downloads CT2 model
│
├── preprocess/                  # Data pipeline scripts (importable by notebooks)
│   ├── download_cv.py           # Load mozilla-foundation/common_voice_XX_0, pa
│   ├── normalize_text.py        # Gurmukhi text normalization (strip punct, normalize unicode)
│   ├── prepare_dataset.py       # Resample to 16kHz, extract log-mel features, encode labels
│   └── split.py                 # Train/dev/test split; saves to disk as HF Dataset
│
├── train/
│   ├── config.py                # Hyperparams: base_model, lr, batch_size, max_steps
│   ├── collator.py              # DataCollatorSpeechSeq2SeqWithPadding
│   ├── metrics.py               # compute_metrics with jiwer WER
│   └── train.py                 # Seq2SeqTrainer entry point
│
├── export/
│   └── convert_to_ct2.sh        # ct2-transformers-converter --quantization int8
│
├── server/
│   ├── main.py                  # FastAPI app, WebSocket endpoint /ws/transcribe
│   ├── audio_buffer.py          # Per-connection PCM accumulator, emits segments
│   ├── transcriber.py           # WhisperModel wrapper: load CT2 model, transcribe()
│   ├── connection_manager.py    # WebSocket lifecycle, JSON serializer
│   └── config.py                # Model path, VAD params, host/port, language="pa"
│
├── client/
│   ├── stream_client.py         # PyAudio → asyncio queue → WebSocket sender
│   └── latency_measure.py       # Timestamps: first chunk sent vs first partial received
│
├── eval/
│   ├── benchmark_wer.py         # Orchestrator: runs all 3 systems, collects results
│   ├── sarvam_client.py         # Sarvam REST API caller (pa-IN, saarika:v2.5)
│   ├── baseline_whisper.py      # Stock whisper-small on test files
│   ├── finetuned_whisper.py     # CT2 fine-tuned model on test files
│   └── report.py                # jiwer.wer(), prints table: baseline vs fine-tuned vs Sarvam
│
├── models/                      # Gitignored; stores CT2 model weights locally
│   └── whisper-small-pa-ct2/
│       ├── model.bin
│       ├── config.json
│       ├── tokenizer.json
│       └── preprocessor_config.json
│
├── data/                        # Gitignored; HF Dataset cache + test WAV files
│   ├── cv_pa_prepared/
│   └── test_wavs/
│
└── requirements.txt
```

### Structure Rationale

- **notebooks/:** Colab/Kaggle cells call into `preprocess/` and `train/` as Python modules — avoids duplicating logic between notebook and script.
- **server/ vs client/:** Separate packages so client can be run independently against any WebSocket server (or the production bolkey-backend).
- **eval/:** Isolated from server code so evaluation can run on any machine with just an audio directory + Sarvam API key, without starting the streaming server.
- **models/ + data/:** Gitignored large artifacts. `export/convert_to_ct2.sh` is the reproducible recipe to regenerate `models/`.

## Architectural Patterns

### Pattern 1: VAD-Gated Chunked Streaming

**What:** Audio arrives as a continuous PCM byte stream from the client. Rather than running Whisper on every fixed-size chunk (which produces hallucinations on silence), Silero VAD gates what reaches the model. faster-whisper exposes this natively via `vad_filter=True`.

**When to use:** Any streaming Whisper deployment. Without VAD gating, silence and background noise cause Whisper to hallucinate text (a well-documented failure mode).

**Trade-offs:** Adds ~1ms latency per 30ms chunk (Silero VAD is 1.8MB, processes 30ms chunks in ~1ms). Eliminates silence hallucinations. Slightly increases first-word latency because VAD must accumulate enough audio to detect speech onset.

**Example:**
```python
# server/transcriber.py
from faster_whisper import WhisperModel

class Transcriber:
    def __init__(self, model_path: str):
        self.model = WhisperModel(
            model_path,
            device="cpu",          # "cuda" if GPU available
            compute_type="int8",   # quantized CT2 model
        )

    def transcribe(self, audio_np):  # float32 numpy, 16kHz mono
        segments, info = self.model.transcribe(
            audio_np,
            language="pa",
            task="transcribe",
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
        )
        for seg in segments:
            yield seg.text, seg.start, seg.end
```

### Pattern 2: Per-Connection Audio Buffer with Segment Emission

**What:** Each WebSocket connection maintains an isolated deque of raw PCM bytes. The buffer accumulates chunks until it reaches a minimum segment length (e.g., 1 second), then emits a float32 numpy array for transcription. After a final result, the buffer resets.

**When to use:** Multi-client WebSocket server where each connection has independent audio state. Prevents audio from one connection contaminating another.

**Trade-offs:** Memory grows linearly with connected clients and utterance length. For IME dictation (2-15s utterances), this is negligible. Does not support true continuous long-form streaming (would need a sliding window approach for that).

**Example:**
```python
# server/audio_buffer.py
import numpy as np
from collections import deque

class AudioBuffer:
    def __init__(self, sample_rate=16000, min_seconds=1.0):
        self._chunks = deque()
        self._sample_rate = sample_rate
        self._min_samples = int(sample_rate * min_seconds)

    def push(self, raw_bytes: bytes):
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self._chunks.append(pcm)

    def get_audio(self) -> np.ndarray | None:
        total = sum(len(c) for c in self._chunks)
        if total < self._min_samples:
            return None
        return np.concatenate(list(self._chunks))

    def reset(self):
        self._chunks.clear()
```

### Pattern 3: HuggingFace → CTranslate2 Export Pipeline

**What:** Fine-tune with HuggingFace `Seq2SeqTrainer` (PyTorch), save checkpoint to disk or HF Hub, then convert once to CTranslate2 format for faster-whisper inference. The fine-tuned CT2 model is a drop-in replacement — same API as stock `WhisperModel("openai/whisper-small")`.

**When to use:** Always. Training in HF Transformers is the standard; inference with faster-whisper is 2-4x faster than native PyTorch and supports quantized int8 for CPU deployment.

**Trade-offs:** Conversion step (once) takes ~5 minutes. CT2 format is not directly loadable by HF pipelines without converting back. Model weights are stored in a separate directory from the HF checkpoint.

**Example:**
```bash
# export/convert_to_ct2.sh
ct2-transformers-converter \
  --model ./checkpoints/whisper-small-pa \
  --output_dir ./models/whisper-small-pa-ct2 \
  --copy_files tokenizer.json preprocessor_config.json \
  --quantization int8
```

## Data Flow

### Fine-Tuning Flow

```
Common Voice Punjabi (HF Hub, pa)
    │
    ▼
download_cv.py
    │ raw audio arrays + Gurmukhi text labels
    ▼
normalize_text.py
    │ cleaned labels (strip non-Gurmukhi punct, unicode normalization)
    ▼
prepare_dataset.py
    │ input_features: log-mel spectrogram (80 bins, 3000 frames)
    │ labels: token IDs from WhisperTokenizer(language="pa")
    ▼
HF Dataset (saved to disk)
    │
    ▼
Seq2SeqTrainer.train()
    │ best checkpoint (by eval WER)
    ▼
./checkpoints/whisper-small-pa/
    │
    ▼
ct2-transformers-converter
    │
    ▼
./models/whisper-small-pa-ct2/   ← production artifact
```

### Streaming Request Flow

```
Microphone (PyAudio, 16kHz int16 mono)
    │ 100ms PCM chunks (3200 bytes per chunk)
    ▼
stream_client.py (asyncio queue)
    │ raw bytes over WebSocket
    ▼
FastAPI /ws/transcribe handler
    │
    ├─► AudioBuffer.push(raw_bytes)
    │
    ▼
AudioBuffer.get_audio()   [if >= 1 second accumulated]
    │ float32 numpy array
    ▼
Transcriber.transcribe(audio_np)
    │ faster-whisper with vad_filter=True, language="pa"
    ├─► partial segments (is_final=False) → sent as they yield
    └─► final segment (is_final=True) → AudioBuffer.reset()
    │
    ▼ JSON {"text": "...", "start": 0.0, "end": 1.4, "final": true}
    │
    ▼
WebSocket response to client
    │
    ▼
stream_client.py prints transcript + records latency timestamps
```

### WER Evaluation Flow

```
data/test_wavs/ (ground-truth WAV + reference transcript pairs)
    │
    ├─► baseline_whisper.py  → stock whisper-small (pa, transcribe)
    ├─► finetuned_whisper.py → CT2 fine-tuned model  (pa, transcribe)
    └─► sarvam_client.py     → POST /speech-to-text (language_code=pa-IN)
    │
    ▼ (hypothesis, reference) pairs for each system
    ▼
report.py
    │ jiwer.wer(references, hypotheses) per system
    │ jiwer.cer() for character-level (important for Gurmukhi)
    ▼
Printed comparison table:
  System               WER     CER
  baseline-whisper     XX.X%   XX.X%
  finetuned-whisper    XX.X%   XX.X%
  sarvam-saarika-v2    XX.X%   XX.X%
```

## Scaling Considerations

| Scale | Architecture Adjustments |
|-------|--------------------------|
| 1 developer (v1.0) | Single-process FastAPI with synchronous `model.transcribe()` in WebSocket handler is fine. One model instance shared across connections. |
| Multiple concurrent users | Move transcription to a thread pool (`asyncio.run_in_executor`); model.transcribe() releases GIL. Consider one model instance per GPU. |
| Production load | Ray Serve or Triton Inference Server for horizontal scaling; load balance WebSocket connections at L4 (not HTTP layer). |

### Scaling Priorities

1. **First bottleneck:** CPU inference latency. `whisper-small` on CPU takes ~2-4s per 30s chunk. Solution: quantize to int8 (already in the export step) or move to GPU.
2. **Second bottleneck:** Single model instance serializes concurrent requests. Solution: thread pool + multiple model instances. Not needed for v1.0.

## Anti-Patterns

### Anti-Pattern 1: Running Whisper on Fixed-Size Silence Chunks

**What people do:** Split audio into fixed 5-10 second chunks regardless of speech activity, then run Whisper on every chunk.

**Why it's wrong:** Whisper hallucin­ates on silence — it will output random English/Hindi text for silent audio. This creates garbage transcripts and wastes compute.

**Do this instead:** Enable `vad_filter=True` in faster-whisper, or run Silero VAD as a pre-filter and only pass speech-active segments to Whisper.

### Anti-Pattern 2: Fine-Tuning Without Gurmukhi Text Normalization

**What people do:** Feed raw Common Voice transcripts directly to the tokenizer without cleaning.

**Why it's wrong:** Common Voice Punjabi transcripts contain inconsistent punctuation, mixed Gurmukhi/Latin characters, and unicode variants of the same character. The model trains on inconsistent targets, increasing WER on clean input.

**Do this instead:** Apply a normalization pass: unicode normalization (NFC), strip non-Gurmukhi punctuation, remove numeric romanizations, normalize whitespace. Verify with `unicodedata.normalize("NFC", text)` at minimum.

### Anti-Pattern 3: Comparing WER Without Text Normalization

**What people do:** Compute `jiwer.wer(reference, hypothesis)` directly on raw API outputs.

**Why it's wrong:** Sarvam returns capitalized text with punctuation; fine-tuned Whisper may return lowercase Gurmukhi without punctuation. Raw WER comparisons are unfair and misleading.

**Do this instead:** Apply identical normalization to all hypotheses and references before scoring: lowercase (for romanized text), strip punctuation, normalize whitespace. `jiwer` has `transformations` pipeline for this.

### Anti-Pattern 4: Sharing a Single AudioBuffer Across WebSocket Connections

**What people do:** Use a global audio buffer for all connections.

**Why it's wrong:** Audio from different clients gets concatenated, producing garbled transcripts and corrupted state.

**Do this instead:** Instantiate one `AudioBuffer` per WebSocket connection inside the connection handler. Destroy it on disconnect.

### Anti-Pattern 5: Blocking the asyncio Event Loop with model.transcribe()

**What people do:** Call `model.transcribe()` directly inside an `async def` WebSocket handler.

**Why it's wrong:** faster-whisper's `transcribe()` is synchronous and CPU/GPU-bound. It blocks the event loop, preventing the server from receiving new audio chunks from any client during inference.

**Do this instead:** Wrap with `await asyncio.get_event_loop().run_in_executor(None, transcriber.transcribe, audio_np)`. The GIL is released during CTranslate2 inference, so threads work effectively here.

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| Sarvam REST STT | `POST https://api.sarvam.ai/speech-to-text` multipart/form-data, `language_code=pa-IN`, `model=saarika:v2.5`, header `api-subscription-key` | Evaluation only; not used in streaming server. Max 30s audio files. |
| HuggingFace Hub | `load_dataset("mozilla-foundation/common_voice_17_0", "pa")` + optional `trainer.push_to_hub()` | Auth token needed. Use versioned dataset (17_0 or latest at time of training). |
| Google Colab / Kaggle | Notebook imports local `preprocess/` and `train/` modules via sys.path; GPU runtime for training | Mount Google Drive or use Kaggle output dir for checkpoint persistence. |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| Fine-tuning → Server | File system: CT2 model directory (`models/whisper-small-pa-ct2/`) | No runtime coupling. Server reads the model dir at startup. |
| Server ↔ Client | WebSocket: raw bytes inbound (PCM), JSON outbound (`{"text", "start", "end", "final"}`) | Protocol is simple enough to document in a 1-page spec. |
| Eval ↔ Fine-tuned model | `faster_whisper.WhisperModel(model_path)` loaded in `finetuned_whisper.py` | Same loading code as server; eval is a standalone script. |
| Eval ↔ Sarvam | HTTP REST via `sarvam_client.py` | Requires `SARVAM_API_KEY` env var. Rate-limited; add delay between requests. |
| Client ↔ Server | WebSocket `ws://localhost:8765/ws/transcribe` | Port and host configurable via `server/config.py`. |

## New vs Modified Components

All components are **new** for v1.0 (greenfield project):

| Component | Status | Notes |
|-----------|--------|-------|
| `preprocess/` scripts | NEW | Wrap HF `datasets` API for Common Voice Punjabi |
| `train/` + notebooks | NEW | Standard HF Seq2SeqTrainer pattern |
| `export/convert_to_ct2.sh` | NEW | One-shot conversion script |
| `server/` (FastAPI + WebSocket) | NEW | Based on established VoiceStreamAI / whisper_streaming_web pattern |
| `client/stream_client.py` | NEW | PyAudio + asyncio pattern |
| `eval/` scripts | NEW | Offline benchmarking; `jiwer` + Sarvam REST |
| `models/` directory (CT2 weights) | NEW (gitignored) | Artifact of export step |

## Suggested Build Order

Dependencies constrain the order: you cannot stream a model that doesn't exist; you cannot compare WER without something to compare.

```
Phase 1: Data + Baseline
    preprocess/ scripts → Common Voice Punjabi HF Dataset on disk
    notebooks/01_baseline_eval.ipynb → stock whisper-small WER on pa test set
    (establishes baseline WER; motivates fine-tuning; catches data issues early)

Phase 2: Fine-Tuning
    train/ + notebooks/02_finetune.ipynb
    (requires: Phase 1 dataset on disk + GPU runtime)

Phase 3: Export
    export/convert_to_ct2.sh → models/whisper-small-pa-ct2/
    (requires: Phase 2 checkpoint saved)

Phase 4: Streaming Server
    server/ (FastAPI + WhisperModel + AudioBuffer + VAD)
    (requires: Phase 3 CT2 model directory)
    (can be scaffolded in parallel with Phase 2; just load stock model for testing)

Phase 5: Test Client
    client/stream_client.py
    (requires: Phase 4 server running; can be built in parallel with Phase 4)

Phase 6: WER Evaluation
    eval/ scripts (benchmark_wer.py, sarvam_client.py, report.py)
    (requires: Phase 3 CT2 model + Sarvam API key; independent of streaming server)
    (run against fine-tuned model; compare to baseline + Sarvam)
```

**Key dependency:** Phase 3 (CT2 export) must complete before Phase 4 (server) can use the fine-tuned model. However, Phase 4 server scaffolding can be developed and tested with the stock `openai/whisper-small` model (downloaded automatically by faster-whisper) before the fine-tuned weights are ready. This parallelism saves calendar time.

## Sources

- [faster-whisper GitHub (SYSTRAN)](https://github.com/SYSTRAN/faster-whisper) — VAD parameters, ct2 conversion, WhisperModel API
- [HuggingFace Fine-Tune Whisper Blog](https://huggingface.co/blog/fine-tune-whisper) — Complete fine-tuning pipeline with data collator, Seq2SeqTrainer config
- [whisper_streaming (ufal)](https://github.com/ufal/whisper_streaming) — OnlineASRProcessor, local agreement policy, VAD integration
- [whisper_streaming_web (ScienceIO)](https://github.com/ScienceIO/whisper_streaming_web) — FastAPI + WebSocket server architecture reference
- [VoiceStreamAI (alesaccoia)](https://github.com/alesaccoia/VoiceStreamAI) — VAD factory, ASR factory, per-connection buffering pattern
- [Sarvam AI STT REST API Docs](https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe) — Endpoint, `pa-IN` language code, multipart format
- [jiwer (jitsi)](https://github.com/jitsi/jiwer) — WER/CER computation with normalization transforms
- [Silero VAD GitHub](https://github.com/snakers4/silero-vad) — 30ms chunk processing, 1ms latency, threshold defaults

---
*Architecture research for: Punjabi Whisper Fine-Tuning + WebSocket Streaming ASR*
*Researched: 2026-02-25*
