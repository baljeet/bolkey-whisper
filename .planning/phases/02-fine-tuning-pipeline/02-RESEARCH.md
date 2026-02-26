# Phase 2: Fine-Tuning Pipeline - Research

**Researched:** 2026-02-26
**Domain:** Whisper LoRA fine-tuning (PEFT/Transformers) + WebSocket streaming server (websockets + Silero VAD)
**Confidence:** HIGH for LoRA setup and training loop; MEDIUM for hyperparameters given tiny dataset; HIGH for WebSocket pattern

---

<user_constraints>
## User Constraints (from CONTEXT.md)

### Locked Decisions

- **Dataset staging:** Pre-stage Common Voice Punjabi to Google Drive (Colab) or Kaggle Datasets (Kaggle) — mount once, no re-downloading per session
- **Training monitoring:** TensorBoard inside Colab (`%load_ext tensorboard`) for loss/eval curves — no WandB account
- **VAD:** Use Silero VAD (not energy-threshold) — torch dependency accepted; sets up Phase 4 correctly
- **LoRA target layers:** Decoder + encoder attention layers — encoder attention included to help with Punjabi acoustic features; this is NOT frozen-encoder-only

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

### Deferred Ideas (OUT OF SCOPE)

None — discussion stayed within phase scope.
</user_constraints>

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| TUNE-01 | User can set up a reproducible fine-tuning environment on Colab/Kaggle (pinned requirements, preprocessing scripts, Punjabi language token configuration) | Platform comparison (Kaggle preferred: 30h/week P100, predictable), pip install cell with pinned deps, WhisperProcessor with language="Panjabi" |
| TUNE-02 | User can fine-tune whisper-small on Punjabi data using LoRA/PEFT with correct `<\|pa\|>` decoder token | LoraConfig with TaskType.SEQ_2_SEQ_LM, target_modules covering encoder+decoder q_proj/v_proj, forced_decoder_ids / suppress_tokens setup, model.config.use_cache=False |
| TUNE-03 | Fine-tuning runs with EarlyStoppingCallback and a held-out evaluation set to prevent overfitting on small dataset | EarlyStoppingCallback(patience=3), load_best_model_at_end=True, metric_for_best_model="wer", eval_strategy="steps" — critical because dataset is only ~1.1h |
| STREAM-01 | User can scaffold the WebSocket server with stock whisper-small to develop streaming architecture in parallel with fine-tuning | websockets 16.0 asyncio server, asyncio.to_thread() for inference offload, Silero VADIterator, AudioBuffer pattern, binary PCM wire format |
</phase_requirements>

---

## Summary

Phase 2 has two independent workstreams: (1) fine-tuning whisper-small on Common Voice Punjabi using LoRA/PEFT via Transformers Seq2SeqTrainer, and (2) scaffolding a WebSocket server with stock whisper-small + Silero VAD to prove the streaming architecture before the fine-tuned model is ready.

**Critical discovered constraint:** The prepared dataset (`data/cv_pa_prepared/`) contains only 808 training examples (~1.1 hours of audio, avg ~5s per clip). This is extremely small. Overfitting is the primary risk. EarlyStoppingCallback is not optional — it is essential. LoRA rank should stay low (r=8 or r=16 at most), learning rate conservative (~1e-4), and `max_steps` should be bounded (not unlimited epochs). The validation set has 489 examples; use it as the eval split.

For the WebSocket scaffold, `websockets` 16.0 with asyncio is the current standard. The canonical pattern for CPU-bound inference is `asyncio.to_thread()` (Python 3.9+), which internally uses a thread pool. Silero VAD provides `VADIterator` for chunk-by-chunk streaming detection, returning speech start/end events. The server receives raw binary PCM (int16, 16kHz) frames, runs VAD per 512-sample chunk, accumulates speech segments, then dispatches to faster-whisper inference in a thread.

**Primary recommendation:** Use Kaggle as the training platform (30h/week P100, persistent dataset upload, more predictable than Colab free tier), cache preprocessed log-mel features to disk once before training, and run the WebSocket server locally on the developer machine using stock faster-whisper.

---

## Standard Stack

### Core (Fine-Tuning)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| transformers | >=4.36 (latest) | WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback | Official HF training loop; handles forced_decoder_ids, generate, metrics |
| peft | >=0.7 (latest) | LoraConfig, get_peft_model, TaskType.SEQ_2_SEQ_LM | Standard PEFT library; verified for Whisper seq2seq |
| datasets | 4.5.0 (pinned) | Load/cache preprocessed features; Audio column | Already in project; must stay pinned |
| accelerate | >=0.24 | Backend for Trainer mixed precision, device placement | Required by Trainer |
| jiwer | 4.0.0 (pinned) | WER compute_metrics callback | Already in project |
| tensorboard | latest | Loss/eval curve visualization in Colab/Kaggle | No account needed; report_to=["tensorboard"] |

### Core (WebSocket Server)

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| websockets | 16.0 | asyncio WebSocket server | Current standard Python WS library; asyncio-native |
| silero-vad | latest (pip: silero-vad) | VADIterator for chunk streaming | User-locked choice; torch dependency accepted |
| faster-whisper | 1.2.1 (pinned) | Transcription inference | Already in project; CTranslate2 backend |
| torch | >=2.0 | Required by Silero VAD | Accepted per CONTEXT.md decision |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| soundfile | >=0.12.0 | Audio decode for DataCollator | Already pinned; use instead of torchaudio |
| numpy | any | PCM int16 -> float32 conversion in WS server | Standard |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| Kaggle P100 | Google Colab T4 | Colab free tier is unpredictable; Kaggle gives 30 guaranteed GPU-hours/week on P100 (16GB). For whisper-small, either works, but Kaggle is more reliable for uninterrupted runs |
| On-the-fly preprocessing | Pre-cache log-mel spectrograms as HF Dataset | Pre-caching adds one-time cost (~2 min for 808 examples) but eliminates repeated CPU overhead during training; strongly recommended for Colab/Kaggle where session restarts are possible |
| websockets | FastAPI + WebSocket | FastAPI adds dependency weight; websockets is lighter for a scaffold whose only job is proving the streaming architecture |
| asyncio.to_thread() | loop.run_in_executor(ThreadPoolExecutor) | to_thread() is simpler (Python 3.9+) and uses the default thread pool; functionally equivalent; prefer to_thread() |

**Installation (fine-tuning environment, training-requirements.txt):**
```bash
pip install transformers>=4.36.0 peft>=0.7.0 accelerate>=0.24.0 \
    datasets==4.5.0 jiwer==4.0.0 soundfile>=0.12.0 \
    tensorboard torch torchaudio
```

**Installation (WebSocket server, server-requirements.txt):**
```bash
pip install websockets>=16.0 silero-vad torch faster-whisper==1.2.1 soundfile>=0.12.0 numpy
```

---

## Architecture Patterns

### Recommended Project Structure

```
train/
├── training-requirements.txt      # pinned for reproducibility
├── preprocess_features.py         # one-shot: audio -> log-mel cache
├── finetune_whisper.py            # main training script (or .ipynb)
└── notebooks/
    └── 02-01-finetune-colab.ipynb # Colab/Kaggle notebook version
server/
├── server-requirements.txt
├── ws_server.py                   # WebSocket server scaffold
└── test_client.py                 # test client for manual verification
```

### Pattern 1: LoRA Setup for Whisper (Encoder + Decoder Attention)

**What:** Apply LoRA adapters to q_proj and v_proj in both encoder self-attention and decoder self-attention + cross-attention layers.
**When to use:** Default for this project — user decision locked.

```python
# Source: https://huggingface.co/blog/fine-tune-whisper + https://github.com/huggingface/peft
from transformers import WhisperForConditionalGeneration
from peft import LoraConfig, TaskType, get_peft_model

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# CRITICAL: must disable cache before applying LoRA + gradient checkpointing
model.config.use_cache = False

# CRITICAL: must call enable_input_require_grads() BEFORE get_peft_model
# when gradient_checkpointing=True in training args — prevents
# "element 0 of tensors does not require grad" RuntimeError
model.enable_input_require_grads()

lora_config = LoraConfig(
    r=16,                                          # low rank for tiny dataset
    lora_alpha=32,                                 # typically 2*r
    # q_proj and v_proj cover both encoder self-attn, decoder self-attn,
    # and decoder cross-attn (all three attention types in Whisper small)
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,                              # higher dropout for tiny dataset
    bias="none",
    task_type=TaskType.SEQ_2_SEQ_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# Expected: ~3-5M trainable / ~244M total for whisper-small with r=16
```

**Note on target_modules for encoder+decoder:** Using `["q_proj", "v_proj"]` without any layer filter automatically targets ALL attention layers in both encoder and decoder. Whisper-small's q_proj/v_proj appear in encoder self-attention, decoder self-attention, AND decoder cross-attention. No manual filtering is required — PEFT applies to every module whose name matches. This is the correct behavior for the locked decision to include encoder attention.

### Pattern 2: Language Token and Generation Config Setup

**What:** Configure the `<|pa|>` decoder token and disable legacy forced_decoder_ids for training.
**Why critical:** Without explicit language config, whisper-small detects Punjabi as Urdu ~99% of the time (documented in Phase 1, STATE.md). Fine-tuning with wrong language token poisons the model.

```python
# Source: https://github.com/openai/whisper/discussions/2033
# Language string for WhisperProcessor/Tokenizer is "Panjabi" (not "Punjabi")
# — this is Whisper's internal name for the pa language token

from transformers import WhisperProcessor, WhisperTokenizer

LANGUAGE = "Panjabi"   # exact string whisper uses internally for <|pa|>
TASK = "transcribe"

processor = WhisperProcessor.from_pretrained(
    "openai/whisper-small",
    language=LANGUAGE,
    task=TASK,
)

model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

# Set forced decoder IDs so model always starts with <|pa|><|transcribe|>
model.config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(
    language=LANGUAGE, task=TASK
)
model.config.suppress_tokens = []
model.generation_config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(
    language=LANGUAGE, task=TASK
)
model.generation_config.suppress_tokens = []
# Must also set in generation_config (not just model.config) — both required
```

### Pattern 3: DataCollatorSpeechSeq2SeqWithPadding

**What:** Custom data collator that pads input_features and labels correctly for Seq2SeqTrainer.
**Why not hand-roll:** The -100 label masking and BOS token removal are required for correct cross-entropy loss computation.

```python
# Source: https://huggingface.co/blog/fine-tune-whisper
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import torch

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [
            {"input_features": f["input_features"]} for f in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        # Replace padding token id with -100 so loss ignores padding
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Strip BOS token if present (added by tokenizer, not part of labels)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch

data_collator = DataCollatorSpeechSeq2SeqWithPadding(
    processor=processor,
    decoder_start_token_id=model.config.decoder_start_token_id,
)
```

### Pattern 4: Seq2SeqTrainer with EarlyStoppingCallback (Tiny Dataset Config)

**What:** Training arguments tuned for 808 training examples, ~1.1h of audio, on a P100/T4.

```python
# Source: https://huggingface.co/blog/fine-tune-whisper (adapted for tiny dataset)
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, EarlyStoppingCallback
import evaluate

wer_metric = evaluate.load("wer")

def compute_metrics(pred):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}

training_args = Seq2SeqTrainingArguments(
    output_dir="./whisper-small-pa-lora",
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,          # effective batch 16
    learning_rate=1e-4,                     # standard LoRA LR
    warmup_steps=50,                        # small warmup for small dataset
    max_steps=500,                          # ~10 epochs over 808 examples; EarlyStopping will cut it
    gradient_checkpointing=True,
    fp16=True,
    eval_strategy="steps",
    per_device_eval_batch_size=8,
    predict_with_generate=True,
    generation_max_length=225,
    save_steps=100,
    eval_steps=100,
    logging_steps=25,
    report_to=["tensorboard"],
    load_best_model_at_end=True,
    metric_for_best_model="wer",
    greater_is_better=False,
    save_total_limit=2,                     # Colab/Kaggle disk space constraint
    remove_unused_columns=False,            # REQUIRED for PEFT compatibility
    label_names=["labels"],                 # REQUIRED for PEFT loss computation
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    processing_class=processor.feature_extractor,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
)
trainer.train()
```

### Pattern 5: WebSocket Server with Silero VAD + asyncio.to_thread()

**What:** asyncio WebSocket server that receives binary PCM frames, runs Silero VAD per chunk, accumulates speech segments, dispatches inference to thread pool.
**When to use:** STREAM-01 scaffold — proves architecture with stock faster-whisper.

```python
# Source: websockets 16.0 docs + snakers4/silero-vad docs
import asyncio
import json
import numpy as np
import torch
from websockets.asyncio.server import serve
from silero_vad import load_silero_vad, VADIterator
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512   # 32ms at 16kHz — required window for Silero VAD

# Load models once at startup (outside handler)
vad_model = load_silero_vad()
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

def transcribe_sync(audio_float32: np.ndarray) -> str:
    """Blocking transcription — runs in thread pool via to_thread()."""
    import tempfile, soundfile as sf, os
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
    try:
        sf.write(tmp_path, audio_float32, SAMPLE_RATE, subtype="PCM_16")
        segments, _ = whisper_model.transcribe(
            tmp_path, language="pa", task="transcribe", beam_size=5
        )
        return " ".join(seg.text.strip() for seg in segments)
    finally:
        os.unlink(tmp_path)

async def handler(websocket):
    vad_iter = VADIterator(
        vad_model,
        threshold=0.5,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=300,
        speech_pad_ms=30,
    )
    speech_buffer: list[np.ndarray] = []
    in_speech = False

    async for message in websocket:
        if not isinstance(message, bytes):
            continue
        # Client sends raw int16 PCM at 16kHz in 512-sample chunks
        audio_int16 = np.frombuffer(message, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        chunk_tensor = torch.from_numpy(audio_float32)

        speech_event = vad_iter(chunk_tensor, return_seconds=True)
        if speech_event:
            if "start" in speech_event:
                in_speech = True
                speech_buffer.clear()
            elif "end" in speech_event and in_speech:
                in_speech = False
                full_audio = np.concatenate(speech_buffer)
                # Offload blocking inference to thread pool
                transcript = await asyncio.to_thread(transcribe_sync, full_audio)
                await websocket.send(json.dumps({
                    "type": "transcript",
                    "text": transcript,
                    "is_final": True,
                }))
                speech_buffer.clear()

        if in_speech:
            speech_buffer.append(audio_float32)

async def main():
    async with serve(handler, "localhost", 8765) as server:
        print("WebSocket server running on ws://localhost:8765")
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
```

### Anti-Patterns to Avoid

- **Using `language="punjabi"` or `language="Punjabi"`:** Whisper's internal language name is `"Panjabi"`. Wrong string silently falls back to no language constraint, causing Urdu misdetection. Always use `"Panjabi"` as the string.
- **Setting only `model.config.forced_decoder_ids`:** Must also set `model.generation_config.forced_decoder_ids` — they are separate objects and both are checked.
- **Forgetting `model.config.use_cache = False`:** Causes training to fail or produce incorrect gradients when gradient_checkpointing=True.
- **Forgetting `remove_unused_columns=False`:** PeftModel has extra columns that Trainer would otherwise strip, causing a KeyError during training.
- **Forgetting `label_names=["labels"]`:** Trainer cannot compute loss without this for PEFT models.
- **NOT calling `model.enable_input_require_grads()` before `get_peft_model()`:** Causes `RuntimeError: element 0 of tensors does not require grad` when gradient_checkpointing is enabled (documented in multiple HF issues).
- **Running full fine-tuning without LoRA on 808 examples:** Will massively overfit; baseline WER would likely worsen, not improve.
- **Using `eval_strategy="epoch"` with tiny dataset:** With 808 examples and batch 16, each epoch is ~50 steps. With `eval_strategy="steps"` at eval_steps=100, you get 5 evals per epoch — much better early stopping granularity.
- **Passing audio numpy arrays directly to faster-whisper:** Cross-version incompatible; write temp WAV file (already established pattern in Phase 1).
- **Using threads directly in websockets handler:** websockets asyncio server and raw threads are incompatible; use `asyncio.to_thread()` or `loop.run_in_executor()`.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| LoRA weight injection | Custom weight modification | `peft.get_peft_model()` | Handles forward/backward hooks, adapter merge, save/load correctly |
| Label padding for seq2seq | Manual -100 masking loop | `DataCollatorSpeechSeq2SeqWithPadding` | Handles variable-length labels + BOS strip edge cases |
| Early stopping | Manual loss tracking | `EarlyStoppingCallback` | Handles `load_best_model_at_end` integration, patience, threshold |
| VAD threshold logic | Energy-based silence detection | `silero_vad.VADIterator` | Neural VAD; much more accurate on noisy speech than energy threshold |
| WER metric | Custom edit distance | `evaluate.load("wer")` | Standard; consistent with jiwer already used in harness |
| Thread pool for inference | `threading.Thread` in async | `asyncio.to_thread()` | Correct pattern for blocking work in asyncio; thread-safe |

**Key insight:** The combination of PEFT + Transformers Trainer handles the most error-prone parts (gradient routing through frozen layers, best checkpoint loading, mixed precision interaction) correctly out of the box. Building any of this manually on a tiny dataset introduces bugs that are hard to diagnose.

---

## Common Pitfalls

### Pitfall 1: Wrong Language String for Punjabi

**What goes wrong:** `WhisperProcessor.from_pretrained("openai/whisper-small", language="Punjabi")` raises no error but silently misconfigures the decoder prompt. At inference, the model misdetects Punjabi audio as Urdu (this was the Phase 1 observation: WER=1.000 without explicit language=pa).
**Why it happens:** Whisper's internal tokenizer maps language names to token IDs. The correct string is `"Panjabi"` (the alternate spelling used internally), not `"Punjabi"`.
**How to avoid:** Always use `language="Panjabi"` in processor, tokenizer, and generation_config. Verify with: `processor.tokenizer.get_decoder_prompt_ids(language="Panjabi", task="transcribe")` — should return a non-empty list with the `<|pa|>` token ID.
**Warning signs:** `processor.tokenizer.get_decoder_prompt_ids(...)` returns `[]` or raises KeyError.

### Pitfall 2: LoRA + Gradient Checkpointing Incompatibility

**What goes wrong:** `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn` during trainer.train().
**Why it happens:** `gradient_checkpointing=True` in TrainingArguments enables gradient checkpointing, which requires all input tensors to have `requires_grad=True`. The frozen base model weights don't meet this condition until `enable_input_require_grads()` is called.
**How to avoid:** Call `model.enable_input_require_grads()` before `get_peft_model(model, config)`, and set `model.config.use_cache = False`.
**Warning signs:** Training crashes at the first backward pass, not at model loading.

### Pitfall 3: Overfitting on 808 Examples

**What goes wrong:** Training loss drops to near-zero while validation WER climbs — the model memorizes 808 utterances rather than learning Punjabi phonetics.
**Why it happens:** 808 examples (~1.1h) is an extremely small fine-tuning corpus even for LoRA. Without EarlyStopping, training for 10+ epochs will overfit.
**How to avoid:** Use `EarlyStoppingCallback(patience=3)` with `eval_steps=100`. Keep LoRA rank low (r=8 or r=16). Use `lora_dropout=0.1`. Set `max_steps=500` as a hard cap. Monitor TensorBoard: eval loss must not climb after early stopping triggers.
**Warning signs:** Train loss < 0.1 while eval WER > Phase 1 baseline.

### Pitfall 4: Colab Session Timeout Losing Training Progress

**What goes wrong:** Free Colab disconnects after ~4-6h of GPU activity; if checkpoints aren't saved to Drive, all progress is lost.
**Why it happens:** Colab runtime does not persist local disk across disconnections.
**How to avoid:** Use Kaggle instead (P100, 9h session limit, 30h/week, checkpoints survive session). Or if using Colab: save output_dir to Google Drive, use `save_steps=100`.
**Warning signs:** Training starts from step 0 after reconnect.

### Pitfall 5: `compute_metrics` Incompatible with INT8 Training

**What goes wrong:** If using bitsandbytes INT8 quantization (8-bit training), `predict_with_generate=True` in training args will fail because `model.generate()` doesn't support autocast in INT8 mode.
**Why it happens:** INT8 training is a different code path than standard fp16. The `compute_metrics` callback that calls generate is invoked inside the INT8 autocast context.
**How to avoid:** This project uses fp16 (not INT8) for whisper-small (smaller model, fits on P100 without INT8). Keep `fp16=True`, avoid bitsandbytes INT8 for whisper-small. If memory is tight, reduce batch size instead.
**Warning signs:** Error about `autocast` or `generate` during first eval step.

### Pitfall 6: Silero VAD Chunk Size Must Be Exactly 512 Samples

**What goes wrong:** Silero VAD model silently produces random/wrong results if chunk size is not exactly 512 samples (at 16kHz).
**Why it happens:** The ONNX model has a fixed window size of 512 samples for 16kHz audio (256 for 8kHz).
**How to avoid:** Always send exactly 512-sample chunks from the WebSocket client. If the last chunk is short, pad with zeros.
**Warning signs:** VAD detects speech everywhere or nowhere consistently.

---

## Code Examples

Verified patterns from official sources:

### WhisperProcessor Feature Extraction (for training dataset map)

```python
# Source: https://huggingface.co/blog/fine-tune-whisper
def prepare_dataset(batch):
    # Load audio
    audio = batch["audio"]
    # Extract log-mel spectrogram features
    batch["input_features"] = processor.feature_extractor(
        audio["array"],
        sampling_rate=audio["sampling_rate"],
    ).input_features[0]
    # Tokenize labels
    batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
    return batch

dataset = dataset.map(
    prepare_dataset,
    remove_columns=dataset.column_names["train"],
    num_proc=1,          # Single process safe on Colab/Kaggle
)
# Cache to disk so preprocessing is not repeated on session restart
dataset.save_to_disk("./cv_pa_features_cached")
```

### Silero VAD Initialization

```python
# Source: snakers4/silero-vad Context7 docs
from silero_vad import load_silero_vad, VADIterator
import torch

model = load_silero_vad()
vad_iterator = VADIterator(
    model,
    threshold=0.5,
    sampling_rate=16000,
    min_silence_duration_ms=300,    # 300ms silence = end of utterance
    speech_pad_ms=30,               # 30ms padding around speech
)
# window_size_samples MUST be 512 at 16kHz
window_size_samples = 512
```

### Saving and Loading LoRA Adapter (not full model)

```python
# Source: huggingface/peft docs
# Save only adapter weights (much smaller than full model)
model.save_pretrained("./whisper-small-pa-lora-adapter")
processor.save_pretrained("./whisper-small-pa-lora-adapter")

# Load for inference
from peft import PeftModel
base_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
model = PeftModel.from_pretrained(base_model, "./whisper-small-pa-lora-adapter")
model = model.merge_and_unload()  # merge LoRA weights into base for inference speed
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Full fine-tuning all layers | LoRA on attention projections | 2022-2023 | 95%+ reduction in trainable params; on-par or better WER |
| `forced_decoder_ids` set via `processor.get_decoder_prompt_ids` once | Set in BOTH `model.config` AND `model.generation_config` | Transformers 4.28+ | Separate config objects — must set both |
| `evaluation_strategy` arg | `eval_strategy` arg | Transformers 4.41+ | Old name deprecated; use `eval_strategy` |
| `tokenizer=` kwarg to Trainer | `processing_class=` kwarg | Transformers 4.40+ | `tokenizer` still works but deprecated; new arg is `processing_class` |
| Energy-based VAD | Neural VAD (Silero) | 2021 | Much more robust to noise; fixed model size |
| websockets `serve()` (old API) | `websockets.asyncio.server.serve` | websockets 14+ | Explicit asyncio import path required in v14+ |

**Deprecated/outdated:**
- `prepare_model_for_int8_training` (bitsandbytes): not needed for whisper-small on fp16; adds complexity without benefit at this model size
- `push_to_hub=True` in training args: not relevant for local Colab/Kaggle run; omit

---

## Platform Recommendation: Kaggle over Colab

**Recommendation:** Kaggle (Claude's discretion area).

**Reasoning:**
- Kaggle provides 30 GPU-hours/week on P100 (16GB VRAM), consistent allocation
- Colab free tier allocation is unpredictable, can disconnect mid-training
- Kaggle Datasets allow uploading `cv_pa_prepared/` as a private dataset (via `kagglehub.dataset_upload`); mounted at `/kaggle/input/<dataset-name>/` in notebooks — persistent across sessions
- Whisper-small with fp16, batch=8, gradient_accumulation=2 fits comfortably in 16GB P100
- 808 training examples with max_steps=500 will complete in < 30 minutes on P100

**Dataset staging on Kaggle:**
1. Run `kagglehub.dataset_upload("username/cv-pa-prepared", "data/cv_pa_prepared/")` once from local machine (requires Kaggle API key)
2. In notebook, add dataset via "Add data" button → available at `/kaggle/input/cv-pa-prepared/`
3. Or programmatically: `import kagglehub; path = kagglehub.dataset_download("username/cv-pa-prepared")`

---

## Open Questions

1. **Will LoRA actually improve WER on 808 examples?**
   - What we know: Phase 1 baseline WER=1.000 on 5 examples (limited sample). Whisper-small has near-zero Punjabi training data, so even marginal LoRA adaptation should help significantly.
   - What's unclear: Whether 808 training examples is enough to meaningfully adapt to Gurmukhi phonetics, or whether WER improvement will be modest.
   - Recommendation: Run 2-3 evals during training (steps 100, 200, 300) to get early signal. If WER is still above 0.95 at step 300, consider extending max_steps and reducing learning rate.

2. **`compute_metrics` with LoRA: WER vs loss as early stopping metric**
   - What we know: `predict_with_generate=True` + WER is the standard early stopping metric for ASR; it requires generation during eval.
   - What's unclear: Whether PEFT model's generate() works correctly out-of-the-box with Seq2SeqTrainer when model is wrapped in PeftModel. Most evidence says it works for fp16 (not INT8).
   - Recommendation: Use `metric_for_best_model="wer"` with `predict_with_generate=True`. If generate() fails in PEFT context, fall back to `metric_for_best_model="eval_loss"`.

3. **Silero VAD torch version compatibility**
   - What we know: Silero VAD requires torch; faster-whisper does not. Installing torch for Silero VAD adds ~2GB to server dependencies.
   - What's unclear: Whether the current silero-vad PyPI package pins a specific torch version that conflicts with anything else.
   - Recommendation: Install `silero-vad` separately from training deps. Test `from silero_vad import load_silero_vad` after install. Use CPU-only torch for the server (`pip install torch --index-url https://download.pytorch.org/whl/cpu`) to save disk space.

---

## Sources

### Primary (HIGH confidence)
- `/huggingface/peft` (Context7) — LoraConfig, get_peft_model, TaskType.SEQ_2_SEQ_LM patterns
- `/huggingface/transformers` (Context7) — Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback, DataCollator
- `/snakers4/silero-vad` (Context7) — VADIterator, load_silero_vad, 512-sample chunk requirement
- https://huggingface.co/blog/fine-tune-whisper — official HF blog; DataCollatorSpeechSeq2SeqWithPadding, complete Whisper fine-tuning recipe
- https://websockets.readthedocs.io/en/stable/faq/asyncio.html — asyncio.to_thread() / run_in_executor guidance for blocking ops

### Secondary (MEDIUM confidence)
- https://github.com/openai/whisper/discussions/2033 — Punjabi-specific fine-tuning config; "Panjabi" language string, forced_decoder_ids in both model.config and generation_config
- https://github.com/huggingface/peft/blob/main/examples/int8_training/peft_bnb_whisper_large_v2_training.ipynb — model setup sequence: use_cache=False, enable_input_require_grads, get_peft_model; remove_unused_columns=False, label_names requirements
- https://github.com/Vaibhavs10/fast-whisper-finetuning — LoRA r=32, target_modules=["q_proj","v_proj"] for Whisper
- Multiple HF GitHub issues on LoRA + gradient_checkpointing RuntimeError — confirmed `enable_input_require_grads()` fix

### Tertiary (LOW confidence — needs validation)
- Kaggle 30h/week P100 spec: from comparison articles (2025); confirm in Kaggle account before committing to Kaggle as platform
- LoRA WER improvement magnitude for 808 Punjabi examples: no direct data found; extrapolated from Hindi (8h, whisper-small: ~31.5% WER after fine-tuning from 63.5% baseline) — our dataset is 7x smaller, results will likely be more modest

---

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — all key libraries verified via Context7 and official docs
- Architecture (LoRA setup, DataCollator, Trainer): HIGH — patterns from official HF blog and PEFT examples
- Punjabi language token ("Panjabi"): HIGH — verified via openai/whisper discussion #2033 and cross-referenced with Phase 1 STATE.md observation about Urdu misdetection
- WebSocket pattern: HIGH — websockets 16.0 docs, Silero VAD Context7 docs
- Hyperparameters (r, lr, max_steps): MEDIUM — calibrated for 808 examples based on general LoRA guidance; actual values need empirical tuning
- Platform comparison (Kaggle vs Colab): MEDIUM — from community comparison articles; actual GPU allocation should be confirmed

**Research date:** 2026-02-26
**Valid until:** 2026-05-26 (90 days — transformers/peft evolve but breaking changes are rare on stable APIs)
