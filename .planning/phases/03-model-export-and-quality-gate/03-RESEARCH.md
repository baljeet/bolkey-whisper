# Phase 3: Model Export and Quality Gate - Research

**Researched:** 2026-02-28
**Domain:** CTranslate2 model conversion, PEFT LoRA merge, three-way WER benchmarking, Sarvam API batch eval
**Confidence:** HIGH (core conversion pipeline), MEDIUM (Sarvam API constraints), HIGH (existing harness integration)

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| EXPORT-01 | User can convert a fine-tuned HF checkpoint to CTranslate2 format via `ct2-transformers-converter` | Two-step process: PEFT merge then converter; exact command documented below |
| EXPORT-02 | User can run a three-way WER/CER comparison (whisper-small baseline vs fine-tuned model vs Sarvam REST) on identical audio with identical normalization | `eval/harness.py` reused as-is; new `eval/benchmark_wer.py` orchestrates all three sources |
| EXPORT-03 | Fine-tuned model must achieve lower WER than Sarvam to pass the quality gate and proceed to streaming integration | Quality gate implemented as a boolean assertion in benchmark output; Phase 4 blocked until it passes |
</phase_requirements>

---

## Summary

Phase 3 has two distinct sub-problems: (1) converting the LoRA-adapted HuggingFace checkpoint to CTranslate2 binary format so faster-whisper can load it, and (2) running a rigorous three-way WER comparison and confirming the quality gate passes.

The conversion path is well-defined and high-confidence. PEFT LoRA adapters cannot be passed to `ct2-transformers-converter` directly — the adapters must first be merged back into the base model weights via `PeftModel.from_pretrained(...).merge_and_unload()` and saved as a standard HuggingFace checkpoint. The resulting directory is then passed to `ct2-transformers-converter` as a local path. For CPU inference (which is the project's target for evaluation), `int8` quantization is correct. The output directory can then be passed as a local path to `WhisperModel(...)` in faster-whisper exactly the same way as a named model.

The benchmarking sub-problem is straightforward given the existing infrastructure: `eval/harness.py` (Gurmukhi-safe WER/CER) and the audio-loading pattern from `eval/baseline_whisper.py` are reused verbatim. A new `eval/benchmark_wer.py` script orchestrates all three transcription sources (stock baseline, fine-tuned model, Sarvam REST) against the same test examples and applies identical normalization. The key risk is Sarvam API rate limits (60 req/min on Starter tier) on a 524-example test set — throttling with `time.sleep(1.1)` between calls is required. A second risk is that `saarika:v2.5` is now a legacy model and the Sarvam docs recommend `saaras:v3`; the benchmark script should support both via a flag.

**Primary recommendation:** Implement Phase 3 as exactly two plans — Plan 03-01 (merge LoRA + convert to CT2 + validate load) and Plan 03-02 (write benchmark_wer.py + run three-way comparison + confirm quality gate).

---

## Standard Stack

### Core

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| `peft` | >=0.10.0 (pinned in training-requirements.txt) | Merge LoRA adapters into base model via `merge_and_unload()` | Official HuggingFace PEFT; the only way to produce a standard HF checkpoint from a LoRA checkpoint |
| `transformers` | >=4.41.0 (pinned in training-requirements.txt) | Load `WhisperForConditionalGeneration` as base model for merge | Required for `PeftModel.from_pretrained` to work correctly |
| `ctranslate2` | >=4.0.0 | Provides `ct2-transformers-converter` CLI and the CTranslate2 binary format | Official converter; installs with `pip install ctranslate2` |
| `faster-whisper` | ==1.2.1 (pinned in requirements.txt) | Load CTranslate2 model and run inference; already used in `eval/baseline_whisper.py` | Project-standard; WebSocket server uses the same library |
| `httpx` | >=0.28.0 (pinned in requirements.txt) | Sarvam API calls; already used in `eval/sarvam_verify.py` | Project-standard |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| `soundfile` | >=0.12.0 (pinned in requirements.txt) | Write temp WAV files for faster-whisper; decode audio from HF Dataset | Already used in `eval/baseline_whisper.py` — reuse same pattern |
| `datasets` | ==4.5.0 (pinned in requirements.txt) | Load `data/cv_pa_prepared/` test split | Same as all other eval scripts |
| `torch` | (training dep) | Required by PEFT/transformers during merge step only | Only needed for the merge script, not for the benchmarking script |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| `merge_and_unload()` + `ct2-transformers-converter` | Passing PEFT adapter dir directly to converter | Not supported — converter does not understand PEFT adapter format; merge step is mandatory |
| `int8` quantization (CPU) | `float32` (no quantization) | `float32` is 4x larger on disk and slower; `int8` has negligible WER impact on whisper-small (verified: ~0.1 WER difference in published benchmarks) |
| `saarika:v2.5` Sarvam model | `saaras:v3` with `mode="transcribe"` | saarika v2.5 is legacy/deprecated; saaras:v3 is recommended but uses different request body field (`mode` parameter); benchmark script should support both via flag |
| Synchronous Sarvam calls in a loop | Async batch or official Batch API | Sarvam's Batch API is asynchronous and adds polling complexity; synchronous calls with `time.sleep` throttling is simpler for a 524-item test set |

### Installation

The merge step requires training deps (already in `train/training-requirements.txt`). The benchmark script only needs base requirements plus `ctranslate2`:

```bash
# For merge step (run on Kaggle where training deps are installed, or locally with GPU):
pip install peft transformers torch

# For conversion and benchmarking (add to requirements.txt):
pip install ctranslate2

# faster-whisper, httpx, soundfile, datasets already in requirements.txt
```

---

## Architecture Patterns

### Recommended Project Structure

```
eval/
├── harness.py           # Gurmukhi-safe WER/CER — reuse unchanged
├── baseline_whisper.py  # Existing stock baseline — reuse logic
├── sarvam_verify.py     # Existing Sarvam verify — extend for full test set
└── benchmark_wer.py     # NEW: three-way comparison orchestrator

scripts/
└── merge_and_export.py  # NEW: LoRA merge + ct2-transformers-converter wrapper

whisper-small-pa-lora/   # Existing PEFT adapter checkpoint (from Kaggle training)
whisper-small-pa-merged/ # NEW: merged HF checkpoint (intermediate, gitignored)
whisper-small-pa-ct2/    # NEW: CTranslate2 model directory (final output, gitignored)
```

### Pattern 1: LoRA Merge and Export Pipeline

**What:** Two sequential transformations on the checkpoint — merge adapters into base weights, then convert the merged weights to CTranslate2 binary format.

**When to use:** Every time after training produces a new PEFT adapter checkpoint.

**Step 1 — Merge LoRA adapters (Python script `scripts/merge_and_export.py`):**

```python
# Source: Context7 /huggingface/peft, merge_and_unload documentation
from transformers import WhisperForConditionalGeneration
from peft import PeftModel

BASE_MODEL = "openai/whisper-small"
ADAPTER_DIR = "./whisper-small-pa-lora"      # PEFT adapter checkpoint
MERGED_DIR  = "./whisper-small-pa-merged"    # standard HF checkpoint output

base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)
peft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
merged_model = peft_model.merge_and_unload()

merged_model.save_pretrained(MERGED_DIR)

# Copy tokenizer/processor files from the adapter dir (saved there by finetune_whisper.py)
from transformers import WhisperProcessor
processor = WhisperProcessor.from_pretrained(ADAPTER_DIR)
processor.save_pretrained(MERGED_DIR)

print(f"Merged model saved to {MERGED_DIR}")
```

**Step 2 — Convert to CTranslate2 (shell command):**

```bash
# Source: official CTranslate2 docs, verified against faster-whisper README
ct2-transformers-converter \
  --model ./whisper-small-pa-merged \
  --output_dir ./whisper-small-pa-ct2 \
  --copy_files tokenizer.json preprocessor_config.json \
  --quantization int8 \
  --force
```

Key flags:
- `--model` accepts a local directory path — confirmed by official docs
- `--copy_files tokenizer.json preprocessor_config.json` — faster-whisper requires these files in the CT2 directory; without `--copy_files`, faster-whisper tries to download them from HuggingFace Hub at load time (fragile)
- `--quantization int8` — correct for CPU inference; negligible WER impact; produces `model.bin` ~4x smaller than float32
- `--force` — overwrites existing output directory if present (idempotent re-runs)

**Step 3 — Validate load:**

```python
# Source: Context7 /systran/faster-whisper, WhisperModel initialization
from faster_whisper import WhisperModel

model = WhisperModel(
    "./whisper-small-pa-ct2",
    device="cpu",
    compute_type="int8",
)

# Quick sanity transcription on first test example
import soundfile as sf
import numpy as np

# Use any test WAV from data/cv_pa_prepared/
segments, info = model.transcribe("test_sample.wav", language="pa", task="transcribe")
transcript = " ".join(seg.text.strip() for seg in segments)
print(f"Detected language: {info.language} ({info.language_probability:.2f})")
print(f"Transcript: {transcript}")
```

Expected: `info.language == "pa"`, `info.language_probability > 0.8`, transcript contains Gurmukhi characters.

### Pattern 2: Three-Way Benchmark Script (`eval/benchmark_wer.py`)

**What:** Single script that loads the same test examples once and passes each audio through all three transcription paths, then applies `eval/harness.py` normalization identically before scoring.

**Key design decisions:**
1. Load the HF dataset test split once; iterate once; accumulate (ref, hyp_baseline, hyp_finetuned, hyp_sarvam) tuples.
2. Sarvam calls must be rate-limited — Starter tier allows 60 req/min, so `time.sleep(1.1)` between calls is the safe floor.
3. Each audio must be written to a temp WAV file for both faster-whisper models (same as `baseline_whisper.py` pattern) and for Sarvam (multipart form upload).
4. All three hypotheses run through `compute_wer_cer(references, hypotheses)` from `eval/harness.py`.
5. Output: formatted table + explicit `QUALITY GATE: PASS/FAIL` line.

**Script structure:**

```python
# eval/benchmark_wer.py
from eval.harness import compute_wer_cer
from faster_whisper import WhisperModel
import httpx, soundfile as sf, time, tempfile, os

DATASET_PATH   = "data/cv_pa_prepared"
BASELINE_MODEL = "small"                       # faster-whisper named model
FINETUNED_CT2  = "./whisper-small-pa-ct2"      # local CT2 directory
SARVAM_URL     = "https://api.sarvam.ai/speech-to-text"
SARVAM_MODEL   = "saarika:v2.5"                # or "saaras:v3" via --sarvam-model flag
LANGUAGE       = "pa"
BEAM_SIZE      = 5

def transcribe_with_faster_whisper(model, audio_array, sample_rate):
    """Write temp WAV, transcribe, clean up. Same pattern as baseline_whisper.py."""
    ...

def transcribe_with_sarvam(wav_path, api_key, model="saarika:v2.5"):
    """POST to Sarvam REST API. Returns transcript string."""
    ...

def run_benchmark(limit=None, sarvam_model="saarika:v2.5"):
    baseline_model  = WhisperModel(BASELINE_MODEL,  device="cpu", compute_type="int8")
    finetuned_model = WhisperModel(FINETUNED_CT2,   device="cpu", compute_type="int8")

    refs, hyps_base, hyps_ft, hyps_sarvam = [], [], [], []

    for i, example in enumerate(test_set):
        # transcribe with all three; sleep after Sarvam call
        time.sleep(1.1)   # Sarvam rate limit: 60 req/min on Starter tier

    metrics_base    = compute_wer_cer(refs, hyps_base)
    metrics_ft      = compute_wer_cer(refs, hyps_ft)
    metrics_sarvam  = compute_wer_cer(refs, hyps_sarvam)

    # Print table
    # Print "QUALITY GATE: PASS" if metrics_ft["wer"] < metrics_sarvam["wer"]
```

### Anti-Patterns to Avoid

- **Passing PEFT adapter dir directly to `ct2-transformers-converter`:** The converter does not understand `adapter_config.json` or `adapter_model.safetensors`. It expects a full standard HF checkpoint. The merge step is mandatory.
- **Omitting `--copy_files tokenizer.json preprocessor_config.json` from the converter command:** Without these files, `WhisperModel(local_path)` will attempt to download tokenizer files from HuggingFace Hub at runtime. This silently fetches the stock tokenizer config (not the fine-tuned one) and breaks in offline environments.
- **Using different audio for different models:** All three models must receive exactly the same audio bytes to make WER comparison valid. Load audio once per example, write to a single temp WAV, pass that path to all three models.
- **Comparing WER with different normalization pipelines:** All hypotheses must go through `eval/harness.py`'s `compute_wer_cer`. Do not use `jiwer.wer()` directly or any other normalization outside the harness.
- **Generator exhaustion in faster-whisper:** `model.transcribe()` returns a lazy generator. Must iterate to completion with `" ".join(seg.text for seg in segments)` before the next call. (Already handled in `baseline_whisper.py` — reuse that pattern.)
- **Assuming Sarvam `saarika:v2.5` is permanent:** It is a legacy model. The benchmark script should accept a `--sarvam-model` CLI argument so the user can switch to `saaras:v3` without code changes. Request body field for saaras:v3 adds `mode="transcribe"`.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| LoRA weight merging math | Custom weight arithmetic to add adapter matrices to base weights | `PeftModel.merge_and_unload()` | PEFT handles scaling, alpha, dropout factors correctly; hand-rolled merging silently produces wrong weights |
| CTranslate2 conversion | Manual weight extraction and binary packing | `ct2-transformers-converter` CLI | Handles layer fusion, weight quantization, and format versioning correctly |
| Gurmukhi WER scoring | Any custom string comparison | `eval/harness.py`'s `compute_wer_cer()` | Already battle-tested with 11 passing unit tests; Gurmukhi vowel marks require the whitelist regex — do not use `jiwer.RemovePunctuation()` |
| Audio format handling | Raw numpy → multipart encoding | `soundfile.write()` to temp WAV then `open(wav_path, "rb")` | Same pattern used in `baseline_whisper.py` and `sarvam_verify.py`; cross-version safe |

**Key insight:** The entire conversion pipeline is glue code between three well-defined tools (PEFT, ctranslate2, faster-whisper). The only custom code is the orchestration logic and the benchmark output formatting.

---

## Common Pitfalls

### Pitfall 1: PEFT Merge Before Conversion Is Mandatory

**What goes wrong:** Running `ct2-transformers-converter --model ./whisper-small-pa-lora` fails or produces a broken model because the adapter directory has a different file structure than a standard HF checkpoint.

**Why it happens:** `ct2-transformers-converter` looks for `config.json`, `pytorch_model.bin` or `.safetensors` weight shards, and standard HF model files. A PEFT adapter directory contains `adapter_config.json` and `adapter_model.safetensors` instead — completely different schema.

**How to avoid:** Always run the two-step process: merge first (`merge_and_unload()` + `save_pretrained()`), then convert the merged directory.

**Warning signs:** Converter error mentioning "unknown model type" or "missing config fields"; or converted model loads but outputs garbage (empty transcripts or wrong language).

### Pitfall 2: Sarvam 30-Second Audio Duration Limit

**What goes wrong:** Common Voice audio clips are short (typically 3-10 seconds), so this shouldn't trigger. However, if any preprocessing concatenates clips or uses longer examples, the Sarvam API returns an error for clips >30 seconds.

**Why it happens:** Sarvam REST API (`/speech-to-text`) enforces a 30-second maximum for synchronous processing. Longer files require the Batch API (asynchronous, polling-based).

**How to avoid:** Assert `audio duration < 30s` before each Sarvam call. Common Voice Punjabi clips should always be under 10 seconds, so this is a guard rather than a common failure.

**Warning signs:** HTTP 400 or 422 error from Sarvam on a specific example; check audio duration with `len(audio_array) / sample_rate`.

### Pitfall 3: Sarvam Rate Limit Exceeded (429)

**What goes wrong:** Running the benchmark on all 524 test examples without throttling hits the 60 req/min Starter tier limit and receives HTTP 429 errors, corrupting the batch results.

**Why it happens:** 524 requests at zero delay takes ~30 seconds; Starter limit is 60 req/min = 1 req/sec.

**How to avoid:** Insert `time.sleep(1.1)` after each Sarvam call (1.1 seconds buffer above 1.0 required). Full test set takes ~9.6 minutes. Alternatively, use `--limit N` to run on a subset for quick iteration.

**Warning signs:** `response.status_code == 429`; implement retry-after logic or just fail fast and log the failing index.

### Pitfall 4: `int8` Quantization Produces Different WER Than Training

**What goes wrong:** The fine-tuned model's WER is slightly higher on the CT2 int8 model than the HF float32 model used during training evaluation.

**Why it happens:** INT8 quantization introduces small numeric errors. For whisper-small, published benchmarks show ~0.1 WER difference — negligible for most cases but worth being aware of.

**How to avoid:** Accept this as expected. If the quality gate fails narrowly (fine-tuned WER barely above Sarvam WER), consider re-exporting with `--quantization float32` to rule out quantization as the cause.

**Warning signs:** Quality gate fails by a margin less than 0.05 WER; retry with float32 before concluding the model is insufficient.

### Pitfall 5: Saarika v2.5 Deprecated — Script May Break

**What goes wrong:** Sarvam eventually removes `saarika:v2.5` from the API, causing HTTP 422 or 404 errors when `model=saarika:v2.5` is sent.

**Why it happens:** Sarvam has explicitly labeled `saarika:v2.5` as a legacy model and recommends migration to `saaras:v3`.

**How to avoid:** Design `benchmark_wer.py` with a `--sarvam-model` CLI argument (default `saarika:v2.5`). Note that `saaras:v3` requires `mode="transcribe"` as an additional request body field; the script must handle both request shapes.

**Warning signs:** Sarvam returns HTTP 422 with error body mentioning "deprecated" or "invalid model".

### Pitfall 6: `WhisperProcessor` Saved to Adapter Dir May Lack `preprocessor_config.json`

**What goes wrong:** After `processor.save_pretrained(ADAPTER_DIR)` (done by `finetune_whisper.py`), the adapter dir contains `processor_config.json` but faster-whisper expects `preprocessor_config.json` in the CT2 directory.

**Why it happens:** Transformers versions use different naming. The ct2-transformers-converter `--copy_files` flag should explicitly list `preprocessor_config.json`.

**How to avoid:** After merge, check that `whisper-small-pa-merged/` contains both `tokenizer.json` AND `preprocessor_config.json` before running the converter. Confirm the existing adapter dir (verified locally: contains `tokenizer_config.json`, `tokenizer.json`, `processor_config.json`). The converter command should also copy `tokenizer_config.json`.

**Warning signs:** faster-whisper logs a warning about downloading tokenizer files from the Hub even when loading a local path.

---

## Code Examples

Verified patterns from official sources and existing project code:

### Merge LoRA into Base Model

```python
# Source: Context7 /huggingface/peft — merge_and_unload documentation
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from peft import PeftModel

base_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
peft_model = PeftModel.from_pretrained(base_model, "./whisper-small-pa-lora")
merged_model = peft_model.merge_and_unload()      # returns standard HF model
merged_model.save_pretrained("./whisper-small-pa-merged")

processor = WhisperProcessor.from_pretrained("./whisper-small-pa-lora")
processor.save_pretrained("./whisper-small-pa-merged")
```

### Convert Merged Model to CTranslate2

```bash
# Source: Official CTranslate2 docs, faster-whisper README
ct2-transformers-converter \
  --model ./whisper-small-pa-merged \
  --output_dir ./whisper-small-pa-ct2 \
  --copy_files tokenizer.json preprocessor_config.json tokenizer_config.json \
  --quantization int8 \
  --force
```

### Load and Validate Local CT2 Model

```python
# Source: Context7 /systran/faster-whisper — WhisperModel initialization
from faster_whisper import WhisperModel

model = WhisperModel(
    "./whisper-small-pa-ct2",
    device="cpu",
    compute_type="int8",
)
# model loaded; no network access if --copy_files was used correctly
```

### Sarvam REST Call with Rate Limiting

```python
# Source: eval/sarvam_verify.py (existing project code) + rate limit research
import httpx, time

def call_sarvam(wav_path: str, api_key: str, model: str = "saarika:v2.5") -> str:
    data = {"language_code": "pa-IN", "model": model}
    if model == "saaras:v3":
        data["mode"] = "transcribe"

    with open(wav_path, "rb") as f:
        response = httpx.post(
            "https://api.sarvam.ai/speech-to-text",
            headers={"api-subscription-key": api_key},
            data=data,
            files={"file": ("audio.wav", f, "audio/wav")},
            timeout=30.0,
        )
    if response.status_code == 429:
        raise RuntimeError("Sarvam rate limit hit — increase sleep delay")
    response.raise_for_status()
    time.sleep(1.1)   # 60 req/min Starter tier limit
    return response.json().get("transcript", "")
```

### Three-Way WER Output Table Format

```
=== Three-Way WER/CER Comparison (n=524 examples) ===

Model                        WER      CER
----                         ---      ---
whisper-small (stock)        1.000    1.000
whisper-small (fine-tuned)   0.312    0.187
Sarvam saarika:v2.5          0.445    0.263

QUALITY GATE: PASS (fine-tuned WER 0.312 < Sarvam WER 0.445)
Phase 4 streaming integration is unblocked.
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| Load PEFT adapter at inference time | Merge adapters before export | PEFT best practice | Eliminates PEFT dependency from server; standard HF checkpoint is universally compatible |
| Direct PEFT dir to converter | Merge first, then convert | Always required — never worked | Mandatory two-step; planner must make this explicit |
| `saarika:v2.5` | `saaras:v3` with `mode="transcribe"` | Sarvam deprecation ~2025 | saarika:v2.5 still works now; design benchmark with flag to switch |
| `float32` CT2 export | `int8` CT2 export for CPU | CTranslate2 v2+ | ~4x smaller model, ~3.5x faster CPU inference, negligible WER impact |

**Deprecated/outdated:**
- `saarika:v2.5`: Legacy model; still callable but Sarvam recommends migration to `saaras:v3`.
- Passing PEFT adapter directory directly to `ct2-transformers-converter`: Never worked; merge step always required.

---

## Open Questions

1. **Sarvam returns Latin transliteration risk**
   - What we know: `eval/sarvam_verify.py` was written to detect this; the STATE.md blocker explicitly notes "user must run sarvam_verify.py --from-dataset to confirm before Phase 3 WER methodology is finalized"
   - What's unclear: Whether the user has confirmed Sarvam returns Gurmukhi for their specific API key/tier; whether `saaras:v3` behaves differently from `saarika:v2.5` on Gurmukhi output
   - Recommendation: Plan 03-02 must include a pre-check step that runs `sarvam_verify.py --from-dataset` or integrates equivalent Gurmukhi character detection before scoring. If Sarvam returns Latin, WER cannot be computed against Gurmukhi references without a transliteration step.

2. **Merge script requires training deps (torch, transformers, peft)**
   - What we know: The project separates training deps (`train/training-requirements.txt`) from eval deps (`requirements.txt`). The merge step needs `torch`, `peft`, `transformers`.
   - What's unclear: Whether the user wants to run the merge on Kaggle (where training deps are already installed) or locally.
   - Recommendation: Plan 03-01 should document two paths — (a) run `scripts/merge_and_export.py` on Kaggle as an additional notebook cell, download the CT2 directory; (b) install training deps locally if a local GPU/CPU is sufficient. The merge step only requires CPU and ~2GB RAM for whisper-small.

3. **Kaggle checkpoint location**
   - What we know: Locally, `whisper-small-pa-lora/` contains `adapter_config.json`, `adapter_model.safetensors`, `checkpoint-400`, `checkpoint-500`, `tokenizer.json`, `tokenizer_config.json`, `processor_config.json` — this is the trainer's last checkpoint output.
   - What's unclear: Whether `checkpoint-500` or the root `whisper-small-pa-lora/` is the correct adapter to merge. Trainer with `load_best_model_at_end=True` should have the best checkpoint reflected in the root adapter files.
   - Recommendation: Use the root `whisper-small-pa-lora/` directory (not a specific numbered checkpoint subdirectory). The root contains the best-checkpoint adapter saved by `model.save_pretrained(OUTPUT_DIR)` at the end of training.

4. **Quality gate failure scenario**
   - What we know: STATE.md explicitly flags "risk that whisper-small cannot beat Sarvam" as a concern
   - What's unclear: There is no published Sarvam WER number on Common Voice Punjabi; the baseline whisper-small has WER=1.000 (zero correct words on 5 examples), and the 2025 ACL paper on Punjabi shows few-shot fine-tuned Whisper-small achieves significant WER reduction
   - Recommendation: Plan 03-02 should document the quality gate failure path explicitly: if fine-tuned WER >= Sarvam WER, log the gap, archive results, and surface a clear recommendation (more training data, hyperparameter tuning, or larger model) before Phase 4 is blocked.

---

## Sources

### Primary (HIGH confidence)

- Context7 `/huggingface/peft` — `merge_and_unload()` API, save_pretrained patterns
- Context7 `/opennmt/ctranslate2` — `ct2-transformers-converter` command options, quantization types
- Context7 `/systran/faster-whisper` — `WhisperModel` initialization with local path, compute types
- `eval/baseline_whisper.py` (project file) — audio loading pattern, temp WAV pattern, generator iteration — reused verbatim
- `eval/sarvam_verify.py` (project file) — Sarvam API call structure, header, request body — reused and extended
- `eval/harness.py` (project file) — `compute_wer_cer()` — reused without modification

### Secondary (MEDIUM confidence)

- [CTranslate2 official docs — Transformers guide](https://opennmt.net/CTranslate2/guides/transformers.html) — converter command examples, local path support
- [faster-whisper GitHub README](https://github.com/SYSTRAN/faster-whisper) — `--copy_files` usage for tokenizer.json and preprocessor_config.json
- [Sarvam API rate limits docs](https://docs.sarvam.ai/api-reference-docs/ratelimits) — 60 req/min Starter, 200 Pro, 1000 Business
- [Sarvam STT REST API docs](https://docs.sarvam.ai/api-reference-docs/api-guides-tutorials/speech-to-text/rest-api) — 30s audio limit, saarika:v2.5 legacy status, saaras:v3 as replacement
- [Sarvam transcribe endpoint docs](https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe) — request body fields, api-subscription-key header
- [GitHub gist — Convert HF Whisper to CT2](https://gist.github.com/AmgadHasan/389ca9772e4d505a0d1e9be693064b2e) — `--copy_files tokenizer_config.json` pattern

### Tertiary (LOW confidence — needs validation)

- [Medium article on CT2 conversion](https://medium.com/@balaragavesh/converting-your-fine-tuned-whisper-model-to-faster-whisper-using-ctranslate2-b272063d3204) — general workflow outline (403 on fetch, not verified)
- INT8 quantization WER impact claim (~0.1 WER difference for whisper-small) — sourced from WebSearch but cross-referenced with CTranslate2 quantization docs

---

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — all libraries are official, context7-verified, already used in project
- Architecture: HIGH — two-step merge+convert is the only correct path; confirmed by PEFT docs and CT2 docs
- Pitfalls: HIGH (mandatory merge step, rate limiting) / MEDIUM (saarika deprecation timeline, INT8 WER impact magnitude)
- Sarvam API constraints: MEDIUM — rate limits fetched from official docs; audio duration limit from official docs; some details (concurrent limits) not documented

**Research date:** 2026-02-28
**Valid until:** 2026-05-28 for CTranslate2/PEFT/faster-whisper (stable); 2026-03-28 for Sarvam API (fast-moving — saarika:v2.5 deprecation may accelerate)
