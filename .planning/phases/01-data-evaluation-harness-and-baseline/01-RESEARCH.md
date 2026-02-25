# Phase 1: Data, Evaluation Harness, and Baseline - Research

**Researched:** 2026-02-25
**Domain:** Common Voice dataset acquisition, Gurmukhi-safe WER/CER evaluation, stock Whisper baseline inference, Sarvam API script verification
**Confidence:** MEDIUM-HIGH (dataset access path: MEDIUM due to HF mirror removal; evaluation harness patterns: HIGH; Whisper baseline inference: HIGH; Sarvam script verification: MEDIUM — documentation does not explicitly confirm Gurmukhi output for pa-IN)

---

<phase_requirements>
## Phase Requirements

| ID | Description | Research Support |
|----|-------------|-----------------|
| EVAL-01 | User can download Common Voice Punjabi from Mozilla Data Collective with train/test sentence deduplication applied | Dataset is available via `fsicoli/common_voice_17_0` on HF Hub (language code: `"pa"`) as the authoritative fallback since mozilla-foundation mirrors removed Oct 2025; sentence deduplication uses a set intersection check on the `"sentence"` field |
| EVAL-02 | User can evaluate any model using a Gurmukhi-safe WER/CER harness (vowel marks preserved, identical normalization across all models) | jiwer 4.0 `Compose` + `SubstituteRegexes` to strip ASCII punctuation while preserving U+0A00–U+0A7F Gurmukhi range; `process_words` and `process_characters` for WER and CER respectively |
| EVAL-03 | User can measure stock whisper-small baseline WER/CER on the deduplicated Punjabi test set | faster-whisper `WhisperModel("small", language="pa")` on the test set WAV files, transcript collected per segment, scored against references via jiwer harness |
| EVAL-04 | User can verify Sarvam API returns Gurmukhi-script transcripts for pa-IN requests before building the evaluation harness around it | Sarvam `POST /speech-to-text` with `language_code=pa-IN`, model `saarika:v2.5`; response `transcript` field must contain characters in U+0A00–U+0A7F range to confirm Gurmukhi output |
</phase_requirements>

---

## Summary

Phase 1 lays the foundation that every downstream WER number in the project depends on. Its three tasks are sequenced so that data quality is verified first, evaluation correctness is locked in second, and baseline numbers are measured last. None of these steps requires GPU compute — all work runs on CPU in a local Python environment.

The most important Phase 1 finding is that two separate things must be verified before any evaluation numbers are treated as valid: (1) the sentence deduplication of the Common Voice train/test split, and (2) the Gurmukhi vowel preservation in the normalization pipeline. If either is wrong, every WER number in the project is invalid and fine-tuning decisions in Phase 2 will be based on garbage metrics. Both verifications require explicit print/inspection steps in the task, not just "no errors thrown."

The dataset access path has changed since October 2025. The `mozilla-foundation/common_voice_17_0` HuggingFace mirror is no longer served. The `fsicoli/common_voice_17_0` community mirror (which includes `"pa"` for Punjabi) is the recommended HF Hub path. The Mozilla Data Collective is the official source but requires account creation and an API key. The task plan should attempt the fsicoli HF mirror first and fall back to Mozilla Data Collective download.

For the Sarvam script verification (EVAL-04), the official Sarvam documentation does not explicitly state whether `pa-IN` returns Gurmukhi or Latin transliteration. A verification step with a known Punjabi audio sample must be the first thing built in task 01-03 — before the full evaluation harness is wired around Sarvam output. If Sarvam returns Latin (romanized) Punjabi, the WER comparison methodology changes entirely.

**Primary recommendation:** Build the Gurmukhi-safe normalization function and its validation tests (task 01-02) before running any evaluation numbers. The normalizer is the linchpin — it must be correct before EVAL-03 and EVAL-04 are executed.

---

## Standard Stack

### Core

| Library | Version | Purpose | Why Standard |
|---------|---------|---------|--------------|
| datasets | 4.5.0 | Load Common Voice Punjabi from HF Hub or local dir, manipulate splits | HF `load_dataset` is the standard access path; handles audio deserialization, cast_column for audio, and HF Dataset on-disk caching |
| faster-whisper | 1.2.1 | Stock whisper-small baseline inference for EVAL-03 | 4x faster than openai/whisper; same model weights; `WhisperModel("small")` downloads from CTranslate2 Hub automatically |
| jiwer | 4.0.0 | WER and CER computation with custom normalization pipeline | Language-agnostic; `Compose` + `SubstituteRegexes` handles Gurmukhi preservation; `process_words` and `process_characters` APIs are stable; no HF Hub dependency |
| httpx | 0.28.x | Async HTTP client for Sarvam REST API verification call | Async-first; handles single verification call and future batch evaluation in EVAL-04 |
| soundfile | 0.12.x | Read WAV files for baseline inference and Sarvam API upload | Lightweight; returns numpy arrays; no torch dependency needed for eval-only scripts |

### Supporting

| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| torchaudio | match torch | Resample audio to 16kHz mono if needed | Use if Common Voice audio is not already 16kHz; soundfile handles I/O, torchaudio handles resampling |
| unicodedata (stdlib) | — | NFC normalization of Gurmukhi text before WER scoring | Apply `unicodedata.normalize("NFC", text)` as first step in any text normalization; free, no install |
| librosa | 0.10.x | Audio loading and resampling alternative | Use if torchaudio version conflicts occur; heavier dependency but more robust for varied audio formats |
| pytest | 8.x | Unit tests for the Gurmukhi normalization function | Required for EVAL-02 success criterion: "normalization validation tests" must verify vowel marks are preserved |

### Alternatives Considered

| Instead of | Could Use | Tradeoff |
|------------|-----------|----------|
| fsicoli/common_voice_17_0 (HF Hub) | Mozilla Data Collective direct download | MDC requires account creation + API key; fsicoli HF mirror is frictionless for first run; MDC is the authoritative source for reproducibility |
| jiwer SubstituteRegexes | IndicNLP IndicNormalization | IndicNLP is heavier dependency and overkill for eval-only; jiwer SubstituteRegexes with unicode-range pattern achieves the same Gurmukhi preservation |
| faster-whisper WhisperModel("small") | openai/whisper pip package | openai/whisper is 4x slower and does not return per-segment timing; never use for inference |
| httpx | requests | requests is fine for a single verification call but httpx is already in the project stack for Phase 3 batch Sarvam evaluation; consistent choice |

**Installation (Phase 1 only):**
```bash
pip install "datasets==4.5.0" "faster-whisper==1.2.1" "jiwer==4.0.0" "httpx" "soundfile" "pytest"
# if resampling is needed:
pip install torchaudio
```

---

## Architecture Patterns

### Recommended Project Structure for Phase 1

```
bolkey-whisper/
├── data/                        # gitignored; HF Dataset cache + WAV files
│   ├── cv_pa_raw/               # raw Common Voice download (HF Dataset format)
│   └── cv_pa_prepared/          # deduplicated, resampled, split dataset on disk
│
├── preprocess/
│   ├── download_cv.py           # load Common Voice pa, run dedup check, save to data/
│   └── normalize_text.py        # Gurmukhi-safe normalization function + tests
│
├── eval/
│   ├── harness.py               # WER/CER evaluation harness using jiwer
│   ├── baseline_whisper.py      # stock whisper-small on test set WAV files
│   └── sarvam_verify.py         # single Sarvam API call, script verification
│
├── tests/
│   └── test_normalize_text.py   # pytest tests for normalization (required by EVAL-02)
│
└── requirements.txt
```

### Pattern 1: Common Voice Dataset Load with Sentence Deduplication Check

**What:** Load Common Voice Punjabi via HF Hub, run sentence set intersection between train and test, and rebuild evaluation split if overlap exceeds 5%.

**When to use:** Task 01-01. Run once; save deduplicated dataset to disk. All subsequent tasks use the saved dataset.

**Example:**
```python
# preprocess/download_cv.py
from datasets import load_dataset

# Primary: fsicoli HF mirror (available as of Feb 2026)
# Fallback: Mozilla Data Collective manual download + load_from_disk
dataset = load_dataset("fsicoli/common_voice_17_0", "pa", trust_remote_code=True)

train_sentences = set(dataset["train"]["sentence"])
test_sentences  = set(dataset["test"]["sentence"])
overlap         = train_sentences & test_sentences
overlap_pct     = len(overlap) / len(test_sentences) * 100

print(f"Sentence overlap: {len(overlap)} / {len(test_sentences)} = {overlap_pct:.1f}%")

if overlap_pct > 5.0:
    # Rebuild test set: exclude any test example whose sentence appears in train
    dataset["test"] = dataset["test"].filter(
        lambda ex: ex["sentence"] not in train_sentences
    )
    print(f"Test set after dedup: {len(dataset['test'])} examples")

# Confirm overlap is now clean
overlap_after = set(dataset["test"]["sentence"]) & train_sentences
print(f"Post-dedup overlap: {len(overlap_after)} (must be 0 or < 5%)")
```

**Critical:** Print the intersection count to stdout. The Phase 1 success criterion requires this to be visible to the user, not just silently corrected.

### Pattern 2: Gurmukhi-Safe jiwer Normalization Pipeline

**What:** Custom jiwer `Compose` transformation that strips ASCII punctuation and normalizes whitespace while preserving all Gurmukhi Unicode characters (U+0A00–U+0A7F).

**When to use:** Task 01-02. Define this function once in `eval/harness.py`. Import it everywhere: baseline eval (EVAL-03), Sarvam eval (EVAL-04), and all downstream phases.

**Example:**
```python
# eval/harness.py
import re
import unicodedata
import jiwer

def _normalize_gurmukhi(text: str) -> str:
    """NFC-normalize and strip non-Gurmukhi punctuation from a Punjabi string.
    Preserves all characters in U+0A00-U+0A7F (Gurmukhi block).
    Strips ASCII punctuation, digits, and Latin characters that are not speech.
    """
    text = unicodedata.normalize("NFC", text)
    # Remove ASCII punctuation and Latin characters; keep Gurmukhi and spaces
    text = re.sub(r"[^\u0A00-\u0A7F\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# jiwer transform that applies the above to each sentence in a batch
gurmukhi_transform = jiwer.Compose([
    jiwer.SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

gurmukhi_char_transform = jiwer.Compose([
    jiwer.SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfChars(),
])

def compute_wer_cer(references: list[str], hypotheses: list[str]) -> dict:
    """Compute WER and CER with Gurmukhi-safe normalization."""
    wer_result = jiwer.process_words(
        references, hypotheses,
        reference_transform=gurmukhi_transform,
        hypothesis_transform=gurmukhi_transform,
    )
    cer_result = jiwer.process_characters(
        references, hypotheses,
        reference_transform=gurmukhi_char_transform,
        hypothesis_transform=gurmukhi_char_transform,
    )
    return {"wer": wer_result.wer, "cer": cer_result.cer}
```

**Validation test pattern (pytest):**
```python
# tests/test_normalize_text.py
def test_gurmukhi_vowel_marks_preserved():
    """Matras (vowel marks) must survive normalization."""
    # ਪੰਜਾਬੀ contains the matra ੀ (U+0A40) — a Gurmukhi vowel mark
    sample = "ਪੰਜਾਬੀ"
    result = _normalize_gurmukhi(sample)
    # Confirm ੀ (U+0A40) is present in the output
    assert "\u0A40" in result, f"Vowel mark stripped: {repr(result)}"

def test_ascii_punctuation_stripped():
    text = "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਜੀ!"
    result = _normalize_gurmukhi(text)
    assert "," not in result and "!" not in result

def test_wer_cer_identical_strings():
    refs  = ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"]
    hyps  = ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"]
    out = compute_wer_cer(refs, hyps)
    assert out["wer"] == 0.0
    assert out["cer"] == 0.0
```

### Pattern 3: Stock Whisper-Small Baseline Evaluation

**What:** Load `WhisperModel("small")` via faster-whisper, run transcription on each test-set WAV file with `language="pa"`, collect hypotheses, compute WER/CER using the Phase 1 harness.

**When to use:** Task 01-03, after the harness is validated. This produces the EVAL-03 baseline numbers.

**Example:**
```python
# eval/baseline_whisper.py
from faster_whisper import WhisperModel
from eval.harness import compute_wer_cer
import soundfile as sf
import os

model = WhisperModel("small", device="cpu", compute_type="int8")

def transcribe_file(wav_path: str) -> str:
    """Transcribe a single WAV file with stock whisper-small, language=pa."""
    audio, sr = sf.read(wav_path, dtype="float32")
    # faster-whisper accepts file path or numpy array
    segments, info = model.transcribe(
        wav_path,
        language="pa",
        task="transcribe",
        beam_size=5,
        vad_filter=False,  # batch eval: no VAD needed; full audio file
    )
    return " ".join(seg.text.strip() for seg in segments)

def run_baseline(test_examples: list[dict]) -> dict:
    """Run stock whisper-small on test set and return WER/CER."""
    references  = [ex["sentence"] for ex in test_examples]
    hypotheses  = [transcribe_file(ex["wav_path"]) for ex in test_examples]
    return compute_wer_cer(references, hypotheses)
```

**Note:** `segments` from faster-whisper is a generator. Iterating it triggers inference. Do NOT convert to list prematurely — iterate once.

### Pattern 4: Sarvam API Script Verification

**What:** Send a single known Punjabi audio sample to Sarvam's `POST /speech-to-text` endpoint and inspect the `transcript` field for Gurmukhi characters. This must happen before building the full evaluation harness around Sarvam output.

**When to use:** Task 01-03, before running the full baseline evaluation. A single verification call suffices.

**Example:**
```python
# eval/sarvam_verify.py
import httpx
import unicodedata
import os

SARVAM_API_KEY = os.environ["SARVAM_API_KEY"]
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"

def verify_sarvam_script(wav_path: str) -> dict:
    """Send one audio file to Sarvam and verify the transcript is Gurmukhi.
    Returns {'transcript': str, 'is_gurmukhi': bool, 'script_chars': list[str]}
    """
    with open(wav_path, "rb") as f:
        response = httpx.post(
            SARVAM_STT_URL,
            headers={"api-subscription-key": SARVAM_API_KEY},
            data={"language_code": "pa-IN", "model": "saarika:v2.5"},
            files={"file": ("audio.wav", f, "audio/wav")},
            timeout=30.0,
        )
    response.raise_for_status()
    transcript = response.json()["transcript"]

    # Check whether transcript contains characters in Gurmukhi Unicode block
    gurmukhi_chars = [
        ch for ch in transcript if "\u0A00" <= ch <= "\u0A7F"
    ]
    is_gurmukhi = len(gurmukhi_chars) > 0

    print(f"Sarvam transcript:   {repr(transcript)}")
    print(f"Gurmukhi chars found: {gurmukhi_chars}")
    print(f"Is Gurmukhi script:  {is_gurmukhi}")

    if not is_gurmukhi:
        print("WARNING: Sarvam returned non-Gurmukhi output for pa-IN.")
        print("If Latin transliteration, WER comparison against Gurmukhi references is invalid.")
        print("Add a transliteration step or change comparison methodology before Phase 3.")

    return {
        "transcript": transcript,
        "is_gurmukhi": is_gurmukhi,
        "gurmukhi_chars": gurmukhi_chars,
    }
```

### Anti-Patterns to Avoid

- **Using `WhisperNormalizer` for Punjabi WER:** The built-in Whisper normalizer strips Gurmukhi vowel marks (matras). Never use it. Use the custom `_normalize_gurmukhi` function from `eval/harness.py` exclusively.
- **Skipping the dedup print:** The Phase 1 success criterion requires the overlap count to be printed and visible. A silent filter that doesn't report the count does not satisfy EVAL-01.
- **Running EVAL-03 before EVAL-02 is validated:** If the normalization function is wrong, all WER numbers from EVAL-03 are invalid. Run `pytest tests/test_normalize_text.py` and see it pass before running baseline evaluation.
- **Running Sarvam eval before verifying script:** Building the full evaluation harness around Sarvam output before confirming the script is Gurmukhi risks investing effort in a comparison that cannot produce valid WER numbers against Gurmukhi references.
- **Using `language="punjabi"` (lowercase):** faster-whisper accepts `"pa"` as the language code. HuggingFace Transformers accepts `"Panjabi"` (capitalized) or `"punjabi"`. Verify the exact string against the tokenizer in each library separately.

---

## Don't Hand-Roll

| Problem | Don't Build | Use Instead | Why |
|---------|-------------|-------------|-----|
| WER computation | Custom edit-distance WER function | `jiwer.process_words()` | jiwer handles edge cases: empty strings (v4.0 behavior), multiple sentences, insertions/deletions/substitutions; custom implementations commonly fail on empty hypothesis |
| CER computation | Custom character diff | `jiwer.process_characters()` | Same reason as WER; jiwer's CER properly handles multi-sentence batches |
| Audio resampling | Hand-written sample-rate converter | `torchaudio.functional.resample()` or `librosa.resample()` | Anti-aliasing filter handling; integer ratio resampling optimization |
| Unicode normalization | Homegrown NFC loop | `unicodedata.normalize("NFC", text)` | stdlib; handles all Unicode edge cases including Gurmukhi canonical decomposition |
| HTTP POST to Sarvam | `urllib` raw HTTP call | `httpx.post()` | timeout handling, error codes, multipart form-data encoding |

**Key insight:** The only custom code required in Phase 1 is the Gurmukhi character range filter. Everything else is a direct library call.

---

## Common Pitfalls

### Pitfall 1: Gurmukhi Vowel Marks Stripped by Default jiwer Transforms

**What goes wrong:** Using `jiwer.RemovePunctuation()` strips Gurmukhi diacritics because it removes all Unicode "mark" class characters, including matras. The resulting WER is artificially low and meaningless.

**Why it happens:** `RemovePunctuation()` uses Python's `string.punctuation` plus Unicode category-based filtering. Gurmukhi matras fall in category `Mn` (non-spacing mark), which some jiwer transform implementations treat as punctuation.

**How to avoid:** Use `SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""})` instead of `RemovePunctuation()`. This whitelists Gurmukhi characters and strips everything else, rather than blacklisting "punctuation" in an English-centric way.

**Warning signs:** After normalization, reference strings for words like "ਪੰਜਾਬੀ" appear as "ਪਜਬ" (bare consonants, no matras/bindis). Run the pytest validation test to catch this before any evaluation.

### Pitfall 2: Common Voice Default Split Has Sentence Overlap

**What goes wrong:** Using `dataset["test"]` directly from `load_dataset()` without deduplication includes test sentences that also appear in `dataset["train"]`. A baseline model that has seen these sentences produces misleadingly low WER.

**Why it happens:** Common Voice splits by speaker, not sentence. Multiple speakers record the same prompted sentence text. Low-resource languages like Punjabi have small sentence pools, so the same sentence text appears frequently across speakers in different splits.

**How to avoid:** Run the set intersection check immediately after loading. Print the count. If overlap > 5%, filter the test set using `.filter(lambda ex: ex["sentence"] not in train_sentences)`. Save the filtered dataset with `.save_to_disk("data/cv_pa_prepared")` so all subsequent tasks use the same deduplicated set.

**Warning signs:** After fine-tuning (Phase 2), WER drops by > 30% in the first epoch — suggests test memorization, not generalization.

### Pitfall 3: Sarvam Returns Latin Transliteration for pa-IN

**What goes wrong:** Sarvam's `saarika:v2.5` model may return romanized Punjabi (Latin script transliteration) rather than Gurmukhi for some or all `pa-IN` requests. Computing WER between Latin hypothesis and Gurmukhi reference produces 100% WER — not a fair comparison.

**Why it happens:** Sarvam documentation does not explicitly specify the output script for `pa-IN`. The `saaras:v3` model has a `translit` mode for deliberate romanization, but `saarika:v2.5` behavior for Punjabi script is unconfirmed from public documentation.

**How to avoid:** Run `verify_sarvam_script()` on a known Punjabi audio file before any batch evaluation. Inspect `is_gurmukhi` flag. If `False`, two options: (a) switch to `saaras:v3` with `mode=transcribe` which is more likely to produce Gurmukhi, or (b) accept that the comparison requires a Latin-to-Gurmukhi transliteration step (adds complexity and uncertainty).

**Warning signs:** Sarvam transcript for a Punjabi phrase contains only ASCII or Latin characters with no U+0A00–U+0A7F characters.

### Pitfall 4: faster-whisper Segment Generator Consumed Before Inspection

**What goes wrong:** `model.transcribe()` returns a generator for `segments`. If you call `list(segments)` prematurely or iterate the generator twice, the second iteration yields nothing.

**Why it happens:** faster-whisper uses lazy evaluation — transcription runs as the generator is consumed. A common pattern is `segments, info = model.transcribe(...)` followed by `for seg in segments: ...`, but if you also do `info.language` before iterating, it works fine. The trap is trying to iterate `segments` after it is already exhausted.

**How to avoid:** Iterate segments exactly once with a list comprehension or a for loop that immediately stores results: `texts = [seg.text for seg in segments]`.

### Pitfall 5: Dataset HF Hub Access Fails — No Fallback Plan

**What goes wrong:** `load_dataset("fsicoli/common_voice_17_0", "pa")` may fail if the community mirror is removed, gated, or requires `trust_remote_code=True`.

**Why it happens:** Community mirrors on HF Hub are not guaranteed. The mozilla-foundation official mirror was removed October 2025. The fsicoli mirror is a community contribution.

**How to avoid:** Plan two access paths in the task:
1. `load_dataset("fsicoli/common_voice_17_0", "pa", trust_remote_code=True)` — try first
2. If that fails, download from Mozilla Data Collective (requires MDC account + API key), extract tar.gz, load with `load_dataset("audiofolder", data_dir="./data/cv_pa_raw/")` after placing audio files

Document which path succeeded in a comment in `download_cv.py`.

---

## Code Examples

Verified patterns from official sources:

### faster-whisper: Load Stock whisper-small and Transcribe

```python
# Source: https://github.com/SYSTRAN/faster-whisper README
from faster_whisper import WhisperModel

# "small" downloads the CTranslate2 whisper-small automatically
model = WhisperModel("small", device="cpu", compute_type="int8")

segments, info = model.transcribe("audio.wav", language="pa", beam_size=5)

print(f"Detected language: {info.language} (prob={info.language_probability:.2f})")
for segment in segments:
    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
```

### jiwer: Compute WER and CER with Custom Transforms

```python
# Source: https://jitsi.github.io/jiwer/usage/
import jiwer

transform = jiwer.Compose([
    jiwer.SubstituteRegexes({r"[^\u0A00-\u0A7F\s]": ""}),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])

result = jiwer.process_words(
    ["ਸਤ ਸ੍ਰੀ ਅਕਾਲ"],
    ["ਸਤ ਸ੍ਰੀ"],
    reference_transform=transform,
    hypothesis_transform=transform,
)
print(f"WER: {result.wer:.3f}")  # word error rate as float
```

### HuggingFace datasets: Load Common Voice Punjabi

```python
# Source: fsicoli/common_voice_17_0 dataset card
from datasets import load_dataset, Audio

dataset = load_dataset(
    "fsicoli/common_voice_17_0",
    "pa",
    trust_remote_code=True,
)
# Cast audio column to 16kHz (required by Whisper)
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

print(dataset)
# Expected: DatasetDict with train/validation/test splits
# Each example: {"audio": {"array": np.array, "sampling_rate": 16000}, "sentence": str, ...}
```

### Sarvam API: Single Verification Call

```python
# Source: https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe
import httpx

with open("sample.wav", "rb") as f:
    response = httpx.post(
        "https://api.sarvam.ai/speech-to-text",
        headers={"api-subscription-key": "YOUR_KEY"},
        data={"language_code": "pa-IN", "model": "saarika:v2.5"},
        files={"file": ("audio.wav", f, "audio/wav")},
        timeout=30.0,
    )

data = response.json()
print(data["transcript"])   # should contain Gurmukhi if script=Gurmukhi
print(data["language_code"])  # should be "pa-IN"
```

---

## State of the Art

| Old Approach | Current Approach | When Changed | Impact |
|--------------|------------------|--------------|--------|
| `load_dataset("mozilla-foundation/common_voice_17_0", "pa")` | `load_dataset("fsicoli/common_voice_17_0", "pa", trust_remote_code=True)` OR Mozilla Data Collective download | October 2025 | Must update download script; HF mozilla-foundation mirror is empty |
| `WhisperNormalizer()` for all languages | Language-specific normalizer (Gurmukhi: preserve U+0A00–U+0A7F block) | EMNLP 2024 paper documented the failure | Gurmukhi WER was meaningless with WhisperNormalizer; custom normalizer required |
| `jiwer.wer(ref, hyp)` with default transforms | `jiwer.process_words(ref, hyp, reference_transform=..., hypothesis_transform=...)` with custom Compose | jiwer 3.x → 4.0 | v4.0 defines empty-string behavior and separates WER/CER paths; use `process_words`/`process_characters` not top-level `wer()`/`cer()` for custom transforms |
| Implicit Whisper language detection for Punjabi | `language="pa"` explicit in every `model.transcribe()` call | Persistent issue since Whisper release | Without explicit language, whisper-small detects Urdu ~99% of the time for Punjabi audio |

**Deprecated/outdated:**
- `WhisperNormalizer` for Indic script evaluation: produces vowel-stripped WER that looks better than reality; replaced by custom normalizers
- `mozilla-foundation/common_voice_17_0` on HF Hub: empty as of October 2025; replaced by fsicoli mirror or direct MDC download

---

## Open Questions

1. **Common Voice Punjabi validated hours — actual count unknown**
   - What we know: Community experiments reference "30 hours" and "8,000 examples" as typical Punjabi Common Voice sizes, but this varies by version
   - What's unclear: Exact validated clip count in `fsicoli/common_voice_17_0 "pa"` split; whether the data is Gurmukhi-script (India) or Shahmukhi-script (Pakistan/Western Punjabi)
   - Recommendation: Print `len(dataset["train"])`, `len(dataset["test"])`, and a sample `sentence` value immediately after loading to confirm Gurmukhi script and estimate data volume. Log in task output.

2. **Sarvam pa-IN output script — unconfirmed from documentation**
   - What we know: Sarvam supports `pa-IN` language code; documentation shows Hindi examples in Devanagari; `saarika:v2.5` transcribes "in the spoken language"; `saaras:v3` has an explicit `translit` mode for romanization
   - What's unclear: Whether `saarika:v2.5` returns Gurmukhi for Punjabi or falls back to Latin transliteration by default
   - Recommendation: EVAL-04 must verify this with a real API call before any batch evaluation is built. If non-Gurmukhi, switch to `saaras:v3` with `mode=transcribe` and re-verify.

3. **fsicoli/common_voice_17_0 long-term availability**
   - What we know: Community mirror exists as of Feb 2026; requires `trust_remote_code=True`
   - What's unclear: Mirror permanence; whether it will still be available during Phase 2 training
   - Recommendation: After successfully downloading, save to disk with `dataset.save_to_disk("data/cv_pa_prepared")` immediately. This creates a local copy that is independent of HF Hub availability.

4. **Whisper language string: "pa", "punjabi", or "Panjabi"**
   - What we know: faster-whisper `transcribe()` accepts `language="pa"` (ISO 639-1 code); HuggingFace Transformers tokenizer accepts `language="Panjabi"` (full name with capital P); the openai/whisper tokenizer uses "Panjabi" as the internal name for `<|pa|>` token
   - What's unclear: Whether faster-whisper also accepts "Panjabi" or "punjabi" as aliases, or only "pa"
   - Recommendation: Use `language="pa"` in faster-whisper. Use `language="Panjabi"` when calling `processor.tokenizer.get_decoder_prompt_ids()` in HuggingFace Transformers (Phase 2). These are different libraries with different string conventions.

---

## Sources

### Primary (HIGH confidence)
- SYSTRAN/faster-whisper GitHub README — `WhisperModel("small")` loading, `transcribe(language="pa")` API, segments generator behavior: https://github.com/SYSTRAN/faster-whisper
- jiwer official docs (usage + transforms) — `process_words`, `process_characters`, `Compose`, `SubstituteRegexes`, v4.0 empty-string behavior: https://jitsi.github.io/jiwer/usage/ and https://jitsi.github.io/jiwer/reference/transforms/
- Sarvam AI STT REST API docs — endpoint URL, `api-subscription-key` header, `pa-IN` language code, response JSON schema: https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe
- fsicoli/common_voice_17_0 HF Hub — Punjabi `"pa"` language config available, `trust_remote_code=True` required: https://huggingface.co/datasets/fsicoli/common_voice_17_0

### Secondary (MEDIUM confidence)
- EMNLP 2024: "What is Lost in Normalization? Pitfalls in Multilingual ASR Evaluation" (arXiv 2409.02449) — WhisperNormalizer strips Gurmukhi vowel marks; custom normalizer required
- HuggingFace mozilla-foundation/common_voice_17_0 — confirmed empty as of October 2025 with redirect to Mozilla Data Collective: https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0
- openai/whisper Discussion #2033 — Punjabi language detection failure (~99% misdetected as Urdu), forced decoder ID solution; "Panjabi" vs "pa" string conventions: https://github.com/openai/whisper/discussions/2033
- Kaldi issue #2141 — Common Voice train/test sentence overlap documented as > 99% in early versions; persists for low-resource languages with small sentence pools
- HuggingFace datasets Audio API — `cast_column("audio", Audio(sampling_rate=16000))` pattern for resampling

### Tertiary (LOW confidence)
- Common Voice Punjabi validated hours — references to "30 hours / 8,000 examples" from community fine-tuning experiments; not verified against current dataset version
- Sarvam output script for pa-IN — inferred from "transcribes in spoken language" documentation claim; not verified with actual API call; confirmed uncertain via docs review
- Mozilla Data Collective Python SDK ("datacollective-python") — mentioned in MDC community blog; not verified from official SDK docs

---

## Metadata

**Confidence breakdown:**
- Standard stack: HIGH — versions verified against PyPI (Feb 2026)
- Architecture patterns: HIGH — patterns derived from official faster-whisper README and jiwer docs
- Dataset access: MEDIUM — primary HF mirror gone; fsicoli fallback verified as existing but community-maintained; MDC official access requires account
- Sarvam script verification: MEDIUM — API endpoint and language code confirmed; output script for pa-IN not explicitly documented; must be empirically verified in task 01-03
- Pitfalls: HIGH for normalization and deduplication (verified via peer-reviewed sources); MEDIUM for Sarvam script output (inferred, not confirmed)

**Research date:** 2026-02-25
**Valid until:** 2026-03-25 (30 days — fsicoli HF mirror and Sarvam API docs are subject to change)
