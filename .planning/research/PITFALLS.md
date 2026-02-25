# Pitfalls Research

**Domain:** Punjabi ASR — Whisper fine-tuning + VAD streaming + WER evaluation + WebSocket server
**Researched:** 2026-02-25
**Confidence:** MEDIUM-HIGH (core fine-tuning and streaming pitfalls verified via official docs and peer-reviewed 2024/2025 papers; Sarvam-specific comparison pitfalls based on general ASR evaluation literature)

---

## Critical Pitfalls

### Pitfall 1: Whisper Normalization Strips Gurmukhi Vowel Marks — WER Looks Artificially Low

**What goes wrong:**
Whisper's built-in text normalization routine removes Unicode characters in the "mark" class — which includes Gurmukhi vowel signs (matras) and the virama. When you evaluate WER using `normalizer(reference)` vs `normalizer(hypothesis)`, both strings lose their diacritics, breaking words into bare consonants. The resulting WER is meaningless: it measures consonant-skeleton matching, not actual Punjabi accuracy. You can get deceptively low WER numbers while the model's actual output is unintelligible.

**Why it happens:**
Whisper's English-centric normalization was designed for Latin script. The "mark class removal" removes accents and combining characters that are noise in English, but in Indic scripts like Gurmukhi these marks are phonemically essential (not decorative). This was documented in a November 2024 EMNLP paper showing that Whisper's normalization caused some Indic language evaluations to have METEOR scores of 0, yet WER still looked acceptable.

**How to avoid:**
Do NOT use `WhisperNormalizer` for Punjabi WER calculation. Use one of:
- `jiwer` with a custom normalizer that preserves Gurmukhi Unicode ranges (U+0A00–U+0A7F).
- IndicNLP Library's `IndicNormalization` which retains matras and virama.
- Raw character comparison (CER) as a parallel metric, since CER is less sensitive to normalization pitfalls for Indic scripts.

Run both WER and CER during evaluation. If WER is suspiciously low and CER is high, normalization is stripping vowels.

**Warning signs:**
- WER on Punjabi looks surprisingly good (< 20%) before any fine-tuning on whisper-small.
- Reference and hypothesis strings look identical after normalization but differ visually.
- Transcriptions are missing vowel marks when rendered in Gurmukhi.

**Phase to address:**
Phase 1 (Baseline Evaluation) — establish correct evaluation harness BEFORE measuring any numbers. Every WER number in the project depends on this being right.

---

### Pitfall 2: Wrong Language Token Causes Transliteration or Hindi Output Instead of Gurmukhi

**What goes wrong:**
If `forced_decoder_ids` or `generation_config.language` is not set to `"punjabi"` explicitly, Whisper's language identification at the start of decoding may predict the wrong language. For Punjabi audio, Whisper-small frequently predicts Hindi (which shares many phonemes) and outputs Devanagari script instead of Gurmukhi. The model produces text that is "correct phonetically" but in the wrong script — a WER of 100% even though the audio was transcribed.

**Why it happens:**
Whisper is a multilingual model with language identification as the first decoder step. Punjabi and Hindi share phonemic inventory and Whisper-small saw far more Hindi training data than Punjabi (Punjabi is severely low-resource in Whisper's training set). Without explicit language forcing, the model defaults to the highest-probability language — often Hindi.

Additionally, the legacy `forced_decoder_ids` API was partially deprecated in HuggingFace Transformers and setting it incorrectly (e.g., leaving it at its default non-None value while also setting `generation_config.language`) causes the two settings to conflict during fine-tuning, producing training instability.

**How to avoid:**
Set exactly one of these patterns and use it consistently throughout training, evaluation, and inference:

```python
# Modern approach (HuggingFace Transformers >= 4.27)
model.generation_config.language = "punjabi"
model.generation_config.task = "transcribe"
model.config.forced_decoder_ids = None
model.config.suppress_tokens = []
```

Verify during data collation that `decoder_start_token_id` is the Punjabi language token, not `<|startoftranscript|>` alone. Confirm by decoding the first 4 decoder input IDs and checking they are `[startoftranscript, <|pa|>, <|transcribe|>, <|notimestamps|>]`.

**Warning signs:**
- Training loss converges but val WER stays near 100%.
- Model outputs appear phonetically similar to references but in Devanagari instead of Gurmukhi.
- `processor.tokenizer.decode([forced_decoder_ids])` returns Hindi language token.

**Phase to address:**
Phase 1 (Baseline Evaluation) to catch the issue immediately, and Phase 2 (Fine-tuning Pipeline Setup) to lock in the correct configuration before any training runs.

---

### Pitfall 3: Common Voice Punjabi Test Set Has Sentence Overlap With Train Split — Reported WER Is Inflated (Too Optimistic)

**What goes wrong:**
Early versions of Mozilla Common Voice (up to at least v5) had >99% sentence text overlap between the train, dev, and test splits for many languages including low-resource ones. If you use the HuggingFace Common Voice split directly without checking for sentence leakage, a model that has memorized training sentences will score falsely low WER on "test" data that contains identical sentences. Your fine-tuned model will appear to dramatically beat Sarvam when it has actually just memorized training sentences.

**Why it happens:**
Common Voice builds splits by speaker, not by sentence. Multiple speakers recording the same prompted sentence means the sentence text appears in both train and test. The Kaldi community documented this as "pretty much meaningless" WER numbers for v1, and the problem persisted in later versions for low-resource languages with small sentence pools like Punjabi.

**How to avoid:**
Before any fine-tuning, run a deduplication check:
```python
train_sentences = set(dataset["train"]["sentence"])
test_sentences = set(dataset["test"]["sentence"])
overlap = train_sentences & test_sentences
print(f"Overlap: {len(overlap)} sentences ({len(overlap)/len(test_sentences)*100:.1f}% of test)")
```

If overlap > 5%, construct a held-out evaluation set by:
1. Using a later Common Voice version (v13+ improved splitting), OR
2. Manually partitioning by sentence text to ensure zero sentence overlap in eval, OR
3. Using a completely separate Punjabi evaluation set (OpenSLR Punjabi if available).

Use the custom non-overlapping split as the primary quality gate for the Sarvam comparison.

**Warning signs:**
- After fine-tuning for just 1 epoch, WER drops by 40%+ — too fast for genuine generalization.
- Fine-tuned model WER on the "test" set is suspiciously lower than on new audio you record yourself.
- Sentence overlap check shows > 10% of test sentences appear in train.

**Phase to address:**
Phase 1 (Dataset Assembly and Baseline). Fix the split before any fine-tuning begins. Do not let a leaky test set be the quality gate for "beating Sarvam."

---

### Pitfall 4: Overfitting on Small Punjabi Dataset — Model Memorizes, Doesn't Generalize

**What goes wrong:**
Common Voice Punjabi is small (a few hundred hours at most, and validated subsets are much smaller — often < 50 hours). Fine-tuning whisper-small (244M parameters) with full gradient updates on < 10 hours of data without regularization causes rapid overfitting. Training loss continues to drop, eval loss starts rising after 1-2 epochs, but the standard HuggingFace training loop doesn't stop automatically unless `load_best_model_at_end=True` and early stopping is configured. The result is a model that performs worse than the baseline on out-of-domain Punjabi audio.

**Why it happens:**
Researchers follow the official HuggingFace Whisper fine-tuning blog post literally, which is written for Hindi (much larger dataset). The blog sets `num_train_epochs=1` but this is dataset-size-specific. With a smaller Punjabi dataset, 1 epoch = fewer steps total, but if `max_steps` is set high, training continues past the optimal point. Overfitting on Common Voice specifically also causes the model to learn Common Voice-specific speaking style (prompted, careful reading) and fail on conversational Punjabi.

**How to avoid:**
- Always use `EarlyStoppingCallback` with `patience=3` and `load_best_model_at_end=True`.
- Set evaluation frequency high enough to catch overfitting: `eval_steps=100` or `evaluation_strategy="steps"` with a small step count for small datasets.
- Freeze the encoder (`model.freeze_encoder()`) for the first 50% of training when dataset < 10 hours — this reduces overfitting risk by reducing trainable parameter count from 244M to ~100M.
- If dataset is < 5 hours, use LoRA/PEFT rather than full fine-tuning.
- Monitor the gap between train WER and eval WER on a held-out set (not Common Voice test).

**Warning signs:**
- Train loss < 0.1 while eval loss > 0.5 and diverging.
- Model WER on Common Voice test set is very low but WER on self-recorded audio is high.
- Model outputs repeat training phrases for novel input.

**Phase to address:**
Phase 2 (Fine-tuning Pipeline). The training loop configuration must include early stopping and encoder freezing from the start — retrofitting this after discovering overfitting wastes GPU compute.

---

### Pitfall 5: VAD Chunk Boundaries Cut Mid-Word — Streaming Transcription Produces Garbled Output

**What goes wrong:**
Naive fixed-size chunking (e.g., every 2 seconds) splits audio at arbitrary points, often mid-phoneme or mid-word. When faster-whisper receives a chunk that starts or ends mid-word, the encoder has insufficient context to identify the word, producing substitution errors or dropped words at every boundary. With a 2-second chunk size and 4 words/second speech rate, roughly 1 word per chunk is at risk at each boundary — causing WER 20-40% higher than batch inference on the same audio.

**Why it happens:**
Whisper was trained as a batch model on up to 30-second segments with natural speech boundaries. Streaming requires chunking, but the VAD step (silero-vad or webrtcvad) is easy to skip or misconfigure. Silero-vad requires careful tuning of `threshold` (default 0.5) and `min_silence_duration_ms` (default 100ms). Too aggressive VAD splits short Punjabi syllables; too lenient VAD creates overly large chunks that defeat latency targets.

**How to avoid:**
- Use `whisper_streaming`'s LocalAgreement-2 policy: only commit a transcript segment after it has appeared in 2 consecutive inference passes. This prevents boundary artifacts from being emitted.
- Pad every VAD chunk with 200ms of audio on each side (overlap) so the encoder has context at both boundaries.
- Use silero-vad (built into faster-whisper) with `vad_filter=True` and configure `vad_parameters={"min_silence_duration_ms": 300, "threshold": 0.4}` — tuned for conversational Punjabi, which has shorter inter-word pauses than English.
- Set `min_chunk_size` to at least 1.0 second — chunks shorter than 1 second produce unreliable Whisper output regardless of VAD alignment.

**Warning signs:**
- Streaming WER is > 15% higher than batch WER on the same audio.
- Transcription outputs frequently drop the first or last word of a phrase.
- Boundary words appear twice (in end of one chunk and start of next).

**Phase to address:**
Phase 3 (Streaming Server Implementation). The LocalAgreement policy and VAD parameters must be built into the initial streaming server design — adding them afterward requires refactoring the entire transcript emission logic.

---

### Pitfall 6: Silence Hallucinations — Whisper Generates Repetitive Text on Non-Speech Audio

**What goes wrong:**
When a VAD-chunked audio segment contains silence, low-energy noise, or audio below the speech threshold, Whisper hallucinates text rather than returning an empty transcript. This manifests as repeated phrases ("Thank you", "you", "...") being emitted continuously during pauses. In a streaming context where the audio buffer always contains the last N seconds, silence periods cause Whisper to run on essentially silent audio repeatedly, generating increasing hallucination loops that corrupt the transcript state.

**Why it happens:**
Whisper was trained to always produce text — it was never trained to output "no speech" (it has a `<|nospeech|>` token but it's not reliably predicted on marginal audio). For streaming, if the VAD layer fails to gate out a silence chunk, faster-whisper runs inference and hallucinates. The whisper_streaming project issue tracker documents this as one of its most common production failure modes (GitHub issue #102).

**How to avoid:**
- Enable faster-whisper's built-in VAD filter: `vad_filter=True` with `vad_parameters={"threshold": 0.5}`. This gates inference — if no speech energy is detected, transcription is skipped entirely.
- Add a secondary `no_speech_prob` gate: after transcription, if `segment.no_speech_prob > 0.6`, discard the segment before emitting to the WebSocket client.
- Set `hallucination_silence_threshold=2.0` in faster-whisper (available in newer versions) to skip silence chunks > 2 seconds.
- Set `beam_size=1` during streaming — lower beam size reduces (but does not eliminate) hallucination probability, and improves latency.

**Warning signs:**
- WebSocket client receives identical repeated words during pauses in speech.
- Server logs show inference running every chunk interval even when user is not speaking.
- `no_speech_prob` values are low (< 0.3) but segment text is clearly wrong or repetitive.

**Phase to address:**
Phase 3 (Streaming Server Implementation). Must be implemented at initial build — hallucinations corrupt the running transcript buffer state and are hard to clean up retroactively.

---

### Pitfall 7: WebSocket Back-Pressure — Slow Inference Blocks Audio Reception, Client Disconnects

**What goes wrong:**
If Whisper inference runs synchronously in the WebSocket message handler, the server cannot receive new audio chunks while inference is running. Audio frames pile up in the OS TCP buffer. When the buffer overflows, frames are silently dropped. The client side experiences this as the server becoming unresponsive — websocket timeouts fire, the client disconnects, and the session is lost. On slower hardware (no GPU, or CPU-only faster-whisper), a 2-second audio chunk can take 3-5 seconds to transcribe, making the synchronous pattern completely unviable.

**Why it happens:**
The natural `async def on_message(websocket, data)` handler pattern in Python websockets library runs in the asyncio event loop. Calling `model.transcribe()` inside this handler blocks the entire event loop — no other messages, pings, or connections are processed until inference completes. This is a subtle asyncio error that appears to work at low load but fails under real usage.

**How to avoid:**
Run inference in a thread pool, not the event loop:
```python
import asyncio
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor(max_workers=1)

async def on_message(websocket, data):
    audio_buffer.extend(data)
    if len(audio_buffer) >= chunk_threshold:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, transcribe, audio_buffer.copy())
        await websocket.send(result)
```

Use a bounded `asyncio.Queue` between the audio receiver coroutine and the inference worker thread, with `maxsize=3`. If the queue is full, drop the oldest chunk (not the newest) to maintain latency.

**Warning signs:**
- WebSocket client disconnects after 10-30 seconds with a timeout error.
- Server logs show inference running but no new audio frames being received during that time.
- Latency measurements show first-partial latency growing proportionally with audio length rather than staying constant.

**Phase to address:**
Phase 3 (Streaming Server Implementation). The async/thread architecture must be decided at design time — retrofitting a synchronous handler into async threading requires rewriting the entire message loop.

---

### Pitfall 8: Comparing WER Against Sarvam on Different Audio — Test Set Must Be Identical

**What goes wrong:**
The project goal is to beat Sarvam's WER on Punjabi. If the fine-tuned model is evaluated on Common Voice Punjabi test set (clean, prompted speech, microphone recordings) and Sarvam is evaluated on different or uncaptured audio (or vice versa), the comparison is meaningless. Sarvam's API may have been trained on conversational Punjabi, making it perform better on natural speech while the fine-tuned model wins on Common Voice read speech. Or Sarvam may have been trained on Common Voice itself, making it unfair in the other direction.

**Why it happens:**
The default approach is to evaluate your own model on whatever data you have (Common Voice), call Sarvam's REST API on the same audio, and compare. This sounds correct but misses: (1) Sarvam may apply its own normalization before returning transcripts, (2) Sarvam's transcripts may use different Unicode normalization or punctuation conventions than the reference transcripts, and (3) REST API latency means Sarvam's evaluation loop is slow and tempting to run on a small subset only.

**How to avoid:**
- Use the EXACT same audio files (as bytes) for both fine-tuned model and Sarvam API calls. Use the same audio stored to disk, not live microphone captures.
- Strip punctuation from BOTH Sarvam output and reference before WER calculation (Sarvam may add commas/periods that the Common Voice reference lacks).
- Apply the same Punjabi-safe normalization to BOTH outputs (see Pitfall 1).
- Evaluate on at least 100 utterances — the Sarvam REST API comparison should not be sampled down because "API calls are slow." Use async batch calling to Sarvam's REST API.
- Record whether Sarvam's API returns Gurmukhi or Latin transliteration — if it returns transliteration, you cannot compare WER against Gurmukhi references directly.

**Warning signs:**
- Sarvam evaluation runs on a subset of 20-30 utterances while fine-tuned model evaluates on 500.
- Fine-tuned model appears to win by > 30% WER — check normalization and script consistency first.
- Reference transcripts contain trailing punctuation that neither model produces.

**Phase to address:**
Phase 2 (Quality Evaluation / Sarvam Comparison). The evaluation harness must be designed to handle both models identically before any comparison numbers are reported.

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Use `WhisperNormalizer` for Punjabi WER | Quick to implement | Strips Gurmukhi vowels, makes all WER numbers invalid | Never — Indic script requires custom normalizer |
| Evaluate on Common Voice test set without checking sentence overlap | Simple HuggingFace dataset download | Inflated WER improvement claims, can't trust quality gate | Never for "beat Sarvam" claim — always check overlap |
| Synchronous Whisper inference in WebSocket handler | 10 lines of code | Client disconnects under any load, can't serve streaming | Only for local single-session testing, not prototype demo |
| Fixed-size chunking without VAD | Simplest chunking implementation | 20-40% WER degradation vs batch, boundary artifacts | Never — VAD chunking is not significantly harder |
| Skip early stopping, train for fixed epochs | Simpler training loop | Likely overfitting on small Punjabi dataset, wasted GPU time | Never — always monitor eval loss |
| Evaluate fine-tuned model on training data split to check "it works" | Fast sanity check | Learns nothing about generalization | Only as a sanity check (train loss not NaN), not as a quality metric |

---

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| Sarvam REST API | Send raw bytes without verifying audio format accepted | Sarvam requires 16kHz mono WAV or specific format — check API docs and verify with a known-good test file before batch evaluation |
| Sarvam REST API | Compare Sarvam output directly against Common Voice reference without normalization | Strip punctuation and normalize Unicode on Sarvam output before WER comparison |
| HuggingFace `datasets` Common Voice | Use default splits without overlap check | Run sentence deduplication before accepting train/test split as valid |
| `faster-whisper` + fine-tuned model | Load fine-tuned HuggingFace `.bin` weights directly in faster-whisper | faster-whisper requires CTranslate2 format — must convert with `ct2-transformers-converter --model [path] --output_dir [ct2_path] --quantization float16` |
| `silero-vad` in faster-whisper | Use default threshold (0.5) without tuning | Punjabi conversational speech has short pauses — tune `min_silence_duration_ms` to 300-500ms, else VAD splits phrases mid-sentence |
| WebSocket client latency measurement | Measure time from connection open to first message | Measure from first audio byte sent to first partial transcript received — connection setup time is not part of STT latency |

---

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Synchronous inference in event loop | Latency grows with audio length, clients timeout | Run inference in `ThreadPoolExecutor`, use `asyncio.Queue` to decouple audio reception from inference | Immediately under any load > 1 concurrent session |
| Unbounded audio buffer — never flushed | Memory grows proportionally with session length | Ring buffer with max 30 seconds, flush on sentence boundary | After > 5 minutes of continuous speech |
| VAD chunk sizes < 1 second | WER spikes, model produces single-word fragments | Set `min_chunk_size=1.0` in whisper_streaming | Every chunk with short utterances (Punjabi IME has short commands) |
| Evaluating Sarvam API serially | Sarvam comparison takes hours for 500 utterances | Use `asyncio.gather` with rate limiting for concurrent API calls | Immediately on any dataset > 50 utterances |
| beam_size=5 (default) in streaming | High latency per chunk, > 2s time-to-first-partial | Use `beam_size=1` for streaming (latency), `beam_size=5` for batch evaluation (accuracy) | On any hardware slower than A100 for streaming |

---

## "Looks Done But Isn't" Checklist

- [ ] **WER Evaluation:** Uses Gurmukhi-safe normalization (not WhisperNormalizer) — verify by printing raw reference and hypothesis strings after normalization and confirming vowel marks are present.
- [ ] **Language Token:** `model.generation_config.language == "punjabi"` and `model.config.forced_decoder_ids is None` — check both, they can conflict.
- [ ] **Dataset Split:** Sentence overlap between train and test is < 5% — run the set intersection check and log the result.
- [ ] **Fine-tuned Model Conversion:** CTranslate2 conversion completed and model loads in faster-whisper without errors before streaming server is built.
- [ ] **VAD Gate Active:** Server logs show "skipping silence chunk" events during pauses — if inference runs every interval regardless of speech, VAD is not gating.
- [ ] **Streaming Decoupled:** Inference runs in a thread pool — verify by sending a 10-second audio chunk and confirming the WebSocket connection stays alive and responsive during inference.
- [ ] **Sarvam Comparison Fair:** Same audio files, same normalization, same script (Gurmukhi), same evaluation set used for both models.
- [ ] **Latency Measurement Correct:** Time-to-first-partial measured from first audio byte sent, not from connection open. Measured on-device (not over internet).

---

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| Wrong normalization used for WER | LOW | Re-run evaluation script with corrected normalizer — no retraining needed |
| Wrong language token in fine-tuned model | HIGH | Retrain from checkpoint — cannot fix inference-time without retraining; start from pre-fine-tuning checkpoint |
| Test set contaminated with train sentences | MEDIUM | Rebuild evaluation set from scratch using sentence deduplication; existing WER numbers are invalid and must be recalculated |
| Overfit model (train WER low, real audio WER high) | HIGH | Retrain with encoder frozen + early stopping from pre-fine-tuning checkpoint; may need 1-2 full GPU training runs |
| Synchronous inference blocking WebSocket | LOW | Refactor handler to use `run_in_executor` — no model changes needed, 1-2 hours of server code refactoring |
| Hallucination loops corrupting transcript buffer | MEDIUM | Add `no_speech_prob` gate + VAD filter; requires testing streaming behavior to confirm fix works under load |
| Sarvam comparison invalid (different audio or normalization) | LOW | Re-run Sarvam API calls on correct audio subset with matching normalization; ~1 day of work |

---

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| Gurmukhi normalization strips vowels | Phase 1: Baseline Evaluation | Print raw normalized reference strings and visually confirm vowel marks present |
| Wrong language token | Phase 1: Baseline + Phase 2: Fine-tuning Setup | Decode `forced_decoder_ids` tokens and confirm `<\|pa\|>` is present |
| Common Voice train/test sentence overlap | Phase 1: Dataset Assembly | Run and log sentence set intersection, must be < 5% |
| Overfitting on small dataset | Phase 2: Fine-tuning Pipeline | Monitor train vs eval loss gap; eval loss must not rise while train loss falls |
| VAD chunk boundary artifacts | Phase 3: Streaming Server | Compare streaming WER vs batch WER on same audio; gap must be < 15% |
| Silence hallucinations | Phase 3: Streaming Server | Send 10 seconds of silence over WebSocket, confirm zero transcript output |
| WebSocket back-pressure / client timeout | Phase 3: Streaming Server | Send 30-second audio chunk, confirm connection stays alive throughout |
| Sarvam comparison on mismatched audio/normalization | Phase 2: Quality Evaluation | Audit evaluation script to confirm identical audio bytes and identical normalization applied to both outputs |

---

## Sources

- [Fine-tuning Whisper on Low-Resource Languages for Real-World Applications (arXiv 2412.15726)](https://arxiv.org/html/2412.15726v1) — Documented failure modes: segmentation loss, OOD degradation, language forgetting
- [What is Lost in Normalization? Pitfalls in Multilingual ASR Evaluation (EMNLP 2024)](https://arxiv.org/html/2409.02449v3) — Whisper normalization strips Indic vowel marks; WER artificially deflated
- [Fine-Tune Whisper for Multilingual ASR — HuggingFace Official Blog](https://huggingface.co/blog/fine-tune-whisper) — forced_decoder_ids deprecation, sampling rate mismatch, padding token handling
- [whisper_streaming GitHub (ufal)](https://github.com/ufal/whisper_streaming) — LocalAgreement policy, chunk size recommendations, VAC vs VAD
- [whisper_streaming Issue #102: Hallucination During Long Pauses](https://github.com/ufal/whisper_streaming/issues/102) — Production hallucination behavior documented
- [Common Voice train/test sentence overlap (Kaldi issue #2141)](https://github.com/kaldi-asr/kaldi/issues/2141) — >99% sentence overlap in early Common Voice versions
- [Benchmarking Whisper on Pashto, Punjabi, Urdu (ACL 2025 CHIPSAL)](https://aclanthology.org/2025.chipsal-1.20/) — Whisper-small WER >90% on Punjabi without fine-tuning
- [Advancing Multilingual Speech Recognition: Fine-Tuning Whisper (Medium)](https://medium.com/@ccibeekeoc42/advancing-multilingual-speech-recognition-fine-tuning-whisper-for-enhanced-low-resource-34529b525f90) — Catastrophic forgetting when fine-tuning on single language
- [VoiceStreamAI — WebSocket + Faster Whisper Reference Implementation](https://github.com/alesaccoia/VoiceStreamAI) — Practical buffer management patterns
- [Whisper Hallucination Discussion (openai/whisper #679)](https://github.com/openai/whisper/discussions/679) — no_speech_prob threshold recommendations
- [Real and Synthetic Punjabi Speech Datasets (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10749247/) — Punjabi dataset quality and sourcing context
- [Data Quality Issues in Multilingual Speech Datasets (arXiv 2506.17525)](https://arxiv.org/html/2506.17525) — Common Voice quality control limitations for low-resource languages
- [WebSocket Back-Pressure (websockets library docs)](https://websockets.readthedocs.io/en/stable/topics/memory.html) — Queue overflow and bounded buffer configuration

---
*Pitfalls research for: Punjabi Whisper fine-tuning + VAD streaming + WER evaluation + WebSocket server (BolKey v1.0)*
*Researched: 2026-02-25*
