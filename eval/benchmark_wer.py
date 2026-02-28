#!/usr/bin/env python3
"""Three-way WER/CER benchmark: stock whisper-small vs fine-tuned CT2 vs Sarvam STT.

Evaluates all three models on identical audio samples with identical Gurmukhi-safe
normalization (via eval/harness.py). Produces an explicit QUALITY GATE: PASS/FAIL
verdict that gates Phase 4 streaming integration.

Prerequisites:
    - data/cv_pa_prepared/       — Common Voice Punjabi test set (run preprocess/download_cv.py)
    - whisper-small-pa-ct2/      — CT2 fine-tuned model (run python -m scripts.merge_and_export)
    - SARVAM_API_KEY env var set

Usage:
    python -m eval.benchmark_wer --limit 20   # quick smoke test (~22s for Sarvam calls)
    python -m eval.benchmark_wer              # full 524-example run (~9.6 min for Sarvam)
    python -m eval.benchmark_wer --sarvam-model saaras:v3
"""
import io
import os
import sys
import time
import tempfile
import argparse

import httpx
import numpy as np
import soundfile as sf
from datasets import load_from_disk, Audio
from faster_whisper import WhisperModel

from eval.harness import compute_wer_cer

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
DATASET_PATH   = "data/cv_pa_prepared"
BASELINE_MODEL = "small"                   # faster-whisper named model (downloads/caches)
FINETUNED_CT2  = "./whisper-small-pa-ct2"  # local CT2 directory from 03-01
LANGUAGE       = "pa"
BEAM_SIZE      = 5
GURMUKHI_START = "\u0A00"
GURMUKHI_END   = "\u0A7F"
SARVAM_SLEEP_SEC = 1.1                     # rate-limit guard between Sarvam calls


# ---------------------------------------------------------------------------
# Transcription helpers
# ---------------------------------------------------------------------------

def transcribe_with_faster_whisper(model: WhisperModel, audio_array: np.ndarray, sample_rate: int) -> str:
    """Transcribe a numpy audio array with a faster-whisper model, language=pa.

    Writes audio to a temporary WAV file (faster-whisper accepts file paths,
    not raw numpy arrays in all versions).
    Iterates segments exactly once to avoid generator exhaustion.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, audio_array, sample_rate, subtype="PCM_16")
        segments, _info = model.transcribe(
            tmp_path,
            language=LANGUAGE,
            task="transcribe",
            beam_size=BEAM_SIZE,
            vad_filter=False,  # Full audio file — no VAD needed for batch eval
        )
        # Iterate generator exactly once
        transcript = " ".join(seg.text.strip() for seg in segments)
        return transcript
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def call_sarvam(wav_path: str, api_key: str, sarvam_model: str = "saarika:v2.5") -> str:
    """Send a WAV file to Sarvam STT and return the transcript.

    Args:
        wav_path:     Path to a 16kHz mono WAV file.
        api_key:      Sarvam API subscription key.
        sarvam_model: Sarvam model name — "saarika:v2.5" or "saaras:v3".

    Returns:
        Raw transcript string from Sarvam JSON response.

    Raises:
        RuntimeError: If Sarvam returns HTTP 429 (rate limit).
        httpx.HTTPStatusError: For all other non-200 responses.
    """
    data = {"language_code": "pa-IN", "model": sarvam_model}
    if sarvam_model == "saaras:v3":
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
        raise RuntimeError("Sarvam rate limit hit — increase SARVAM_SLEEP_SEC or reduce --limit")
    response.raise_for_status()
    return response.json().get("transcript", "")


def is_gurmukhi(text: str) -> bool:
    """Return True if text contains at least one Gurmukhi character (U+0A00–U+0A7F)."""
    return any(GURMUKHI_START <= ch <= GURMUKHI_END for ch in text)


# ---------------------------------------------------------------------------
# Main benchmark orchestrator
# ---------------------------------------------------------------------------

def run_benchmark(limit: int = None, sarvam_model: str = "saarika:v2.5") -> dict:
    """Run three-way WER/CER benchmark: stock baseline vs fine-tuned CT2 vs Sarvam.

    Args:
        limit:        Evaluate only the first N examples. None = full test set.
        sarvam_model: Sarvam model name ("saarika:v2.5" or "saaras:v3").

    Returns:
        dict with keys:
            "metrics_base"   — {"wer": float, "cer": float}
            "metrics_ft"     — {"wer": float, "cer": float}
            "metrics_sarvam" — {"wer": float, "cer": float}
            "gate_pass"      — bool (True if fine-tuned WER < Sarvam WER)
    """
    # ------------------------------------------------------------------
    # Pre-checks
    # ------------------------------------------------------------------
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        print("Run preprocess/download_cv.py first.")
        sys.exit(1)

    if not os.path.exists(FINETUNED_CT2):
        print(f"ERROR: Fine-tuned CT2 model not found at {FINETUNED_CT2}")
        print("Run python -m scripts.merge_and_export first")
        sys.exit(1)

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        print("ERROR: SARVAM_API_KEY environment variable not set.")
        print("Set it: export SARVAM_API_KEY=your_key_here")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------------------
    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_from_disk(DATASET_PATH)
    # decode=False avoids torchcodec — returns raw bytes/path dicts, loaded manually below
    test_set = dataset["test"].cast_column("audio", Audio(sampling_rate=16000, decode=False))

    if limit:
        test_set = test_set.select(range(min(limit, len(test_set))))

    total = len(test_set)
    print(f"Test set size: {total} examples")

    # ------------------------------------------------------------------
    # Load both faster-whisper models outside the loop
    # ------------------------------------------------------------------
    print(f"Loading baseline WhisperModel({BASELINE_MODEL!r}, device=cpu, compute_type=int8)...")
    model_base = WhisperModel(BASELINE_MODEL, device="cpu", compute_type="int8")

    print(f"Loading fine-tuned WhisperModel({FINETUNED_CT2!r}, device=cpu, compute_type=int8)...")
    model_ft = WhisperModel(FINETUNED_CT2, device="cpu", compute_type="int8")

    # ------------------------------------------------------------------
    # Sarvam pre-check: verify pa-IN returns Gurmukhi on first example
    # ------------------------------------------------------------------
    print("\nPre-check: verifying Sarvam returns Gurmukhi for pa-IN...")
    first_example = test_set[0]
    audio_info = first_example["audio"]
    if audio_info.get("bytes"):
        audio_array, sample_rate = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
    else:
        audio_array, sample_rate = sf.read(audio_info["path"], dtype="float32")

    # Write temp WAV for pre-check Sarvam call
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as precheck_tmp:
        precheck_path = precheck_tmp.name
    try:
        sf.write(precheck_path, audio_array, sample_rate, subtype="PCM_16")
        precheck_transcript = call_sarvam(precheck_path, api_key, sarvam_model)
    finally:
        if os.path.exists(precheck_path):
            os.unlink(precheck_path)

    if not is_gurmukhi(precheck_transcript):
        print(f"ERROR: Sarvam returned non-Gurmukhi output for pa-IN.")
        print(f"Transcript sample: {repr(precheck_transcript)}")
        print("ACTION REQUIRED: Run 'python -m eval.sarvam_verify --from-dataset' to diagnose.")
        print("Try '--sarvam-model saaras:v3' if saarika:v2.5 is returning Latin transliteration.")
        print("WER cannot be computed between Latin hypothesis and Gurmukhi references.")
        sys.exit(1)

    print("Pre-check passed: Sarvam returns Gurmukhi script.\n")

    # ------------------------------------------------------------------
    # Main evaluation loop
    # ------------------------------------------------------------------
    refs       = []
    hyps_base  = []
    hyps_ft    = []
    hyps_sarvam = []

    for i, example in enumerate(test_set):
        audio_info = example["audio"]
        if audio_info.get("bytes"):
            audio_array, sample_rate = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
        else:
            audio_array, sample_rate = sf.read(audio_info["path"], dtype="float32")

        reference = example["sentence"]

        # Write one temp WAV shared by all three models
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as shared_tmp:
            shared_path = shared_tmp.name
        try:
            sf.write(shared_path, audio_array, sample_rate, subtype="PCM_16")

            # 1. Baseline faster-whisper transcription
            hyp_base = transcribe_with_faster_whisper(model_base, audio_array, sample_rate)

            # 2. Fine-tuned CT2 faster-whisper transcription
            hyp_ft = transcribe_with_faster_whisper(model_ft, audio_array, sample_rate)

            # 3. Sarvam REST API — same WAV path, then rate-limit sleep
            hyp_sarvam = call_sarvam(shared_path, api_key, sarvam_model)
            time.sleep(SARVAM_SLEEP_SEC)

        finally:
            if os.path.exists(shared_path):
                os.unlink(shared_path)

        refs.append(reference)
        hyps_base.append(hyp_base)
        hyps_ft.append(hyp_ft)
        hyps_sarvam.append(hyp_sarvam)

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"[{i + 1}/{total}] Transcribed...")

    # ------------------------------------------------------------------
    # Scoring — all three via eval/harness.py (never jiwer.wer() directly)
    # ------------------------------------------------------------------
    print("\nComputing WER/CER with Gurmukhi-safe normalization...")
    metrics_base   = compute_wer_cer(refs, hyps_base)
    metrics_ft     = compute_wer_cer(refs, hyps_ft)
    metrics_sarvam = compute_wer_cer(refs, hyps_sarvam)

    # ------------------------------------------------------------------
    # Output table
    # ------------------------------------------------------------------
    n = len(refs)
    print()
    print(f"=== Three-Way WER/CER Comparison (n={n} examples) ===")
    print()
    print(f"{'Model':<30} {'WER':<8} {'CER'}")
    print(f"{'----':<30} {'---':<8} {'---'}")
    print(f"{'whisper-small (stock)':<30} {metrics_base['wer']:.3f}    {metrics_base['cer']:.3f}")
    print(f"{'whisper-small (fine-tuned)':<30} {metrics_ft['wer']:.3f}    {metrics_ft['cer']:.3f}")
    print(f"{'Sarvam ' + sarvam_model:<30} {metrics_sarvam['wer']:.3f}    {metrics_sarvam['cer']:.3f}")

    # ------------------------------------------------------------------
    # Quality gate decision
    # ------------------------------------------------------------------
    gate_pass = metrics_ft["wer"] < metrics_sarvam["wer"]
    if gate_pass:
        print(f"\nQUALITY GATE: PASS (fine-tuned WER {metrics_ft['wer']:.3f} < Sarvam WER {metrics_sarvam['wer']:.3f})")
        print("Phase 4 streaming integration is unblocked.")
    else:
        gap = metrics_ft["wer"] - metrics_sarvam["wer"]
        print(f"\nQUALITY GATE: FAIL (fine-tuned WER {metrics_ft['wer']:.3f} >= Sarvam WER {metrics_sarvam['wer']:.3f}, gap={gap:+.3f})")
        print("Phase 4 is BLOCKED until quality gate passes.")
        print()
        print("Recommendations:")
        if gap < 0.05:
            print("  - Narrow miss: Re-export with --quantization float32 to rule out int8 quantization error (~0.1 WER impact)")
        print("  - Try more training steps (increase max_steps in finetune_whisper.py, re-run Kaggle training)")
        print("  - Try --sarvam-model saaras:v3 (newer model may score higher, making the gate easier to pass)")
        print("  - Review Sarvam output for Gurmukhi correctness with: python -m eval.sarvam_verify --from-dataset")

    return {
        "metrics_base": metrics_base,
        "metrics_ft": metrics_ft,
        "metrics_sarvam": metrics_sarvam,
        "gate_pass": gate_pass,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Three-way WER/CER benchmark: stock whisper-small vs fine-tuned CT2 vs Sarvam"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Evaluate only first N examples (omit for full test set)"
    )
    parser.add_argument(
        "--sarvam-model", type=str, default="saarika:v2.5",
        choices=["saarika:v2.5", "saaras:v3"],
        help="Sarvam model name (default: saarika:v2.5)"
    )
    args = parser.parse_args()
    run_benchmark(limit=args.limit, sarvam_model=args.sarvam_model)


if __name__ == "__main__":
    main()
