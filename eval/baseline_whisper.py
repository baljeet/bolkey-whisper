#!/usr/bin/env python3
"""Stock whisper-small baseline evaluation on deduplicated Common Voice Punjabi test set.

Prerequisites:
    - Run preprocess/download_cv.py first to create data/cv_pa_prepared/
    - pip install -r requirements.txt

Usage:
    python eval/baseline_whisper.py

Output:
    WER and CER printed to stdout. Record these numbers as the Phase 1 baseline.
"""
import io
import os
import sys
import tempfile
import numpy as np
import soundfile as sf
from datasets import load_from_disk, Audio
from faster_whisper import WhisperModel
from eval.harness import compute_wer_cer

DATASET_PATH = "data/cv_pa_prepared"
WHISPER_MODEL = "small"
LANGUAGE = "pa"   # Must be "pa" — not "punjabi" or "Panjabi" for faster-whisper
BEAM_SIZE = 5


def transcribe_audio_array(model: WhisperModel, audio_array: np.ndarray, sample_rate: int) -> str:
    """Transcribe a numpy audio array with stock whisper-small, language=pa.

    Writes audio to a temporary WAV file (faster-whisper accepts file paths,
    not raw numpy arrays in all versions).
    Iterates segments exactly once to avoid generator exhaustion.
    """
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, audio_array, sample_rate, subtype="PCM_16")
        segments, info = model.transcribe(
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


def run_baseline(limit: int = None) -> dict:
    """Run stock whisper-small on the deduplicated Punjabi test set.

    Args:
        limit: If set, evaluate only the first N examples (useful for quick sanity checks).
               Pass None to evaluate the full test set.

    Returns:
        dict with "wer", "cer", "n_examples" keys.
    """
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at {DATASET_PATH}")
        print("Run preprocess/download_cv.py first.")
        sys.exit(1)

    print(f"Loading dataset from {DATASET_PATH}...")
    dataset = load_from_disk(DATASET_PATH)
    # decode=False avoids torchcodec — returns raw bytes/path dicts, loaded manually below
    test_set = dataset["test"].cast_column("audio", Audio(sampling_rate=16000, decode=False))

    if limit:
        test_set = test_set.select(range(min(limit, len(test_set))))

    total = len(test_set)
    print(f"Test set size: {total} examples")
    print(f"Loading WhisperModel({WHISPER_MODEL!r}, device=cpu, compute_type=int8)...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")

    references = []
    hypotheses = []

    for i, example in enumerate(test_set):
        # decode=False gives {"path": str|None, "bytes": bytes|None} — load manually
        audio_info = example["audio"]
        if audio_info.get("bytes"):
            audio_array, sample_rate = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
        else:
            audio_array, sample_rate = sf.read(audio_info["path"], dtype="float32")
        reference = example["sentence"]

        hypothesis = transcribe_audio_array(model, audio_array, sample_rate)

        references.append(reference)
        hypotheses.append(hypothesis)

        if (i + 1) % 50 == 0 or (i + 1) == total:
            print(f"[{i + 1}/{total}] Transcribed...")

    print("\nComputing WER/CER with Gurmukhi-safe normalization...")
    metrics = compute_wer_cer(references, hypotheses)

    print()
    print("=== Baseline Results (whisper-small) ===")
    print(f"WER: {metrics['wer']:.3f}")
    print(f"CER: {metrics['cer']:.3f}")
    print(f"Test examples: {total}")

    return {"wer": metrics["wer"], "cer": metrics["cer"], "n_examples": total}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Stock whisper-small baseline evaluation")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only first N examples (omit for full set)")
    args = parser.parse_args()
    run_baseline(limit=args.limit)
