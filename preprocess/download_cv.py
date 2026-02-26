#!/usr/bin/env python3
"""Download Punjabi speech data, verify deduplication, save to disk.

Dataset priority:
  1. mozilla-foundation/common_voice_17_0  (Parquet, gated — requires HF_TOKEN + accepted terms)
  2. google/fleurs pa_in                   (Parquet, open access, automatic fallback)
"""
import os
import sys
from datasets import load_dataset, Audio

MOZILLA_DATASET = "mozilla-foundation/common_voice_17_0"
MOZILLA_LANG = "pa"
FLEURS_DATASET = "google/fleurs"
FLEURS_LANG = "pa_in"
OUTPUT_DIR = "data/cv_pa_prepared"
OVERLAP_THRESHOLD_PCT = 5.0


def load_mozilla(hf_token):
    """Attempt to load Common Voice 17.0 Punjabi. Returns (dataset, sentence_col) or raises."""
    dataset = load_dataset(MOZILLA_DATASET, MOZILLA_LANG, token=hf_token)
    return dataset, "sentence"


def load_fleurs():
    """Load FLEURS Punjabi (open access, no token needed). Returns (dataset, sentence_col)."""
    print(f"Loading {FLEURS_DATASET} [{FLEURS_LANG}]...")
    dataset = load_dataset(FLEURS_DATASET, FLEURS_LANG)
    # FLEURS uses 'transcription' column; rename to 'sentence' for downstream consistency
    dataset = dataset.rename_column("transcription", "sentence")
    return dataset, "sentence"


def main():
    hf_token = os.environ.get("HF_TOKEN")

    # Primary: Common Voice 17.0 (requires HF account + accepted terms at huggingface.co)
    dataset = None
    print(f"Trying {MOZILLA_DATASET} [{MOZILLA_LANG}]...")
    try:
        dataset, sentence_col = load_mozilla(hf_token)
        print(f"  Loaded from Common Voice 17.0")
    except Exception as e:
        print(f"  Unavailable ({e.__class__.__name__}: {str(e)[:120]})")
        print(f"  Falling back to FLEURS ({FLEURS_DATASET} {FLEURS_LANG})...")
        try:
            dataset, sentence_col = load_fleurs()
            print(f"  Loaded from FLEURS")
        except Exception as e2:
            print(f"ERROR: Both dataset sources failed.")
            print(f"  FLEURS error: {e2}")
            print()
            print("Manual fallback — download from Mozilla Data Collective:")
            print("  1. https://commonvoice.mozilla.org/en/datasets → Common Voice 17.0 pa")
            print("  2. Extract to data/cv_pa_raw/")
            print("  3. Set HF_TOKEN and re-run, or contact maintainer.")
            sys.exit(1)

    # Cast audio to 16kHz for Whisper compatibility
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    print(f"Splits loaded: {list(dataset.keys())}")
    print(f"Train size: {len(dataset['train'])}, Test size: {len(dataset['test'])}")

    # Sentence deduplication check
    train_sentences = set(dataset["train"][sentence_col])
    test_sentences  = set(dataset["test"][sentence_col])
    overlap         = train_sentences & test_sentences
    overlap_pct     = len(overlap) / len(test_sentences) * 100 if test_sentences else 0.0

    print(f"Sentence overlap: {len(overlap)} / {len(test_sentences)} = {overlap_pct:.1f}%")

    if overlap_pct > OVERLAP_THRESHOLD_PCT:
        print(f"Overlap exceeds {OVERLAP_THRESHOLD_PCT}% — filtering test set...")
        dataset["test"] = dataset["test"].filter(
            lambda ex: ex[sentence_col] not in train_sentences
        )
        print(f"Post-dedup test size: {len(dataset['test'])} examples")
        overlap_after = set(dataset["test"][sentence_col]) & train_sentences
        print(f"Post-dedup overlap: {len(overlap_after)} (must be 0 or < 5%)")
    else:
        print(f"Overlap within threshold — no filtering needed.")
        print(f"Post-dedup test size: {len(dataset['test'])} examples")

    # Visual confirmation of Gurmukhi script
    if len(dataset["test"]) > 0:
        sample = dataset["test"][0][sentence_col]
        print(f"Sample sentence from test: {sample}")

    # Save to disk (all downstream scripts use load_from_disk on this path)
    dataset.save_to_disk(OUTPUT_DIR)
    print(f"Dataset saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
