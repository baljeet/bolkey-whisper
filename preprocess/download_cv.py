#!/usr/bin/env python3
"""Download Common Voice Punjabi, verify deduplication, save to disk."""
import sys
from datasets import load_dataset, Audio

PRIMARY_DATASET = "fsicoli/common_voice_17_0"
LANGUAGE_CODE = "pa"
OUTPUT_DIR = "data/cv_pa_prepared"
OVERLAP_THRESHOLD_PCT = 5.0


def main():
    print(f"Loading {PRIMARY_DATASET} [{LANGUAGE_CODE}]...")
    try:
        dataset = load_dataset(PRIMARY_DATASET, LANGUAGE_CODE, trust_remote_code=True)
    except Exception as e:
        print(f"ERROR: Failed to load from HF Hub: {e}")
        print("FALLBACK: Download from Mozilla Data Collective:")
        print("  1. Create account at https://commonvoice.mozilla.org/en/datasets")
        print("  2. Download Common Voice 17.0 Punjabi (pa) corpus")
        print("  3. Extract to data/cv_pa_raw/")
        print("  4. Run: from datasets import load_dataset")
        print("         dataset = load_dataset('audiofolder', data_dir='data/cv_pa_raw/')")
        sys.exit(1)

    # Cast audio to 16kHz for Whisper compatibility
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    print(f"Splits loaded: {list(dataset.keys())}")
    print(f"Train size: {len(dataset['train'])}, Test size: {len(dataset['test'])}")

    # Sentence deduplication check
    train_sentences = set(dataset["train"]["sentence"])
    test_sentences  = set(dataset["test"]["sentence"])
    overlap         = train_sentences & test_sentences
    overlap_pct     = len(overlap) / len(test_sentences) * 100 if test_sentences else 0.0

    print(f"Sentence overlap: {len(overlap)} / {len(test_sentences)} = {overlap_pct:.1f}%")

    if overlap_pct > OVERLAP_THRESHOLD_PCT:
        print(f"Overlap exceeds {OVERLAP_THRESHOLD_PCT}% — filtering test set...")
        dataset["test"] = dataset["test"].filter(
            lambda ex: ex["sentence"] not in train_sentences
        )
        print(f"Post-dedup test size: {len(dataset['test'])} examples")
        # Re-verify
        overlap_after = set(dataset["test"]["sentence"]) & train_sentences
        print(f"Post-dedup overlap: {len(overlap_after)} (must be 0 or < 5%)")
    else:
        print(f"Overlap within threshold — no filtering needed.")
        print(f"Post-dedup test size: {len(dataset['test'])} examples")

    # Visual confirmation of Gurmukhi script
    if len(dataset["test"]) > 0:
        sample = dataset["test"][0]["sentence"]
        print(f"Sample sentence from test: {sample}")

    # Save to disk
    dataset.save_to_disk(OUTPUT_DIR)
    print(f"Dataset saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
