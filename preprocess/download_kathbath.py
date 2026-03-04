"""
download_kathbath.py — Download AI4Bharat Kathbath Punjabi for Whisper fine-tuning.

Normalizes schema to match Common Voice format (audio_filepath→audio, text→sentence)
and saves as a HuggingFace Dataset to data/kathbath_pa_prepared/.

Usage:
  python -m preprocess.download_kathbath               # 5000 train examples (default)
  python -m preprocess.download_kathbath --limit 10000
  python -m preprocess.download_kathbath --limit 0     # all ~83k examples
  python -m preprocess.download_kathbath --force       # re-download if output exists
"""

import argparse
import sys
from pathlib import Path

OUTPUT_PATH = "data/kathbath_pa_prepared"
VALIDATION_LIMIT = 500       # cap validation — enough for eval signal
MAX_DURATION_SEC = 28.0      # slightly under Whisper's 30s limit


def parse_args():
    p = argparse.ArgumentParser(description="Download Kathbath Punjabi from HuggingFace.")
    p.add_argument("--limit", type=int, default=5000,
                   help="Train examples to keep (0 = all ~83k). Default: 5000")
    p.add_argument("--output", default=OUTPUT_PATH,
                   help=f"Output directory. Default: {OUTPUT_PATH}")
    p.add_argument("--force", action="store_true",
                   help="Re-download even if output already exists.")
    # parse_known_args ignores Jupyter/Colab kernel args injected into sys.argv
    return p.parse_known_args()[0]


def normalize_split(split):
    """Cast audio to 16 kHz, filter long clips, rename columns to match CV schema."""
    from datasets import Audio

    split = split.cast_column("audio_filepath", Audio(sampling_rate=16000))

    if "duration" in split.column_names:
        before = len(split)
        split = split.filter(
            lambda x: x["duration"] is not None and x["duration"] <= MAX_DURATION_SEC
        )
        dropped = before - len(split)
        if dropped:
            print(f"  Filtered {dropped} clips longer than {MAX_DURATION_SEC}s")

    split = split.rename_column("audio_filepath", "audio")
    split = split.rename_column("text", "sentence")

    keep = {"audio", "sentence"}
    drop = [c for c in split.column_names if c not in keep]
    if drop:
        split = split.remove_columns(drop)

    return split


def main():
    args = parse_args()

    if Path(args.output).exists() and not args.force:
        print(f"Already exists at {args.output} — skipping. Use --force to re-download.")
        sys.exit(0)

    from datasets import load_dataset, DatasetDict

    print("Loading ai4bharat/Kathbath (punjabi) from HuggingFace ...")
    ds = load_dataset("ai4bharat/Kathbath", "punjabi", trust_remote_code=True)
    print(f"Available splits: {list(ds.keys())}")

    train = ds["train"]
    valid_key = "valid" if "valid" in ds else "validation"
    validation = ds[valid_key]

    if args.limit > 0:
        n = min(args.limit, len(train))
        print(f"Selecting {n} of {len(train)} train examples ...")
        train = train.select(range(n))

    n_val = min(VALIDATION_LIMIT, len(validation))
    print(f"Selecting {n_val} of {len(validation)} validation examples ...")
    validation = validation.select(range(n_val))

    print("Normalizing schema ...")
    train = normalize_split(train)
    validation = normalize_split(validation)

    result = DatasetDict({"train": train, "validation": validation})

    print(f"Saving to {args.output} ...")
    result.save_to_disk(args.output)

    print(f"\nDone.")
    print(f"  Train:      {len(train)} examples")
    print(f"  Validation: {len(validation)} examples")


if __name__ == "__main__":
    main()
