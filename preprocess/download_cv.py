#!/usr/bin/env python3
"""Download Punjabi speech data, verify deduplication, save to disk.

Dataset load order:
  1. mozilla-foundation/common_voice_17_0 on HF Hub (Parquet, gated — HF_TOKEN + accepted terms)
  2. data/cv_pa_raw/ local Mozilla Data Collective download (TSV + MP3 clips)
"""
import csv
import os
import sys
from pathlib import Path
from datasets import load_dataset, Dataset, DatasetDict, Audio

MOZILLA_LANG = "pa"
LOCAL_CV_DIR = "data/cv_pa_raw"
OUTPUT_DIR = "data/cv_pa_prepared"
OVERLAP_THRESHOLD_PCT = 5.0

# Ordered list to try; 17.0 is empty on HF since Mozilla moved to MDC Oct 2025,
# but 16.1 and earlier may still have Parquet data served from HF.
MOZILLA_HF_CANDIDATES = [
    "mozilla-foundation/common_voice_17_0",
    "mozilla-foundation/common_voice_16_1",
    "mozilla-foundation/common_voice_11_0",
]


def load_mozilla_hf(hf_token):
    """Try each Common Voice version on HF until one works. Returns (dataset, version_used)."""
    last_error = None
    for repo in MOZILLA_HF_CANDIDATES:
        try:
            print(f"  Trying {repo}...")
            ds = load_dataset(repo, MOZILLA_LANG, token=hf_token)
            return ds, repo
        except Exception as e:
            print(f"    Unavailable: {e.__class__.__name__}: {str(e)[:80]}")
            last_error = e
    raise last_error


def load_local_mozilla(local_dir=LOCAL_CV_DIR):
    """Load Common Voice from a manually downloaded Mozilla Data Collective archive.

    Expected structure:
      {local_dir}/
        clips/        (MP3 audio files named as in the TSV 'path' column)
        train.tsv     (tab-separated: client_id, path, sentence, ...)
        test.tsv
        dev.tsv       (optional validation split)

    Requires ffmpeg on PATH to decode MP3 files.
    """
    data_dir = Path(local_dir)
    clips_dir = data_dir / "clips"

    if not data_dir.exists():
        raise FileNotFoundError(f"{local_dir} directory not found")
    if not clips_dir.exists():
        raise FileNotFoundError(f"{local_dir}/clips/ directory not found")

    split_files = [("train", "train.tsv"), ("test", "test.tsv"), ("validation", "dev.tsv")]
    split_datasets = {}

    for split_name, tsv_name in split_files:
        tsv_path = data_dir / tsv_name
        if not tsv_path.exists():
            continue
        audio_paths, sentences = [], []
        with open(tsv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                clip_path = clips_dir / row["path"]
                if clip_path.exists():
                    audio_paths.append(str(clip_path))
                    sentences.append(row["sentence"])
        if not audio_paths:
            continue
        ds = Dataset.from_dict({"audio": audio_paths, "sentence": sentences})
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        split_datasets[split_name] = ds
        print(f"  {split_name}: {len(ds)} examples loaded")

    if not split_datasets:
        raise ValueError(f"No valid TSV splits found in {local_dir}")
    if "test" not in split_datasets:
        raise ValueError(f"test.tsv is required but not found in {local_dir}")

    return DatasetDict(split_datasets)


def main():
    hf_token = os.environ.get("HF_TOKEN")
    dataset = None

    # 1. Try HuggingFace Hub — multiple CV versions in order
    print(f"Trying Common Voice on HF Hub [{MOZILLA_LANG}]...")
    try:
        dataset, version_used = load_mozilla_hf(hf_token)
        print(f"  Loaded from {version_used}")
    except Exception as e:
        print(f"  All HF versions failed.")

    # 2. Try local Mozilla Data Collective download
    if dataset is None:
        print(f"Trying local archive at {LOCAL_CV_DIR}/...")
        try:
            dataset = load_local_mozilla(LOCAL_CV_DIR)
            print("  Loaded from local files.")
        except FileNotFoundError as e:
            print(f"  Not found: {e}")
        except Exception as e:
            print(f"  Failed to load local files: {e}")

    if dataset is None:
        print()
        print("No data source available. Download the Punjabi corpus first:")
        print()
        print("  1. Go to https://datacollective.mozillafoundation.org/datasets")
        print("     (Mozilla moved all downloads here Oct 2025; commonvoice.mozilla.org/datasets is 404)")
        print("  2. Download: Common Voice 17.0 → Punjabi (pa) → Download")
        print("  3. Extract the archive so these paths exist:")
        print(f"       {LOCAL_CV_DIR}/clips/    ← MP3 audio files")
        print(f"       {LOCAL_CV_DIR}/train.tsv")
        print(f"       {LOCAL_CV_DIR}/test.tsv")
        print("  4. Install ffmpeg (needed to decode MP3):")
        print("       brew install ffmpeg        # macOS")
        print("       sudo apt install ffmpeg    # Ubuntu/Debian")
        print("  5. Re-run: python preprocess/download_cv.py")
        sys.exit(1)

    # Cast audio to 16kHz for Whisper compatibility
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    print(f"Splits: {list(dataset.keys())}")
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
        overlap_after = set(dataset["test"]["sentence"]) & train_sentences
        print(f"Post-dedup overlap: {len(overlap_after)} (must be 0 or < 5%)")
    else:
        print("Overlap within threshold — no filtering needed.")
        print(f"Post-dedup test size: {len(dataset['test'])} examples")

    # Visual confirmation of Gurmukhi script
    if len(dataset["test"]) > 0:
        sample = dataset["test"][0]["sentence"]
        print(f"Sample sentence from test: {sample}")

    # Save to disk — all downstream scripts use load_from_disk on this path
    dataset.save_to_disk(OUTPUT_DIR)
    print(f"Dataset saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
