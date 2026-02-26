#!/usr/bin/env python3
"""Download Punjabi speech data, verify deduplication, save to disk.

Dataset load order:
  1. mozilla-foundation/common_voice_* on HF Hub (Parquet, tries 17.0 → 16.1 → 11.0)
  2. Mozilla Data Collective API  (set MDC_API_KEY env var)
  3. data/cv_pa_raw/ local archive already extracted
"""
import csv
import io
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx
from datasets import load_dataset, Dataset, DatasetDict, Audio

MOZILLA_LANG = "pa"
MDC_DATASET_ID = "cmj8u3pm100ktnxxb7yoj6rzu"   # Common Voice Scripted Speech 24.0 - Punjabi
MDC_API_URL = f"https://datacollective.mozillafoundation.org/api/datasets/{MDC_DATASET_ID}/download"
LOCAL_CV_DIR = "data/cv_pa_raw"
OUTPUT_DIR = "data/cv_pa_prepared"
OVERLAP_THRESHOLD_PCT = 5.0

MOZILLA_HF_CANDIDATES = [
    "mozilla-foundation/common_voice_17_0",
    "mozilla-foundation/common_voice_16_1",
    "mozilla-foundation/common_voice_11_0",
]


def load_mozilla_hf(hf_token):
    """Try each Common Voice version on HF until one works."""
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


def download_mdc(mdc_api_key, extract_dir=LOCAL_CV_DIR):
    """Download Common Voice Punjabi from Mozilla Data Collective API and extract."""
    print("  Requesting signed download URL from MDC...")
    resp = httpx.post(
        MDC_API_URL,
        headers={"Authorization": f"Bearer {mdc_api_key}", "Content-Type": "application/json"},
        timeout=30.0,
    )
    resp.raise_for_status()
    download_url = resp.json()["downloadUrl"]

    print("  Downloading archive (this may take a few minutes)...")
    Path(extract_dir).mkdir(parents=True, exist_ok=True)

    with httpx.stream("GET", download_url, timeout=600.0, follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        chunks = []
        for chunk in r.iter_bytes(chunk_size=1024 * 1024):
            chunks.append(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\r  {downloaded // 1_000_000}MB / {total // 1_000_000}MB ({pct:.0f}%)", end="", flush=True)
        print()

    print("  Extracting archive...")
    data = b"".join(chunks)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        members = tf.getmembers()
        # Strip leading path components to land files directly in extract_dir
        strip = min(m.name.count("/") for m in members if m.isfile()) if members else 0
        for m in members:
            parts = Path(m.name).parts
            if len(parts) > strip:
                m.name = str(Path(*parts[strip:]))
                tf.extract(m, path=extract_dir)
    print(f"  Extracted to {extract_dir}/")


def load_local_mozilla(local_dir=LOCAL_CV_DIR):
    """Load Common Voice from extracted Mozilla Data Collective archive (TSV + MP3 clips).

    Requires ffmpeg on PATH to decode MP3 files:
      brew install ffmpeg    # macOS
      sudo apt install ffmpeg  # Debian/Ubuntu
    """
    data_dir = Path(local_dir)
    clips_dir = data_dir / "clips"

    if not data_dir.exists():
        raise FileNotFoundError(f"{local_dir} not found")
    if not clips_dir.exists():
        raise FileNotFoundError(f"{local_dir}/clips/ not found")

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
        print(f"  {split_name}: {len(ds)} examples")

    if not split_datasets:
        raise ValueError(f"No valid TSV splits found in {local_dir}")
    if "test" not in split_datasets:
        raise ValueError(f"test.tsv required but not found in {local_dir}")

    return DatasetDict(split_datasets)


def main():
    hf_token = os.environ.get("HF_TOKEN")
    mdc_api_key = os.environ.get("MDC_API_KEY")
    dataset = None

    # 1. Try HuggingFace Hub
    print(f"Trying Common Voice on HF Hub [{MOZILLA_LANG}]...")
    try:
        dataset, version_used = load_mozilla_hf(hf_token)
        print(f"  Loaded from {version_used}")
    except Exception:
        print("  All HF versions unavailable.")

    # 2. Try Mozilla Data Collective API (downloads + extracts automatically)
    if dataset is None and mdc_api_key:
        print("Trying Mozilla Data Collective API...")
        try:
            download_mdc(mdc_api_key)
            dataset = load_local_mozilla(LOCAL_CV_DIR)
            print("  Loaded via MDC API.")
        except Exception as e:
            print(f"  MDC download failed: {e}")

    # 3. Try already-extracted local archive
    if dataset is None:
        print(f"Trying local archive at {LOCAL_CV_DIR}/...")
        try:
            dataset = load_local_mozilla(LOCAL_CV_DIR)
            print("  Loaded from local files.")
        except FileNotFoundError as e:
            print(f"  Not found: {e}")
        except Exception as e:
            print(f"  Failed: {e}")

    if dataset is None:
        print()
        print("No data source available. Options:")
        print()
        print("  A) Set MDC_API_KEY and re-run (automatic download):")
        print("     MDC_API_KEY=your_key python preprocess/download_cv.py")
        print()
        print("  B) Manual download from https://datacollective.mozillafoundation.org/datasets")
        print(f"     Extract so {LOCAL_CV_DIR}/clips/ and {LOCAL_CV_DIR}/train.tsv exist.")
        print("     Then: brew install ffmpeg && python preprocess/download_cv.py")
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

    # Visual confirmation of Gurmukhi script (access text column only — avoids audio decode)
    if len(dataset["test"]) > 0:
        sample = dataset["test"]["sentence"][0]
        print(f"Sample sentence from test: {sample}")

    # Save to disk — all downstream scripts use load_from_disk on this path
    dataset.save_to_disk(OUTPUT_DIR)
    print(f"Dataset saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
