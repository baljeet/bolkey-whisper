"""
preprocess_features.py — One-shot log-mel feature cache for Whisper fine-tuning.

Loads Common Voice Punjabi (data/cv_pa_prepared/) and optionally Kathbath Punjabi,
extracts log-mel spectrograms and tokenizes Gurmukhi labels, then saves to disk.

Usage (CV only — same as before):
  python -m train.preprocess_features

Usage (CV + Kathbath from local disk):
  python -m train.preprocess_features --kathbath-path data/kathbath_pa_prepared

Usage (CV + Kathbath loaded directly from HuggingFace — for Kaggle):
  python -m train.preprocess_features --kathbath-hf-limit 5000

Output path:
  data/cv_pa_features_cached/         (CV only)
  data/combined_pa_features_cached/   (CV + Kathbath)
"""

import argparse
import os
import sys
from pathlib import Path

LANGUAGE = "Panjabi"   # Whisper's internal name for <|pa|> token — NOT "Punjabi"
TASK = "transcribe"
SAMPLE_RATE = 16000
CV_DATASET_PATH = "data/cv_pa_prepared"
KATHBATH_HF_ID = "ai4bharat/Kathbath"
KATHBATH_HF_CONFIG = "punjabi"
OUTPUT_CV_ONLY = "data/cv_pa_features_cached"
OUTPUT_COMBINED = "data/combined_pa_features_cached"
MODEL_NAME = "openai/whisper-small"


def parse_args():
    p = argparse.ArgumentParser(description="Extract and cache log-mel features for Whisper.")
    p.add_argument("--cv-path", default=CV_DATASET_PATH,
                   help=f"Path to Common Voice prepared dataset. Default: {CV_DATASET_PATH}")
    p.add_argument("--kathbath-path", default=None,
                   help="Path to Kathbath prepared dataset on disk (optional).")
    p.add_argument("--kathbath-hf-limit", type=int, default=0,
                   help="Load this many Kathbath train examples from HuggingFace (0 = skip). "
                        "Use on Kaggle to avoid a separate dataset upload.")
    p.add_argument("--force", action="store_true",
                   help="Re-extract even if output already cached.")
    # parse_known_args ignores Jupyter/Colab kernel args injected into sys.argv
    return p.parse_known_args()[0]


def load_kathbath_from_disk(path):
    from datasets import load_from_disk, Audio
    print(f"Loading Kathbath from disk: {path} ...")
    ds = load_from_disk(path)
    ds = ds.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    return ds


def load_kathbath_from_hf(limit):
    from datasets import load_dataset, Audio, DatasetDict
    print(f"Loading {limit} Kathbath examples from HuggingFace ...")
    raw = load_dataset(KATHBATH_HF_ID, KATHBATH_HF_CONFIG, trust_remote_code=True)

    valid_key = "valid" if "valid" in raw else "validation"
    train = raw["train"].select(range(min(limit, len(raw["train"]))))
    validation = raw[valid_key].select(range(min(500, len(raw[valid_key]))))

    # Normalize schema: audio_filepath→audio, text→sentence
    for split in [train, validation]:
        pass  # cast happens below after reassignment

    def normalize(ds):
        ds = ds.cast_column("audio_filepath", Audio(sampling_rate=SAMPLE_RATE))
        if "duration" in ds.column_names:
            ds = ds.filter(lambda x: x["duration"] is not None and x["duration"] <= 28.0)
        ds = ds.rename_column("audio_filepath", "audio")
        ds = ds.rename_column("text", "sentence")
        keep = {"audio", "sentence"}
        ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
        return ds

    train = normalize(train)
    validation = normalize(validation)
    print(f"  Kathbath train: {len(train)}, validation: {len(validation)}")
    return DatasetDict({"train": train, "validation": validation})


def main():
    args = parse_args()

    # Resolve which kathbath source to use
    use_kathbath_disk = args.kathbath_path and Path(args.kathbath_path).exists()
    use_kathbath_hf = args.kathbath_hf_limit > 0 and not use_kathbath_disk

    combining = use_kathbath_disk or use_kathbath_hf
    output_path = OUTPUT_COMBINED if combining else OUTPUT_CV_ONLY

    # Idempotency guard
    if Path(output_path).exists() and not args.force:
        print(f"Features already cached at {output_path} — skipping.")
        sys.exit(0)

    from datasets import load_from_disk, Audio, concatenate_datasets, DatasetDict
    from transformers import WhisperProcessor

    cv_available = Path(args.cv_path).exists()

    # CV is optional when Kathbath is the primary source
    if not cv_available and not combining:
        print(f"ERROR: {args.cv_path} not found.")
        print("Run: python -m preprocess.download_cv")
        sys.exit(1)
    if not cv_available:
        print(f"CV dataset not found at {args.cv_path} — using Kathbath only.")

    print(f"Loading processor: {MODEL_NAME} (language={LANGUAGE}, task={TASK})")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)

    # Feature extraction
    def prepare_dataset(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
        return batch

    def extract(ds):
        return ds.map(
            prepare_dataset,
            remove_columns=ds.column_names,
            num_proc=1,
        )

    # Load and extract Kathbath
    kb_feat = None
    if combining:
        kb = None
        if use_kathbath_disk:
            kb = load_kathbath_from_disk(args.kathbath_path)
        elif use_kathbath_hf:
            kb = load_kathbath_from_hf(args.kathbath_hf_limit)
        if kb is not None:
            print("Extracting log-mel features from Kathbath ...")
            kb_feat = {split: extract(kb[split]) for split in kb.keys()}

    # Load and extract Common Voice
    cv_feat = None
    if cv_available:
        print(f"Loading CV dataset from {args.cv_path} ...")
        cv = load_from_disk(args.cv_path)
        cv = cv.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
        print("Extracting log-mel features from Common Voice ...")
        cv_feat = {split: extract(cv[split]) for split in cv.keys()}

    # Build final dataset
    if cv_feat is not None and kb_feat is not None:
        # Both sources: merge train+val, keep CV test
        dataset = DatasetDict({
            "train": concatenate_datasets(
                [cv_feat["train"], kb_feat["train"]]
            ).shuffle(seed=42),
            "validation": concatenate_datasets(
                [cv_feat["validation"], kb_feat["validation"]]
            ),
            "test": cv_feat["test"],
        })
    elif kb_feat is not None:
        # Kathbath only: use its train/validation; no test split
        dataset = DatasetDict({
            "train": kb_feat["train"].shuffle(seed=42),
            "validation": kb_feat["validation"],
            "test": kb_feat["validation"],  # reuse val as test proxy
        })
    else:
        dataset = DatasetDict(cv_feat)

    print(f"Saving cached features to {output_path} ...")
    dataset.save_to_disk(output_path)

    print(f"\nFeatures cached to {output_path}")
    print(f"  Train:      {len(dataset['train'])} examples")
    print(f"  Validation: {len(dataset['validation'])} examples")
    print(f"  Test:       {len(dataset['test'])} examples")
    print(f"  Features shape: {dataset['train'][0]['input_features'].shape}")


if __name__ == "__main__":
    main()
