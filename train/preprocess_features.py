"""
preprocess_features.py — One-shot log-mel feature cache for Whisper fine-tuning.

Loads data/cv_pa_prepared/ (Common Voice Punjabi deduplicated HF Dataset from Phase 1),
runs WhisperProcessor to extract log-mel spectrograms and tokenize Gurmukhi labels,
then saves the result to data/cv_pa_features_cached/ for use by Seq2SeqTrainer.

Purpose:
  Kaggle sessions can restart mid-training. Pre-caching log-mel features eliminates
  repeated CPU preprocessing overhead and makes training restartable without data loss.

Usage:
  python -m train.preprocess_features
"""

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LANGUAGE = "Panjabi"   # Whisper's internal name for <|pa|> token — NOT "Punjabi"
TASK = "transcribe"
SAMPLE_RATE = 16000
INPUT_DATASET_PATH = "data/cv_pa_prepared"
OUTPUT_DATASET_PATH = "data/cv_pa_features_cached"
MODEL_NAME = "openai/whisper-small"


def main():
    # Heavy imports deferred to runtime so module is importable without training deps
    from datasets import load_from_disk, Audio
    from transformers import WhisperProcessor

    # ------------------------------------------------------------------
    # Guard: input dataset must exist
    # ------------------------------------------------------------------
    if not Path(INPUT_DATASET_PATH).exists():
        print(f"ERROR: {INPUT_DATASET_PATH} not found.")
        print("Run: python -m preprocess.download_cv")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Guard: idempotency — skip if output already cached
    # ------------------------------------------------------------------
    if Path(OUTPUT_DATASET_PATH).exists():
        print(f"Features already cached at {OUTPUT_DATASET_PATH} — skipping.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Load WhisperProcessor
    # ------------------------------------------------------------------
    print(f"Loading processor: {MODEL_NAME} (language={LANGUAGE}, task={TASK})")
    processor = WhisperProcessor.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)

    # ------------------------------------------------------------------
    # Load dataset and cast audio column to 16 kHz
    # ------------------------------------------------------------------
    print(f"Loading dataset from {INPUT_DATASET_PATH} ...")
    dataset = load_from_disk(INPUT_DATASET_PATH)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))

    # ------------------------------------------------------------------
    # Feature extraction + tokenization
    # ------------------------------------------------------------------
    def prepare_dataset(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["sentence"]).input_ids
        return batch

    print("Extracting log-mel features and tokenizing labels (num_proc=1) ...")
    dataset = dataset.map(
        prepare_dataset,
        remove_columns=dataset["train"].column_names,
        num_proc=1,
    )

    # ------------------------------------------------------------------
    # Save to disk
    # ------------------------------------------------------------------
    print(f"Saving cached features to {OUTPUT_DATASET_PATH} ...")
    dataset.save_to_disk(OUTPUT_DATASET_PATH)

    print(f"Features cached to {OUTPUT_DATASET_PATH}")
    print(f"  Train:      {len(dataset['train'])} examples")
    print(f"  Validation: {len(dataset['validation'])} examples")
    print(f"  Test:       {len(dataset['test'])} examples")
    print(f"  Features shape: {dataset['train'][0]['input_features'].shape}")


if __name__ == "__main__":
    main()
