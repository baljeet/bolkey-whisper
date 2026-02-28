"""
merge_and_export.py — Merge LoRA adapter into base model, convert to CTranslate2, validate.

Two-step mandatory pipeline:
  Step 1: Merge LoRA adapter weights into base Whisper checkpoint (PEFT format cannot be
          read directly by ct2-transformers-converter — the merge step is required).
  Step 2: Convert merged HuggingFace checkpoint to CTranslate2 int8 format for faster-whisper.
  Step 3: Validate the CT2 model loads and transcribes a sample audio without network access.

Usage:
  python -m scripts.merge_and_export
  python -m scripts.merge_and_export --skip-validation
"""

import argparse
import io
import os
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# Constants (module-level, pure Python — no training deps required for import)
# ---------------------------------------------------------------------------
BASE_MODEL  = "openai/whisper-small"
ADAPTER_DIR = "./whisper-small-pa-lora"
MERGED_DIR  = "./whisper-small-pa-merged"
CT2_DIR     = "./whisper-small-pa-ct2"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter, convert to CTranslate2, validate with faster-whisper."
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        default=False,
        help="Skip load-validation step (useful on Kaggle where cv_pa_prepared is not available).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Heavy imports deferred inside main() — same pattern as train/preprocess_features.py
    # and train/finetune_whisper.py — so the module is importable without training deps.
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from peft import PeftModel

    # -----------------------------------------------------------------------
    # Guard: adapter dir must exist before we can do anything
    # -----------------------------------------------------------------------
    if not os.path.exists(ADAPTER_DIR):
        print(f"ERROR: Adapter checkpoint not found at {ADAPTER_DIR}")
        print("Run Kaggle training first: python -m train.finetune_whisper")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Step 1 — LoRA merge
    # -----------------------------------------------------------------------
    if os.path.exists(MERGED_DIR) and len(os.listdir(MERGED_DIR)) > 0:
        print(f"Merged checkpoint already exists at {MERGED_DIR} — skipping merge.")
    else:
        print(f"Loading base model: {BASE_MODEL}")
        base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL)

        print(f"Loading PEFT adapter from: {ADAPTER_DIR}")
        peft_model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

        print("Merging LoRA adapters into base model weights...")
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(MERGED_DIR)

        processor = WhisperProcessor.from_pretrained(ADAPTER_DIR)
        processor.save_pretrained(MERGED_DIR)

        print(f"Merged model saved to {MERGED_DIR}")

    # Verify required tokenizer files exist before conversion
    for fname in ["tokenizer.json", "tokenizer_config.json"]:
        fpath = os.path.join(MERGED_DIR, fname)
        if not os.path.exists(fpath):
            print(f"WARNING: {fname} not found in {MERGED_DIR} — conversion may miss tokenizer files")

    # -----------------------------------------------------------------------
    # Step 2 — CTranslate2 conversion
    # -----------------------------------------------------------------------
    if os.path.exists(CT2_DIR) and len(os.listdir(CT2_DIR)) > 0:
        print(f"CT2 model already exists at {CT2_DIR} — skipping conversion.")
    else:
        cmd = [
            "ct2-transformers-converter",
            "--model", MERGED_DIR,
            "--output_dir", CT2_DIR,
            "--copy_files", "tokenizer.json", "preprocessor_config.json", "tokenizer_config.json",
            "--quantization", "int8",
            "--force",
        ]
        print(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True)
        print(f"CTranslate2 model written to {CT2_DIR}")

    # -----------------------------------------------------------------------
    # Step 3 — Load validation
    # -----------------------------------------------------------------------
    if args.skip_validation:
        print("\n--skip-validation flag set — skipping load validation.")
        print("Script complete. CT2 model is ready for faster-whisper.")
        return

    from faster_whisper import WhisperModel
    import soundfile as sf
    from datasets import load_from_disk, Audio

    print(f"\nValidating CT2 model load from {CT2_DIR}...")
    model = WhisperModel(CT2_DIR, device="cpu", compute_type="int8")

    # Load first test example using decode=False pattern (cross-version safe)
    dataset = load_from_disk("data/cv_pa_prepared")
    test_set = dataset["test"].cast_column("audio", Audio(sampling_rate=16000, decode=False))
    example = test_set[0]
    audio_info = example["audio"]

    if audio_info.get("bytes"):
        audio_array, sample_rate = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
    else:
        audio_array, sample_rate = sf.read(audio_info["path"], dtype="float32")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    sf.write(tmp_path, audio_array, sample_rate, subtype="PCM_16")

    try:
        segments, info = model.transcribe(
            tmp_path, language="pa", task="transcribe", beam_size=5, vad_filter=False
        )
        transcript = " ".join(seg.text.strip() for seg in segments)
    finally:
        os.unlink(tmp_path)

    print(f"Reference:         {repr(example['sentence'])}")
    print(f"Detected language: {info.language} ({info.language_probability:.2f})")
    print(f"Transcript:        {repr(transcript)}")

    if info.language_probability < 0.5:
        print("WARNING: Low language confidence — model may not have converged on Punjabi")
    else:
        print("VALIDATION PASSED: CT2 model loads and transcribes with language=pa")


if __name__ == "__main__":
    main()
