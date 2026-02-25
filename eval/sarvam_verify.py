#!/usr/bin/env python3
"""Sarvam API script verification — confirms pa-IN returns Gurmukhi (not Latin).

This script sends a single audio file to Sarvam's saarika:v2.5 model
with language_code=pa-IN and inspects the transcript for Gurmukhi characters.

Run BEFORE building any evaluation harness around Sarvam output.

Prerequisites:
    - SARVAM_API_KEY environment variable set
    - A sample Punjabi WAV file (16kHz, mono) available
    - pip install -r requirements.txt (httpx)

Usage:
    SARVAM_API_KEY=your_key python eval/sarvam_verify.py --wav path/to/sample.wav

    # Or use a test file from the dataset (after running download_cv.py):
    SARVAM_API_KEY=your_key python eval/sarvam_verify.py --from-dataset

Output:
    Prints the transcript, Gurmukhi character count, and a clear
    "Is Gurmukhi script: True/False" verdict.
"""
import os
import sys
import argparse
import tempfile
import numpy as np
import soundfile as sf
import httpx

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
GURMUKHI_RANGE_START = "\u0A00"
GURMUKHI_RANGE_END   = "\u0A7F"


def verify_sarvam_script(wav_path: str, api_key: str) -> dict:
    """Send one WAV file to Sarvam STT and verify the transcript script.

    Args:
        wav_path: Path to a 16kHz mono WAV file.
        api_key: Sarvam API subscription key.

    Returns:
        dict:
            "transcript": str — raw API response text
            "is_gurmukhi": bool — True if transcript has >=1 Gurmukhi char
            "gurmukhi_chars": list[str] — the Gurmukhi characters found
            "language_code": str — language_code field from API response
    """
    with open(wav_path, "rb") as f:
        response = httpx.post(
            SARVAM_STT_URL,
            headers={"api-subscription-key": api_key},
            data={"language_code": "pa-IN", "model": "saarika:v2.5"},
            files={"file": ("audio.wav", f, "audio/wav")},
            timeout=30.0,
        )

    if response.status_code != 200:
        print(f"ERROR: Sarvam API returned {response.status_code}")
        print(f"Response body: {response.text}")
        sys.exit(1)

    data = response.json()
    transcript = data.get("transcript", "")
    language_code = data.get("language_code", "")

    # Check for Gurmukhi characters (U+0A00-U+0A7F)
    gurmukhi_chars = [
        ch for ch in transcript
        if GURMUKHI_RANGE_START <= ch <= GURMUKHI_RANGE_END
    ]
    is_gurmukhi = len(gurmukhi_chars) > 0

    print(f"Sarvam transcript:    {repr(transcript)}")
    print(f"Language code:        {language_code}")
    print(f"Gurmukhi chars found: {gurmukhi_chars[:10]}{'...' if len(gurmukhi_chars) > 10 else ''}")
    print(f"Is Gurmukhi script:   {is_gurmukhi}")
    print()

    if is_gurmukhi:
        print("RESULT: Sarvam returns Gurmukhi script for pa-IN.")
        print("Phase 3 WER comparison can use identical Gurmukhi normalization.")
    else:
        print("WARNING: Sarvam returned non-Gurmukhi output for pa-IN.")
        print(f"Transcript appears to be: {repr(transcript)}")
        print()
        print("ACTION REQUIRED before Phase 3:")
        print("  Option A: Switch to saaras:v3 with mode=transcribe and re-verify.")
        print("  Option B: Add a Latin-to-Gurmukhi transliteration step before WER scoring.")
        print("  Either way, do NOT compute WER between Latin hypothesis and Gurmukhi references.")

    return {
        "transcript": transcript,
        "is_gurmukhi": is_gurmukhi,
        "gurmukhi_chars": gurmukhi_chars,
        "language_code": language_code,
    }


def get_sample_wav_from_dataset() -> str:
    """Extract the first test example from the saved dataset as a temp WAV file."""
    try:
        from datasets import load_from_disk
    except ImportError:
        print("ERROR: datasets not installed. Run: pip install datasets")
        sys.exit(1)

    dataset_path = "data/cv_pa_prepared"
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        print("Run preprocess/download_cv.py first, or provide --wav path directly.")
        sys.exit(1)

    dataset = load_from_disk(dataset_path)
    example = dataset["test"][0]
    audio_array = example["audio"]["array"]
    sample_rate  = example["audio"]["sampling_rate"]
    sentence     = example["sentence"]

    print(f"Using test example: {repr(sentence)}")

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio_array, sample_rate, subtype="PCM_16")
    return tmp.name


def main():
    parser = argparse.ArgumentParser(
        description="Verify Sarvam API returns Gurmukhi for pa-IN requests"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--wav", type=str, help="Path to a Punjabi WAV file (16kHz mono)")
    group.add_argument("--from-dataset", action="store_true",
                       help="Use first test example from data/cv_pa_prepared")
    args = parser.parse_args()

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        print("ERROR: SARVAM_API_KEY environment variable not set.")
        print("Set it: export SARVAM_API_KEY=your_key_here")
        sys.exit(1)

    if args.from_dataset:
        wav_path = get_sample_wav_from_dataset()
        cleanup = True
    else:
        wav_path = args.wav
        cleanup = False
        if not os.path.exists(wav_path):
            print(f"ERROR: WAV file not found: {wav_path}")
            sys.exit(1)

    try:
        verify_sarvam_script(wav_path, api_key)
    finally:
        if cleanup and os.path.exists(wav_path):
            os.unlink(wav_path)


if __name__ == "__main__":
    main()
