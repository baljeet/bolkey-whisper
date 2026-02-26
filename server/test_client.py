"""
Test client for the WebSocket server: reads a WAV file and sends it as 512-sample
int16 PCM chunks to the server, then waits for and prints the JSON transcript.

Usage:
    python -m server.test_client <path-to-wav-file>
    python -m server.test_client data/sample.wav

Requirements:
    - WAV file must be 16kHz mono for accurate results (warning issued otherwise)
    - Server must be running: python -m server.ws_server
"""

import asyncio
import json
import sys

import numpy as np
import soundfile as sf
import websockets

# ---------------------------------------------------------------------------
# Constants (must match server constants)
# ---------------------------------------------------------------------------

SERVER_URI = "ws://localhost:8765"
CHUNK_SAMPLES = 512   # Must match server CHUNK_SAMPLES
SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Send WAV file as PCM chunks and print transcript
# ---------------------------------------------------------------------------

async def send_wav_file(wav_path: str):
    """Send a WAV file to the server as 512-sample int16 PCM chunks and print transcripts."""
    audio, sr = sf.read(wav_path, dtype="int16")
    if sr != SAMPLE_RATE:
        print(f"WARNING: WAV file sample rate is {sr}Hz, expected {SAMPLE_RATE}Hz")
        print("Resample to 16kHz before sending for accurate results.")

    # Ensure mono
    if audio.ndim > 1:
        audio = audio[:, 0]

    print(f"Sending {len(audio)} samples ({len(audio)/SAMPLE_RATE:.1f}s) to {SERVER_URI}")

    async with websockets.connect(SERVER_URI) as ws:
        # Send in 512-sample chunks; pad last chunk if needed
        for i in range(0, len(audio), CHUNK_SAMPLES):
            chunk = audio[i:i + CHUNK_SAMPLES]
            if len(chunk) < CHUNK_SAMPLES:
                chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
            await ws.send(chunk.tobytes())
            await asyncio.sleep(0)  # yield to event loop

        # Wait for transcript (with timeout)
        try:
            response = await asyncio.wait_for(ws.recv(), timeout=30.0)
            data = json.loads(response)
            print(f"\nTranscript: {data.get('text', '')}")
            print(f"Is final: {data.get('is_final', False)}")
        except asyncio.TimeoutError:
            print("No transcript received within 30s. Check server logs.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python -m server.test_client <path-to-wav-file>")
        print("Example: python -m server.test_client data/sample.wav")
        sys.exit(1)
    wav_path = sys.argv[1]
    asyncio.run(send_wav_file(wav_path))


if __name__ == "__main__":
    main()
