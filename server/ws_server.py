"""
WebSocket streaming server: Silero VAD + faster-whisper + asyncio.to_thread().

Usage:
    python -m server.ws_server
    python server/ws_server.py

Protocol:
    Client sends raw int16 PCM frames of exactly 512 samples (1024 bytes) at 16kHz.
    Server responds with JSON: {"type": "transcript", "text": "...", "is_final": true}
"""

import asyncio
import json
import os
import tempfile

import numpy as np
import soundfile as sf
import torch
from websockets.asyncio.server import serve  # websockets 14+ asyncio path
from silero_vad import load_silero_vad, VADIterator
from faster_whisper import WhisperModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 512      # MUST be exactly 512 at 16kHz for Silero VAD
WHISPER_MODEL = "small"
HOST = "localhost"
PORT = 8765

# ---------------------------------------------------------------------------
# Module-level model loading (once at startup, not per connection)
# ---------------------------------------------------------------------------

print("Loading Silero VAD model...")
vad_model = load_silero_vad()
print("Loading Whisper model (stock whisper-small)...")
whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
print("Models loaded. Server ready.")


# ---------------------------------------------------------------------------
# Blocking transcription (runs in thread pool via asyncio.to_thread)
# ---------------------------------------------------------------------------

def transcribe_sync(audio_float32: np.ndarray) -> str:
    """Blocking transcription. Runs in thread pool via asyncio.to_thread()."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_path = f.name
    try:
        sf.write(tmp_path, audio_float32, SAMPLE_RATE, subtype="PCM_16")
        segments, _ = whisper_model.transcribe(
            tmp_path, language="pa", task="transcribe", beam_size=5
        )
        return " ".join(seg.text.strip() for seg in segments)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# WebSocket handler (one VADIterator per connection)
# ---------------------------------------------------------------------------

async def handler(websocket):
    """Handle a single WebSocket connection with per-connection VAD state."""
    vad_iter = VADIterator(
        vad_model,
        threshold=0.5,
        sampling_rate=SAMPLE_RATE,
        min_silence_duration_ms=300,
        speech_pad_ms=30,
    )
    speech_buffer: list[np.ndarray] = []
    in_speech = False

    async for message in websocket:
        if not isinstance(message, bytes):
            continue

        # Client sends raw int16 PCM at 16kHz in exactly 512-sample chunks
        if len(message) != CHUNK_SAMPLES * 2:  # 2 bytes per int16
            continue  # discard malformed chunks

        audio_int16 = np.frombuffer(message, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        chunk_tensor = torch.from_numpy(audio_float32)

        speech_event = vad_iter(chunk_tensor, return_seconds=True)
        if speech_event:
            if "start" in speech_event:
                in_speech = True
                speech_buffer.clear()
            elif "end" in speech_event and in_speech:
                in_speech = False
                if speech_buffer:
                    full_audio = np.concatenate(speech_buffer)
                    # Offload blocking inference to thread pool — never blocks event loop
                    transcript = await asyncio.to_thread(transcribe_sync, full_audio)
                    await websocket.send(json.dumps({
                        "type": "transcript",
                        "text": transcript,
                        "is_final": True,
                    }))
                speech_buffer.clear()

        if in_speech:
            speech_buffer.append(audio_float32)


# ---------------------------------------------------------------------------
# Server entry point
# ---------------------------------------------------------------------------

async def main():
    async with serve(handler, HOST, PORT) as server:
        print(f"WebSocket server running on ws://{HOST}:{PORT}")
        print("Send raw int16 PCM frames (512 samples = 1024 bytes) at 16kHz")
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
