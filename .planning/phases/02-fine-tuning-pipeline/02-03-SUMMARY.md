---
phase: 02-fine-tuning-pipeline
plan: "03"
subsystem: api
tags: [websocket, silero-vad, faster-whisper, asyncio, pcm, streaming]

# Dependency graph
requires:
  - phase: 01-data-evaluation-harness-and-baseline
    provides: faster-whisper usage pattern (temp WAV + language=pa) established in Plan 01-03

provides:
  - asyncio WebSocket server (server/ws_server.py) with Silero VAD speech detection + faster-whisper inference offloaded via asyncio.to_thread()
  - WAV-to-PCM test client (server/test_client.py) for manual verification of the streaming pipeline
  - Pinned server dependency set (server/server-requirements.txt) independent of training env

affects:
  - Phase 3 export/integration — ws_server.py is the drop-in target for the fine-tuned model checkpoint
  - Phase 4 STREAM-02/03 — streaming architecture validated; mic capture and Sarvam comparison build on this scaffold

# Tech tracking
tech-stack:
  added: [websockets>=16.0, silero-vad, torch (CPU), soundfile>=0.12.0]
  patterns:
    - asyncio WebSocket server with per-connection VADIterator state
    - asyncio.to_thread() for blocking faster-whisper inference (never blocks event loop)
    - Binary PCM wire format: raw int16 512-sample chunks (1024 bytes), server validates exact size
    - Silero VAD speech_event detection driving speech_buffer accumulation
    - Module-level model loading (once at startup, not per connection)

key-files:
  created:
    - server/__init__.py
    - server/server-requirements.txt
    - server/ws_server.py
    - server/test_client.py
  modified: []

key-decisions:
  - "websockets.asyncio.server.serve used (not legacy websockets.serve) — websockets 14+ asyncio-native API"
  - "CHUNK_SAMPLES=512 exactly — Silero VAD requires exactly 512 samples at 16kHz; mismatches silently degrade VAD"
  - "server/server-requirements.txt separate from requirements.txt — server deps (torch, silero-vad) are heavy; training env stays independent"
  - "asyncio.to_thread() for transcribe_sync — blocks ~1-5s on CPU; required to avoid stalling WebSocket event loop"

patterns-established:
  - "Binary PCM chunks: client sends int16.tobytes(), server frombuffer(dtype=np.int16) / 32768.0 to float32"
  - "VADIterator per connection: fresh state per client prevents cross-client speech contamination"
  - "JSON transcript format: {type: 'transcript', text: '...', is_final: true}"

requirements-completed: [STREAM-01]

# Metrics
duration: 15min
completed: 2026-02-26
---

# Phase 2 Plan 03: WebSocket Server Scaffold Summary

**asyncio WebSocket streaming server with Silero VAD speech detection and stock faster-whisper inference dispatched via asyncio.to_thread(), validated running on localhost:8765**

## Performance

- **Duration:** ~15 min
- **Started:** 2026-02-26T17:50:00Z
- **Completed:** 2026-02-26T18:05:00Z
- **Tasks:** 3 (2 auto + 1 checkpoint)
- **Files modified:** 4

## Accomplishments
- Full asyncio WebSocket server (ws_server.py, 127 lines) with Silero VAD + faster-whisper; server starts and reaches "Models loaded" state on CPU
- Test client (test_client.py, 81 lines) that reads any 16kHz mono WAV, sends as 512-sample int16 PCM chunks, and prints the JSON transcript
- Separate server/server-requirements.txt keeps heavy torch/silero-vad deps out of the base evaluation env
- STREAM-01 requirement satisfied: user can start the scaffold against stock whisper-small and receive transcript responses over WebSocket

## Task Commits

Each task was committed atomically:

1. **Task 1: Create server-requirements.txt, __init__.py, and ws_server.py** - `ed0a995` (feat)
2. **Task 2: Implement test_client.py** - `9d4b780` (feat)
3. **Task 3: Checkpoint: Verify WebSocket server scaffold starts successfully** - approved by user

**Plan metadata:** (this commit)

## Files Created/Modified
- `server/__init__.py` - Package marker
- `server/server-requirements.txt` - Pinned server deps: websockets>=16.0, silero-vad, torch, faster-whisper==1.2.1, soundfile, numpy
- `server/ws_server.py` - asyncio WebSocket server: Silero VADIterator per connection, asyncio.to_thread() for transcribe_sync, binary int16 PCM wire format, JSON transcript response
- `server/test_client.py` - Test client: sf.read dtype=int16, 512-sample chunk loop with padding, 30s receive timeout, prints transcript JSON

## Decisions Made
- Used `websockets.asyncio.server.serve` (not legacy `websockets.serve`) — websockets 14+ asyncio-native path; avoids deprecation warnings and is required for compatibility with websockets>=16.0
- `CHUNK_SAMPLES = 512` hardcoded in both server and client — Silero VAD's strict requirement at 16kHz; documented in comments to prevent accidental change
- `server/server-requirements.txt` is separate from top-level `requirements.txt` — torch (~750MB) and silero-vad should not be pulled into the lightweight eval environment
- `asyncio.to_thread()` wraps `transcribe_sync` — faster-whisper's Python GIL means blocking inference would stall all connected clients if run on the event loop

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required.
The user verified the server starts successfully (reached "Models loaded. Server ready." + ws://localhost:8765) and typed "approved".

## Next Phase Readiness
- Server scaffold is complete and validated. When the fine-tuned LoRA model is exported (Phase 3), `ws_server.py` only needs `WHISPER_MODEL` constant updated to point to the checkpoint path — architecture is already correct.
- Phase 4 STREAM-02 (microphone capture client) can now be built against this scaffold without waiting for fine-tuning.
- STREAM-01 is complete. Next streaming requirement is STREAM-02 (real mic input) and STREAM-03 (Sarvam comparison mode).

---
*Phase: 02-fine-tuning-pipeline*
*Completed: 2026-02-26*

## Self-Check: PASSED

- FOUND: .planning/phases/02-fine-tuning-pipeline/02-03-SUMMARY.md
- FOUND: server/__init__.py
- FOUND: server/server-requirements.txt
- FOUND: server/ws_server.py
- FOUND: server/test_client.py
- FOUND commit: ed0a995 (Task 1 — server scaffold)
- FOUND commit: 9d4b780 (Task 2 — test_client.py)
