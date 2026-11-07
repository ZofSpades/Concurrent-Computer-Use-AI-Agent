# Findings

## What was built

A working prototype of the concurrent computer-use agent:

- **OBSERVE**: 30 FPS screen capture with mss, pHash change detection, a
  latest-only frame buffer, and a worker thread for capture.
- **LISTEN**: microphone capture with pyaudio. With no Deepgram key it uses a
  local Whisper model (`faster-whisper`, default `base`) and cuts speech into
  phrases at about 0.6 s of silence. With `DEEPGRAM_API_KEY` it streams to
  Deepgram. `STT_PROVIDER=mock` turns the microphone off; text then comes in
  through `POST /intent`. Each transcript is a new intent version.
- **INFER**: event-driven loop. Streaming Claude client with prompt caching,
  incremental JSON command parser, cost optimizer (no-intent, idle, cache,
  rate limit), cancellation when the intent version changes, and target-region
  fingerprints attached to pointer commands.
- **EXECUTE**: immediate execution with validation (action whitelist, bounds,
  parameters, confidence), rate limiting, and staleness detection (frame
  changed, too old, target region changed).
- **API + UI**: FastAPI server (REST + WebSocket at 5 updates/second) and a
  React dashboard.
- **Benchmarks + tests**: 10-task benchmark suite (traditional vs concurrent)
  and 56 unit/integration tests.

## Measured results

From `benchmarks/run_benchmarks.py` (simulated environment, see
`docs/BENCHMARKS.md`):

- Latency p50: **516 ms** (target < 1 s). Traditional: 1153 ms. p95: 685 ms vs
  1205 ms. Every concurrent task finished under 1 s in the latest run.- Success rate: **100%** vs 80%. The concurrent agent wins on interruption
  (cancels the old inference) and idle efficiency.
- API calls: **50% lower** overall; **0 calls** during 3 s idle vs 9 for the
  polling baseline.
- Cost estimate: **64% lower** ($0.046 vs $0.130 for 10 tasks).
- Back pressure: **94% of captured frames dropped** (18 processed out of 308
  captured).

From `benchmarks/run_benchmarks.py --real` (local `qwen3-vl:2b-instruct`):

- Success rate: 60% vs 60% in the latest run (60% vs 70% in the run before).
- Calls: 20 vs 5 (75% lower); estimated cost 80% lower.
- Frames dropped: 5928 of 5950 (99.6%).
- Latency is model-bound: a warm answer is 2-4.5 s on this CPU, a cold answer
  is 25-30 s. Results vary a lot when the model is cold.

## Key findings

1. **Streaming plus immediate execution gives most of the latency win.**
   First-token delay dominates. Parsing each command as soon as its closing
   brace arrives lets the executor start while the model is still writing the
   next command.
2. **Intent versioning handles interruptions cleanly.** The in-flight stream is
   cancelled when the intent version changes, so the wrong action is never
   queued. The cost optimizer key includes the intent version, so a repeated
   final command always runs (it is a new request, not a cache hit).
3. **Strict frame-ID invalidation is safe and now uses target regions.**
   Every real screen change creates a new frame ID, so in early runs commands
   from the current stream were dropped after the agent's own click and the
   engine inferred again. The fix: a pointer command with a region hash passes
   on a newer frame when its target region is unchanged, and `type`/`key`/
   `scroll`/`wait` do not check the frame. The executor also waits for the next
   rate slot instead of dropping commands that arrive together. In the latest
   simulated run this removed stale drops entirely. On the real model, a new
   frame still triggers a second inference call when the model answered in a
   previous call on the same intent (seen on `form_fill` in the earlier run).
4. **pHash alone misses small color-only changes.** On a 100x100 crop, a blue
   button that turns red had pHash distance 2 (below the threshold of 8).
   The region fingerprint now combines pHash and colorhash
   (`phash:colorhash`), and the distance is
   `phash_distance + 3 * color_distance`. Plain pHash strings still work.
5. **Idle and no-intent gating saves the most money.** No intent means no API
   call at all.
6. **Python 3.12 / library issues found on the way**:
   - `Command.action` had no default value after fields with defaults; this is
     a dataclass error in Python 3.12. Fixed with a default.
   - `mss` objects are thread-local on Windows, so capture creates one per call
     inside the worker thread.
   - `imagehash` subtraction failed for colorhash values; the distance is now
     computed with integer XOR and `bit_count()`.
   - The environment exported `PORT=0`; the config now falls back to 8000.

## What is not verified

- No run against the real Claude API or real Deepgram STT (no keys in the dev
  environment). Those code paths are written but only syntax-checked.
- Local voice STT (`faster-whisper`, `base`) was verified with a computer-made
  clip ("Click the blue submit button." at confidence 0.55) and fake audio.
  A live microphone run was tried on the dev machine: it heard phrases such as
  "Click on API.MD file", but no click executed — the mouse did not move.
  The log showed noise phrases cancelling the slow model call (0 completed,
  4 cancelled). After that run, the speech segmenter got an adaptive noise
  floor, local Whisper drops low-confidence noise segments, and inference is
  cancelled only when the new text looks like a command. These fixes pass the
  unit tests but were not yet checked in a live run. The local voice mode
  transcribes one phrase at a time after about 0.6 s of silence, not word by
  word.
- No real mouse/keyboard actions on the desktop (they need a display and move
  the pointer). The action runner is tested through a simulated runner.
- The frontend builds (`npm run build`), but the UI was not opened in a browser.
- The default benchmark uses simulated delays. A separate `--real` run calls
  the local qwen3-vl:2b-instruct model and writes `benchmark_results_real.json`
  (latest run: traditional 60%, concurrent 60%).

## Live demo

`docs/DEMO.md` has the 60-second script: preflight check
(`python scripts/preflight.py`), start the server, speak three commands, show
`/metrics`, then show the simulated benchmark. The preflight check passes on
the dev machine (packages, cached `base` model, Ollama model, microphone
devices, local STT mode). The live microphone run and recording are still to
be done.

## Status and next steps

This is a working prototype. Development continues in these areas:

1. Retest the live microphone path end to end (after the noise and cancel
   fixes) and record the live demo (`docs/DEMO.md`) with a real microphone
   and a real desktop.
2. Run one session with `ANTHROPIC_API_KEY` and `DEEPGRAM_API_KEY` if keys
   are available, and record latencies for the same 10 tasks.
3. Add a retry when an action fails without a new user command (for example,
   verify the screen after a click and re-infer automatically).
4. Open and check the dashboard in a browser.
5. Send compressed frame previews over the WebSocket to the dashboard.
6. Use a GPU (or Claude) to reach the sub-1-second target with the real model.
