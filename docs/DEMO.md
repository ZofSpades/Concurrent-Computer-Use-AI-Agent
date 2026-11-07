# Demo guide (live microphone, about 60 seconds)

This is the script for a live demo recording. It is a planned step and has
not been recorded yet. The preflight check must pass before you record.

## 0. Preflight check (no recording)

```bash
python scripts/preflight.py
```

It checks Python packages, the local STT model cache, the Ollama model, and
the microphone device count. It does not open or record the microphone.

## 1. Start the server

Terminal 1:

```bash
python -m src.main
```

Wait until the log shows:
- `Local STT model loaded: base`
- `VoiceListener initialized (local mode)`
- `OBSERVE loop started`

Terminal 2:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/status
```

`/status` must show `"model": "qwen3-vl:2b-instruct"` inside `components`.

## 2. Open a safe target window

Open a simple page or app with one clear button, for example a local HTML page
with a button in the middle. Keep the window where it is. The agent moves your
real mouse and clicks.

Optional: start the dashboard (`cd frontend && npm run dev`, open
`http://127.0.0.1:3000`) so the video shows the intent, actions and metrics.

## 3. Say commands near the microphone

Say these in order. Wait about 1 s after each phrase.

1. "click the blue button" -> the mouse moves and clicks.
2. "type hello world" -> text is typed.
3. "press enter" -> the key is pressed.

Watch the log for `Intent updated: '...' (final=True)` and `Executed click in ... ms`.

## 4. Show the four loops and the benchmark

```bash
curl http://127.0.0.1:8000/metrics
```

Shows observer FPS, frames dropped, listener mode `local`, API calls and cost estimate.

## 5. Show the benchmark result

```bash
python benchmarks/run_benchmarks.py
```

The simulated run finishes in a few seconds:
- traditional 80%, p50 1153 ms
- concurrent 100%, p50 516 ms

## What to record

- Terminal 1 log while you speak (intent and actions).
- The target window (click and typed text).
- The benchmark summary at the end.

The live local model takes about 2-4.5 s per answer on CPU (25-30 s when
cold). In the video, say that this is the model speed, and that the benchmark
with fixed model timing shows the architecture saves about 55% latency and
64% cost.

## If something fails

- Log says `mock mode`: set `STT_PROVIDER=local` in `.env` and restart.
- Words are wrong: set `LOCAL_STT_MODEL=medium` in `.env` and restart.
- No microphone found: check Windows privacy settings for microphone access.
- Click misses: the small model is about 5 grid units off. Use a larger button.
