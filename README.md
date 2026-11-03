# Concurrent Computer-Use AI Agent

A real-time AI agent that achieves **sub-1-second latency** by decoupling perception, inference, and execution into concurrent asynchronous loops.

## Challenge

Build a computer-use AI agent that:
- Continuously sees your screen
- Listens to your voice
- Performs actions in under 1 second
- Handles UI changes, intent interruptions, and back pressure

## How it works

Four loops run at the same time with `asyncio.gather()`:

```
┌─────────────────────────────────────────────────────────┐
│  OBSERVE (30 FPS)   →   Frame Buffer (latest only)      │
│  LISTEN (streaming) →   Intent Buffer (versioned)       │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  INFER (event-driven, streaming) → Command Queue        │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│  EXECUTE (immediate) → validation + staleness check     │
└─────────────────────────────────────────────────────────┘
```

- **OBSERVE** (`src/perception/screen_observer.py`): captures at 30 FPS, hashes each frame (pHash), keeps only the latest frame, and wakes the engine only when the screen changes enough.
- **LISTEN** (`src/perception/voice_listener.py`): captures microphone audio and turns each spoken phrase into an intent. It uses a local Whisper model (`faster-whisper`, default `base`) when `DEEPGRAM_API_KEY` is not set. Set `STT_PROVIDER=deepgram` to use Deepgram, or `STT_PROVIDER=mock` to turn the microphone off and send text with `POST /intent`.
- **INFER** (`src/inference/`): event-driven. Streaming model client (Claude with prompt caching, or a tiny local vision model via Ollama), incremental JSON command parser (a command is queued as soon as its closing `}` arrives), and a cost optimizer (no intent, idle, cache, rate limit). A new intent version cancels the running inference.
- **EXECUTE** (`src/execution/`): takes each command, validates it (allowed action, bounds, parameters, confidence, rate limit), checks staleness (frame changed, too old, target region changed), then runs it with pyautogui.

## Quick start

### Backend

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # optional: add ANTHROPIC_API_KEY (Claude) or DEEPGRAM_API_KEY (voice)
python -m src.main
```

### Model: local tiny model by default

The agent needs no Anthropic subscription. With no `ANTHROPIC_API_KEY`, it sends frames to a small vision model on your own machine through [Ollama](https://ollama.com):

```bash
ollama pull qwen3-vl:2b-instruct   # ~1.9 GB, runs on CPU
python -m src.main
```

Settings in `.env`:

- `MODEL_PROVIDER=auto` uses Claude when `ANTHROPIC_API_KEY` is set, else Ollama. Set `anthropic` or `ollama` to force one.
- `LOCAL_MODEL=qwen3-vl:2b-instruct` is the Ollama model name. Other small vision models work (for example `gemma3:4b`). Text-only models such as `gemma3:1b` cannot read screenshots.
- `OLLAMA_URL=http://127.0.0.1:11434` is the Ollama server.

Measured here on CPU (no GPU), with a 1024x640 test screen: about 2-3 seconds per answer when the model is loaded. The first answer after the model unloads takes about 25-30 seconds. Qwen3-VL answers on a 0-1000 grid, so the client converts its coordinates to pixels.

The small model is weaker than Claude. It may give rough coordinates or wrong JSON. Expect lower success on complex screens.

Use `POST /intent` to send text commands (the same path as voice). Voice works without an API key through the local model. `pip install -r requirements.txt` adds `faster-whisper`. The `base` model is about 140 MB and downloads once. Set `STT_PROVIDER=mock` if you do not want the microphone.

Check it:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/status
curl -X POST http://127.0.0.1:8000/intent -H "Content-Type: application/json" -d '{"text": "click the submit button"}'
```

API details: `docs/API.md`.

### Live demo

Run the preflight check first (no microphone recording):

```bash
python scripts/preflight.py
```

Then follow the 60-second live demo script in `docs/DEMO.md`.

### Frontend

```bash
cd frontend
npm install
npm run dev        # http://127.0.0.1:3000
```

The dashboard shows the current frame state, intent, recent actions, dropped commands and metrics from the WebSocket stream.

## Tests and benchmarks

```bash
python -m pytest tests -q
python scripts/preflight.py                  # live demo readiness check
python benchmarks/run_benchmarks.py          # simulated model
python benchmarks/run_benchmarks.py --real   # real qwen3-vl:2b-instruct via Ollama
python benchmarks/analyze_results.py
```

The benchmark suite is headless and needs no keys. It compares a traditional sequential agent with the concurrent agent on 10 tasks using a simulated screen and action runner. The concurrent side runs the real inference and execution loops. With `--real`, both agents call the real local model and the results go to `benchmark_results_real.json`.

### Results (simulated, one run)

| Metric | Traditional | Concurrent | Change |
|---|---|---|---|
| Success rate | 80% | 100% | +20pp |
| Latency p50 | 1155 ms | 500 ms | 57% lower |
| Latency p95 | 1207 ms | 1216 ms | ~same |
| Total API calls (10 tasks) | 20 | 14 | 30% lower |
| Estimated cost | $0.13020 | $0.06459 | 50% lower |
| Frames processed / dropped | 20 / 0 | 14 / 337 | 96% dropped |

Single-action commands finish in ~500 ms (target < 1 s). Multi-step tasks are slower because the strict "frame changed -> drop" rule forces re-inference after each action. More in `docs/BENCHMARKS.md` and `docs/FINDINGS.md`.

## Project structure

```
├── src/
│   ├── main.py              # entry point: API server + four loops
│   ├── core/                # coordinator, buffers, events, config
│   ├── perception/          # screen_observer, voice_listener, change_detector
│   ├── inference/           # engine, model_client, command_parser, cost_optimizer, prompt_manager
│   ├── execution/           # executor, actions, validators, staleness
│   └── api/                 # FastAPI server, routes, websocket
├── benchmarks/              # sim_env, tasks, traditional_agent, concurrent_agent, run/analyze
├── frontend/                # React + TypeScript + Vite + Tailwind + Zustand
├── tests/                   # unit + integration
└── docs/                    # ARCHITECTURE, PLAN, API, BENCHMARKS, FINDINGS
```

## Known limits

- The benchmark uses simulated delays, not a real model. The local model (qwen3-vl:2b-instruct) was run on a test screen, but the benchmark numbers still use simulated delays.
- The local model takes about 2-3 seconds per answer on CPU, so it does not meet the sub-1-second target. A GPU or Claude is needed for that.
- Voice uses a local Whisper model by default (`faster-whisper`, `base`). It was tested only with a computer-made speech clip and fake audio. A live microphone run was not done here.
- The local voice model is not streaming. It transcribes one phrase at a time after about 0.6 s of silence. The `base` model takes about 1 s per phrase on CPU and can mishear words. Set `LOCAL_STT_MODEL=medium` for more accuracy, at about 10 s per phrase on this CPU.
- Deepgram voice and pyautogui actions were not verified against real services and a real desktop in this environment.
- The dashboard UI was built but not checked in a browser.

## License

MIT
