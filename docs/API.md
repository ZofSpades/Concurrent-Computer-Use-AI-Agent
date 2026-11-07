# API

Base URL: `http://127.0.0.1:8000` (change `HOST` / `PORT` in `.env`).

## REST

| Method | Path | Body | What it does |
|---|---|---|---|
| GET | `/health` | - | Returns `{"status": "ok"}` |
| GET | `/status` | - | Agent state: running, queue size, frame presence, components |
| GET | `/metrics` | - | Metrics for observer, listener, inference and executor |
| POST | `/intent` | `{"text": "...", "is_final": true, "confidence": 1.0}` | Updates the intent buffer (same path as a final voice transcript) and wakes the inference loop |
| POST | `/command` | `{"action": "click", "parameters": {...}, "confidence": 1.0, "frame_id": null}` | Queues a command directly, without the model. Uses the current frame ID when `frame_id` is null |

Example:

```bash
curl -X POST http://127.0.0.1:8000/intent \
  -H "Content-Type: application/json" \
  -d '{"text": "click the submit button"}'
```

## WebSocket

`ws://127.0.0.1:8000/ws/agent`

The server sends a state snapshot every 200 ms:

```json
{
  "type": "state",
  "ts": 1766000000.0,
  "running": true,
  "intent": {"text": "click the submit button", "version": 2, "final": true},
  "frame": {"id": "abc...", "timestamp": 1766000000.0},
  "queue_size": 0,
  "recent_actions": [
    {"id": "...", "action": "click", "parameters": {}, "confidence": 0.95, "duration_ms": 51.2, "timestamp": 1766000000.0}
  ],
  "recent_drops": [
    {"id": "...", "action": "click", "reason": "stale:frame_changed", "timestamp": 1766000000.0}
  ],
  "metrics": {"inference": {}, "executor": {}}
}
```

Client messages:

```json
{"type": "intent", "text": "type hello", "is_final": true, "confidence": 1.0}
{"type": "command", "action": "key", "parameters": {"key": "enter"}, "confidence": 1.0}
```

## Command format

```json
{"action": "click", "coordinates": {"x": 450, "y": 300}, "confidence": 0.95}
{"action": "double_click", "x": 100, "y": 200}
{"action": "type", "text": "hello world"}
{"action": "key", "key": "enter", "presses": 1}
{"action": "scroll", "amount": -3, "x": 400, "y": 300}
{"action": "wait", "seconds": 0.2}
```

Allowed actions: `click`, `double_click`, `right_click`, `move`, `type`, `key`,
`scroll`, `wait`. The model may also return `done`, which the engine ignores.

Every command is checked before it runs:

1. Action is allowed, confidence >= 0.5, parameters are valid, coordinates are
   on screen, and the rate limit passes.
2. Staleness: not older than 2 s. For pointer actions (`click`, `double_click`,
   `right_click`, `move`), the target area hash must still match; a newer frame
   passes if the target area is unchanged. `type`, `key`, `scroll` and `wait`
   do not require the same frame.
