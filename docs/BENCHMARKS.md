# Benchmarks

Run the suite:

```bash
python benchmarks/run_benchmarks.py
python benchmarks/analyze_results.py   # markdown report from benchmark_results.json
```

The suite is headless. It uses a simulated screen, a simulated vision model and a
simulated action runner (`benchmarks/sim_env.py`), so it needs no display,
microphone or API key. The concurrent agent runs the real `InferenceEngine` and
the real `ActionExecutor` from `src/`.

## Latency model (from the plan)

| Step | Traditional agent | Concurrent agent |
|---|---|---|
| Screen capture | 200 ms, before the model call | 30 FPS loop, change detection |
| Voice command | waits for the final transcript | streams; intent updates on each event |
| Model | waits 800 ms for the full response | 250 ms to first token, 12 ms per 6-char chunk |
| Parse | 50 ms after full response | parses each command as soon as `}` arrives |
| Action | 20-50 ms | 20-50 ms, as soon as the command is complete |

## Results (one run, Windows, Python 3.12)

### Summary

| Metric | Traditional | Concurrent | Change |
|---|---|---|---|
| Success rate | 80% | 100% | +20pp |
| Latency p50 | 1153 ms | 516 ms | 55% lower |
| Latency p95 | 1205 ms | 685 ms | 43% lower |
| Total API calls | 20 | 10 | 50% lower |
| Estimated cost (10 tasks) | $0.13020 | $0.04640 | 64% lower |
| Frames processed | 20 | 18 | |
| Frames dropped | 0 | 290 | 94% of captures dropped |

"Latency" is intent-finalized to action-completed. Token and cost numbers are
estimates: about 1550 input tokens and 120 output tokens per call, $3 per
million input tokens, $15 per million output tokens, and $0.30 per million for
cached system-prompt tokens.

### Per-task results

| Task | Agent | Success | Latency | API calls | Commands | Stale dropped | Invalid dropped |
|---|---|---|---|---|---|---|---|
| simple_click | traditional | yes | 1149 ms | 1 | 1 | 0 | 0 |
| form_fill | traditional | yes | 1183 ms | 1 | 2 | 0 | 0 |
| multi_step | traditional | yes | 1216 ms | 1 | 3 | 0 | 0 |
| dynamic_ui | traditional | yes | 1154 ms | 1 | 1 | 0 | 0 |
| interruption | traditional | no | - | 2 | 2 | 0 | 0 |
| rapid_fire | traditional | yes | 1151 ms | 1 | 1 | 0 | 0 |
| precision_click | traditional | yes | 1151 ms | 1 | 1 | 0 | 0 |
| context_switch | traditional | yes | 1178 ms | 1 | 2 | 0 | 0 |
| error_recovery | traditional | yes | 1140 ms | 2 | 1 | 0 | 0 |
| idle_efficiency | traditional | no | - | 9 | 0 | 0 | 0 |
| simple_click | concurrent | yes | 513 ms | 1 | 1 | 0 | 0 |
| form_fill | concurrent | yes | 602 ms | 1 | 3 | 0 | 0 |
| multi_step | concurrent | yes | 731 ms | 1 | 5 | 0 | 3 |
| dynamic_ui | concurrent | yes | 510 ms | 1 | 1 | 0 | 0 |
| interruption | concurrent | yes | 515 ms | 1 | 1 | 0 | 0 |
| rapid_fire | concurrent | yes | 530 ms | 1 | 1 | 0 | 0 |
| precision_click | concurrent | yes | 480 ms | 1 | 1 | 0 | 0 |
| context_switch | concurrent | yes | 615 ms | 1 | 3 | 0 | 0 |
| error_recovery | concurrent | yes | 501 ms | 2 | 1 | 0 | 0 |
| idle_efficiency | concurrent | yes | - | 0 | 0 | 0 | 0 |

Note: the simulated run is sensitive to timing. An earlier run was slightly
slower on multi-step tasks (stale drops after each click forced a second
inference). In this latest run the executor waited for the rate slot, and all
steps streamed in one reply, so one call finished each task.

## Notes on the numbers

- Every concurrent task finishes under the 1 s target in this run (480-731 ms).
  The traditional agent takes about 1.14-1.22 s.
- Interruption: the traditional agent acts on the first final transcript
  ("Click the red button") and fails. The concurrent agent cancels the in-flight
  inference and clicks blue in 515 ms.
- Error recovery: the first click fails. The traditional agent needs a second
  full cycle (1140 ms). The concurrent agent runs the repeated command in 501 ms.
- Idle efficiency: over 3 s with no command, the traditional polling loop sends
  9 requests. The concurrent agent sends 0 (cost optimizer: "no intent").
- Multi-step tasks (form_fill, multi_step, context_switch) are 602-731 ms here.
  The timing matters: if a new frame arrives while steps are still streaming,
  strict staleness drops them and the engine must infer again (seen in earlier
  runs, and on the real model below). The executor now waits for the next rate
  slot instead of dropping commands that arrive together.

These are numbers from a simulation with fixed delay values. They show how the
architecture behaves, not the latency of a real Claude model. Real numbers need
a run with an API key.

## Real model run (`qwen3-vl:2b-instruct` on Ollama, CPU)

```bash
python benchmarks/run_benchmarks.py --real
# writes benchmark_results_real.json
```

The same 10 tasks and the same simulated screen and action runner. Only the
model is real: both agents call the local `qwen3-vl:2b-instruct` model through
`OllamaClient`, and the real `InferenceEngine` / `ActionExecutor` run the
concurrent side. The model was warmed up before the run. Each real-mode task
has a 30 s timeout. Cost columns use the Claude price table only as a
placeholder; the local model costs nothing.

### Prompt and guidance changes

- A short, strict prompt for the local model (`local_system_prompt`): flat
  `x`/`y` integers on the 0-1000 grid, one integer only, point at the CENTRE of
  the target, and write ALL steps in order in one reply. It includes multi-step
  examples (search, switch window, three clicks, choose the blue button).
- The parser accepts flat `x`/`y` and repairs common tiny-model mistakes:
  `"x": [825, 149]` with no `y`, string numbers, trailing commas, single quotes.
- The executor waits for the next rate slot instead of dropping steps that a
  single reply streams in together (click, type, key).
- The staleness check still drops a click if the target area changed, but a
  newer frame with the same target area passes. Type, key, scroll and wait do
  not need the same frame.

### Summary (latest run, 800x600 scenes, CPU/GPU)

| Metric | Traditional | Concurrent | Change |
|---|---|---|---|
| Success rate | 60% | 60% | same |
| Latency p50 | 24287 ms | 19506 ms | lower (cold model) |
| Latency p95 | 25601 ms | 28208 ms | higher (see notes) |
| Total API calls | 20 | 5 | 75% lower |
| Estimated cost | $0.13020 | $0.02627 | 80% lower |
| Frames processed | 20 | 22 | |
| Frames dropped | 0 | 5928 | 99.6% of captures dropped |
| Stale dropped | 0 | 0 | |

### Per-task results (latest run)

| Task | Traditional | Traditional ms | Concurrent | Concurrent ms | Calls t/c |
|---|---|---|---|---|---|
| simple_click | yes | 24119 | yes | 2506 | 1/1 |
| form_fill | yes | 24456 | yes | 3242 | 1/1 |
| multi_step | no | - | yes | 29443 | 1/1 |
| dynamic_ui | yes | 23838 | no | - | 1/0 |
| interruption | no | - | no | - | 2/0 |
| rapid_fire | yes | 25764 | yes | 19506 | 1/0 |
| precision_click | no | - | no | - | 1/0 |
| context_switch | yes | 25109 | yes | 23269 | 1/1 |
| error_recovery | yes | 2363 | no | - | 2/1 |
| idle_efficiency | no | - | yes | - | 9/0 |

Run variance is large on this machine. In this run most calls took 20-30 s
(warm answer on mixed CPU/GPU was 2.5-3.2 s for two concurrent tasks), so
task timeouts hid several concurrent tasks. The run before this one gave
traditional 60% and concurrent 70%, latency p50 2850 ms vs 3380 ms, p95
4251 ms vs 8363 ms, and 20 vs 8 calls. A warm single answer takes about
2.0-4.5 s on CPU. A cold answer takes about 25-30 s.

### Remaining failures with the tiny model

- `precision_click`: the model gives a point about 5 grid units off the 10x10
  target centre, so the click misses. The prompt asks for the centre, but the
  model is not exact enough.
- `error_recovery` (concurrent): the first click fails. No new frame arrives,
  so the engine does not infer again. The traditional agent retries because
  the user repeats the command after its call has finished.
- `dynamic_ui` (concurrent): the single model call did not complete in the
  30 s task timeout in this run. It passed in an earlier run.
- `multi_step` (traditional): the single response did not match the verify
  check in this run. It passed in the run before.
- `interruption` (traditional): it acts on the first transcript (red button).
- `idle_efficiency` (traditional): the polling loop sends 9 calls in 3 s.

Latency is model-bound: a warm answer is 2.0-4.5 s on this CPU and cold
starts add 25-30 s, above the 1 s target. The concurrent agent makes far fewer
calls (5 vs 20 in the latest run, 8 vs 20 in the previous run), so it costs
about 80% less.
