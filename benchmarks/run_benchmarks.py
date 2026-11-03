"""Run the benchmark suite: traditional agent vs concurrent agent.

Usage:
    python benchmarks/run_benchmarks.py                 # simulated model
    python benchmarks/run_benchmarks.py --real          # real local Ollama model
    python benchmarks/run_benchmarks.py --real --model qwen3-vl:2b-instruct
"""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.concurrent_agent import ConcurrentAgent  # noqa: E402
from benchmarks.metrics import MetricsCollector  # noqa: E402
from benchmarks.tasks import BENCHMARK_TASKS  # noqa: E402
from benchmarks.traditional_agent import TraditionalAgent  # noqa: E402


async def run_benchmark(agent, task, collector: MetricsCollector):
    print(f"  [{agent.name}] {task.name} ... ", end="", flush=True)
    start = time.time()
    try:
        metrics = await agent.run_task(task)
    except Exception as e:  # keep the suite running on unexpected errors
        from benchmarks.metrics import TaskMetrics

        metrics = TaskMetrics(
            task_name=task.name,
            agent_type=agent.name,
            intent_to_action=0.0,
            success=False,
            error=f"{type(e).__name__}: {e}",
        )
    collector.add_result(metrics)
    status = "OK" if metrics.success else f"FAIL ({metrics.error})"
    print(
        f"{status}  latency={metrics.intent_to_action * 1000:.0f}ms  "
        f"calls={metrics.api_calls}  ({time.time() - start:.2f}s)"
    )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real",
        action="store_true",
        help="use the real local Ollama model instead of the simulated model",
    )
    parser.add_argument("--model", default=None, help="Ollama model name (with --real)")
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="per-task timeout in seconds for --real (default 30)",
    )
    args = parser.parse_args()

    collector = MetricsCollector()

    # Warm up image rendering and hashing so the first task is not slowed down.
    from benchmarks.sim_env import make_scene

    make_scene("buttons").make_frame()

    traditional_factory = None
    concurrent_factory = None
    out_name = "benchmark_results.json"
    task_timeout = None

    if args.real:
        from src.core.config import Config
        from src.inference.model_client import OllamaClient
        from benchmarks.sim_env import SCREEN_H, SCREEN_W  # noqa: F401
        from PIL import Image
        from src.core.buffers import Frame

        cfg = Config()
        model_name = args.model or cfg.local_model
        inf_cfg = cfg.inference
        task_timeout = args.timeout

        def factory(scene):
            return OllamaClient(inf_cfg, model_name=model_name)

        traditional_factory = factory
        concurrent_factory = factory
        out_name = "benchmark_results_real.json"

        # Load the model once so the first task does not pay the cold start.
        print(f"Real model: {model_name} (Ollama: {cfg.ollama_url})")
        print("Warming up the model...", flush=True)
        warm_img = Image.new("RGB", (320, 200), "white")
        from io import BytesIO

        buf = BytesIO()
        warm_img.save(buf, format="PNG")
        warm_frame = Frame(image=buf.getvalue(), width=320, height=200)
        warm_client = factory(None)
        t0 = time.time()
        warm_text = ""
        async for chunk in warm_client.stream_inference(warm_frame, "Say OK"):
            warm_text += chunk
        print(f"Model ready in {time.time() - t0:.1f}s\n", flush=True)

    print("=" * 64)
    print("TRADITIONAL SEQUENTIAL AGENT")
    print("=" * 64)
    traditional = TraditionalAgent(model_factory=traditional_factory)
    for task in BENCHMARK_TASKS:
        await run_benchmark(traditional, task, collector)

    print()
    print("=" * 64)
    print("CONCURRENT AGENT")
    print("=" * 64)
    concurrent = ConcurrentAgent(
        model_factory=concurrent_factory, task_timeout=task_timeout
    )
    for task in BENCHMARK_TASKS:
        await run_benchmark(concurrent, task, collector)

    summary = collector.get_summary()

    print()
    print("=" * 64)
    print("BENCHMARK RESULTS")
    print("=" * 64)
    for label in ("traditional", "concurrent"):
        s = summary[label]
        print(f"\n{label.title()} agent:")
        print(f"  Success rate:      {s['success_rate']:.1%}")
        print(f"  Latency p50:       {s['latency_p50'] * 1000:.0f}ms")
        print(f"  Latency p95:       {s['latency_p95'] * 1000:.0f}ms")
        print(f"  Total API calls:   {s['total_api_calls']}")
        print(f"  Total cost (est):  ${s['total_cost']:.5f}")
        print(f"  Frames processed:  {s['total_frames_processed']}")
        print(f"  Frames dropped:    {s['total_frames_dropped']}")
        print(f"  Stale dropped:     {s['total_stale_dropped']}")

    imp = summary["improvement"]
    print("\nImprovement (concurrent vs traditional):")
    print(f"  Latency reduction (p95): {imp.get('latency_reduction_pct', 0)}%")
    print(f"  Cost reduction:          {imp.get('cost_reduction_pct', 0)}%")
    print(f"  API call reduction:      {imp.get('api_call_reduction_pct', 0)}%")
    print(f"  Success rate delta:      {imp.get('success_rate_delta', 0)}pp")

    out_path = ROOT / out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(collector.to_dict(), f, indent=2)
    print(f"\nDetailed results written to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
