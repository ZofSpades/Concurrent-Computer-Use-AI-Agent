"""Print a markdown report from benchmark_results.json.

Usage:
    python benchmarks/analyze_results.py [path/to/benchmark_results.json]
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmark_results.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data["summary"]
    results = data["results"]

    print("# Benchmark Report\n")
    print("## Summary\n")
    print("| Metric | Traditional | Concurrent | Improvement |")
    print("|---|---|---|---|")
    t, c, imp = summary["traditional"], summary["concurrent"], summary["improvement"]
    print(f"| Success rate | {t['success_rate']:.0%} | {c['success_rate']:.0%} | {imp.get('success_rate_delta', 0):+}pp |")
    print(f"| Latency p50 | {t['latency_p50'] * 1000:.0f}ms | {c['latency_p50'] * 1000:.0f}ms | |")
    print(f"| Latency p95 | {t['latency_p95'] * 1000:.0f}ms | {c['latency_p95'] * 1000:.0f}ms | {imp.get('latency_reduction_pct', 0)}% lower |")
    print(f"| Total API calls | {t['total_api_calls']} | {c['total_api_calls']} | {imp.get('api_call_reduction_pct', 0)}% lower |")
    print(f"| Estimated cost | ${t['total_cost']:.5f} | ${c['total_cost']:.5f} | {imp.get('cost_reduction_pct', 0)}% lower |")
    print(f"| Frames processed | {t['total_frames_processed']} | {c['total_frames_processed']} | |")
    print(f"| Frames dropped | {t['total_frames_dropped']} | {c['total_frames_dropped']} | |")

    print("\n## Per-task results\n")
    print("| Task | Agent | Success | Latency | API calls | Commands | Stale dropped | Invalid dropped |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['task_name']} | {r['agent_type']} | {'yes' if r['success'] else 'no'} | "
            f"{r['intent_to_action'] * 1000:.0f}ms | {r['api_calls']} | {r['commands_executed']} | "
            f"{r['stale_dropped']} | {r['invalid_dropped']} |"
        )


if __name__ == "__main__":
    main()
