"""Metric collection and summary statistics."""

import statistics
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass
class TaskMetrics:
    task_name: str
    agent_type: str  # "traditional" or "concurrent"

    intent_to_action: float  # seconds (0 for failed runs)
    success: bool
    latency_relevant: bool = True

    perception_delay: float = 0.0
    inference_time: float = 0.0
    execution_time: float = 0.0

    frames_captured: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    api_calls: int = 0
    commands_executed: int = 0
    stale_dropped: int = 0
    invalid_dropped: int = 0
    tokens_est: int = 0
    cost_usd_est: float = 0.0
    error: str = ""


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


class MetricsCollector:
    def __init__(self):
        self.results: List[TaskMetrics] = []

    def add_result(self, metrics: TaskMetrics):
        self.results.append(metrics)

    def _stats(self, items: List[TaskMetrics]) -> Dict:
        if not items:
            return {"count": 0}
        latencies = [m.intent_to_action for m in items if m.latency_relevant and m.success]
        return {
            "count": len(items),
            "success_rate": sum(1 for m in items if m.success) / len(items),
            "latency_p50": _percentile(latencies, 50),
            "latency_p95": _percentile(latencies, 95),
            "latency_p99": _percentile(latencies, 99),
            "latency_mean": statistics.mean(latencies) if latencies else 0.0,
            "avg_inference_time": statistics.mean([m.inference_time for m in items]),
            "total_api_calls": sum(m.api_calls for m in items),
            "total_cost": sum(m.cost_usd_est for m in items),
            "total_frames_processed": sum(m.frames_processed for m in items),
            "total_frames_dropped": sum(m.frames_dropped for m in items),
            "total_stale_dropped": sum(m.stale_dropped for m in items),
        }

    def get_summary(self) -> Dict:
        traditional = [m for m in self.results if m.agent_type == "traditional"]
        concurrent = [m for m in self.results if m.agent_type == "concurrent"]
        t_stats = self._stats(traditional)
        c_stats = self._stats(concurrent)

        improvement = {}
        if t_stats.get("count") and c_stats.get("count"):
            t_p95 = t_stats["latency_p95"]
            c_p95 = c_stats["latency_p95"]
            improvement["latency_reduction_pct"] = (
                round((t_p95 - c_p95) / t_p95 * 100, 1) if t_p95 > 0 else 0.0
            )
            t_cost = t_stats["total_cost"]
            c_cost = c_stats["total_cost"]
            improvement["cost_reduction_pct"] = (
                round((t_cost - c_cost) / t_cost * 100, 1) if t_cost > 0 else 0.0
            )
            improvement["success_rate_delta"] = round(
                (c_stats["success_rate"] - t_stats["success_rate"]) * 100, 1
            )
            t_calls = t_stats["total_api_calls"]
            c_calls = c_stats["total_api_calls"]
            improvement["api_call_reduction_pct"] = (
                round((t_calls - c_calls) / t_calls * 100, 1) if t_calls > 0 else 0.0
            )

        return {"traditional": t_stats, "concurrent": c_stats, "improvement": improvement}

    def to_dict(self) -> Dict:
        return {
            "summary": self.get_summary(),
            "results": [asdict(m) for m in self.results],
        }
