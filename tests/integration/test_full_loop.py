"""Integration tests: real loops with the simulated screen and model."""

import asyncio

from benchmarks.concurrent_agent import ConcurrentAgent
from benchmarks.tasks import BENCHMARK_TASKS


def _task(name):
    return next(t for t in BENCHMARK_TASKS if t.name == name)


def test_concurrent_agent_simple_click_under_one_second():
    metrics = asyncio.run(ConcurrentAgent().run_task(_task("simple_click")))
    assert metrics.success
    assert metrics.intent_to_action < 1.0
    assert metrics.commands_executed == 1
    assert metrics.frames_dropped > 0  # 30 FPS capture, frames were dropped


def test_concurrent_agent_handles_interruption():
    metrics = asyncio.run(ConcurrentAgent().run_task(_task("interruption")))
    assert metrics.success
    assert metrics.intent_to_action < 1.0


def test_concurrent_agent_recovers_from_failed_action():
    metrics = asyncio.run(ConcurrentAgent().run_task(_task("error_recovery")))
    assert metrics.success
    assert metrics.intent_to_action < 1.0


def test_concurrent_agent_is_idle_when_no_intent():
    metrics = asyncio.run(ConcurrentAgent().run_task(_task("idle_efficiency")))
    assert metrics.success
    assert metrics.api_calls == 0
