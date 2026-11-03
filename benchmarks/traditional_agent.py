"""Traditional sequential agent (baseline).

Loop: capture screenshot -> wait for full voice command -> wait for full model
response -> parse -> execute -> repeat. Nothing runs in parallel.
"""

import asyncio
import time

from src.inference.command_parser import CommandParser

from .metrics import TaskMetrics
from .sim_env import (
    CAPTURE_DELAY,
    FULL_RESPONSE_DELAY,
    PARSE_DELAY,
    SimulatedActionRunner,
    SimulatedModelClient,
    execute_command,
)
from .tasks import BenchmarkTask

# Rough per-call cost for a traditional agent (no prompt caching).
INPUT_TOKENS = 450 + 1100 + 20
OUTPUT_TOKENS = 120
COST_PER_CALL_USD = (INPUT_TOKENS * 3.0 + OUTPUT_TOKENS * 15.0) / 1_000_000

POLL_IDLE_INTERVAL = 0.35  # how often the naive loop sends a frame while idle


class _CompleteAdapter:
    """Wraps a streaming model client with a non-streaming complete()."""

    def __init__(self, client):
        self.client = client

    async def complete(self, frame, intent_text: str) -> str:
        parts = []
        async for chunk in self.client.stream_inference(frame, intent_text):
            parts.append(chunk)
        return "".join(parts)

    def transform_command(self, command, frame) -> None:
        transform = getattr(self.client, "transform_command", None)
        if transform is not None:
            transform(command, frame)


class TraditionalAgent:
    name = "traditional"

    def __init__(self, model_factory=None):
        """model_factory(scene) -> model client. None uses the simulated model."""
        self.model_factory = model_factory

    async def run_task(self, task: BenchmarkTask) -> TaskMetrics:
        scene = task.make_scene()
        runner = SimulatedActionRunner(scene, fail_first_click=task.fail_first_click)
        if self.model_factory is not None:
            model = _CompleteAdapter(self.model_factory(scene))
        else:
            model = SimulatedModelClient(scene, use_cache=False)

        api_calls = 0
        frames_captured = 0
        errors = []

        # Idle task: naive loop keeps capturing and sending frames.
        if task.duration > 0:
            start = time.time()
            while time.time() - start < task.duration:
                await asyncio.sleep(POLL_IDLE_INTERVAL)
                frames_captured += 1
                await asyncio.sleep(0.0)
                api_calls += 1  # frame sent to model with no new command
            success = task.verify(scene, api_calls)
            return TaskMetrics(
                task_name=task.name,
                agent_type="traditional",
                intent_to_action=task.duration if success else 0.0,
                success=success,
                latency_relevant=False,
                frames_captured=frames_captured,
                frames_processed=frames_captured,
                api_calls=api_calls,
                tokens_est=api_calls * (INPUT_TOKENS + OUTPUT_TOKENS),
                cost_usd_est=api_calls * COST_PER_CALL_USD,
                error="" if success else "too many API calls while idle",
            )

        latency = 0.0
        success = False
        commands_executed = 0

        for event in task.events:
            await asyncio.sleep(event.delay)
            if not event.is_final:
                continue

            intent_time = time.time()

            # 1. Capture screenshot (blocking, before the model call)
            frames_captured += 1
            await asyncio.sleep(CAPTURE_DELAY)
            frame = scene.make_frame()

            # 2. Wait for the full model response (no streaming)
            api_calls += 1
            response_text = await model.complete(frame, event.text)

            # 3. Parse
            await asyncio.sleep(PARSE_DELAY)
            parser = CommandParser()
            commands = parser.extract_commands(response_text)

            # 4. Execute each command in order
            try:
                for command in commands:
                    # Same model-specific fixup as the engine (e.g. coordinates).
                    if hasattr(model, "transform_command"):
                        model.transform_command(command, frame)
                    await execute_command(runner, command)
                    commands_executed += 1
            except Exception as e:
                errors.append(str(e))

            elapsed = time.time() - intent_time
            if task.verify(scene, api_calls):
                success = True
                latency = elapsed
                break
            latency = elapsed

        return TaskMetrics(
            task_name=task.name,
            agent_type="traditional",
            intent_to_action=latency if success else 0.0,
            success=success,
            latency_relevant=task.latency_relevant,
            perception_delay=CAPTURE_DELAY,
            inference_time=FULL_RESPONSE_DELAY if self.model_factory is None else max(0.0, latency - CAPTURE_DELAY - PARSE_DELAY),
            execution_time=max(0.0, (latency - FULL_RESPONSE_DELAY - CAPTURE_DELAY - PARSE_DELAY))
            if success
            else 0.0,
            frames_captured=frames_captured,
            frames_processed=frames_captured,
            api_calls=api_calls,
            commands_executed=commands_executed,
            tokens_est=api_calls * (INPUT_TOKENS + OUTPUT_TOKENS),
            cost_usd_est=api_calls * COST_PER_CALL_USD,
            error="; ".join(errors),
        )
