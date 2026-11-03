"""Concurrent agent benchmark wrapper.

Uses the real loops from src/: the real InferenceEngine (with the simulated
model client) and the real ActionExecutor (with the simulated runner).
Screen capture and voice are simulated with the same timing as the real
OBSERVE (30 FPS) and LISTEN (streaming chunks) loops.
"""

import asyncio
import time

from src.core.buffers import ActionQueue, FrameBuffer, IntentBuffer
from src.core.config import ExecutionConfig, InferenceConfig
from src.core.events import StateChangeEvent
from src.execution.executor import ActionExecutor
from src.execution.validators import CommandValidator
from src.inference.engine import InferenceEngine

from .metrics import TaskMetrics
from .sim_env import SimulatedActionRunner, SimulatedModelClient
from .tasks import BenchmarkTask


class ConcurrentAgent:
    name = "concurrent"

    def __init__(self, model_factory=None, task_timeout=None):
        """model_factory(scene) -> model client. None uses the simulated model."""
        self.model_factory = model_factory
        self.task_timeout = task_timeout

    async def run_task(self, task: BenchmarkTask) -> TaskMetrics:
        scene = task.make_scene()
        runner = SimulatedActionRunner(scene, fail_first_click=task.fail_first_click)
        if self.model_factory is not None:
            model = self.model_factory(scene)
        else:
            model = SimulatedModelClient(scene, use_cache=True)

        frame_buffer = FrameBuffer(maxsize=1)
        intent_buffer = IntentBuffer()
        action_queue = ActionQueue(maxsize=50)
        state_changed = StateChangeEvent()

        inf_cfg = InferenceConfig(
            model_name="bench-sim",
            max_inferences_per_second=50,
            idle_timeout=2.0,
            cache_ttl=1.0,
            use_prompt_caching=True,
        )
        ex_cfg = ExecutionConfig(
            max_command_age=2.0,
            region_size=100,
            region_change_threshold=8,
            enable_safety_checks=True,
            action_queue_size=50,
        )

        engine = InferenceEngine(
            frame_buffer=frame_buffer,
            intent_buffer=intent_buffer,
            action_queue=action_queue,
            state_changed=state_changed,
            config=inf_cfg,
            api_key="",
            model_client=model,
            region_size=100,
        )
        validator = CommandValidator(
            ex_cfg, screen_size=(scene.width, scene.height), max_actions_per_second=20.0
        )
        executor = ActionExecutor(
            action_queue, frame_buffer, ex_cfg, runner=runner, validator=validator
        )

        running = [True]
        counters = {"captured": 0, "processed": 0, "dropped": 0}
        final_times = []

        async def observe():
            """Simulated OBSERVE loop at 30 FPS with change detection."""
            last_version = None
            while running[0]:
                counters["captured"] += 1
                version = scene.version
                if version != last_version:
                    frame = scene.make_frame()
                    await frame_buffer.put(frame)
                    state_changed.set()
                    counters["processed"] += 1
                    last_version = version
                else:
                    counters["dropped"] += 1
                await asyncio.sleep(1.0 / 30)

        async def listen():
            """Simulated LISTEN loop: transcript events arrive over time."""
            for event in task.events:
                await asyncio.sleep(event.delay)
                await intent_buffer.update(event.text, confidence=1.0, is_final=event.is_final)
                if event.is_final:
                    final_times.append(time.time())
                    state_changed.set()

        tasks = [
            asyncio.create_task(observe()),
            asyncio.create_task(listen()),
            asyncio.create_task(engine.infer_loop(lambda: running[0])),
            asyncio.create_task(executor.execute_loop(lambda: running[0])),
        ]

        start = time.time()
        if task.duration > 0:
            await asyncio.sleep(task.duration)
            success = task.verify(scene, engine.cost_optimizer.api_calls)
        else:
            deadline = start + (self.task_timeout or task.timeout)
            success = False
            while time.time() < deadline:
                if task.verify(scene, engine.cost_optimizer.api_calls):
                    success = True
                    break
                await asyncio.sleep(0.005)

        action_time = runner.action_times[-1] if runner.action_times else None
        latency = 0.0
        if success and task.latency_relevant and final_times and action_time:
            latency = max(0.0, action_time - final_times[-1])

        # Stop all loops
        running[0] = False
        state_changed.set()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

        inf_m = engine.get_metrics()
        cost = inf_m["cost"]
        ex_m = executor.get_metrics()

        first_cmd_ms = inf_m.get("first_command_latency_ms") or 0.0
        return TaskMetrics(
            task_name=task.name,
            agent_type="concurrent",
            intent_to_action=latency,
            success=success,
            latency_relevant=task.latency_relevant,
            perception_delay=1.0 / 30,
            inference_time=first_cmd_ms / 1000.0,
            execution_time=runner.click_delay if runner.action_times else 0.0,
            frames_captured=counters["captured"],
            frames_processed=counters["processed"],
            frames_dropped=counters["dropped"],
            api_calls=cost["api_calls"],
            commands_executed=ex_m["successful_actions"],
            stale_dropped=ex_m["stale_commands"],
            invalid_dropped=ex_m["validation_failures"],
            tokens_est=cost["tokens_in_est"] + cost["tokens_cached_est"] + cost["tokens_out_est"],
            cost_usd_est=cost["cost_usd_est"],
            error="" if success else "task not completed before timeout",
        )
