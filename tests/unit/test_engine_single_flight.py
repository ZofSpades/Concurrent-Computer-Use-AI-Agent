"""Tests: the inference engine runs one inference at a time."""

import asyncio

from src.core.buffers import ActionQueue, Frame, FrameBuffer, IntentBuffer
from src.core.config import InferenceConfig
from src.core.events import StateChangeEvent
from src.inference.engine import InferenceEngine


class SlowModelClient:
    """Fake model that answers after a delay and records its calls."""

    def __init__(self, delay=0.05):
        self.delay = delay
        self.calls = []
        self.cancelled = 0

    async def stream_inference(self, frame, intent_text):
        self.calls.append(intent_text)
        try:
            await asyncio.sleep(self.delay)
            yield '{"action": "done", "confidence": 0.9}'
        except asyncio.CancelledError:
            self.cancelled += 1
            raise


def _make_engine(model):
    frame_buffer = FrameBuffer()
    intent_buffer = IntentBuffer()
    action_queue = ActionQueue(10)
    state_changed = StateChangeEvent()
    engine = InferenceEngine(
        frame_buffer=frame_buffer,
        intent_buffer=intent_buffer,
        action_queue=action_queue,
        state_changed=state_changed,
        config=InferenceConfig(model_name="test", max_inferences_per_second=50),
        api_key="",
        model_client=model,
        region_size=100,
    )
    return engine, frame_buffer, intent_buffer, state_changed


def _frame(tag="f1"):
    return Frame(id=tag, image=b"", width=1000, height=800)


async def _wait_for(condition, timeout=1.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.005)


def test_many_frame_events_start_only_one_inference():
    async def run():
        model = SlowModelClient(delay=0.1)
        engine, fb, ib, ev = _make_engine(model)
        running = [True]
        loop_task = asyncio.create_task(engine.infer_loop(lambda: running[0]))

        await fb.put(_frame())
        await ib.update("click api.md", confidence=1.0, is_final=True)
        ev.set()
        # New frames arrive while the model is still thinking.
        for i in range(5):
            await asyncio.sleep(0.005)
            await fb.put(_frame(f"f{i + 2}"))
            ev.set()

        await _wait_for(lambda: engine.inferences_completed == 1)

        running[0] = False
        ev.set()
        await loop_task

        assert len(model.calls) == 1
        assert engine.inferences_started == 1
        assert engine.inferences_cancelled == 0

    asyncio.run(run())


def test_repeated_same_phrase_does_not_cancel_running_inference():
    async def run():
        model = SlowModelClient(delay=0.1)
        engine, fb, ib, ev = _make_engine(model)
        running = [True]
        loop_task = asyncio.create_task(engine.infer_loop(lambda: running[0]))

        await fb.put(_frame())
        await ib.update("Click on API.MD...", confidence=1.0, is_final=True)
        ev.set()
        await asyncio.sleep(0.02)

        # STT sends the same phrase again: new version, same text.
        await ib.update("Click on API.MD...", confidence=1.0, is_final=True)
        ev.set()
        await asyncio.sleep(0.02)

        await _wait_for(lambda: engine.inferences_completed == 1)

        running[0] = False
        ev.set()
        await loop_task

        assert len(model.calls) == 1
        assert engine.inferences_started == 1
        assert engine.inferences_cancelled == 0

    asyncio.run(run())


def test_new_phrase_cancels_running_inference_and_starts_new_one():
    async def run():
        model = SlowModelClient(delay=0.1)
        engine, fb, ib, ev = _make_engine(model)
        running = [True]
        loop_task = asyncio.create_task(engine.infer_loop(lambda: running[0]))

        await fb.put(_frame())
        await ib.update("click the red button", confidence=1.0, is_final=True)
        ev.set()
        await asyncio.sleep(0.02)

        await ib.update("click the blue button", confidence=1.0, is_final=True)
        ev.set()

        await _wait_for(lambda: engine.inferences_completed == 1)

        running[0] = False
        ev.set()
        await loop_task

        assert model.calls == ["click the red button", "click the blue button"]
        assert engine.inferences_started == 2
        assert engine.inferences_cancelled == 1
        assert model.cancelled == 1

    asyncio.run(run())


def test_noise_phrase_does_not_cancel_running_command():
    async def run():
        model = SlowModelClient(delay=0.1)
        engine, fb, ib, ev = _make_engine(model)
        running = [True]
        loop_task = asyncio.create_task(engine.infer_loop(lambda: running[0]))

        await fb.put(_frame())
        await ib.update("Click on API.md", confidence=1.0, is_final=True)
        ev.set()
        await asyncio.sleep(0.02)

        # Room noise is transcribed while the command is still in flight.
        await ib.update("I'm going to put it in here.", confidence=1.0, is_final=True)
        ev.set()
        await asyncio.sleep(0.02)

        await _wait_for(lambda: engine.inferences_completed == 1)

        running[0] = False
        ev.set()
        await loop_task

        assert model.calls == ["Click on API.md"]
        assert engine.inferences_started == 1
        assert engine.inferences_cancelled == 0
        assert model.cancelled == 0

    asyncio.run(run())


def test_new_command_after_noise_phrase_replaces_it():
    async def run():
        model = SlowModelClient(delay=0.1)
        engine, fb, ib, ev = _make_engine(model)
        running = [True]
        loop_task = asyncio.create_task(engine.infer_loop(lambda: running[0]))

        await fb.put(_frame())
        await ib.update("Okay", confidence=1.0, is_final=True)
        ev.set()
        await asyncio.sleep(0.02)

        await ib.update("Open VS Code", confidence=1.0, is_final=True)
        ev.set()

        await _wait_for(lambda: engine.inferences_completed == 1)

        running[0] = False
        ev.set()
        await loop_task

        assert model.calls == ["Okay", "Open VS Code"]
        assert engine.inferences_started == 2
        assert engine.inferences_cancelled == 1

    asyncio.run(run())


def test_stopping_loop_cancels_running_inference():
    async def run():
        model = SlowModelClient(delay=1.0)
        engine, fb, ib, ev = _make_engine(model)
        running = [True]
        loop_task = asyncio.create_task(engine.infer_loop(lambda: running[0]))

        await fb.put(_frame())
        await ib.update("click api.md", confidence=1.0, is_final=True)
        ev.set()
        await _wait_for(lambda: engine.inferences_started == 1)

        running[0] = False
        ev.set()
        await asyncio.wait_for(loop_task, timeout=1.0)
        await asyncio.sleep(0.01)

        assert engine.inferences_completed == 0
        assert model.calls == ["click api.md"]

    asyncio.run(run())
