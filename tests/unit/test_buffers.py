"""Tests for core buffers."""

import asyncio

from src.core.buffers import ActionQueue, Command, Frame, FrameBuffer, IntentBuffer


def test_frame_buffer_keeps_only_latest():
    async def run():
        buf = FrameBuffer()
        await buf.put(Frame(id="a"))
        await buf.put(Frame(id="b"))
        frame = await buf.get()
        assert frame.id == "b"
        await buf.clear()
        assert await buf.get() is None

    asyncio.run(run())


def test_intent_buffer_versioning():
    async def run():
        buf = IntentBuffer()
        await buf.update("click the red button", is_final=False)
        intent = await buf.get()
        assert intent.version == 1
        assert intent.text == "click the red button"

        # Same interim text again: no new version
        await buf.update("click the red button", is_final=False)
        assert (await buf.get()).version == 1

        # New text: new version
        await buf.update("click the blue button", is_final=True)
        assert (await buf.get()).version == 2

        # Repeated final command: new version (new request)
        await buf.update("click the blue button", is_final=True)
        intent = await buf.get()
        assert intent.version == 3
        assert intent.is_final

        await buf.clear()
        assert (await buf.get()).text == ""

    asyncio.run(run())


def test_action_queue_fifo_and_clear():
    async def run():
        q = ActionQueue(maxsize=5)
        await q.put(Command(action="click"))
        await q.put(Command(action="type"))
        assert q.qsize() == 2
        assert (await q.get()).action == "click"
        await q.clear()
        assert q.empty()

    asyncio.run(run())
