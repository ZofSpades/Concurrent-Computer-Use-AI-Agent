"""Tests for staleness detection."""

import asyncio
import time
from io import BytesIO

import imagehash
from PIL import Image, ImageDraw

from src.core.buffers import Command, Frame, FrameBuffer
from src.core.config import ExecutionConfig
from src.execution.staleness import StalenessDetector, decode_image, hash_distance, region_hash


def make_frame(fid, box_color="blue", box=(180, 130, 220, 170), ts=None):
    img = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(img).rectangle(box, fill=box_color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return Frame(
        id=fid,
        image=buf.getvalue(),
        timestamp=ts if ts is not None else time.time(),
        hash="x",
        width=400,
        height=300,
    )


def click_cmd(frame_id="f1", x=200, y=150, ts=None, region=""):
    return Command(
        action="click",
        parameters={"coordinates": {"x": x, "y": y}},
        frame_id=frame_id,
        timestamp=ts if ts is not None else time.time(),
        confidence=0.9,
        expected_region_hash=region,
    )


def test_fresh_command_is_valid():
    async def run():
        fb = FrameBuffer()
        frame = make_frame("f1")
        await fb.put(frame)
        det = StalenessDetector(fb, ExecutionConfig())
        img = decode_image(frame)
        rh = region_hash(img, 200, 150, 100)
        result = await det.check(click_cmd("f1", region=rh))
        assert not result.stale

    asyncio.run(run())


def test_frame_changed_drops_command():
    async def run():
        fb = FrameBuffer()
        await fb.put(make_frame("f2"))
        det = StalenessDetector(fb, ExecutionConfig())
        result = await det.check(click_cmd("f1"))
        assert result.stale and result.code == "frame_changed"

    asyncio.run(run())


def test_click_with_unchanged_region_passes_on_new_frame():
    async def run():
        fb = FrameBuffer()
        frame = make_frame("f1")
        await fb.put(frame)
        det = StalenessDetector(fb, ExecutionConfig())
        rh = region_hash(decode_image(frame), 200, 150, 100)
        await fb.put(make_frame("f2"))
        result = await det.check(click_cmd("f1", region=rh))
        assert not result.stale

    asyncio.run(run())


def test_type_command_does_not_need_same_frame():
    async def run():
        fb = FrameBuffer()
        await fb.put(make_frame("f2"))
        det = StalenessDetector(fb, ExecutionConfig())
        cmd = Command(action="type", parameters={"text": "hi"}, frame_id="f1", confidence=0.9)
        result = await det.check(cmd)
        assert not result.stale

    asyncio.run(run())


def test_old_command_drops():
    async def run():
        fb = FrameBuffer()
        await fb.put(make_frame("f1"))
        det = StalenessDetector(fb, ExecutionConfig(max_command_age=2.0))
        result = await det.check(click_cmd("f1", ts=time.time() - 5))
        assert result.stale and result.code == "too_old"

    asyncio.run(run())


def test_region_color_change_drops():
    async def run():
        fb = FrameBuffer()
        frame = make_frame("f1")
        await fb.put(frame)
        det = StalenessDetector(fb, ExecutionConfig())
        rh = region_hash(decode_image(frame), 200, 150, 100)
        await fb.put(make_frame("f1", box_color="red", ts=frame.timestamp + 1))
        result = await det.check(click_cmd("f1", region=rh))
        assert result.stale and result.code == "region_changed"

    asyncio.run(run())


def test_region_moved_target_drops():
    async def run():
        fb = FrameBuffer()
        frame = make_frame("f1")
        await fb.put(frame)
        det = StalenessDetector(fb, ExecutionConfig())
        rh = region_hash(decode_image(frame), 200, 150, 100)
        await fb.put(make_frame("f1", box=(20, 20, 60, 60), ts=frame.timestamp + 1))
        result = await det.check(click_cmd("f1", region=rh))
        assert result.stale and result.code == "region_changed"

    asyncio.run(run())


def test_no_frame_drops():
    async def run():
        fb = FrameBuffer()
        det = StalenessDetector(fb, ExecutionConfig())
        result = await det.check(click_cmd("f1"))
        assert result.stale and result.code == "no_frame"

    asyncio.run(run())


def test_plain_phash_expected_hash_is_supported():
    async def run():
        fb = FrameBuffer()
        frame = make_frame("f1")
        await fb.put(frame)
        det = StalenessDetector(fb, ExecutionConfig())
        img = decode_image(frame)
        plain = str(imagehash.phash(img.crop((150, 100, 250, 200))))
        result = await det.check(click_cmd("f1", region=plain))
        assert not result.stale

    asyncio.run(run())


def test_hash_distance_handles_composite_and_plain():
    a = region_hash(Image.new("RGB", (50, 50), "blue"), 25, 25, 50)
    b = region_hash(Image.new("RGB", (50, 50), "red"), 25, 25, 50)
    assert hash_distance(a, a) == 0
    assert hash_distance(a, b) > 0
    plain = a.split(":")[0]
    assert hash_distance(a, plain) == 0
