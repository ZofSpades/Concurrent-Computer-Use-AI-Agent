"""Staleness detection - drops commands that no longer match the screen.

Three checks:
1. Frame changed  - the command was made for an older frame.
2. Too old        - the command is older than max_command_age.
3. Region changed - the pixels around the target point look different.
"""

import base64
import logging
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Optional

import imagehash
from PIL import Image

from ..core.buffers import Command, Frame, FrameBuffer
from ..core.config import ExecutionConfig
from .validators import TARGET_ACTIONS, get_coordinates

logger = logging.getLogger(__name__)

# Staleness codes
FRAME_CHANGED = "frame_changed"
TOO_OLD = "too_old"
REGION_CHANGED = "region_changed"
NO_FRAME = "no_frame"
NO_EXPECTED_HASH = "no_expected_hash"


@dataclass
class StalenessResult:
    """Outcome of the staleness check."""

    stale: bool
    reason: str = "valid"
    code: str = "valid"


# How much a color change counts compared with a shape (pHash) change.
COLOR_WEIGHT = 3


def region_hash(image: Image.Image, x: int, y: int, size: int = 100) -> str:
    """Fingerprint of the area around (x, y).

    Combines a shape hash (pHash) and a color hash, as "phash:colorhash".
    pHash alone misses small color-only changes (e.g. a button turns red).
    """
    half = max(1, size // 2)
    left = max(0, x - half)
    top = max(0, y - half)
    right = min(image.width, x + half)
    bottom = min(image.height, y + half)
    if right <= left or bottom <= top:
        return ""
    crop = image.crop((left, top, right, bottom))
    return f"{imagehash.phash(crop)}:{imagehash.colorhash(crop)}"


def _hex_distance(hash_a: str, hash_b: str) -> int:
    """Hamming distance between two hex bit strings."""
    try:
        a = int(hash_a, 16)
        b = int(hash_b, 16)
    except (TypeError, ValueError) as e:
        raise ValueError(f"bad hash: {hash_a!r} / {hash_b!r}") from e
    return (a ^ b).bit_count()


def hash_distance(hash_a: str, hash_b: str) -> int:
    """Distance between two region hashes.

    Accepts "phash:colorhash" fingerprints, plain pHash hex strings, or one
    of each (then only the pHash parts are compared). Raises ValueError if
    a string cannot be parsed.
    """
    parts_a = hash_a.split(":")
    parts_b = hash_b.split(":")
    phash_distance = _hex_distance(parts_a[0], parts_b[0])
    if len(parts_a) > 1 and len(parts_b) > 1:
        color_distance = _hex_distance(parts_a[1], parts_b[1])
        return phash_distance + COLOR_WEIGHT * color_distance
    return phash_distance


def decode_image(frame: Frame) -> Optional[Image.Image]:
    """Decode frame.image (raw bytes, data URL or base64) to a PIL image."""
    data = frame.image
    if not data:
        return None
    try:
        if isinstance(data, str):
            if data.startswith("data:"):
                data = data.split(",", 1)[1]
            data = base64.b64decode(data)
        return Image.open(BytesIO(data)).convert("RGB")
    except Exception as e:
        logger.warning(f"Could not decode frame image: {e}")
        return None


_IMAGE_CACHE_LIMIT = 64


class StalenessDetector:
    """Decides if a command is too old or points at a changed UI."""

    def __init__(self, frame_buffer: FrameBuffer, config: ExecutionConfig):
        self.frame_buffer = frame_buffer
        self.config = config

        # metrics
        self.checked = 0
        self.dropped = 0
        self.drop_reasons = {}

        # small cache: (frame id, timestamp) -> decoded image
        self._image_cache = {}

    def _record_drop(self, code: str, reason: str) -> StalenessResult:
        self.dropped += 1
        self.drop_reasons[code] = self.drop_reasons.get(code, 0) + 1
        return StalenessResult(True, reason, code)

    def _get_image(self, frame: Frame) -> Optional[Image.Image]:
        key = (frame.id, frame.timestamp)
        if key in self._image_cache:
            return self._image_cache[key]
        image = decode_image(frame)
        if image is not None:
            if len(self._image_cache) >= _IMAGE_CACHE_LIMIT:
                self._image_cache.clear()
            self._image_cache[key] = image
        return image

    async def check(self, command: Command) -> StalenessResult:
        """Run all staleness checks. Returns StalenessResult."""
        self.checked += 1

        # Check 1: too old
        age = time.time() - command.timestamp
        if age > self.config.max_command_age:
            return self._record_drop(TOO_OLD, f"command too old ({age:.2f}s)")

        # Need the current frame for the other checks
        current = await self.frame_buffer.get()
        if current is None:
            return self._record_drop(NO_FRAME, "no current frame")

        # Steps that do not point at pixels (type, key, scroll, wait) do not
        # depend on the exact frame. Age and intent checks still apply.
        if command.action not in TARGET_ACTIONS:
            return StalenessResult(False, "valid (frame not needed)")

        expected = command.expected_region_hash or (
            command.metadata or {}
        ).get("expected_region_hash", "")

        # Check 2: frame changed. Only used when there is no target area to compare.
        if not expected and command.frame_id != current.id:
            return self._record_drop(
                FRAME_CHANGED,
                f"frame changed ({command.frame_id[:8]} -> {current.id[:8]})",
            )

        # Check 3: target region changed. A newer frame is fine as long as the
        # pixels around the target still look the same (e.g. multi-step reply).
        if expected:
            coords = get_coordinates(command)
            if coords is not None:
                image = self._get_image(current)
                if image is not None:
                    current_hash = region_hash(
                        image, coords[0], coords[1], self.config.region_size
                    )
                    if not current_hash:
                        return self._record_drop(
                            REGION_CHANGED, "target area is off the frame"
                        )
                    try:
                        distance = hash_distance(expected, current_hash)
                    except ValueError:
                        logger.warning("Invalid expected region hash, skipping check")
                        return StalenessResult(False, "valid (bad region hash)", "valid")
                    if distance > self.config.region_change_threshold:
                        return self._record_drop(
                            REGION_CHANGED,
                            f"target region changed (distance {distance})",
                        )
            return StalenessResult(False, "valid")

        return StalenessResult(False, "valid (no region hash)", NO_EXPECTED_HASH)

    def get_metrics(self) -> dict:
        return {
            "checked": self.checked,
            "dropped": self.dropped,
            "drop_reasons": dict(self.drop_reasons),
        }
