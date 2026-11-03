"""Command validation - safety checks, parameter checks and bounds checks."""

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from ..core.buffers import Command
from ..core.config import ExecutionConfig

logger = logging.getLogger(__name__)

# Actions the executor is allowed to run.
ALLOWED_ACTIONS = {
    "click",
    "double_click",
    "right_click",
    "move",
    "type",
    "key",
    "scroll",
    "wait",
}

# Pointer actions need on-screen coordinates.
POINTER_ACTIONS = {"click", "double_click", "right_click", "move"}

# Actions that act on an on-screen target (checked for staleness).
TARGET_ACTIONS = {"click", "double_click", "right_click", "move"}

MAX_TEXT_LENGTH = 2000
MAX_WAIT_SECONDS = 5.0
MAX_SCROLL_AMOUNT = 50
MIN_INTERVAL_BETWEEN_ACTIONS = 0.05  # rate limit, seconds


@dataclass
class ValidationResult:
    """Outcome of validating one command."""

    valid: bool
    reason: str = ""


def get_coordinates(command: Command) -> Optional[Tuple[int, int]]:
    """Read (x, y) from a command.

    Supports both {"coordinates": {"x": .., "y": ..}} and {"x": .., "y": ..}.
    Returns None if the coordinates are missing or not numbers.
    """
    params: Dict[str, Any] = command.parameters or {}
    coords = params.get("coordinates", params)
    if not isinstance(coords, dict):
        return None
    x, y = coords.get("x"), coords.get("y")
    if isinstance(x, bool) or isinstance(y, bool):
        return None
    if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    return int(x), int(y)


class CommandValidator:
    """Checks each command before it can run."""

    def __init__(
        self,
        config: ExecutionConfig,
        screen_size: Optional[Tuple[int, int]] = None,
        screen_size_provider: Optional[Callable[[], Tuple[int, int]]] = None,
        min_confidence: float = 0.5,
        max_actions_per_second: float = 20.0,
    ):
        self.config = config
        self._screen_size = screen_size
        self._screen_size_provider = screen_size_provider
        self.min_confidence = min_confidence
        self.min_interval = max(
            MIN_INTERVAL_BETWEEN_ACTIONS, 1.0 / max_actions_per_second
        ) if max_actions_per_second > 0 else MIN_INTERVAL_BETWEEN_ACTIONS
        self._last_action_time = 0.0
        self._last_action: Optional[str] = None

        # metrics
        self.validation_failures = 0
        self.rejection_reasons: Dict[str, int] = {}

    def _reject(self, reason: str) -> ValidationResult:
        self.validation_failures += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
        return ValidationResult(False, reason)

    def _resolve_screen_size(self) -> Optional[Tuple[int, int]]:
        if self._screen_size is not None:
            return self._screen_size
        if self._screen_size_provider is not None:
            try:
                self._screen_size = self._screen_size_provider()
                return self._screen_size
            except Exception as e:
                logger.warning(f"Could not get screen size: {e}")
                return None
        try:
            import mss

            with mss.mss() as sct:
                monitor = sct.monitors[1]
                self._screen_size = (int(monitor["width"]), int(monitor["height"]))
                return self._screen_size
        except Exception as e:
            logger.warning(f"Could not get screen size: {e}")
            return None

    def validate(self, command: Command) -> ValidationResult:
        """Return ValidationResult for a command."""
        if command is None:
            return self._reject("null_command")

        action = command.action
        if not isinstance(action, str) or not action:
            return self._reject("missing_action")

        if action not in ALLOWED_ACTIONS:
            return self._reject("action_not_allowed")

        # Confidence gate
        if command.confidence < self.min_confidence:
            return self._reject("low_confidence")

        params = command.parameters or {}
        if not isinstance(params, dict):
            return self._reject("bad_parameters")

        if self.config.enable_safety_checks:
            # Reject control characters in typed text.
            text = params.get("text")
            if isinstance(text, str) and any(ord(c) < 32 and c not in "\n\t" for c in text):
                return self._reject("unsafe_text")

        if action in POINTER_ACTIONS:
            coords = get_coordinates(command)
            if coords is None:
                return self._reject("missing_coordinates")
            x, y = coords
            bounds = self._resolve_screen_size()
            if bounds is not None:
                width, height = bounds
                if x < 0 or y < 0 or x >= width or y >= height:
                    return self._reject("out_of_bounds")
            # Negative coordinates are never valid, even without screen size.
            elif x < 0 or y < 0:
                return self._reject("out_of_bounds")

            button = params.get("button", "left")
            if action == "click" and button not in ("left", "right", "middle"):
                return self._reject("bad_button")

            clicks = params.get("clicks", 1)
            if not isinstance(clicks, int) or isinstance(clicks, bool) or clicks < 1 or clicks > 3:
                return self._reject("bad_clicks")

            if action == "move":
                duration = params.get("duration", 0.0)
                if (
                    not isinstance(duration, (int, float))
                    or isinstance(duration, bool)
                    or duration < 0
                    or duration > MAX_WAIT_SECONDS
                ):
                    return self._reject("bad_duration")

        elif action == "type":
            text = params.get("text")
            if not isinstance(text, str) or not text:
                return self._reject("missing_text")
            if len(text) > MAX_TEXT_LENGTH:
                return self._reject("text_too_long")
            interval = params.get("interval", 0.0)
            if (
                not isinstance(interval, (int, float))
                or isinstance(interval, bool)
                or interval < 0
                or interval > 1.0
            ):
                return self._reject("bad_interval")

        elif action == "key":
            key = params.get("key")
            if not isinstance(key, str) or not key:
                return self._reject("missing_key")
            if len(key) > 20:
                return self._reject("bad_key")
            presses = params.get("presses", 1)
            if not isinstance(presses, int) or isinstance(presses, bool) or presses < 1 or presses > 20:
                return self._reject("bad_presses")

        elif action == "scroll":
            amount = params.get("amount")
            if not isinstance(amount, (int, float)) or isinstance(amount, bool):
                return self._reject("bad_scroll_amount")
            if abs(amount) > MAX_SCROLL_AMOUNT:
                return self._reject("scroll_too_large")
            if ("x" in params) != ("y" in params):
                return self._reject("missing_coordinates")

        elif action == "wait":
            seconds = params.get("seconds", 0.1)
            if (
                not isinstance(seconds, (int, float))
                or isinstance(seconds, bool)
                or seconds < 0
                or seconds > MAX_WAIT_SECONDS
            ):
                return self._reject("bad_wait_seconds")

        return ValidationResult(True, "valid")

    def time_until_allowed(self) -> float:
        """Seconds to wait before the next action is allowed."""
        remaining = self.min_interval - (time.monotonic() - self._last_action_time)
        return max(0.0, remaining)

    def allow_rate(self) -> ValidationResult:
        """Rate limit check. Call right before running a valid command."""
        now = time.monotonic()
        if now - self._last_action_time < self.min_interval:
            return self._reject("rate_limited")
        self._last_action_time = now
        return ValidationResult(True, "ok")
