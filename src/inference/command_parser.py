"""Command parser - extracts complete JSON commands from a stream.

The model streams JSON objects as text. This parser scans the growing
buffer and returns each command as soon as its closing brace arrives,
so the executor can start before the model finishes.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from ..core.buffers import Command

logger = logging.getLogger(__name__)

# Actions that the agent can use.
KNOWN_ACTIONS = {
    "click",
    "double_click",
    "right_click",
    "move",
    "type",
    "key",
    "scroll",
    "wait",
    "done",
}

# Top-level keys that belong inside command.parameters.
PARAM_KEYS = {
    "coordinates",
    "x",
    "y",
    "text",
    "key",
    "amount",
    "seconds",
    "button",
    "clicks",
    "interval",
    "presses",
    "duration",
}


def _to_number(value: Any) -> Optional[float]:
    """Pull one number out of a value. Small models send lists or strings."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip().rstrip("px").rstrip("%").strip()
        try:
            return float(text) if "." in text else int(text)
        except ValueError:
            return None
    if isinstance(value, (list, tuple)):
        for item in value:
            num = _to_number(item)
            if num is not None:
                return num
    if isinstance(value, dict):
        for key in ("value", "x", "y", "position", "coord"):
            if key in value:
                num = _to_number(value[key])
                if num is not None:
                    return num
    return None


def _normalize_coordinates(value: Any) -> Optional[Dict[str, Any]]:
    """Accept {"x":, "y":}, [x, y] or sloppy variants; return {"x":, "y":}."""
    if isinstance(value, dict):
        x = _to_number(value.get("x"))
        y = _to_number(value.get("y"))
        if x is not None and y is not None:
            return {"x": x, "y": y}
        # Broken form: {"x": [x, y]} with no y key.
        if y is None and isinstance(value.get("x"), (list, tuple)) and len(value["x"]) >= 2:
            x2 = _to_number(value["x"][0])
            y2 = _to_number(value["x"][1])
            if x2 is not None and y2 is not None:
                return {"x": x2, "y": y2}
        return None
    if isinstance(value, (list, tuple)) and len(value) == 2:
        x = _to_number(value[0])
        y = _to_number(value[1])
        if x is not None and y is not None:
            return {"x": x, "y": y}
    return None


def _coerce_confidence(value: Any, default: float = 0.8) -> float:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return default
    if conf != conf:  # NaN
        return default
    return max(0.0, min(1.0, conf))


class CommandParser:
    """Incremental parser for streamed JSON commands."""

    def __init__(self):
        self._text = ""
        self._scan_pos = 0

    def reset(self):
        """Start a new response stream."""
        self._text = ""
        self._scan_pos = 0

    def feed(self, chunk: str) -> List[Command]:
        """Add a streamed chunk and return new complete commands."""
        if not chunk:
            return []
        self._text += chunk
        return self._scan()

    def extract_commands(self, text: str) -> List[Command]:
        """Parse complete commands from the full response text so far.

        Safe to call with the whole accumulated text on every chunk:
        only new objects since the last call are returned.
        """
        if not text:
            return []
        if text.startswith(self._text):
            self._text = text
        else:
            # A new response started without reset().
            self.reset()
            self._text = text
        return self._scan()

    @staticmethod
    def _find_matching(text: str, start: int) -> Optional[int]:
        """Return the index of the '}' that closes the '{' at start.

        Returns None if the object is not complete yet. Strings and escapes
        are respected.
        """
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return i
        return None

    def _scan(self) -> List[Command]:
        """Find balanced {...} objects from the scan position onward."""
        commands: List[Command] = []
        text = self._text
        pos = self._scan_pos

        while True:
            start = text.find("{", pos)
            if start == -1:
                break
            end = self._find_matching(text, start)
            if end is None:
                # This object is not complete yet (or it is junk). Look for a
                # complete command further on, but keep the cursor at the
                # incomplete start so it can still be parsed next time.
                nxt = text.find("{", start + 1)
                if nxt == -1:
                    break
                nxt_end = self._find_matching(text, nxt)
                if nxt_end is None:
                    break
                command = self._parse_object(text[nxt: nxt_end + 1])
                if command is not None:
                    commands.append(command)
                    pos = nxt_end + 1
                    self._scan_pos = pos
                else:
                    break
                continue

            command = self._parse_object(text[start: end + 1])
            if command is not None:
                commands.append(command)
            pos = end + 1
            self._scan_pos = pos

        return commands

    @staticmethod
    def _repair_json(raw: str) -> Optional[Dict[str, Any]]:
        """Try small fixes for common tiny-model JSON errors."""
        import re

        fixed = raw
        # Remove markdown fences and trailing commas.
        fixed = fixed.replace("```json", "").replace("```", "")
        fixed = re.sub(r",\s*([}\]])$", r"\1", fixed)
        fixed = fixed.replace("'", '"')
        for candidate in (fixed, fixed.replace("\n", " ")):
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
        return None

    def _parse_object(self, raw: str) -> Optional[Command]:
        """Turn one JSON object into a Command."""
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = self._repair_json(raw)
            if obj is None:
                logger.debug(f"Ignoring invalid JSON object: {raw[:80]}")
                return None
        if not isinstance(obj, dict):
            return None

        action = obj.get("action")
        if not isinstance(action, str) or not action:
            return None
        action = action.strip().lower()
        if action == "type_text":
            action = "type"
        if action not in KNOWN_ACTIONS:
            logger.debug(f"Ignoring unknown action: {action}")
            return None

        params = obj.get("parameters")
        if not isinstance(params, dict):
            params = {}
        else:
            params = dict(params)

        # Merge top-level parameter keys into params.
        for key in PARAM_KEYS:
            if key in obj and key not in params:
                params[key] = obj[key]

        # Normalize coordinates into {"x": .., "y": ..}.
        if "coordinates" in params:
            coords = _normalize_coordinates(params["coordinates"])
            if coords is not None:
                params["coordinates"] = coords
            else:
                params.pop("coordinates", None)
        elif "x" in params and "y" in params:
            norm = _normalize_coordinates(
                {"x": params.pop("x"), "y": params.pop("y")}
            )
            if norm is not None:
                params["coordinates"] = norm

        confidence = _coerce_confidence(obj.get("confidence", 0.8))
        expected_region_hash = obj.get("expected_region_hash", "")
        if not isinstance(expected_region_hash, str):
            expected_region_hash = ""

        metadata: Dict[str, Any] = {}
        if isinstance(obj.get("reason"), str):
            metadata["reason"] = obj["reason"]

        return Command(
            action=action,
            parameters=params,
            confidence=confidence,
            expected_region_hash=expected_region_hash,
            metadata=metadata,
        )
