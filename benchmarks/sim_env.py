"""Simulated screen, vision model and action runner for headless benchmarks.

No display, microphone or API key is needed. Delay values follow the plan's
numbers: a sequential cycle takes about capture(200ms) + model(800ms) +
parse(50ms) + action(50ms).
"""

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Dict, List, Optional, Set, Tuple

import imagehash
from PIL import Image, ImageDraw

from src.core.buffers import Frame
from src.execution.actions import ActionRunner
from src.execution.validators import get_coordinates

# Latency model (seconds)
FIRST_TOKEN_DELAY = 0.25  # streaming: time to first token
CHUNK_DELAY = 0.012  # streaming: delay per chunk
CHUNK_SIZE = 6  # characters per chunk
FULL_RESPONSE_DELAY = 0.80  # non-streaming: full response
CAPTURE_DELAY = 0.20  # sequential capture
PARSE_DELAY = 0.05  # sequential parse

SCREEN_W, SCREEN_H = 800, 600

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}


@dataclass
class Event:
    """One voice transcript event."""

    delay: float  # seconds after the previous event
    text: str
    is_final: bool = True


class SimScene:
    """A small fake UI with clickable targets and simple state."""

    def __init__(
        self,
        name: str,
        targets: Dict[str, Tuple[int, int, int, int, str, str]],
        aliases: Dict[str, str],
    ):
        self.name = name
        self.width = SCREEN_W
        self.height = SCREEN_H
        self.targets = targets  # name -> (x, y, w, h, color, label)
        self.aliases = aliases  # keyword -> target name
        self._version = 0
        self.state = self._fresh_state()

    def _fresh_state(self) -> dict:
        return {
            "clicked": set(),
            "typed": [],
            "keys": [],
            "counter": 0,
        }

    def reset(self):
        self._version += 1
        self.state = self._fresh_state()

    def bump_version(self):
        self._version += 1

    @property
    def version(self) -> int:
        return self._version

    def center(self, name: str) -> Tuple[int, int]:
        x, y, w, h, _, _ = self.targets[name]
        return x + w // 2, y + h // 2

    def target_at(self, x: int, y: int) -> Optional[str]:
        for name, (tx, ty, tw, th, _, _) in self.targets.items():
            if tx <= x < tx + tw and ty <= y < ty + th:
                return name
        return None

    def click(self, x: int, y: int, clicks: int = 1) -> bool:
        name = self.target_at(x, y)
        if name is None:
            return False
        self.state["clicked"].add(name)
        if name == "increment":
            self.state["counter"] += clicks
        self.bump_version()
        return True

    def type_text(self, text: str):
        self.state["typed"].append(text)
        self.bump_version()

    def press_key(self, key: str):
        self.state["keys"].append(key.lower())
        self.bump_version()

    def render(self) -> Image.Image:
        """Draw the scene: targets plus a status line for typed text/counter."""
        img = Image.new("RGB", (self.width, self.height), "#f4f4f4")
        d = ImageDraw.Draw(img)
        d.text((20, 15), f"Simulated app: {self.name}", fill="#222")
        for name, (x, y, w, h, color, label) in self.targets.items():
            d.rectangle([x, y, x + w, y + h], fill=color, outline="#333")
            d.text((x + 6, y + 6), label, fill="#111")
        typed = " | ".join(self.state["typed"])
        d.text((20, 520), f"typed: {typed}  counter: {self.state['counter']}", fill="#222")
        d.text(
            (20, 545),
            f"clicked: {', '.join(sorted(self.state['clicked']))}  keys: {', '.join(self.state['keys'])}",
            fill="#222",
        )
        return img

    def make_frame(self, frame_id: Optional[str] = None) -> Frame:
        img = self.render()
        buf = BytesIO()
        img.save(buf, format="PNG")
        return Frame(
            id=frame_id or f"frame-{self._version}-{time.time_ns()}",
            image=buf.getvalue(),
            timestamp=time.time(),
            hash=str(imagehash.phash(img)),
            width=img.width,
            height=img.height,
        )


def make_scene(name: str) -> SimScene:
    """Create one of the benchmark scenes."""
    if name == "buttons":
        return SimScene(
            "buttons",
            {
                "red": (150, 260, 120, 60, "#d9534f", "Red"),
                "blue": (480, 260, 120, 60, "#337ab7", "Blue"),
                "submit": (340, 430, 140, 60, "#5cb85c", "Submit"),
                "ok": (100, 100, 100, 50, "#888888", "OK"),
                "search": (650, 60, 110, 50, "#5bc0de", "Search"),
            },
            {
                "red": "red",
                "blue": "blue",
                "submit": "submit",
                "ok": "ok",
                "search": "search",
            },
        )
    if name == "form":
        return SimScene(
            "form",
            {"field": (250, 220, 300, 50, "#ffffff", "Name field")},
            {"name field": "field", "field": "field", "box": "field"},
        )
    if name == "browser":
        return SimScene(
            "browser",
            {"search_box": (200, 60, 400, 45, "#ffffff", "Search box")},
            {"search box": "search_box", "search bar": "search_box", "search": "search_box"},
        )
    if name == "notification":
        return SimScene(
            "notification",
            {"notif": (560, 70, 200, 50, "#f0ad4e", "New notification")},
            {"notification": "notif", "notif": "notif"},
        )
    if name == "counter":
        return SimScene(
            "counter",
            {"increment": (350, 280, 120, 60, "#39c", "Increment")},
            {"increment": "increment"},
        )
    if name == "tiny":
        return SimScene(
            "tiny",
            {"tiny": (395, 395, 10, 10, "#c33", "")},
            {"tiny": "tiny"},
        )
    if name == "windows":
        return SimScene(
            "windows",
            {"notepad": (120, 120, 180, 120, "#eef", "Notepad")},
            {"notepad": "notepad"},
        )
    if name == "dialog":
        return SimScene(
            "dialog",
            {"ok": (350, 300, 100, 50, "#5cb85c", "OK")},
            {"ok": "ok"},
        )
    if name == "static":
        return SimScene("static", {}, {})
    raise ValueError(f"Unknown scene: {name}")


class SimulatedModelClient:
    """Fake vision model. Reads the intent text and the scene state."""

    def __init__(
        self,
        scene: SimScene,
        first_token_delay: float = FIRST_TOKEN_DELAY,
        chunk_delay: float = CHUNK_DELAY,
        chunk_size: int = CHUNK_SIZE,
        full_delay: float = FULL_RESPONSE_DELAY,
        use_cache: bool = True,
    ):
        self.scene = scene
        self.first_token_delay = first_token_delay
        self.chunk_delay = chunk_delay
        self.chunk_size = chunk_size
        self.full_delay = full_delay
        self.use_cache = use_cache

    def _find_target(self, text: str) -> Optional[str]:
        """Pick the target whose alias appears last in the text."""
        best_pos = -1
        best_target = None
        for keyword, target in self.scene.aliases.items():
            pos = text.rfind(keyword)
            if pos > best_pos:
                best_pos = pos
                best_target = target
        return best_target

    def _click_action(self, target: str, clicks: int = 1) -> dict:
        x, y = self.scene.center(target)
        action = {
            "action": "click",
            "coordinates": {"x": x, "y": y},
            "confidence": 0.95,
        }
        if clicks > 1:
            action["clicks"] = clicks
        return action

    def plan_actions(self, intent_text: str) -> List[dict]:
        """Return actions for the intent, or [] if the goal is already met."""
        raw = intent_text or ""
        text = raw.lower()
        state = self.scene.state
        target = self._find_target(text)

        # Keep the original case of typed text; match keywords on lower case.
        match = re.search(r"'([^']*)'", raw)
        typed = match.group(1) if match else None

        clicks = 1
        tm = re.search(r"\b(three|two|one|four|five|\d+)\s+times\b", text)
        if tm:
            token = tm.group(1)
            clicks = int(token) if token.isdigit() else NUM_WORDS.get(token, 1)

        actions: List[dict] = []

        if target == "increment":
            if state["counter"] >= clicks:
                return []
            return [self._click_action(target, clicks)]

        if typed is not None:
            if target is not None and target not in state["clicked"]:
                actions.append(self._click_action(target))
            if typed not in state["typed"]:
                actions.append({"action": "type", "text": typed, "confidence": 0.9})
            elif not actions and not text.strip().startswith("search"):
                return []
            if text.strip().startswith("search") and "enter" not in state["keys"]:
                actions.append({"action": "key", "key": "enter", "confidence": 0.9})
            return actions

        if target is not None:
            if target in state["clicked"]:
                return []
            return [self._click_action(target)]

        return []

    def response_text(self, intent_text: str) -> str:
        actions = self.plan_actions(intent_text)
        if not actions:
            return json.dumps({"action": "done", "confidence": 0.9})
        return "\n".join(json.dumps(a) for a in actions)

    async def stream_inference(self, frame: Frame, intent_text: str):
        """Stream the response as small text chunks."""
        text = self.response_text(intent_text)
        await asyncio.sleep(self.first_token_delay)
        for i in range(0, len(text), self.chunk_size):
            await asyncio.sleep(self.chunk_delay)
            yield text[i: i + self.chunk_size]

    async def complete(self, frame: Optional[Frame], intent_text: str) -> str:
        """Non-streaming response (sequential agent)."""
        await asyncio.sleep(self.full_delay)
        return self.response_text(intent_text)


class SimulatedActionRunner(ActionRunner):
    """Action runner that changes the SimScene instead of the real screen."""

    def __init__(
        self,
        scene: SimScene,
        click_delay: float = 0.05,
        type_delay: float = 0.02,
        fail_first_click: bool = False,
    ):
        super().__init__()
        self.scene = scene
        self.click_delay = click_delay
        self.type_delay = type_delay
        self.fail_first_click = fail_first_click
        self._failed_once = False
        self.calls: List[tuple] = []
        self.action_times: List[float] = []

    async def click(self, x: int, y: int, button: str = "left", clicks: int = 1):
        await asyncio.sleep(self.click_delay)
        if self.fail_first_click and not self._failed_once and self.scene.target_at(x, y):
            self._failed_once = True
            raise RuntimeError("simulated click failure")
        hit = self.scene.click(x, y, clicks)
        self.calls.append(("click", x, y, button, clicks, hit))
        self.action_times.append(time.time())

    async def type_text(self, text: str, interval: float = 0.0):
        await asyncio.sleep(self.type_delay)
        self.scene.type_text(text)
        self.calls.append(("type", text))
        self.action_times.append(time.time())

    async def press_key(self, key: str, presses: int = 1, interval: float = 0.0):
        await asyncio.sleep(self.type_delay)
        if not (self.fail_first_click and self._failed_once):
            self.scene.press_key(key)
        self.calls.append(("key", key, presses))
        self.action_times.append(time.time())

    async def wait(self, seconds: float):
        await asyncio.sleep(seconds)


async def execute_command(runner: SimulatedActionRunner, command) -> None:
    """Run one parsed Command on the simulated runner."""
    action = command.action
    params = command.parameters or {}
    if action in ("click", "double_click", "right_click", "move"):
        coords = get_coordinates(command)
        if coords is None:
            return  # model gave no usable coordinates; do nothing
        x, y = coords
        if action == "click":
            await runner.click(x, y, button=params.get("button", "left"), clicks=params.get("clicks", 1))
        elif action == "double_click":
            await runner.click(x, y, clicks=2)
        elif action == "right_click":
            await runner.click(x, y, button="right")
        else:
            await runner.move(x, y)
    elif action == "type":
        await runner.type_text(params.get("text", ""))
    elif action == "key":
        await runner.press_key(params.get("key", "enter"))
    elif action == "scroll":
        await runner.scroll(params.get("amount", 0))
    elif action == "wait":
        await runner.wait(params.get("seconds", 0.1))
