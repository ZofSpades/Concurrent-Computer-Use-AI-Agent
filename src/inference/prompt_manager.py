"""Prompt building with prompt caching support."""

import base64
import logging
from typing import Any, Dict, List

from ..core.buffers import Frame
from ..core.config import InferenceConfig

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a computer-use agent. You see a screenshot of the user's screen and a short voice command.

Your job: decide the next single action that moves the task forward.

Rules:
- Reply with JSON objects only. One object per action. Put each object on its own line.
- Do not add any text outside the JSON objects.
- Give coordinates in pixels, based on the screenshot image.
- Use only these actions:
  click, double_click, right_click, move, type, key, scroll, wait
- Command format:
  {"action": "click", "coordinates": {"x": 450, "y": 300}, "confidence": 0.95}
  {"action": "type", "text": "hello world", "confidence": 0.9}
  {"action": "key", "key": "enter", "confidence": 0.9}
  {"action": "scroll", "amount": -3, "confidence": 0.8}
- confidence is a number from 0 to 1.
- If the screen already matches the request, return {"action": "done", "confidence": 0.9}.
- Do not write code. Do not call tools. Do not explain.
"""


def local_system_prompt(relative: bool = True) -> str:
    """Short, strict prompt for a small local vision model."""
    if relative:
        coord_rule = (
            "x and y are single integers from 0 to 1000. "
            "x=0 is the left edge, x=1000 is the right edge. "
            "y=0 is the top edge, y=1000 is the bottom edge."
        )
        click_ex = '{"action": "click", "x": 425, "y": 467, "confidence": 0.95}'
        click3_ex = '{"action": "click", "x": 410, "y": 467, "clicks": 3, "confidence": 0.95}'
    else:
        coord_rule = (
            "x and y are single integers in screen pixels. "
            "Do not use relative 0-1000 values."
        )
        click_ex = '{"action": "click", "x": 340, "y": 280, "confidence": 0.95}'
        click3_ex = '{"action": "click", "x": 340, "y": 280, "clicks": 3, "confidence": 0.95}'
    return f"""You are a computer-use agent. You see a screenshot and a voice command. Reply with the actions that complete the command.

Reply rules:
- Write only JSON objects. One object per line. Write no other text.
- Put x and y at the top level of the object, not inside coordinates.
- x and y must each be ONE integer, not a list and not a string.
- {coord_rule}
- Always point at the CENTRE of the target. For a small target, find the middle of it carefully.
- Put ALL steps in order in ONE reply, one object per line.
- Do not repeat a step that the screenshot shows is already done.
- If the command is already complete, reply: {{"action": "done", "confidence": 0.9}}
- Allowed actions: click, double_click, right_click, move, type, key, scroll, wait, done.

Examples:
{click_ex}
{{"action": "type", "text": "hello world", "confidence": 0.9}}
{{"action": "key", "key": "enter", "confidence": 0.9}}
{click3_ex}

Multi-step examples:
- "Search for 'AI news'": click the search box, then type "AI news", then press "enter". Give 3 lines in that order.
- "Switch to Notepad and type 'test'": click Notepad, then type "test". Give 2 lines in that order.
- "Click increment three times": one click with "clicks": 3.
- "Click the blue button": click the blue button, not the red one.

Do not write code. Do not explain.
"""


def _frame_to_base64(frame: Frame) -> str:
    """Turn frame.image (bytes, data URL or base64) into plain base64."""
    data = frame.image
    if isinstance(data, bytes):
        return base64.b64encode(data).decode("ascii")
    if isinstance(data, str):
        if data.startswith("data:"):
            return data.split(",", 1)[1]
        return data
    return ""


class PromptManager:
    """Builds the system prompt and user messages for the vision model."""

    def __init__(self, config: InferenceConfig):
        self.config = config

    def build_system(self) -> List[Dict[str, Any]]:
        """System blocks. The first block is marked for caching."""
        block: Dict[str, Any] = {"type": "text", "text": SYSTEM_PROMPT}
        if self.config.use_prompt_caching:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]

    def build_messages(self, frame: Frame, intent_text: str) -> List[Dict[str, Any]]:
        """User message with the frame image and the intent."""
        content: List[Dict[str, Any]] = []
        image_b64 = _frame_to_base64(frame) if frame is not None else ""
        if image_b64:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_b64,
                    },
                }
            )
        content.append(
            {
                "type": "text",
                "text": f"User command: {intent_text}\nWhat is the next action?",
            }
        )
        return [{"role": "user", "content": content}]

    def build_user_text(self, frame: Frame, intent_text: str) -> str:
        """Plain text prompt for mock or non-vision clients."""
        size = ""
        if frame is not None and frame.width and frame.height:
            size = f" Screen size: {frame.width}x{frame.height}."
        return f"{intent_text}.{size}"
