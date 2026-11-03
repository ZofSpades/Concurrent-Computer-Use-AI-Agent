"""Model clients: Claude (cloud) and Ollama (tiny local vision model)."""

import json
import logging
from typing import Any, AsyncIterator, Dict, Optional

from ..core.buffers import Frame
from ..core.config import Config, InferenceConfig
from .prompt_manager import PromptManager, _frame_to_base64, local_system_prompt

logger = logging.getLogger(__name__)


class ClaudeClient:
    """Streams commands from Claude using the Messages API."""

    def __init__(
        self,
        api_key: str,
        config: InferenceConfig,
        prompt_manager: Optional[PromptManager] = None,
    ):
        self.api_key = api_key
        self.config = config
        self.prompt_manager = prompt_manager or PromptManager(config)
        self._client = None
        self.last_usage: Dict[str, Any] = {}

    def _get_client(self):
        """Create the AsyncAnthropic client on first use."""
        if self._client is None:
            if not self.api_key:
                raise RuntimeError(
                    "No Anthropic API key. Set ANTHROPIC_API_KEY in .env."
                )
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(api_key=self.api_key)
        return self._client

    async def stream_inference(self, frame: Frame, intent_text: str) -> AsyncIterator[str]:
        """Yield response text chunks as they stream from the model."""
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": self.config.model_name,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "system": self.prompt_manager.build_system(),
            "messages": self.prompt_manager.build_messages(frame, intent_text),
        }
        try:
            async with client.messages.stream(**kwargs) as stream:
                async for text in stream.text_stream:
                    if text:
                        yield text
                try:
                    final = await stream.get_final_message()
                    self.last_usage = dict(final.usage) if final and final.usage else {}
                except Exception:
                    self.last_usage = {}
        except Exception as e:
            logger.error(f"Model stream failed: {e}")
            raise


class OllamaClient:
    """Streams commands from a small local vision model served by Ollama."""

    def __init__(
        self,
        config: InferenceConfig,
        prompt_manager: Optional[PromptManager] = None,
        base_url: str = "http://127.0.0.1:11434",
        model_name: Optional[str] = None,
    ):
        self.config = config
        self.prompt_manager = prompt_manager or PromptManager(config)
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name or config.model_name
        self.last_usage: Dict[str, Any] = {}

    def uses_relative_coordinates(self) -> bool:
        """Qwen3-VL models give coordinates on a 0-1000 grid, not pixels."""
        return self.model_name.lower().startswith("qwen3-vl")

    def transform_command(self, command, frame: Frame) -> None:
        """Convert model coordinates to screenshot pixels, in place."""
        if not self.uses_relative_coordinates() or frame is None:
            return
        if not frame.width or not frame.height:
            return
        coords = command.parameters.get("coordinates")
        if not isinstance(coords, dict):
            return
        x, y = coords.get("x"), coords.get("y")
        try:
            x_val, y_val = float(x), float(y)
        except (TypeError, ValueError):
            return
        # Only scale values that look like the 0-1000 grid.
        if 0 <= x_val <= 1000 and 0 <= y_val <= 1000:
            coords["x"] = int(round(x_val * (frame.width - 1) / 1000))
            coords["y"] = int(round(y_val * (frame.height - 1) / 1000))

    async def stream_inference(self, frame: Frame, intent_text: str) -> AsyncIterator[str]:
        """Yield response text chunks as they stream from Ollama /api/chat."""
        import httpx

        image_b64 = _frame_to_base64(frame) if frame is not None else ""
        size = ""
        if frame is not None and frame.width and frame.height:
            if self.uses_relative_coordinates():
                # Qwen3-VL answers on a 0-1000 grid; transform_command scales it.
                size = (
                    "Give x and y as single integers from 0 to 1000 "
                    "for the CENTRE of the target.\n"
                )
            else:
                size = (
                    f"Give x as one integer from 0 to {frame.width - 1} and y as one "
                    f"integer from 0 to {frame.height - 1}. Do not use lists or "
                    "relative 0-1000 values.\n"
                )
        user_message: Dict[str, Any] = {
            "role": "user",
            "content": (
                f"{size}User command: {intent_text}\n"
                "Reply with JSON only. Give ALL steps in order, one JSON object per line."
            ),
        }
        if image_b64:
            user_message["images"] = [image_b64]

        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": local_system_prompt(self.uses_relative_coordinates()),
                },
                user_message,
            ],
            "stream": True,
            # Keep the model in memory between calls (avoids ~25s cold starts).
            "keep_alive": "10m",
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        try:
            timeout = httpx.Timeout(120.0, connect=5.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=payload
                ) as resp:
                    if resp.status_code != 200:
                        body = (await resp.aread()).decode("utf-8", "replace")
                        raise RuntimeError(
                            f"Ollama returned {resp.status_code}: {body[:200]}"
                        )
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if data.get("error"):
                            raise RuntimeError(f"Ollama error: {data['error']}")
                        text = (data.get("message") or {}).get("content") or ""
                        if text:
                            yield text
                        if data.get("done"):
                            self.last_usage = {
                                "prompt_eval_count": data.get("prompt_eval_count", 0),
                                "eval_count": data.get("eval_count", 0),
                            }
                            break
        except httpx.ConnectError as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}. Start it with: ollama serve"
            ) from e
        except Exception as e:
            logger.error(f"Local model stream failed: {e}")
            raise


def build_model_client(config: Config, prompt_manager: Optional[PromptManager] = None):
    """Pick the model client for this config.

    MODEL_PROVIDER=auto uses Claude when ANTHROPIC_API_KEY is set,
    otherwise the local Ollama model.
    """
    provider = (config.model_provider or "auto").strip().lower()
    if provider == "auto":
        provider = "anthropic" if config.anthropic_api_key else "ollama"
    pm = prompt_manager or PromptManager(config.inference)
    if provider in ("anthropic", "claude"):
        return ClaudeClient(config.anthropic_api_key, config.inference, pm)
    if provider in ("ollama", "local"):
        return OllamaClient(
            config.inference,
            pm,
            base_url=config.ollama_url,
            model_name=config.local_model,
        )
    raise ValueError(f"Unknown MODEL_PROVIDER: {config.model_provider}")
