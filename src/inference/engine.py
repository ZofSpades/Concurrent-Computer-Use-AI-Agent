"""Inference engine - coordinates model inference."""

import asyncio
import logging
import time
from typing import Optional

from ..core.buffers import FrameBuffer, IntentBuffer, ActionQueue, Intent
from ..core.events import StateChangeEvent
from ..core.config import InferenceConfig
from .model_client import ClaudeClient
from .command_parser import CommandParser
from .cost_optimizer import CostOptimizer
from .prompt_manager import PromptManager
from ..execution.staleness import decode_image, region_hash
from ..execution.validators import TARGET_ACTIONS, get_coordinates

logger = logging.getLogger(__name__)

# First words of a spoken command. A new phrase only replaces a running
# inference when it starts with one of these. Room noise phrases such as
# "Okay" or "I'm going to..." must not cancel a command that is in flight.
COMMAND_WORDS = {
    "click", "double", "right", "tap", "press", "hold",
    "open", "close", "launch", "start", "run", "switch", "go",
    "type", "write", "enter", "search", "find",
    "scroll", "move", "drag", "select", "choose", "pick",
    "save", "copy", "paste", "delete", "clear", "back", "next",
    "minimize", "maximize", "zoom", "show", "take", "check",
}


# Leading filler words that can come before a command ("No, click the...").
FILLER_WORDS = {
    "no", "nope", "actually", "wait", "sorry", "instead", "um", "uh",
    "oh", "hey", "ok", "okay", "well", "please", "now",
}


def _looks_like_command(text: str) -> bool:
    """Return True when the phrase starts with a command word, after fillers."""
    words = text.strip().lower().split()
    for word in words:
        clean = word.strip(".,!?:;\"'")
        if not clean or clean in FILLER_WORDS:
            continue
        return clean in COMMAND_WORDS
    return False


class InferenceEngine:
    """
    Event-driven inference engine.
    Wakes up when state changes (new frame or intent).
    Streams model responses and queues commands immediately.
    """
    
    def __init__(
        self,
        frame_buffer: FrameBuffer,
        intent_buffer: IntentBuffer,
        action_queue: ActionQueue,
        state_changed: StateChangeEvent,
        config: InferenceConfig,
        api_key: str,
        model_client=None,
        region_size: int = 100
    ):
        self.frame_buffer = frame_buffer
        self.intent_buffer = intent_buffer
        self.action_queue = action_queue
        self.state_changed = state_changed
        self.config = config
        self.region_size = region_size

        self.prompt_manager = PromptManager(config)
        self.model_client = model_client or ClaudeClient(api_key, config, self.prompt_manager)
        self.command_parser = CommandParser()
        self.cost_optimizer = CostOptimizer(config)

        self.current_inference_task: Optional[asyncio.Task] = None
        self.last_intent_version: int = 0
        self.active_intent_text: str = ""
        self.is_busy = False

        # Metrics
        self.inferences_started = 0
        self.inferences_completed = 0
        self.inferences_cancelled = 0
        self.commands_queued = 0
        self.first_command_latencies: list = []
        
        logger.info("InferenceEngine initialized")
    
    @staticmethod
    def _same_text(text_a: str, text_b: str) -> bool:
        """Compare intent texts, ignoring case and extra spaces."""
        return " ".join(text_a.split()).lower() == " ".join(text_b.split()).lower()

    async def infer_loop(self, running_flag):
        """
        Main inference loop.
        Waits for state changes, then runs inference.
        Only one inference runs at a time.
        """
        logger.info("INFER loop started")
        is_running = running_flag if callable(running_flag) else (lambda: running_flag)

        try:
            while is_running():
                try:
                    # Wait for state change
                    await self.state_changed.wait()
                    self.state_changed.clear()
                    if not is_running():
                        break

                    # Get current state
                    intent = await self.intent_buffer.get()
                    frame = await self.frame_buffer.get()

                    # Check if should run inference
                    should_infer, reason = await self.cost_optimizer.should_infer(frame, intent)
                    if not should_infer:
                        logger.debug(f"Skipping inference: {reason}")
                        continue

                    task = self.current_inference_task
                    if task is not None and not task.done():
                        if self._same_text(intent.text, self.active_intent_text):
                            # Same command again (for example, STT repeated a phrase).
                            # Keep the running inference; do not cancel or restart it.
                            self.last_intent_version = intent.version
                            continue
                        if intent.version != self.last_intent_version and _looks_like_command(intent.text):
                            logger.info("New command heard, cancelling previous inference")
                            task.cancel()
                            self.inferences_cancelled += 1
                            self.last_intent_version = intent.version
                            # Give the old call a moment to close before the new one.
                            await asyncio.wait([task], timeout=1.0)
                        else:
                            # Same intent, a new frame, or a noise phrase with no
                            # command. Let the running inference finish.
                            self.last_intent_version = intent.version
                            continue
                    else:
                        self.last_intent_version = intent.version

                    self.active_intent_text = intent.text
                    self.current_inference_task = asyncio.create_task(
                        self._run_inference(frame, intent)
                    )

                except Exception as e:
                    logger.error(f"Error in infer loop: {e}", exc_info=True)
                    await asyncio.sleep(0.5)
        finally:
            # Do not leave a model call running after the loop stops.
            task = self.current_inference_task
            if task is not None and not task.done():
                task.cancel()

        logger.info(f"INFER loop stopped. Stats: started={self.inferences_started}, "
                   f"completed={self.inferences_completed}, cancelled={self.inferences_cancelled}")
    
    async def _run_inference(self, frame, intent: Intent):
        """
        Run a single inference.
        Streams model response and queues commands as they arrive.
        """
        if not frame or not intent.text:
            return
        
        self.is_busy = True
        self.inferences_started += 1
        start_time = time.time()
        
        try:
            logger.info(f"Starting inference: '{intent.text[:50]}...'")

            # Stream inference from model; parser starts from scratch each time
            self.command_parser.reset()
            response_buffer = ""
            image = None
            async for chunk in self.model_client.stream_inference(frame, intent.text):
                # Check if intent changed during streaming. A repeated copy of the
                # same text is not a change: STT can send the same phrase again.
                current_intent = await self.intent_buffer.get()
                if not current_intent.text.strip():
                    logger.info("Intent cleared during streaming, aborting")
                    return
                if not self._same_text(current_intent.text, intent.text) and _looks_like_command(
                    current_intent.text
                ):
                    logger.info("New command during streaming, aborting")
                    return

                # Accumulate response
                response_buffer += chunk

                # Try to parse complete commands
                commands = self.command_parser.extract_commands(response_buffer)

                for command in commands:
                    # Let the client fix model-specific details (e.g. coordinates)
                    transform = getattr(self.model_client, "transform_command", None)
                    if transform is not None:
                        transform(command, frame)

                    # "done" means the screen already matches the request
                    if command.action == "done":
                        logger.info("Model reported done")
                        continue

                    # Enrich command with metadata
                    command.frame_id = frame.id
                    command.timestamp = time.time()

                    # Target region fingerprint for staleness check
                    if command.action in TARGET_ACTIONS and not command.expected_region_hash:
                        coords = get_coordinates(command)
                        if coords is not None:
                            if image is None:
                                image = decode_image(frame)
                            if image is not None:
                                command.expected_region_hash = region_hash(
                                    image, coords[0], coords[1], self.region_size
                                )

                    # Queue command
                    await self.action_queue.put(command)
                    self.commands_queued += 1
                    if not self.first_command_latencies:
                        self.first_command_latencies.append(time.time() - start_time)

                    logger.info(f"Command queued: {command.action} (confidence: {command.confidence:.2f})")
            
            # Mark inference complete
            self.inferences_completed += 1
            elapsed = time.time() - start_time
            
            # Update cost optimizer
            await self.cost_optimizer.record_inference(frame, intent, elapsed)
            
            logger.info(f"Inference completed in {elapsed:.3f}s")
            
        except asyncio.CancelledError:
            logger.info("Inference cancelled")
            raise
        except Exception as e:
            logger.error(f"Inference failed: {e}", exc_info=True)
        finally:
            self.is_busy = False
    
    def get_metrics(self) -> dict:
        """Get inference metrics."""
        first_latencies = self.first_command_latencies
        return {
            "inferences_started": self.inferences_started,
            "inferences_completed": self.inferences_completed,
            "inferences_cancelled": self.inferences_cancelled,
            "commands_queued": self.commands_queued,
            "is_busy": self.is_busy,
            "first_command_latency_ms": (
                round(min(first_latencies) * 1000, 1) if first_latencies else None
            ),
            "cost": self.cost_optimizer.get_metrics(),
        }
