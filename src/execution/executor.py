"""Action executor - the EXECUTE loop.

Takes commands from the action queue, validates them, checks staleness,
then runs the action immediately.
"""

import asyncio
import logging
import time
from typing import Optional

from ..core.buffers import ActionQueue, Command, FrameBuffer
from ..core.config import ExecutionConfig
from .actions import ActionRunner
from .staleness import StalenessDetector
from .validators import CommandValidator, get_coordinates

logger = logging.getLogger(__name__)


class ActionExecutor:
    """Consumes the action queue and runs valid, fresh commands."""

    def __init__(
        self,
        action_queue: ActionQueue,
        frame_buffer: FrameBuffer,
        config: ExecutionConfig,
        runner: Optional[ActionRunner] = None,
        validator: Optional[CommandValidator] = None,
        staleness_detector: Optional[StalenessDetector] = None,
    ):
        self.action_queue = action_queue
        self.frame_buffer = frame_buffer
        self.config = config

        self.runner = runner or ActionRunner()
        self.validator = validator or CommandValidator(
            config,
            screen_size_provider=self._screen_size_sync,
        )
        self.staleness_detector = staleness_detector or StalenessDetector(
            frame_buffer, config
        )

        # Metrics
        self.commands_received = 0
        self.validation_failures = 0
        self.stale_commands = 0
        self.successful_actions = 0
        self.execution_failures = 0
        self.executed: list = []  # last executed commands (for UI / logs)
        self.recent_drops: list = []  # last dropped commands (for UI / logs)
        self._max_history = 50

        logger.info("ActionExecutor initialized")

    def _screen_size_sync(self):
        """Blocking screen size lookup, used by the validator once."""
        runner = self.runner
        pg = runner._pg()
        size = pg.size()
        return int(size[0]), int(size[1])

    async def execute_loop(self, running_flag):
        """Main execution loop. Runs until running_flag is False."""
        logger.info("EXECUTE loop started")
        is_running = running_flag if callable(running_flag) else (lambda: running_flag)

        while is_running():
            try:
                command = await asyncio.wait_for(self.action_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Error reading action queue: {e}", exc_info=True)
                await asyncio.sleep(0.1)
                continue

            try:
                await self.process_command(command)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Unexpected error: {e}", exc_info=True)

        logger.info(
            f"EXECUTE loop stopped. Stats: received={self.commands_received}, "
            f"executed={self.successful_actions}, stale={self.stale_commands}, "
            f"invalid={self.validation_failures}, failed={self.execution_failures}"
        )

    async def process_command(self, command: Command) -> bool:
        """Validate, check staleness and run one command.

        Returns True if the action ran, False if it was dropped or failed.
        """
        self.commands_received += 1
        start = time.perf_counter()

        # 1. Validation (safety, parameters, bounds)
        result = self.validator.validate(command)
        if not result.valid:
            self.validation_failures += 1
            logger.info(f"Dropped invalid command: {result.reason}")
            self._remember_drop(command, result.reason)
            return False

        # 2. Staleness (frame changed, too old, target region changed)
        stale = await self.staleness_detector.check(command)
        if stale.stale:
            self.stale_commands += 1
            logger.info(f"Dropped stale command: {stale.reason}")
            self._remember_drop(command, f"stale:{stale.code}")
            return False

        # 3. Rate limit (only commands that would really run). Wait for the
        # next slot instead of dropping steps that streamed in together.
        wait = self.validator.time_until_allowed()
        if wait > 0:
            await asyncio.sleep(wait)
        rate = self.validator.allow_rate()
        if not rate.valid:
            self.validation_failures += 1
            logger.info(f"Dropped command: {rate.reason}")
            self._remember_drop(command, rate.reason)
            return False

        # 4. Execute
        try:
            await self._execute_async(command)
            self.successful_actions += 1
            elapsed = time.perf_counter() - start
            logger.info(
                f"Executed {command.action} in {elapsed * 1000:.1f}ms "
                f"(confidence {command.confidence:.2f})"
            )
            self._remember_executed(command, elapsed)
            return True
        except Exception as e:
            self.execution_failures += 1
            logger.error(f"Execution failed for {command.action}: {e}", exc_info=True)
            self._remember_drop(command, f"execution_error:{type(e).__name__}")
            return False

    async def _execute_async(self, command: Command):
        """Map a command to an ActionRunner call."""
        action = command.action
        params = command.parameters or {}

        if action in ("click", "double_click", "right_click", "move"):
            x, y = get_coordinates(command)
            if action == "click":
                await self.runner.click(
                    x,
                    y,
                    button=params.get("button", "left"),
                    clicks=params.get("clicks", 1),
                )
            elif action == "double_click":
                await self.runner.double_click(x, y, button=params.get("button", "left"))
            elif action == "right_click":
                await self.runner.right_click(x, y)
            else:
                await self.runner.move(x, y, duration=params.get("duration", 0.0))

        elif action == "type":
            await self.runner.type_text(
                params["text"], interval=params.get("interval", 0.0)
            )

        elif action == "key":
            await self.runner.press_key(
                params["key"],
                presses=params.get("presses", 1),
                interval=params.get("interval", 0.0),
            )

        elif action == "scroll":
            x = params.get("x")
            y = params.get("y")
            await self.runner.scroll(
                params["amount"],
                x=int(x) if x is not None else None,
                y=int(y) if y is not None else None,
            )

        elif action == "wait":
            await self.runner.wait(params.get("seconds", 0.1))

        else:
            raise ValueError(f"Unknown action: {action}")

    def _remember_executed(self, command: Command, elapsed: float):
        self.executed.append(
            {
                "id": command.id,
                "action": command.action,
                "parameters": command.parameters,
                "confidence": command.confidence,
                "duration_ms": round(elapsed * 1000, 2),
                "timestamp": command.timestamp,
            }
        )
        if len(self.executed) > self._max_history:
            self.executed.pop(0)

    def _remember_drop(self, command: Command, reason: str):
        self.recent_drops.append(
            {
                "id": getattr(command, "id", None),
                "action": getattr(command, "action", None),
                "reason": reason,
                "timestamp": time.time(),
            }
        )
        if len(self.recent_drops) > self._max_history:
            self.recent_drops.pop(0)

    def get_metrics(self) -> dict:
        """Get execution metrics."""
        return {
            "commands_received": self.commands_received,
            "successful_actions": self.successful_actions,
            "validation_failures": self.validation_failures,
            "stale_commands": self.stale_commands,
            "execution_failures": self.execution_failures,
            "staleness": self.staleness_detector.get_metrics(),
            "validator_rejections": dict(self.validator.rejection_reasons),
        }
