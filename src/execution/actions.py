"""Low-level action runner for mouse and keyboard automation."""

import asyncio
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class ActionRunner:
    """
    Runs mouse and keyboard actions from a worker thread.

    pyautogui is imported on first use so the rest of the execution
    layer can run (and be tested) without a display or pyautogui installed.
    """

    def __init__(self, pause: float = 0.02, failsafe: bool = True):
        self._pyautogui = None
        self._pause = pause
        self._failsafe = failsafe

    def _pg(self):
        """Import and configure pyautogui lazily."""
        if self._pyautogui is None:
            import pyautogui

            pyautogui.FAILSAFE = self._failsafe
            pyautogui.PAUSE = self._pause
            self._pyautogui = pyautogui
        return self._pyautogui

    async def _run(self, func, *args, **kwargs):
        """Run a blocking pyautogui call in the default executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: func(*args, **kwargs))

    async def click(self, x: int, y: int, button: str = "left", clicks: int = 1):
        pg = self._pg()
        await self._run(pg.click, x, y, clicks=clicks, button=button)

    async def double_click(self, x: int, y: int, button: str = "left"):
        await self.click(x, y, button=button, clicks=2)

    async def right_click(self, x: int, y: int):
        await self.click(x, y, button="right")

    async def move(self, x: int, y: int, duration: float = 0.0):
        pg = self._pg()
        await self._run(pg.moveTo, x, y, duration=duration)

    async def type_text(self, text: str, interval: float = 0.0):
        pg = self._pg()
        await self._run(pg.write, text, interval=interval)

    async def press_key(self, key: str, presses: int = 1, interval: float = 0.0):
        pg = self._pg()
        await self._run(pg.press, key, presses=presses, interval=interval)

    async def scroll(self, amount: int, x: Optional[int] = None, y: Optional[int] = None):
        pg = self._pg()
        if x is not None and y is not None:
            await self._run(pg.moveTo, x, y)
        # pyautogui: positive = scroll up, negative = scroll down
        await self._run(pg.scroll, amount)

    async def wait(self, seconds: float):
        await asyncio.sleep(seconds)

    async def screen_size(self) -> Tuple[int, int]:
        """Return (width, height) of the primary screen."""
        pg = self._pg()
        size = await self._run(pg.size)
        return int(size[0]), int(size[1])
