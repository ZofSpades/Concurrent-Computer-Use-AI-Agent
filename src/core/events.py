"""Event management for inter-loop coordination."""

import asyncio
from typing import Set


class StateChangeEvent:
    """
    Event that signals state changes to wake up the inference loop.
    Supports multiple waiters.
    """
    
    def __init__(self):
        self._event = asyncio.Event()
        self._waiters: Set[asyncio.Task] = set()
    
    def set(self):
        """Signal that state has changed."""
        self._event.set()
    
    def clear(self):
        """Clear the event."""
        self._event.clear()
    
    async def wait(self):
        """Wait for state change."""
        await self._event.wait()
    
    def is_set(self) -> bool:
        """Check if event is set."""
        return self._event.is_set()


class CancellableEvent:
    """
    Event that can be cancelled, used for inference cancellation.
    """
    
    def __init__(self):
        self._cancelled = False
        self._lock = asyncio.Lock()
    
    async def cancel(self):
        """Cancel the event."""
        async with self._lock:
            self._cancelled = True
    
    async def is_cancelled(self) -> bool:
        """Check if cancelled."""
        async with self._lock:
            return self._cancelled
    
    async def reset(self):
        """Reset cancellation state."""
        async with self._lock:
            self._cancelled = False
