"""Thread-safe buffers for inter-loop communication."""

import asyncio
import time
from typing import Optional, Any, Dict
from dataclasses import dataclass, field
from datetime import datetime
import uuid


@dataclass
class Frame:
    """Represents a captured screen frame."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    image: bytes = b""  # Compressed image (base64 or binary)
    timestamp: float = field(default_factory=time.time)
    hash: str = ""  # Perceptual hash
    width: int = 0
    height: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Intent:
    """Represents user intent."""
    
    text: str
    version: int
    timestamp: float
    confidence: float = 1.0
    is_final: bool = False


@dataclass
class Command:
    """Represents an action command."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    action: str = ""  # "click", "type", "scroll", etc.
    parameters: Dict[str, Any] = field(default_factory=dict)
    frame_id: str = ""
    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.0
    expected_region_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class FrameBuffer:
    """
    Thread-safe buffer that keeps only the latest frame.
    Old frames are automatically discarded.
    """
    
    def __init__(self, maxsize: int = 1):
        self._frame: Optional[Frame] = None
        self._lock = asyncio.Lock()
    
    async def put(self, frame: Frame):
        """Replace current frame with new one."""
        async with self._lock:
            self._frame = frame
    
    async def get(self) -> Optional[Frame]:
        """Get latest frame without removing it."""
        async with self._lock:
            return self._frame
    
    def put_nowait(self, frame: Frame):
        """Non-blocking put (for sync contexts)."""
        self._frame = frame
    
    def get_nowait(self) -> Optional[Frame]:
        """Non-blocking get (for sync contexts)."""
        return self._frame
    
    async def clear(self):
        """Clear the buffer."""
        async with self._lock:
            self._frame = None


class IntentBuffer:
    """
    Thread-safe buffer for user intent.
    Supports versioning to detect interruptions.
    """
    
    def __init__(self):
        self._intent: str = ""
        self._version: int = 0
        self._timestamp: float = 0.0
        self._confidence: float = 0.0
        self._is_final: bool = False
        self._lock = asyncio.Lock()
    
    async def update(self, intent: str, confidence: float = 1.0, is_final: bool = False):
        """Update intent and bump the version.

        A new version is made when the text changes, when the final flag
        changes, or when the user sends the same final command again
        (a repeated command is a new request).
        """
        async with self._lock:
            repeated_final = bool(is_final and self._is_final and intent == self._intent)
            if intent != self._intent or is_final != self._is_final or repeated_final:
                self._intent = intent
                self._version += 1
                self._timestamp = time.time()
                self._confidence = confidence
                self._is_final = is_final
    
    async def get(self) -> Intent:
        """Get current intent object."""
        async with self._lock:
            return Intent(
                text=self._intent,
                version=self._version,
                timestamp=self._timestamp,
                confidence=self._confidence,
                is_final=self._is_final
            )
    
    async def get_text(self) -> str:
        """Get just the intent text."""
        async with self._lock:
            return self._intent
    
    async def get_version(self) -> int:
        """Get current version number."""
        async with self._lock:
            return self._version
    
    async def clear(self):
        """Clear the intent."""
        async with self._lock:
            self._intent = ""
            self._version += 1
            self._timestamp = time.time()
            self._confidence = 0.0
            self._is_final = False


class ActionQueue:
    """Thread-safe queue for action commands."""
    
    def __init__(self, maxsize: int = 10):
        self._queue = asyncio.Queue(maxsize=maxsize)
    
    async def put(self, command: Command):
        """Add command to queue."""
        await self._queue.put(command)
    
    async def get(self) -> Command:
        """Get next command (blocks if empty)."""
        return await self._queue.get()
    
    def qsize(self) -> int:
        """Get current queue size."""
        return self._queue.qsize()
    
    def empty(self) -> bool:
        """Check if queue is empty."""
        return self._queue.empty()
    
    async def clear(self):
        """Clear all pending commands."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
