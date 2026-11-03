"""Screen observation loop - captures and processes screen frames."""

import asyncio
import logging
import time
import base64
from io import BytesIO
from typing import Optional

import mss
from PIL import Image
import imagehash

from ..core.buffers import FrameBuffer, Frame
from ..core.events import StateChangeEvent
from ..core.config import PerceptionConfig

logger = logging.getLogger(__name__)


class ScreenObserver:
    """
    Continuously captures screen at high FPS.
    Only sends frames to inference when significant changes detected.
    """
    
    def __init__(
        self,
        frame_buffer: FrameBuffer,
        state_changed: StateChangeEvent,
        config: PerceptionConfig
    ):
        self.frame_buffer = frame_buffer
        self.state_changed = state_changed
        self.config = config
        
        self.last_hash: Optional[str] = None
        self.last_inference_time: float = 0
        
        # Metrics
        self.frames_captured = 0
        self.frames_processed = 0
        self.frames_dropped = 0
        
        logger.info(f"ScreenObserver initialized (target: {config.screen_fps} FPS)")
    
    async def observe_loop(self, running_flag):
        """
        Main observation loop.
        Captures screen continuously at target FPS.
        """
        frame_interval = 1.0 / self.config.screen_fps
        is_running = running_flag if callable(running_flag) else (lambda: running_flag)

        while is_running():
            start_time = time.perf_counter()
            
            try:
                # Capture screen
                screenshot = await self._capture_screen()
                self.frames_captured += 1
                
                # Compute perceptual hash
                current_hash = self._compute_hash(screenshot)
                
                # Check if should process this frame
                should_process = self._should_process_frame(current_hash)
                
                if should_process:
                    # Prepare and buffer frame
                    frame = await self._prepare_frame(screenshot, current_hash)
                    await self.frame_buffer.put(frame)
                    
                    # Signal state change
                    self.state_changed.set()
                    
                    self.last_hash = current_hash
                    self.last_inference_time = time.perf_counter()
                    self.frames_processed += 1
                    
                    logger.debug(f"Frame processed: {frame.id[:8]}...")
                else:
                    self.frames_dropped += 1
                
                # Maintain target FPS
                elapsed = time.perf_counter() - start_time
                sleep_time = max(0, frame_interval - elapsed)
                await asyncio.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Error in observe loop: {e}", exc_info=True)
                await asyncio.sleep(1.0)
        
        logger.info(f"OBSERVE loop stopped. Stats: captured={self.frames_captured}, "
                   f"processed={self.frames_processed}, dropped={self.frames_dropped}")
    
    async def _capture_screen(self) -> Image.Image:
        """Capture screen using mss."""
        # Run in executor to avoid blocking
        loop = asyncio.get_event_loop()
        screenshot = await loop.run_in_executor(
            None,
            self._capture_screen_sync
        )
        return screenshot
    
    def _capture_screen_sync(self) -> Image.Image:
        """Synchronous screen capture.

        mss objects are thread-local, so create one per capture. This keeps
        capture safe when it runs in a worker thread.
        """
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            screenshot = sct.grab(monitor)
            img = Image.frombytes(
                'RGB',
                (screenshot.width, screenshot.height),
                screenshot.rgb
            )

        # Resize for efficiency (1280x720 is good balance)
        img.thumbnail((1280, 720), Image.Resampling.LANCZOS)

        return img
    
    def _compute_hash(self, image: Image.Image) -> str:
        """Compute perceptual hash of image."""
        return str(imagehash.phash(image))
    
    def _should_process_frame(self, current_hash: str) -> bool:
        """
        Decide if frame should be processed.
        
        Criteria:
        1. Significant visual change (hash distance > threshold)
        2. Enough time passed since last inference (rate limiting)
        """
        # First frame always processed
        if self.last_hash is None:
            return True
        
        # Check hash distance
        hash_distance = self._hash_distance(current_hash, self.last_hash)
        if hash_distance < self.config.change_threshold:
            return False  # Not enough change
        
        # Check rate limiting
        time_since_inference = time.perf_counter() - self.last_inference_time
        if time_since_inference < self.config.min_inference_interval:
            return False  # Too soon
        
        return True
    
    def _hash_distance(self, hash1: str, hash2: str) -> int:
        """Calculate Hamming distance between two hashes."""
        h1 = imagehash.hex_to_hash(hash1)
        h2 = imagehash.hex_to_hash(hash2)
        return h1 - h2
    
    async def _prepare_frame(self, image: Image.Image, img_hash: str) -> Frame:
        """Prepare frame for buffering."""
        # Compress image to bytes
        buffer = BytesIO()
        image.save(buffer, format='PNG', optimize=True)
        image_bytes = buffer.getvalue()
        
        # Create frame object
        frame = Frame(
            image=image_bytes,
            timestamp=time.time(),
            hash=img_hash,
            width=image.width,
            height=image.height,
            metadata={
                "size_bytes": len(image_bytes),
                "format": "PNG"
            }
        )
        
        return frame
    
    def get_metrics(self) -> dict:
        """Get observation metrics."""
        total = self.frames_captured
        if total == 0:
            return {}
        
        return {
            "frames_captured": self.frames_captured,
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
            "process_rate": self.frames_processed / total,
            "drop_rate": self.frames_dropped / total,
        }
