"""Main orchestrator for the concurrent AI agent."""

import asyncio
import logging
from typing import Optional

from .buffers import FrameBuffer, IntentBuffer, ActionQueue
from .events import StateChangeEvent
from .config import Config

logger = logging.getLogger(__name__)


class AgentCoordinator:
    """
    Main orchestrator for the concurrent AI agent.
    Manages four concurrent loops and their communication.
    """
    
    def __init__(self, config: Config):
        self.config = config
        self.running = False
        
        # Shared state
        self.frame_buffer = FrameBuffer(maxsize=1)
        self.intent_buffer = IntentBuffer()
        self.action_queue = ActionQueue(maxsize=config.execution.action_queue_size)
        self.state_changed = StateChangeEvent()
        
        # Components (lazy loaded)
        self._screen_observer = None
        self._voice_listener = None
        self._inference_engine = None
        self._action_executor = None
        
        logger.info("AgentCoordinator initialized")
    
    @property
    def screen_observer(self):
        """Lazy load screen observer."""
        if self._screen_observer is None:
            from ..perception.screen_observer import ScreenObserver
            self._screen_observer = ScreenObserver(
                frame_buffer=self.frame_buffer,
                state_changed=self.state_changed,
                config=self.config.perception
            )
        return self._screen_observer
    
    @property
    def voice_listener(self):
        """Lazy load voice listener."""
        if self._voice_listener is None:
            from ..perception.voice_listener import VoiceListener
            self._voice_listener = VoiceListener(
                intent_buffer=self.intent_buffer,
                state_changed=self.state_changed,
                config=self.config.perception,
                api_key=self.config.deepgram_api_key,
                stt_provider=self.config.stt_provider,
                local_model=self.config.local_stt_model,
                local_device=self.config.local_stt_device,
                local_compute_type=self.config.local_stt_compute_type,
            )
        return self._voice_listener
    
    @property
    def inference_engine(self):
        """Lazy load inference engine."""
        if self._inference_engine is None:
            from ..inference.engine import InferenceEngine
            from ..inference.model_client import build_model_client
            self._inference_engine = InferenceEngine(
                frame_buffer=self.frame_buffer,
                intent_buffer=self.intent_buffer,
                action_queue=self.action_queue,
                state_changed=self.state_changed,
                config=self.config.inference,
                api_key=self.config.anthropic_api_key,
                model_client=build_model_client(self.config),
                region_size=self.config.execution.region_size
            )
        return self._inference_engine
    
    @property
    def action_executor(self):
        """Lazy load action executor."""
        if self._action_executor is None:
            from ..execution.executor import ActionExecutor
            self._action_executor = ActionExecutor(
                action_queue=self.action_queue,
                frame_buffer=self.frame_buffer,
                config=self.config.execution
            )
        return self._action_executor
    
    async def start(self):
        """Start all four concurrent loops."""
        if self.running:
            logger.warning("Agent already running")
            return
        
        self.running = True
        logger.info("Starting concurrent agent...")
        
        try:
            # Run all four loops concurrently
            await asyncio.gather(
                self._run_observe_loop(),
                self._run_listen_loop(),
                self._run_infer_loop(),
                self._run_execute_loop(),
                return_exceptions=True
            )
        except Exception as e:
            logger.error(f"Agent crashed: {e}", exc_info=True)
            raise
        finally:
            await self.stop()
    
    async def stop(self):
        """Gracefully stop all loops."""
        if not self.running:
            return
        
        logger.info("Stopping agent...")
        self.running = False
        
        # Wake up waiting loops
        self.state_changed.set()
        
        # Give loops time to clean up
        await asyncio.sleep(0.5)
        
        # Clear buffers
        await self.frame_buffer.clear()
        await self.intent_buffer.clear()
        await self.action_queue.clear()
        
        logger.info("Agent stopped")
    
    async def _run_observe_loop(self):
        """Run the observation loop."""
        try:
            logger.info("OBSERVE loop started")
            await self.screen_observer.observe_loop(lambda: self.running)
        except Exception as e:
            logger.error(f"OBSERVE loop crashed: {e}", exc_info=True)
            raise
    
    async def _run_listen_loop(self):
        """Run the listening loop."""
        try:
            logger.info("LISTEN loop started")
            await self.voice_listener.listen_loop(lambda: self.running)
        except Exception as e:
            logger.error(f"LISTEN loop crashed: {e}", exc_info=True)
            raise
    
    async def _run_infer_loop(self):
        """Run the inference loop."""
        try:
            logger.info("INFER loop started")
            await self.inference_engine.infer_loop(lambda: self.running)
        except Exception as e:
            logger.error(f"INFER loop crashed: {e}", exc_info=True)
            raise
    
    async def _run_execute_loop(self):
        """Run the execution loop."""
        try:
            logger.info("EXECUTE loop started")
            await self.action_executor.execute_loop(lambda: self.running)
        except Exception as e:
            logger.error(f"EXECUTE loop crashed: {e}", exc_info=True)
            raise
    
    def get_status(self) -> dict:
        """Get current agent status."""
        return {
            "running": self.running,
            "queue_size": self.action_queue.qsize(),
            "has_frame": self.frame_buffer.get_nowait() is not None,
            "components": {
                "observer": self._screen_observer is not None,
                "listener": self._voice_listener is not None,
                "inference": self._inference_engine is not None,
                "executor": self._action_executor is not None,
                "model": self._model_label(),
            }
        }

    def _model_label(self) -> Optional[str]:
        """Name of the model client in use, or None before it is loaded."""
        engine = self._inference_engine
        if engine is None:
            return None
        client = getattr(engine, "model_client", None)
        if client is None:
            return None
        # OllamaClient sets model_name; ClaudeClient uses config.model_name.
        return getattr(client, "model_name", None) or getattr(
            getattr(client, "config", None), "model_name", None
        )
