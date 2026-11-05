"""Local speech-to-text with faster-whisper. No API key or network is needed after the model is cached."""

import asyncio
import importlib
import logging
import os
import sys
import types
from typing import Tuple

logger = logging.getLogger(__name__)


def _ensure_pkg_resources():
    """ctranslate2 on Windows imports pkg_resources. Provide a small shim if setuptools dropped it."""
    try:
        import pkg_resources  # noqa: F401
        return
    except Exception:
        pass

    shim = types.ModuleType("pkg_resources")

    def resource_filename(name: str, path: str) -> str:
        mod = importlib.import_module(name)
        return os.path.join(os.path.dirname(mod.__file__), path)

    shim.resource_filename = resource_filename  # type: ignore[attr-defined]
    sys.modules["pkg_resources"] = shim


class LocalWhisperSTT:
    """Transcribe short 16-bit PCM speech clips with a local Whisper model."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        model=None,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = model

    def _load_sync(self):
        if self._model is not None:
            return self._model
        _ensure_pkg_resources()
        from faster_whisper import WhisperModel  # type: ignore

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=True,
            )
        except Exception:
            # Model is not in the local cache yet. Download it once.
            logger.info(f"Local STT model '{self.model_size}' not cached, downloading...")
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )
        logger.info(f"Local STT model loaded: {self.model_size} ({self.device}/{self.compute_type})")
        return self._model

    async def load(self):
        """Load the model in a worker thread."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync)

    def transcribe_pcm(self, pcm: bytes, sample_rate: int = 16000) -> Tuple[str, float]:
        """Return (text, confidence) for 16-bit mono PCM audio."""
        import numpy as np

        model = self._load_sync()
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16000 and len(audio) > 0:
            duration = len(audio) / sample_rate
            target_len = int(duration * 16000)
            x_old = np.linspace(0.0, duration, num=len(audio), endpoint=False)
            x_new = np.linspace(0.0, duration, num=target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)

        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=1,
            condition_on_previous_text=False,
            vad_filter=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
        )
        parts = []
        logprobs = []
        for seg in segments:
            # Drop Whisper guesses that look like noise, not speech.
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(getattr(seg, "avg_logprob", -1.0))
            if no_speech > 0.6 or avg_logprob < -1.0:
                continue
            text = (seg.text or "").strip()
            if text:
                parts.append(text)
                logprobs.append(avg_logprob)
        text = " ".join(parts).strip()
        if not text:
            return "", 0.0
        avg = sum(logprobs) / len(logprobs) if logprobs else -1.0
        confidence = max(0.5, min(1.0, float(np.exp(avg))))
        return text, confidence
