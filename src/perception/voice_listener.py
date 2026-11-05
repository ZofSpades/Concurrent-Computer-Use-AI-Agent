"""Voice listening loop - captures audio and transcribes it with streaming STT."""

import asyncio
import logging
import time
from collections import deque
from typing import Optional

from ..core.buffers import IntentBuffer
from ..core.events import StateChangeEvent
from ..core.config import PerceptionConfig

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM

# Energy settings for local speech segmentation (16-bit RMS).
SPEECH_RMS_THRESHOLD = 300.0
PRE_ROLL_CHUNKS = 20      # 0.2 s of audio kept before speech starts
END_SILENCE_CHUNKS = 60   # 0.6 s of silence ends a phrase
MIN_SPEECH_CHUNKS = 25    # 0.25 s minimum phrase
MAX_PHRASE_CHUNKS = 1200  # 12 s maximum phrase
# The noise floor adapts to the room, so steady fan or room noise is not speech.
NOISE_WINDOW_CHUNKS = 150  # 1.5 s rolling window of levels
NOISE_FLOOR_PERCENTILE = 20
NOISE_MARGIN = 2.5  # speech must be 2.5x above the noise floor
WARMUP_CHUNKS = 100  # 1 s to learn the noise floor before speech is detected


class SpeechSegmenter:
    """Find speech phrases in a stream of 16-bit PCM chunks."""

    def __init__(
        self,
        rms_threshold: float = SPEECH_RMS_THRESHOLD,
        pre_roll_chunks: int = PRE_ROLL_CHUNKS,
        end_silence_chunks: int = END_SILENCE_CHUNKS,
        min_speech_chunks: int = MIN_SPEECH_CHUNKS,
        max_phrase_chunks: int = MAX_PHRASE_CHUNKS,
        noise_window_chunks: int = NOISE_WINDOW_CHUNKS,
        warmup_chunks: int = WARMUP_CHUNKS,
    ):
        self.rms_threshold = rms_threshold
        self.pre_roll_chunks = pre_roll_chunks
        self.end_silence_chunks = end_silence_chunks
        self.min_speech_chunks = min_speech_chunks
        self.max_phrase_chunks = max_phrase_chunks
        self.noise_window_chunks = noise_window_chunks
        self.warmup_chunks = warmup_chunks
        self._levels = deque(maxlen=noise_window_chunks)
        self._chunks_seen = 0
        self._pre_roll = deque(maxlen=pre_roll_chunks)
        self._phrase = []
        self._in_speech = False
        self._speech_count = 0
        self._silence_count = 0

    @staticmethod
    def _rms(chunk: bytes) -> float:
        import numpy as np

        if not chunk:
            return 0.0
        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0

    @property
    def noise_floor(self) -> float:
        """Low percentile of the recent audio levels (the room noise)."""
        if not self._levels:
            return 0.0
        ordered = sorted(self._levels)
        index = len(ordered) * NOISE_FLOOR_PERCENTILE // 100
        return ordered[min(index, len(ordered) - 1)]

    @property
    def current_threshold(self) -> float:
        return max(self.rms_threshold, self.noise_floor * NOISE_MARGIN)

    def feed(self, chunk: bytes) -> Optional[bytes]:
        """Add one chunk. Return finished phrase PCM, or None."""
        rms = self._rms(chunk)
        self._levels.append(rms)
        self._chunks_seen += 1
        # Stay quiet during warmup so the noise floor can settle.
        if self._chunks_seen <= self.warmup_chunks:
            self._pre_roll.append(chunk)
            return None

        is_speech = rms >= self.current_threshold
        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._phrase = list(self._pre_roll) + [chunk]
                self._pre_roll.clear()
                self._speech_count = 1
                self._silence_count = 0
            else:
                self._pre_roll.append(chunk)
            return None

        self._phrase.append(chunk)
        if is_speech:
            self._speech_count += 1
            self._silence_count = 0
        else:
            self._silence_count += 1

        if self._silence_count >= self.end_silence_chunks or len(self._phrase) >= self.max_phrase_chunks:
            phrase = b"".join(self._phrase)
            speech_count = self._speech_count
            self._reset()
            if speech_count >= self.min_speech_chunks:
                return phrase
        return None

    def _reset(self):
        self._phrase = []
        self._in_speech = False
        self._speech_count = 0
        self._silence_count = 0


class AudioCapture:
    """Microphone capture using pyaudio. Yields small PCM chunks."""

    def __init__(self, config: PerceptionConfig):
        self.config = config
        self._audio = None
        self._stream = None
        self._vad = None
        try:
            import webrtcvad  # type: ignore

            self._vad = webrtcvad.Vad(config.vad_aggressiveness)
        except Exception:
            self._vad = None

    async def start_capture(self):
        """Open the microphone stream."""
        import pyaudio

        self._audio = pyaudio.PyAudio()
        self._stream = self._audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=self.config.audio_chunk_size,
        )
        logger.info("Microphone stream opened")

    async def stop_capture(self):
        """Close the microphone stream."""
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
            if self._audio is not None:
                self._audio.terminate()
        except Exception as e:
            logger.warning(f"Error closing audio: {e}")
        finally:
            self._stream = None
            self._audio = None

    def _read_sync(self) -> bytes:
        return self._stream.read(self.config.audio_chunk_size, exception_on_overflow=False)

    async def read_chunk(self) -> bytes:
        """Read one audio chunk from the microphone."""
        if self._stream is None:
            raise RuntimeError("Audio capture is not started")
        loop = asyncio.get_event_loop()
        chunk = await loop.run_in_executor(None, self._read_sync)
        return chunk

    def is_speech(self, chunk: bytes) -> bool:
        """Voice activity check. Returns True if VAD is not available."""
        if self._vad is None:
            return True
        try:
            return self._vad.is_speech(chunk, SAMPLE_RATE)
        except Exception:
            return True


class StreamingSTT:
    """Streaming speech-to-text using Deepgram live transcription."""

    def __init__(self, api_key: str):
        self.api_key = api_key
        self._client = None
        self._connection = None
        self.results: asyncio.Queue = asyncio.Queue()

    async def start_stream(self, loop=None):
        """Connect to Deepgram and route transcript events to the queue."""
        from deepgram import DeepgramClient, LiveOptions, LiveTranscriptionEvents  # type: ignore

        loop = loop or asyncio.get_event_loop()
        self._client = DeepgramClient(self.api_key)
        self._connection = self._client.listen.live.v("1")

        def _put(data):
            try:
                loop.call_soon_threadsafe(self.results.put_nowait, data)
            except Exception:
                pass

        def on_message(*args, **kwargs):
            _put(kwargs.get("result") or (args[1] if len(args) > 1 else None))

        def on_error(*args, **kwargs):
            error = kwargs.get("error") or (args[1] if len(args) > 1 else "unknown")
            logger.error(f"Deepgram stream error: {error}")

        self._connection.on(LiveTranscriptionEvents.Transcript, on_message)
        self._connection.on(LiveTranscriptionEvents.Error, on_error)

        options = LiveOptions(
            model="nova-2",
            language="en-US",
            encoding="linear16",
            sample_rate=SAMPLE_RATE,
            channels=CHANNELS,
            interim_results=True,
            smart_format=True,
            punctuate=True,
        )
        if not self._connection.start(options):
            raise RuntimeError("Could not start Deepgram live transcription")

    async def send_audio(self, audio_chunk: bytes):
        """Send a PCM chunk to Deepgram."""
        if self._connection is None:
            raise RuntimeError("STT stream is not started")
        self._connection.send(audio_chunk)

    async def receive_transcript(self, timeout: float = 0.2) -> Optional[dict]:
        """Return the next transcript event, or None on timeout."""
        try:
            return await asyncio.wait_for(self.results.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    async def close_stream(self):
        """Close the Deepgram connection."""
        try:
            if self._connection is not None:
                self._connection.finish()
        except Exception as e:
            logger.warning(f"Error closing STT stream: {e}")
        finally:
            self._connection = None
            self._client = None


def _parse_deepgram_result(result: dict):
    """Return (text, is_final, confidence) from a Deepgram result dict."""
    try:
        alt = result["channel"]["alternatives"][0]
        text = (alt.get("transcript") or "").strip()
        confidence = float(alt.get("confidence", 1.0))
        is_final = bool(result.get("is_final") or result.get("speech_final"))
        return text, is_final, confidence
    except Exception:
        return "", False, 0.0


class VoiceListener:
    """
    Continuously listens to audio and transcribes using streaming STT.
    Updates intent buffer in real-time.
    """

    def __init__(
        self,
        intent_buffer: IntentBuffer,
        state_changed: StateChangeEvent,
        config: PerceptionConfig,
        api_key: str = "",
        use_mock: Optional[bool] = None,
        stt_provider: str = "auto",
        local_model: str = "base",
        local_device: str = "cpu",
        local_compute_type: str = "int8",
        stt=None,
    ):
        self.intent_buffer = intent_buffer
        self.state_changed = state_changed
        self.config = config
        self.api_key = api_key
        self.local_model = local_model
        self.local_device = local_device
        self.local_compute_type = local_compute_type
        self._stt = stt
        self.mode = self._resolve_mode(use_mock, stt_provider)
        self.use_mock = self.mode == "mock"

        self.is_listening = False
        self.last_update_time: float = 0
        self.debounce_delay: float = 0.3  # 300ms debounce

        # Metrics
        self.transcripts_received = 0
        self.intents_updated = 0
        self.audio_chunks = 0
        self.speech_chunks = 0

        logger.info(f"VoiceListener initialized ({self.mode} mode)")

    def _resolve_mode(self, use_mock: Optional[bool], provider: str) -> str:
        provider = (provider or "auto").lower()
        if use_mock is True or provider == "mock":
            return "mock"
        if self._stt is not None:
            return "local" if provider not in ("deepgram",) else "deepgram"
        if provider in ("deepgram", "local"):
            return provider
        # auto: Deepgram when a key is set, else the local Whisper model.
        return "deepgram" if self.api_key else "local"

    async def listen_loop(self, running_flag):
        """Main listening loop. Uses mock, Deepgram, or the local Whisper model."""
        if self.mode == "mock":
            await self._mock_loop(running_flag)
        elif self.mode == "deepgram":
            await self._deepgram_loop(running_flag)
        else:
            await self._local_loop(running_flag)

        logger.info(
            f"LISTEN loop stopped. Stats: transcripts={self.transcripts_received}, "
            f"intents={self.intents_updated}"
        )

    async def _mock_loop(self, running_flag):
        """No microphone or STT. Intent comes from process_transcript()."""
        logger.info("LISTEN loop started (mock mode: use POST /intent to send text)")
        is_running = running_flag if callable(running_flag) else (lambda: running_flag)
        self.is_listening = True
        while is_running():
            await asyncio.sleep(0.1)
        self.is_listening = False

    async def _deepgram_loop(self, running_flag):
        """Capture microphone audio and stream it to Deepgram."""
        capture = AudioCapture(self.config)
        stt = StreamingSTT(self.api_key)
        try:
            await capture.start_capture()
            await stt.start_stream()
            self.is_listening = True
            loop = asyncio.get_event_loop()
            is_running = running_flag if callable(running_flag) else (lambda: running_flag)
            while is_running():
                chunk = await capture.read_chunk()
                self.audio_chunks += 1
                if not capture.is_speech(chunk):
                    continue
                self.speech_chunks += 1
                await stt.send_audio(chunk)

                result = await stt.receive_transcript(timeout=0.0)
                while result is not None:
                    await self._handle_result(result)
                    result = await stt.receive_transcript(timeout=0.0)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"LISTEN loop failed, switching to mock mode: {e}", exc_info=True)
            await self._mock_loop(running_flag)
        finally:
            self.is_listening = False
            await stt.close_stream()
            await capture.stop_capture()

    async def _local_loop(self, running_flag):
        """Capture microphone audio and transcribe phrases with the local Whisper model."""
        from .local_stt import LocalWhisperSTT

        capture = AudioCapture(self.config)
        stt = self._stt or LocalWhisperSTT(
            model_size=self.local_model,
            device=self.local_device,
            compute_type=self.local_compute_type,
        )
        segmenter = SpeechSegmenter()
        try:
            await stt.load()
            await capture.start_capture()
            self.is_listening = True
            loop = asyncio.get_event_loop()
            is_running = running_flag if callable(running_flag) else (lambda: running_flag)
            while is_running():
                chunk = await capture.read_chunk()
                self.audio_chunks += 1
                self.speech_chunks += 1
                phrase = segmenter.feed(chunk)
                if phrase is None:
                    continue
                text, confidence = await loop.run_in_executor(
                    None, stt.transcribe_pcm, phrase, SAMPLE_RATE
                )
                if text:
                    await self.process_transcript(text, is_final=True, confidence=confidence)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"LISTEN loop failed, switching to mock mode: {e}", exc_info=True)
            await self._mock_loop(running_flag)
        finally:
            self.is_listening = False
            await capture.stop_capture()

    async def _handle_result(self, result: Optional[dict]):
        """Turn one STT result into an intent update."""
        if not result:
            return
        text, is_final, confidence = _parse_deepgram_result(result)
        if not text:
            return
        await self.process_transcript(text, is_final=is_final, confidence=confidence)

    async def process_transcript(
        self,
        text: str,
        is_final: bool = False,
        confidence: float = 1.0,
    ):
        """Process a transcript from STT."""
        self.transcripts_received += 1

        # Ignore empty or very short transcripts
        if not text or len(text.strip()) < 3:
            return

        await self.intent_buffer.update(
            intent=text,
            confidence=confidence,
            is_final=is_final,
        )
        self.intents_updated += 1
        self.last_update_time = time.time()

        # Signal state change if final or confident update
        if is_final or confidence > 0.8:
            self.state_changed.set()
            logger.info(f"Intent updated: '{text[:50]}...' (final={is_final})")

    async def clear_intent(self):
        """Clear current intent."""
        await self.intent_buffer.clear()
        logger.info("Intent cleared")

    def get_metrics(self) -> dict:
        """Get listening metrics."""
        return {
            "transcripts_received": self.transcripts_received,
            "intents_updated": self.intents_updated,
            "audio_chunks": self.audio_chunks,
            "speech_chunks": self.speech_chunks,
            "is_listening": self.is_listening,
            "mode": self.mode,
        }
