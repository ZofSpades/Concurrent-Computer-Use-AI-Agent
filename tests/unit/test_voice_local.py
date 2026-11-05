"""Tests for voice listener provider selection and local STT segmentation."""

import asyncio
import numpy as np
from unittest.mock import patch

from src.core.buffers import IntentBuffer
from src.core.config import PerceptionConfig
from src.core.events import StateChangeEvent
from src.perception.voice_listener import SpeechSegmenter, VoiceListener
from src.perception.local_stt import LocalWhisperSTT


def _listener(**kwargs):
    return VoiceListener(
        intent_buffer=IntentBuffer(),
        state_changed=StateChangeEvent(),
        config=PerceptionConfig(),
        **kwargs,
    )


def test_provider_auto_without_key_uses_local():
    assert _listener(api_key="", stt_provider="auto").get_metrics()["mode"] == "local"


def test_provider_auto_with_key_uses_deepgram():
    assert _listener(api_key="key", stt_provider="auto").get_metrics()["mode"] == "deepgram"


def test_provider_local_ignores_key():
    assert _listener(api_key="key", stt_provider="local").get_metrics()["mode"] == "local"


def test_provider_mock_and_use_mock():
    assert _listener(api_key="key", stt_provider="mock").get_metrics()["mode"] == "mock"
    assert _listener(api_key="key", use_mock=True).get_metrics()["mode"] == "mock"


def _tone(amplitude=3000, samples=160):
    t = np.arange(samples, dtype=np.float32) / 16000.0
    wave = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    return wave.tobytes()


def _silence(samples=160):
    return b"\x00" * (samples * 2)


def test_segmenter_ignores_silence():
    seg = SpeechSegmenter()
    for _ in range(200):
        assert seg.feed(_silence()) is None


def test_segmenter_returns_phrase_after_silence():
    seg = SpeechSegmenter()
    # Quiet room audio during warmup sets the noise floor.
    for _ in range(100):
        assert seg.feed(_tone(amplitude=50)) is None
    result = None
    for _ in range(100):
        result = seg.feed(_tone())
        if result:
            break
    assert result is None
    for _ in range(80):
        result = seg.feed(_silence())
        if result:
            break
    assert result is not None and len(result) > 0


def test_segmenter_ignores_continuous_loud_room_noise():
    seg = SpeechSegmenter()
    # Steady fan-like noise above the fixed threshold is not speech.
    for _ in range(600):
        assert seg.feed(_tone(amplitude=500)) is None


class _FakeSTT:
    def __init__(self):
        self.loaded = False
        self.calls = 0

    async def load(self):
        self.loaded = True

    def transcribe_pcm(self, pcm, sample_rate=16000):
        self.calls += 1
        return "Click the blue submit button", 0.9


class _FakeCapture:
    chunks = (
        [_tone(amplitude=50)] * 100  # warmup: quiet room sets the noise floor
        + [_tone()] * 100            # spoken phrase
        + [_silence()] * 80          # silence ends the phrase
        + [_silence()] * 500
    )

    def __init__(self, config):
        self.i = 0

    async def start_capture(self):
        pass

    async def stop_capture(self):
        pass

    async def read_chunk(self):
        await asyncio.sleep(0)
        chunk = self.chunks[min(self.i, len(self.chunks) - 1)]
        self.i += 1
        return chunk


def test_local_loop_transcribes_phrase():
    listener = _listener(api_key="", stt_provider="local", stt=_FakeSTT())
    with patch("src.perception.voice_listener.AudioCapture", _FakeCapture):
        asyncio.run(listener.listen_loop(lambda: listener.intents_updated == 0))
    assert listener.transcripts_received == 1
    assert listener.intents_updated == 1
    assert listener.mode == "local"


def test_local_stt_uses_injected_model():
    class _Seg:
        text = " Click submit "
        avg_logprob = 0.0

    class _Model:
        def transcribe(self, audio, **kwargs):
            return iter([_Seg()]), None

    stt = LocalWhisperSTT(model=_Model())
    text, confidence = stt.transcribe_pcm(_tone(amplitude=100, samples=1600))
    assert text == "Click submit"
    assert 0.5 <= confidence <= 1.0


def test_local_stt_drops_noise_segments():
    class _NoiseSeg:
        text = "Okay"
        avg_logprob = -0.5
        no_speech_prob = 0.9

    class _Model:
        def transcribe(self, audio, **kwargs):
            return iter([_NoiseSeg()]), None

    stt = LocalWhisperSTT(model=_Model())
    text, confidence = stt.transcribe_pcm(_tone(amplitude=100, samples=1600))
    assert text == ""
    assert confidence == 0.0
