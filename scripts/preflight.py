"""Preflight check for a live demo. Does not open or record the microphone."""

import importlib
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

results = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    results.append((name, ok, detail))
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")


def ok(cond, detail):
    return bool(cond), detail


def check_packages():
    missing = []
    for mod in ("pydantic", "fastapi", "mss", "PIL", "pyautogui", "numpy", "pyaudio"):
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    return ok(not missing, "all core packages import" if not missing else f"missing: {missing}")


def check_local_stt():
    from src.perception.local_stt import LocalWhisperSTT, _ensure_pkg_resources
    _ensure_pkg_resources()
    stt = LocalWhisperSTT(model_size="base")
    model = stt._load_sync()
    return ok(model is not None, "faster-whisper 'base' loaded from local cache")


def check_ollama():
    from src.core.config import Config
    cfg = Config()
    url = cfg.ollama_url.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    names = [m.get("name", "") for m in data.get("models", [])]
    want = cfg.local_model
    found = want in names or any(n.split(":")[0] == want.split(":")[0] for n in names)
    return ok(found, f"model '{want}' " + ("available" if found else f"not found in {names}"))


def check_mic():
    import pyaudio
    pa = pyaudio.PyAudio()
    try:
        count = pa.get_device_count()
        inputs = 0
        for i in range(count):
            info = pa.get_device_info_by_index(i)
            if int(info.get("maxInputChannels", 0)) > 0:
                inputs += 1
        return ok(inputs > 0, f"{inputs} input device(s) found (not opened)")
    finally:
        pa.terminate()


def check_voice_mode():
    from src.core.config import Config
    from src.core.config import PerceptionConfig
    from src.core.buffers import IntentBuffer
    from src.core.events import StateChangeEvent
    from src.perception.voice_listener import VoiceListener
    cfg = Config()
    listener = VoiceListener(
        IntentBuffer(), StateChangeEvent(), PerceptionConfig(),
        api_key=cfg.deepgram_api_key, stt_provider=cfg.stt_provider,
    )
    return ok(listener.mode == "local", f"STT mode = {listener.mode} (want local)")


def check_server():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
            return True, f"server is running ({resp.read().decode('utf-8')})"
    except Exception:
        return True, "server is not running yet (start it with: python -m src.main)"


if __name__ == "__main__":
    check("Python packages", check_packages)
    check("Local STT model", check_local_stt)
    check("Ollama model", check_ollama)
    check("Microphone devices", check_mic)
    check("Voice mode", check_voice_mode)
    check("Server", check_server)
    failed = [n for n, passed, _ in results if not passed]
    print()
    if failed:
        print("Preflight FAILED:", ", ".join(failed))
        sys.exit(1)
    print("Preflight OK. Ready for the live demo.")
