"""Integration tests for the API and WebSocket."""

import asyncio
import json

from fastapi.testclient import TestClient

from src.api.server import create_app
from src.core.buffers import Frame
from src.core.config import Config
from src.core.coordinator import AgentCoordinator


async def _put_frame(coordinator):
    await coordinator.frame_buffer.put(Frame(id="test-frame", width=100, height=100))


def _client():
    coordinator = AgentCoordinator(Config())
    app = create_app(coordinator)
    return TestClient(app), coordinator


def test_health_and_status():
    client, _ = _client()
    assert client.get("/health").json() == {"status": "ok"}
    status = client.get("/status").json()
    assert status["running"] is False
    assert status["has_frame"] is False


def test_post_intent_updates_buffer_and_wakes_inference():
    client, coordinator = _client()
    resp = client.post("/intent", json={"text": "click the submit button"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] == "click the submit button"
    assert body["version"] == 1
    assert coordinator.state_changed.is_set()


def test_post_command_queues_command_for_current_frame():
    client, coordinator = _client()
    asyncio.run(_put_frame(coordinator))
    resp = client.post(
        "/command",
        json={"action": "type", "parameters": {"text": "hello"}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["frame_id"] == "test-frame"
    assert coordinator.action_queue.qsize() == 1


def test_websocket_sends_state_and_accepts_intent():
    client, coordinator = _client()
    with client.websocket_connect("/ws/agent") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "state"
        assert "intent" in first and "metrics" in first

        ws.send_text(json.dumps({"type": "intent", "text": "open settings"}))
        # Read a few ticks until the intent shows up in a snapshot.
        found = False
        for _ in range(10):
            msg = json.loads(ws.receive_text())
            if msg["intent"]["text"] == "open settings":
                found = True
                break
        assert found
