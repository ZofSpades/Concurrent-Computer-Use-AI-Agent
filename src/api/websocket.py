"""WebSocket endpoint that streams agent state to the frontend."""

import asyncio
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..core.buffers import Command

logger = logging.getLogger(__name__)

router = APIRouter()

TICK_SECONDS = 0.2  # 5 updates per second


async def _snapshot(coordinator) -> dict:
    intent = await coordinator.intent_buffer.get()
    frame = await coordinator.frame_buffer.get()
    executor = coordinator._action_executor
    return {
        "type": "state",
        "ts": time.time(),
        "running": coordinator.running,
        "intent": {"text": intent.text, "version": intent.version, "final": intent.is_final},
        "frame": {
            "id": frame.id if frame else None,
            "timestamp": frame.timestamp if frame else None,
        },
        "queue_size": coordinator.action_queue.qsize(),
        "recent_actions": executor.executed[-10:] if executor else [],
        "recent_drops": executor.recent_drops[-10:] if executor else [],
        "metrics": {
            "inference": coordinator._inference_engine.get_metrics()
            if coordinator._inference_engine
            else {},
            "executor": executor.get_metrics() if executor else {},
        },
    }


@router.websocket("/ws/agent")
async def agent_websocket(websocket: WebSocket):
    await websocket.accept()
    coordinator = websocket.app.state.coordinator

    async def ticker():
        while True:
            await websocket.send_json(await _snapshot(coordinator))
            await asyncio.sleep(TICK_SECONDS)

    async def receiver():
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = msg.get("type")
            if kind == "intent":
                await coordinator.intent_buffer.update(
                    msg.get("text", ""),
                    confidence=float(msg.get("confidence", 1.0)),
                    is_final=bool(msg.get("is_final", True)),
                )
                coordinator.state_changed.set()
            elif kind == "command":
                frame = await coordinator.frame_buffer.get()
                await coordinator.action_queue.put(
                    Command(
                        action=msg.get("action", ""),
                        parameters=msg.get("parameters", {}) or {},
                        confidence=float(msg.get("confidence", 1.0)),
                        frame_id=msg.get("frame_id") or (frame.id if frame else ""),
                    )
                )

    send_task = asyncio.create_task(ticker())
    recv_task = asyncio.create_task(receiver())
    try:
        done, pending = await asyncio.wait(
            {send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
    except WebSocketDisconnect:
        pass
    finally:
        send_task.cancel()
        recv_task.cancel()
