"""REST routes for status, metrics, intent and manual commands."""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ..core.buffers import Command


class IntentRequest(BaseModel):
    text: str
    is_final: bool = True
    confidence: float = 1.0


class CommandRequest(BaseModel):
    action: str
    parameters: Dict[str, Any] = {}
    confidence: float = 1.0
    frame_id: Optional[str] = None


router = APIRouter()


def _coordinator(request: Request):
    return request.app.state.coordinator


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/status")
async def status(request: Request):
    return _coordinator(request).get_status()


@router.get("/metrics")
async def metrics(request: Request):
    c = _coordinator(request)
    out: Dict[str, Any] = {"status": c.get_status()}
    if c._screen_observer is not None:
        out["observer"] = c._screen_observer.get_metrics()
    if c._voice_listener is not None:
        out["listener"] = c._voice_listener.get_metrics()
    if c._inference_engine is not None:
        out["inference"] = c._inference_engine.get_metrics()
    if c._action_executor is not None:
        out["executor"] = c._action_executor.get_metrics()
    return out


@router.post("/intent")
async def set_intent(body: IntentRequest, request: Request):
    """Send a text command (same path as a final voice transcript)."""
    c = _coordinator(request)
    await c.intent_buffer.update(body.text, confidence=body.confidence, is_final=body.is_final)
    if body.is_final or body.confidence > 0.8:
        c.state_changed.set()
    intent = await c.intent_buffer.get()
    return {"ok": True, "intent": intent.text, "version": intent.version}


@router.post("/command")
async def manual_command(body: CommandRequest, request: Request):
    """Queue a command directly, without the model."""
    c = _coordinator(request)
    frame = await c.frame_buffer.get()
    if body.frame_id:
        frame_id = body.frame_id
    elif frame is not None:
        frame_id = frame.id
    else:
        frame_id = ""
    command = Command(
        action=body.action,
        parameters=body.parameters,
        confidence=body.confidence,
        frame_id=frame_id,
    )
    await c.action_queue.put(command)
    return {"ok": True, "command_id": command.id, "frame_id": frame_id}
