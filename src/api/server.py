"""FastAPI application factory."""

import logging
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..core.config import Config, config as default_config
from ..core.coordinator import AgentCoordinator
from . import routes, websocket

logger = logging.getLogger(__name__)


def create_app(coordinator: Optional[AgentCoordinator] = None, config: Optional[Config] = None) -> FastAPI:
    """Create the FastAPI app and attach the agent coordinator."""
    cfg = config or default_config
    app = FastAPI(title="Concurrent Computer-Use Agent", version="0.1.0")
    app.state.coordinator = coordinator or AgentCoordinator(cfg)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes.router)
    app.include_router(websocket.router)
    return app
