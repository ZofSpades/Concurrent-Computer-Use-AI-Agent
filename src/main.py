"""Entry point - runs the API server and the four agent loops together."""

import asyncio
import logging

import uvicorn

from .api.server import create_app
from .core.config import config


def setup_logging():
    logging.basicConfig(
        level=getattr(logging, config.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


async def main():
    setup_logging()
    logger = logging.getLogger("main")

    app = create_app(config=config)
    coordinator = app.state.coordinator

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=config.api.host,
            port=config.api.port,
            log_level="warning",
        )
    )

    agent_task = asyncio.create_task(coordinator.start(), name="agent")
    try:
        logger.info(f"API on http://{config.api.host}:{config.api.port}")
        await server.serve()
    finally:
        await coordinator.stop()
        agent_task.cancel()
        try:
            await agent_task
        except (asyncio.CancelledError, Exception):
            pass


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Stopped.")
