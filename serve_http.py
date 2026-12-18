"""HTTP (Streamable HTTP) MCP entry point."""

from __future__ import annotations

import argparse
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import Receive, Scope, Send

from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from mcp_server.config import ServerConfig
from mcp_server.server import initialize_services, server as mcp_server

HTTP_LOG_PATH = Path("logs/http_server.log")
logger = logging.getLogger(__name__)


class StreamableHTTPASGIApp:
    """ASGI application for Streamable HTTP server transport."""

    def __init__(self, session_manager: StreamableHTTPSessionManager):
        self.session_manager = session_manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.session_manager.handle_request(scope, receive, send)


async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "agent-memory-mcp"})


def configure_http_logging(config: ServerConfig) -> None:
    """Configure HTTP server logs separately from the stdio MCP log file."""
    HTTP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, config.log_level.upper(), logging.INFO)
    logging.basicConfig(
        filename=str(HTTP_LOG_PATH),
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for logger_name in ("httpx", "sentence_transformers"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def create_app() -> Starlette:
    config = initialize_services(ServerConfig.from_env())
    configure_http_logging(config)
    session_manager = StreamableHTTPSessionManager(
        app=mcp_server,
        stateless=True,
        json_response=False,
    )
    mcp_asgi = StreamableHTTPASGIApp(session_manager)

    @asynccontextmanager
    async def lifespan(_: Starlette):
        async with session_manager.run():
            yield

    return Starlette(
        routes=[
            Route("/health", health),
            Mount("/mcp", app=mcp_asgi),
        ],
        lifespan=lifespan,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Memory HTTP MCP server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()

    logging.info("Starting HTTP MCP server on %s:%s", args.host, args.port)
    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
