"""Integration tests for HTTP Streamable MCP endpoint (§14 #6)."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from httpx import AsyncClient
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from serve_http import create_app

V2_HEARTBEAT = "http://localhost:8001/api/v2/heartbeat"


def chromadb_available() -> bool:
    try:
        response = httpx.get(V2_HEARTBEAT, timeout=2.0)
        if response.status_code == 200:
            return True
        response = httpx.get("http://localhost:8001/api/v1/heartbeat", timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


pytestmark = pytest.mark.skipif(
    not chromadb_available(),
    reason="ChromaDB not reachable at localhost:8001",
)


@pytest.fixture(scope="module")
def http_mcp_base_url():
    """Start serve_http on an ephemeral port for the module."""
    if "DOCKER_HOST" not in os.environ and os.path.exists(
        os.path.expanduser("~/.rd/docker.sock")
    ):
        os.environ["DOCKER_HOST"] = f"unix://{os.path.expanduser('~/.rd/docker.sock')}"

    port = _free_port()
    config = uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)

    def run_server() -> None:
        asyncio.run(server.serve())

    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()

    deadline = time.time() + 30.0
    base_url = f"http://127.0.0.1:{port}"
    while time.time() < deadline:
        try:
            response = httpx.get(f"{base_url}/health", timeout=0.5)
            if response.status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    else:
        pytest.fail("HTTP MCP server failed to start")

    yield base_url

    server.should_exit = True
    thread.join(timeout=5.0)


class TestHttpMcpEndpointSupportsStreamableSession:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-6-http-mcp-server
    # Spec-Anchor: proj-spec/chapters/11.4-http-transport-usage.md#114-http-transport-usage
    # Spec-Anchor: proj-spec/chapters/07-mcp-tool-interface.md#sub-chapters
    @pytest.mark.asyncio
    async def test_http_mcp_endpoint_lists_seven_tools(self, http_mcp_base_url: str):
        async with AsyncClient(
            base_url=http_mcp_base_url,
            follow_redirects=True,
            timeout=30.0,
        ) as http_client:
            async with streamable_http_client(
                f"{http_mcp_base_url}/mcp/",
                http_client=http_client,
            ) as (read_stream, write_stream, _get_session_id):
                async with ClientSession(read_stream, write_stream) as session:
                    init_result = await session.initialize()
                    assert init_result.serverInfo.name == "agent-memory"

                    tools_result = await session.list_tools()
                    assert {tool.name for tool in tools_result.tools} == {
                        "add_memory",
                        "search_memory",
                        "list_by_tags",
                        "get_memory",
                        "delete_memory",
                        "backup_memory",
                        "update_memory",
                    }
