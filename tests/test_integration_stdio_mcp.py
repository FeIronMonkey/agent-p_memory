"""Integration test for stdio MCP server subprocess (§14 #5)."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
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


pytestmark = [
    pytest.mark.skipif(not VENV_PYTHON.is_file(), reason=".venv Python not found"),
    pytest.mark.skipif(
        not chromadb_available(),
        reason="ChromaDB not reachable at localhost:8001",
    ),
]


class TestStdioMcpServerSubprocessListsToolsAndHandlesCall:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-5-stdio-mcp-server
    # Spec-Anchor: proj-spec/chapters/07-mcp-tool-interface.md#sub-chapters
    # Spec-Anchor: proj-spec/chapters/07.4-tool-get-memory.md#returns
    @pytest.mark.asyncio
    async def test_stdio_mcp_server_subprocess_lists_tools_and_handles_call(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        if "DOCKER_HOST" not in env and os.path.exists(
            os.path.expanduser("~/.rd/docker.sock")
        ):
            env["DOCKER_HOST"] = f"unix://{os.path.expanduser('~/.rd/docker.sock')}"

        params = StdioServerParameters(
            command=str(VENV_PYTHON),
            args=["-m", "mcp_server.server"],
            env=env,
            cwd=str(REPO_ROOT),
        )

        async with stdio_client(params) as (read_stream, write_stream):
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

                tool_result = await session.call_tool(
                    "get_memory",
                    {"doc_id": "00000000-0000-0000-0000-000000000000"},
                )
                text = tool_result.content[0].text
                assert "not found" in text.lower()
