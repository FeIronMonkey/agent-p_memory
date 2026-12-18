"""HTTP health endpoint tests."""

from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

from mcp_server.config import ServerConfig


@pytest.fixture
def client():
    with patch(
        "serve_http.initialize_services",
        return_value=ServerConfig(),
    ):
        from serve_http import create_app

        return TestClient(create_app())


class TestHealthEndpointReturnsOkStatus:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#655-http-entry-serve_httppy
    def test_health_endpoint_returns_ok_status(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "service": "agent-memory-mcp"}
