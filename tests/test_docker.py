"""Integration tests requiring a live ChromaDB container."""

from __future__ import annotations

import os
import shutil
import subprocess

import chromadb
import httpx
import pytest

CHROMADB_URL = "http://localhost:8001"
V1_HEARTBEAT_URL = f"{CHROMADB_URL}/api/v1/heartbeat"
V2_HEARTBEAT_URL = f"{CHROMADB_URL}/api/v2/heartbeat"


def chromadb_available() -> bool:
    """Return True when ChromaDB responds on localhost:8001."""
    try:
        response = httpx.get(V2_HEARTBEAT_URL, timeout=2.0)
        if response.status_code == 200:
            return True
        response = httpx.get(V1_HEARTBEAT_URL, timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def _docker_command() -> list[str]:
    docker = shutil.which("docker")
    if docker is None:
        rancher_docker = "/opt/rancher-desktop/resources/resources/linux/bin/docker"
        docker = rancher_docker if os.path.isfile(rancher_docker) else "docker"
    return [docker]


pytestmark = pytest.mark.skipif(
    not chromadb_available(),
    reason="ChromaDB not reachable at localhost:8001",
)


class TestChromaDBHeartbeatIsReachable:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-3-chromadb-via-docker-compose
    # Spec-Anchor: proj-spec/chapters/06.9-docker-chromadb.md#heartbeat-probing
    def test_chromadb_heartbeat_is_reachable(self):
        # Latest upstream image may return 410 on v1; v2 is probed as fallback (see §6.9).
        v1 = httpx.get(V1_HEARTBEAT_URL, timeout=5.0)
        if v1.status_code == 200:
            return
        v2 = httpx.get(V2_HEARTBEAT_URL, timeout=5.0)
        assert v2.status_code == 200, (
            f"ChromaDB unreachable: v1={v1.status_code}, v2={v2.status_code}"
        )


class TestChromaDBContainerHasNoInternetAccess:
    # Spec-Anchor: proj-spec/chapters/06.9-docker-chromadb.md#network-isolation
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d9-docker-network-isolation
    def test_chromadb_container_has_no_internet_access(self):
        env = os.environ.copy()
        if "DOCKER_HOST" not in env and os.path.exists(os.path.expanduser("~/.rd/docker.sock")):
            env["DOCKER_HOST"] = f"unix://{os.path.expanduser('~/.rd/docker.sock')}"

        result = subprocess.run(
            [
                *_docker_command(),
                "exec",
                "agent-memory-chromadb",
                "ping",
                "-c",
                "1",
                "8.8.8.8",
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        # Passes vacuously if ping is unavailable in the image
        if result.returncode == 127 or "not found" in (result.stderr or "").lower():
            pytest.skip("ping not available in container")
        assert result.returncode != 0


class TestChromaDBCollectionAddAndQueryViaHttpClient:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#methods
    # Spec-Anchor: proj-spec/chapters/12.2-integration-tests.md#test_dockerpy
    def test_chromadb_collection_add_and_query_via_http_client(self):
        client = chromadb.HttpClient(host="localhost", port=8001)
        collection = client.get_or_create_collection("integration_test_http_client")
        collection.add(
            ids=["doc-1"],
            documents=["hello world"],
            embeddings=[[0.1] * 768],
            metadatas=[{"title": "Test"}],
        )
        results = collection.query(query_embeddings=[[0.1] * 768], n_results=1)
        assert results["ids"] and results["ids"][0]
