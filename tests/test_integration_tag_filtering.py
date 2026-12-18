"""End-to-end tag filtering tests against live ChromaDB."""

from __future__ import annotations

import time
import uuid

import httpx
import pytest

from memory_manager import MemoryManager

CHROMADB_URL = "http://localhost:8001"
V2_HEARTBEAT_URL = f"{CHROMADB_URL}/api/v2/heartbeat"
V1_HEARTBEAT_URL = f"{CHROMADB_URL}/api/v1/heartbeat"


def chromadb_available() -> bool:
    try:
        response = httpx.get(V2_HEARTBEAT_URL, timeout=2.0)
        if response.status_code == 200:
            return True
        response = httpx.get(V1_HEARTBEAT_URL, timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(
    not chromadb_available(),
    reason="ChromaDB not reachable at localhost:8001",
)


@pytest.fixture(scope="module")
def manager():
    mgr = MemoryManager(collection_name=f"tag_filter_test_{uuid.uuid4().hex[:8]}")
    mgr.add_memory(
        content="Python testing guide",
        title="Python Testing",
        tags=["python", "testing"],
        doc_type="knowledge",
    )
    mgr.add_memory(
        content="React hooks patterns",
        title="React Hooks",
        tags=["react", "javascript"],
        doc_type="knowledge",
    )
    mgr.add_memory(
        content="Python and React full stack",
        title="Full Stack",
        tags=["python", "react"],
        doc_type="project",
    )
    time.sleep(0.5)
    yield mgr
    mgr.close()


class TestGetByTagsReturnsUnionInAnyMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#tag-mode-any-default-or
    # Spec-Anchor: proj-spec/chapters/12.2-integration-tests.md#test_integration_tag_filteringpy
    def test_get_by_tags_returns_union_in_any_mode(self, manager):
        results = manager.get_by_tags(["python", "react"], tag_mode="any")
        titles = {r["metadata"]["title"] for r in results}
        assert "Python Testing" in titles
        assert "React Hooks" in titles
        assert "Full Stack" in titles


class TestGetByTagsReturnsIntersectionInAllMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#tag-mode-all-and
    # Spec-Anchor: proj-spec/chapters/12.2-integration-tests.md#test_integration_tag_filteringpy
    def test_get_by_tags_returns_intersection_in_all_mode(self, manager):
        results = manager.get_by_tags(["python", "testing"], tag_mode="all")
        titles = {r["metadata"]["title"] for r in results}
        assert titles == {"Python Testing"}


class TestSearchMemoryFiltersByDocType:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#document-type-filter
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d11-testing
    def test_search_memory_filters_by_doc_type(self, manager):
        results = manager.search_memory(
            "full stack project",
            filter_doc_type="project",
            n_results=5,
        )
        assert any(r["metadata"]["doc_type"] == "project" for r in results)
