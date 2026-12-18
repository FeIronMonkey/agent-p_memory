"""Unit tests for tag/type filter construction and MCP presentation helpers."""

from unittest.mock import MagicMock, patch

import pytest

from mcp_server.filters import build_where_filter, get_matched_tags


class TestBuildWhereFilterReturnsContainsClauseWhenSingleTagGiven:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#tag-mode-any-default-or
    def test_build_where_filter_returns_contains_clause_when_single_tag_given(self):
        result = build_where_filter(filter_tags=["python"])
        assert result == {"tags": {"$contains": "python"}}


class TestBuildWhereFilterReturnsOrClauseWhenMultipleTagsInAnyMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#tag-mode-any-default-or
    def test_build_where_filter_returns_or_clause_when_multiple_tags_in_any_mode(self):
        result = build_where_filter(filter_tags=["python", "testing"], tag_mode="any")
        assert result == {
            "$or": [
                {"tags": {"$contains": "python"}},
                {"tags": {"$contains": "testing"}},
            ]
        }


class TestBuildWhereFilterReturnsAndClauseWhenMultipleTagsInAllMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#tag-mode-all-and
    def test_build_where_filter_returns_and_clause_when_multiple_tags_in_all_mode(self):
        result = build_where_filter(filter_tags=["python", "testing"], tag_mode="all")
        assert result == {
            "$and": [
                {"tags": {"$contains": "python"}},
                {"tags": {"$contains": "testing"}},
            ]
        }


class TestBuildWhereFilterReturnsDocTypeClauseWhenTypeFilterGiven:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#document-type-filter
    def test_build_where_filter_returns_doc_type_clause_when_type_filter_given(self):
        result = build_where_filter(filter_doc_type="knowledge")
        assert result == {"doc_type": "knowledge"}


class TestBuildWhereFilterCombinesTagAndTypeWithAndWhenBothGiven:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#combined-filters
    def test_build_where_filter_combines_tag_and_type_with_and_when_both_given(self):
        result = build_where_filter(
            filter_tags=["python"],
            filter_doc_type="knowledge",
            tag_mode="any",
        )
        assert result == {
            "$and": [
                {"tags": {"$contains": "python"}},
                {"doc_type": "knowledge"},
            ]
        }


class TestBuildWhereFilterReturnsNoneWhenNoFiltersGiven:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#combined-filters
    def test_build_where_filter_returns_none_when_no_filters_given(self):
        assert build_where_filter() is None


class TestBuildWhereFilterRaisesWhenTagModeInvalid:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-7-tag-filtering-semantics
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#validation
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d5-strict-tag_mode-validation
    def test_build_where_filter_raises_when_tag_mode_invalid(self):
        with pytest.raises(ValueError, match="tag_mode"):
            build_where_filter(filter_tags=["a", "b"], tag_mode="typo")


class TestGetMatchedTagsReturnsIntersectionInOrMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#mcp-presentation-behavior
    def test_get_matched_tags_returns_intersection_in_or_mode(self):
        matched = get_matched_tags(["python", "react", "frontend"], ["python", "testing"])
        assert matched == ["python"]


class TestGetMatchedTagsReturnsEmptyWhenNoOverlap:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#mcp-presentation-behavior
    def test_get_matched_tags_returns_empty_when_no_overlap(self):
        matched = get_matched_tags(["react"], ["python"])
        assert matched == []


class TestListByTagsHandlerReturnsTagAwareMessageWhenEmptyInAnyMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#mcp-presentation-behavior
    # Spec-Anchor: proj-spec/chapters/07.3-tool-list-by-tags.md#returns
    @pytest.mark.asyncio
    async def test_list_by_tags_handler_returns_tag_aware_message_when_empty_in_any_mode(
        self,
    ):
        from mcp_server import server

        mock_client = MagicMock()
        mock_client.get.return_value = {"ids": [], "documents": [], "metadatas": []}

        with patch.object(server, "db_client", mock_client):
            result = await server.handle_list_by_tags(
                {"tags": ["missing", "tags"], "tag_mode": "any"}
            )

        assert "No memories found with any of these tags" in result
        assert "missing" in result


class TestListByTagsHandlerReturnsAllTagsMessageWhenEmptyInAllMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#mcp-presentation-behavior
    # Spec-Anchor: proj-spec/chapters/07.3-tool-list-by-tags.md#returns
    @pytest.mark.asyncio
    async def test_list_by_tags_handler_returns_all_tags_message_when_empty_in_all_mode(
        self,
    ):
        from mcp_server import server

        mock_client = MagicMock()
        mock_client.get.return_value = {"ids": [], "documents": [], "metadatas": []}

        with patch.object(server, "db_client", mock_client):
            result = await server.handle_list_by_tags(
                {"tags": ["python", "testing"], "tag_mode": "all"}
            )

        assert "No memories found with all tags" in result


class TestSearchMemoryHandlerReportsMatchedTagsInOrMode:
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#mcp-presentation-behavior
    # Spec-Anchor: proj-spec/chapters/07.2-tool-search-memory.md#returns
    @pytest.mark.asyncio
    async def test_search_memory_handler_reports_matched_tags_in_or_mode(self):
        from mcp_server import server

        mock_client = MagicMock()
        mock_client.query.return_value = {
            "ids": [["id-1"]],
            "documents": [["content"]],
            "metadatas": [[{"title": "T", "tags": ["python", "react"], "doc_type": "knowledge"}]],
            "distances": [[0.1]],
        }

        with patch.object(server, "db_client", mock_client), patch.object(
            server, "embedder"
        ) as mock_embedder:
            mock_embedder.encode_single.return_value = [0.0] * 768
            result = await server.handle_search_memory(
                {
                    "query": "test",
                    "filter_tags": ["python", "testing"],
                    "tag_mode": "any",
                }
            )

        assert "Matched tags: python (1/2)" in result
