"""Unit tests for ChromaDBClient with mocked chromadb.HttpClient."""

from unittest.mock import MagicMock, patch

from mcp_server.memory_client import ChromaDBClient


class TestChromaDBClientParsesUrlHostAndPort:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#construction
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d1-single-chromadb-access-path
    def test_chromadb_client_parses_url_host_and_port(self):
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            ChromaDBClient("http://myhost:9000", "coll")

        mock_http.assert_called_once_with(host="myhost", port=9000)


class TestChromaDBClientDefaultsPortTo8001WhenMissing:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#construction
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d1-single-chromadb-access-path
    def test_chromadb_client_defaults_port_to_8001_when_missing(self):
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            ChromaDBClient("http://myhost", "coll")

        mock_http.assert_called_once_with(host="myhost", port=8001)


class TestChromaDBClientAddGeneratesIdsWhenAbsent:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#methods
    def test_chromadb_client_add_generates_ids_when_absent(self):
        collection = MagicMock()
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            mock_http.return_value.get_or_create_collection.return_value = collection
            client = ChromaDBClient("http://localhost:8001", "coll")
            ids = client.add(
                documents=["doc"],
                embeddings=[[0.1] * 768],
                metadatas=[{"title": "T", "tags": ["a"], "doc_type": "knowledge"}],
            )

        assert len(ids) == 1
        collection.add.assert_called_once()
        call_kwargs = collection.add.call_args.kwargs
        assert call_kwargs["ids"] == ids
        assert "timestamp" in call_kwargs["metadatas"][0]


class TestChromaDBClientAddPreservesExistingTimestamp:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#methods
    def test_chromadb_client_add_preserves_existing_timestamp(self):
        collection = MagicMock()
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            mock_http.return_value.get_or_create_collection.return_value = collection
            client = ChromaDBClient("http://localhost:8001", "coll")
            client.add(
                documents=["doc"],
                embeddings=[[0.1] * 768],
                metadatas=[{"timestamp": "2026-01-01T00:00:00"}],
                ids=["fixed-id"],
            )

        meta = collection.add.call_args.kwargs["metadatas"][0]
        assert meta["timestamp"] == "2026-01-01T00:00:00"


class TestChromaDBClientQueryDelegatesToCollection:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#methods
    def test_chromadb_client_query_delegates_to_collection(self):
        collection = MagicMock()
        collection.query.return_value = {"ids": [[]]}
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            mock_http.return_value.get_or_create_collection.return_value = collection
            client = ChromaDBClient("http://localhost:8001", "coll")
            result = client.query(
                query_embeddings=[[0.1] * 768],
                n_results=5,
                where={"doc_type": "knowledge"},
            )

        assert result == {"ids": [[]]}
        collection.query.assert_called_once_with(
            query_embeddings=[[0.1] * 768],
            n_results=5,
            where={"doc_type": "knowledge"},
        )


class TestChromaDBClientUpdateMetadataOnlyCallsCollectionWithoutDocuments:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d2-chromadbclient-exposes-update
    def test_chromadb_client_update_metadata_only_calls_collection_without_documents(self):
        collection = MagicMock()
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            mock_http.return_value.get_or_create_collection.return_value = collection
            client = ChromaDBClient("http://localhost:8001", "coll")
            client.update(ids=["id-1"], metadatas=[{"title": "Updated"}])

        collection.update.assert_called_once_with(
            ids=["id-1"], metadatas=[{"title": "Updated"}]
        )


class TestChromaDBClientUpdateWithContentPassesDocumentsAndEmbeddings:
    # Spec-Anchor: proj-spec/chapters/06.3-chromadb-client.md#methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d2-chromadbclient-exposes-update
    def test_chromadb_client_update_with_content_passes_documents_and_embeddings(self):
        collection = MagicMock()
        embedding = [0.1] * 768
        with patch("mcp_server.memory_client.chromadb.HttpClient") as mock_http:
            mock_http.return_value.get_or_create_collection.return_value = collection
            client = ChromaDBClient("http://localhost:8001", "coll")
            client.update(
                ids=["id-1"],
                metadatas=[{"title": "Updated"}],
                documents=["new body"],
                embeddings=[embedding],
            )

        collection.update.assert_called_once_with(
            ids=["id-1"],
            metadatas=[{"title": "Updated"}],
            documents=["new body"],
            embeddings=[embedding],
        )
