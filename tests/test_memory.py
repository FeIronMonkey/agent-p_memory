"""Unit tests for MemoryManager with mocked dependencies."""

import json
import tarfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from memory_manager import MemoryManager, build_where_filter, similarity_from_distance


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.dimension = 768
    embedder.encode_single.return_value = [0.1] * 768
    embedder.encode.return_value = [[0.1] * 768]
    return embedder


@pytest.fixture
def mock_db():
    db = MagicMock()
    db.count.return_value = 0
    db.get.return_value = {"ids": [], "documents": [], "metadatas": []}
    db.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }
    return db


@pytest.fixture
def manager(mock_embedder, mock_db):
    with patch("memory_manager.EmbeddingModel", return_value=mock_embedder), patch(
        "memory_manager.ChromaDBClient", return_value=mock_db
    ):
        mgr = MemoryManager(collection_name="test_collection")
        yield mgr


class TestMemoryManagerAcceptsInjectedEmbedder:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d2-canonical-factory-store-config-at-startup-reuse-shared-embedder
    def test_memory_manager_accepts_injected_embedder_skips_embedding_model_constructor(
        self, mock_embedder, mock_db
    ):
        with patch("memory_manager.EmbeddingModel") as mock_embedding_cls, patch(
            "memory_manager.ChromaDBClient", return_value=mock_db
        ):
            mgr = MemoryManager(embedder=mock_embedder)
            mgr.add_memory(content="x", title="T", tags=[])

        mock_embedding_cls.assert_not_called()
        mock_embedder.encode_single.assert_called_once_with("x")


class TestMemoryManagerWithoutInjectedEmbedderUsesEmbeddingModel:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d2-canonical-factory-store-config-at-startup-reuse-shared-embedder
    def test_memory_manager_without_injected_embedder_uses_embedding_model(
        self, mock_embedder, mock_db
    ):
        with patch(
            "memory_manager.EmbeddingModel", return_value=mock_embedder
        ) as mock_embedding_cls, patch(
            "memory_manager.ChromaDBClient", return_value=mock_db
        ):
            MemoryManager(embedding_model="custom-model")

        mock_embedding_cls.assert_called_once_with("custom-model")


class TestMemoryManagerConnectsUsingChromadbUrl:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#storage-model
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d1-single-chromadb-access-path
    def test_memory_manager_connects_using_chromadb_url(self, mock_embedder, mock_db):
        with patch("memory_manager.EmbeddingModel", return_value=mock_embedder), patch(
            "memory_manager.ChromaDBClient", return_value=mock_db
        ) as mock_client_cls:
            MemoryManager(chromadb_url="http://remote:9999", collection_name="c1")

        mock_client_cls.assert_called_once_with("http://remote:9999", "c1")


class TestMemoryManagerAddMemoryReturnsIdAndStoresDocument:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    def test_memory_manager_add_memory_returns_id_and_stores_document(
        self, manager, mock_embedder, mock_db
    ):
        doc_id = manager.add_memory(
            content="Hello world",
            title="Test",
            tags=["tag1"],
            doc_type="knowledge",
        )

        assert doc_id
        mock_embedder.encode_single.assert_called_once_with("Hello world")
        mock_db.add.assert_called_once()
        call_kwargs = mock_db.add.call_args.kwargs
        assert call_kwargs["ids"] == [doc_id]
        assert call_kwargs["documents"] == ["Hello world"]
        assert call_kwargs["metadatas"][0]["title"] == "Test"
        assert call_kwargs["metadatas"][0]["tags"] == ["tag1"]


class TestMemoryManagerSearchMemoryReturnsSimilarityScores:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#similarity-scores
    def test_memory_manager_search_memory_returns_similarity_scores(
        self, manager, mock_db
    ):
        mock_db.query.return_value = {
            "ids": [["id-1"]],
            "documents": [["content"]],
            "metadatas": [[{"title": "T", "tags": [], "doc_type": "knowledge"}]],
            "distances": [[0.5]],
        }

        results = manager.search_memory("query")

        assert len(results) == 1
        assert results[0]["id"] == "id-1"
        assert results[0]["similarity"] == pytest.approx(similarity_from_distance(0.5))
        assert results[0]["distance"] == 0.5


class TestMemoryManagerSearchMemoryBuildsWhereFilterWhenTagsGiven:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Spec-Anchor: proj-spec/chapters/06.6-tag-and-type-filtering.md#combined-filters
    def test_memory_manager_search_memory_builds_where_filter_when_tags_given(
        self, manager, mock_db
    ):
        manager.search_memory(
            "query",
            filter_tags=["python"],
            filter_doc_type="knowledge",
            tag_mode="all",
        )

        where = mock_db.query.call_args.kwargs["where"]
        assert where == build_where_filter(
            filter_tags=["python"],
            filter_doc_type="knowledge",
            tag_mode="all",
        )


class TestMemoryManagerGetByTagsReturnsMemories:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    def test_memory_manager_get_by_tags_returns_memories(self, manager, mock_db):
        mock_db.get.return_value = {
            "ids": ["id-1"],
            "documents": ["doc"],
            "metadatas": [{"title": "T", "tags": ["a"], "doc_type": "knowledge"}],
        }

        results = manager.get_by_tags(["a"])

        assert len(results) == 1
        assert results[0]["id"] == "id-1"


class TestMemoryManagerGetMemoryReturnsNoneWhenNotFound:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    def test_memory_manager_get_memory_returns_none_when_not_found(
        self, manager, mock_db
    ):
        mock_db.get.return_value = {"ids": [], "documents": [], "metadatas": []}

        assert manager.get_memory("missing") is None


class TestMemoryManagerGetMemoryReturnsDocumentWhenFound:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    def test_memory_manager_get_memory_returns_document_when_found(
        self, manager, mock_db
    ):
        mock_db.get.return_value = {
            "ids": ["id-1"],
            "documents": ["content"],
            "metadatas": [{"title": "T"}],
        }

        result = manager.get_memory("id-1")

        assert result["document"] == "content"
        assert result["id"] == "id-1"


class TestMemoryManagerDeleteMemoryAlwaysReturnsTrue:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    def test_memory_manager_delete_memory_always_returns_true(
        self, manager, mock_db
    ):
        assert manager.delete_memory("any-id") is True
        mock_db.delete.assert_called_once_with(["any-id"])


class TestMemoryManagerCountMemoriesReturnsCollectionCount:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    def test_memory_manager_count_memories_returns_collection_count(
        self, manager, mock_db
    ):
        mock_db.count.return_value = 42

        assert manager.count_memories() == 42


class TestMemoryManagerExportJsonWritesExpectedShape:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Spec-Anchor: proj-spec/chapters/10.6-backup-and-restore.md#portable-json-exportimport
    def test_memory_manager_export_json_writes_expected_shape(
        self, manager, mock_db, tmp_path
    ):
        mock_db.get.return_value = {
            "ids": ["id-1"],
            "documents": ["content"],
            "metadatas": [{"title": "T", "tags": ["a"], "doc_type": "knowledge"}],
        }
        output = tmp_path / "export" / "memories.json"

        path = manager.export_json(str(output))

        data = json.loads(Path(path).read_text())
        assert data["collection_name"] == "test_collection"
        assert data["count"] == 1
        assert len(data["memories"]) == 1
        assert "export_timestamp" in data


class TestMemoryManagerExportJsonAcceptsBareFilename:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d4-exportimport-robustness
    def test_memory_manager_export_json_accepts_bare_filename(
        self, manager, mock_db, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        mock_db.get.return_value = {
            "ids": ["id-1"],
            "documents": ["content"],
            "metadatas": [{"title": "T", "tags": [], "doc_type": "knowledge"}],
        }

        path = manager.export_json("memories.json")

        assert Path(path).exists()
        assert Path(path).name == "memories.json"


class TestMemoryManagerImportJsonReAddsEachItem:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Spec-Anchor: proj-spec/chapters/10.6-backup-and-restore.md#portable-json-exportimport
    def test_memory_manager_import_json_re_adds_each_item(
        self, manager, mock_db, mock_embedder, tmp_path
    ):
        payload = {
            "collection_name": "test_collection",
            "export_timestamp": "2026-01-01T00:00:00",
            "count": 1,
            "memories": [
                {
                    "id": "id-1",
                    "document": "content",
                    "metadata": {"title": "T", "tags": ["a"], "doc_type": "knowledge"},
                }
            ],
        }
        input_path = tmp_path / "import.json"
        input_path.write_text(json.dumps(payload))

        count = manager.import_json(str(input_path))

        assert count == 1
        mock_embedder.encode.assert_called_once()
        mock_db.add.assert_called_once()


class TestMemoryManagerImportJsonSkipsExistingIds:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d4-exportimport-robustness
    def test_memory_manager_import_json_skips_existing_ids(
        self, manager, mock_db, mock_embedder, tmp_path
    ):
        payload = {
            "memories": [
                {
                    "id": "existing-id",
                    "document": "content",
                    "metadata": {"title": "T", "tags": [], "doc_type": "knowledge"},
                },
                {
                    "id": "new-id",
                    "document": "new content",
                    "metadata": {"title": "N", "tags": [], "doc_type": "knowledge"},
                },
            ]
        }
        input_path = tmp_path / "import.json"
        input_path.write_text(json.dumps(payload))
        mock_db.get.return_value = {
            "ids": ["existing-id"],
            "documents": ["content"],
            "metadatas": [{"title": "T"}],
        }

        count = manager.import_json(str(input_path))

        assert count == 1
        mock_db.add.assert_called_once()
        assert mock_db.add.call_args.kwargs["ids"] == ["new-id"]


class TestMemoryManagerBackupCreatesTarGzArchive:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Spec-Anchor: proj-spec/chapters/10.6-backup-and-restore.md#file-backup-targz
    def test_memory_manager_backup_creates_tar_gz_archive(self, tmp_path):
        persist_dir = tmp_path / "chroma_data"
        persist_dir.mkdir()
        (persist_dir / "file.txt").write_text("data")
        backup_path = tmp_path / "backup"

        with patch("memory_manager.EmbeddingModel"), patch(
            "memory_manager.ChromaDBClient"
        ):
            mgr = MemoryManager(persist_directory=str(persist_dir))
            archive = mgr.backup(str(backup_path))

        assert archive.endswith(".tar.gz")
        assert Path(archive).exists()
        with tarfile.open(archive, "r:gz") as tar:
            names = tar.getnames()
        assert any("file.txt" in name for name in names)


class TestSimilarityFromDistanceMapsDistanceToZeroOneRange:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#similarity-scores
    def test_similarity_from_distance_maps_distance_to_zero_one_range(self):
        assert similarity_from_distance(0) == 1.0
        assert similarity_from_distance(1) == 0.5


def _existing_memory_get_response(
    doc_id: str = "doc-1",
    *,
    content: str = "original content",
    title: str = "Original",
    tags: list[str] | None = None,
    doc_type: str = "knowledge",
    timestamp: str = "2026-01-01T00:00:00",
    extra_metadata: dict | None = None,
) -> dict:
    metadata = {
        "title": title,
        "tags": tags if tags is not None else ["a"],
        "doc_type": doc_type,
        "timestamp": timestamp,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return {
        "ids": [doc_id],
        "documents": [content],
        "metadatas": [metadata],
    }


class TestMemoryManagerUpdateMemoryReembedsWhenContentNonEmpty:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_reembeds_when_content_non_empty(
        self, manager, mock_embedder, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response()

        assert manager.update_memory("doc-1", content="new content") is True

        mock_embedder.encode_single.assert_called_once_with("new content")
        mock_db.update.assert_called_once()
        update_kwargs = mock_db.update.call_args.kwargs
        assert update_kwargs["ids"] == ["doc-1"]
        assert update_kwargs["documents"] == ["new content"]
        assert update_kwargs["embeddings"] == [[0.1] * 768]


class TestMemoryManagerUpdateMemorySkipsReembedOnMetadataOnly:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_skips_reembed_on_metadata_only(
        self, manager, mock_embedder, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response()

        assert manager.update_memory("doc-1", title="New Title") is True

        mock_embedder.encode_single.assert_not_called()
        mock_db.update.assert_called_once()
        update_kwargs = mock_db.update.call_args.kwargs
        assert "documents" not in update_kwargs
        assert "embeddings" not in update_kwargs


class TestMemoryManagerUpdateMemoryReturnsFalseWhenNotFound:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_returns_false_when_not_found(
        self, manager, mock_db
    ):
        mock_db.get.return_value = {"ids": [], "documents": [], "metadatas": []}

        assert manager.update_memory("missing", title="X") is False
        mock_db.update.assert_not_called()


class TestMemoryManagerUpdateMemoryRaisesWhenNoUpdateFields:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_raises_when_no_update_fields(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response()

        with pytest.raises(ValueError):
            manager.update_memory("doc-1")


class TestMemoryManagerUpdateMemoryPreservesTimestampAndSetsUpdatedAt:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_preserves_timestamp_and_sets_updated_at(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response(
            timestamp="2026-01-01T00:00:00"
        )

        manager.update_memory("doc-1", title="Renamed")

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert meta["timestamp"] == "2026-01-01T00:00:00"
        assert "updated_at" in meta
        assert meta["updated_at"] != "2026-01-01T00:00:00"


class TestMemoryManagerUpdateMemoryNullAndEmptyishContentNotProvided:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    @pytest.mark.parametrize("content", [None, "", " ", "\n"])
    def test_memory_manager_update_memory_null_and_emptyish_content_not_provided(
        self, manager, mock_embedder, mock_db, content
    ):
        mock_db.get.return_value = _existing_memory_get_response()

        assert manager.update_memory("doc-1", content=content, title="Touch") is True

        mock_embedder.encode_single.assert_not_called()
        update_kwargs = mock_db.update.call_args.kwargs
        assert "documents" not in update_kwargs
        assert "embeddings" not in update_kwargs


class TestMemoryManagerUpdateMemoryNullOptionalFieldsUnchanged:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_null_optional_fields_unchanged(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response(
            title="Keep Me", tags=["keep"], doc_type="knowledge"
        )

        manager.update_memory(
            "doc-1",
            title=None,
            tags=None,
            doc_type=None,
            metadata={"related_to": ["other-id"]},
        )

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert meta["title"] == "Keep Me"
        assert meta["tags"] == ["keep"]
        assert meta["doc_type"] == "knowledge"
        assert meta["related_to"] == ["other-id"]


class TestMemoryManagerUpdateMemoryEmptyTitleTagsAndDocTypeReplaceStored:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_empty_title_tags_and_doc_type_replace_stored(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response(
            title="Old", tags=["x"], doc_type="knowledge"
        )

        manager.update_memory("doc-1", title="", tags=[], doc_type="")

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert meta["title"] == ""
        assert meta["tags"] == []
        assert meta["doc_type"] == ""


class TestMemoryManagerUpdateMemoryMetadataWinsOverTopLevelTitle:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_metadata_wins_over_top_level_title(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response(title="Original")

        manager.update_memory("doc-1", title="Top Level", metadata={"title": "Metadata Wins"})

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert meta["title"] == "Metadata Wins"


class TestMemoryManagerUpdateMemoryMetadataEmptyDictTouchSetsUpdatedAt:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_metadata_empty_dict_touch_sets_updated_at(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response()

        assert manager.update_memory("doc-1", metadata={}) is True

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert "updated_at" in meta


class TestMemoryManagerUpdateMemoryClearsRelationshipFieldsViaEmptyMetadataValues:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d3-formal-optional-metadata-schema
    def test_memory_manager_update_memory_clears_relationship_fields_via_empty_metadata_values(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response(
            extra_metadata={
                "related_to": ["uuid-a"],
                "previous": "uuid-b",
            }
        )

        manager.update_memory(
            "doc-1", metadata={"related_to": [], "previous": ""}
        )

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert meta["related_to"] == []
        assert meta["previous"] == ""


class TestMemoryManagerUpdateMemoryCallerCannotOverwriteTimestampViaMetadata:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_memory_manager_update_memory_caller_cannot_overwrite_timestamp_via_metadata(
        self, manager, mock_db
    ):
        mock_db.get.return_value = _existing_memory_get_response(
            timestamp="2026-01-01T00:00:00"
        )

        manager.update_memory(
            "doc-1",
            metadata={
                "timestamp": "2099-01-01T00:00:00",
                "updated_at": "2099-01-01T00:00:00",
            },
        )

        meta = mock_db.update.call_args.kwargs["metadatas"][0]
        assert meta["timestamp"] == "2026-01-01T00:00:00"
        assert meta["updated_at"] != "2099-01-01T00:00:00"


class TestMemoryManagerAddUpdateContentAndMetadataGetRoundtrip:
    # Spec-Anchor: proj-spec/chapters/06.1-memory-manager.md#required-methods
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-10-python-addupdateget-round-trip
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d3-formal-optional-metadata-schema
    def test_memory_manager_add_update_content_and_metadata_get_roundtrip(
        self, manager, mock_embedder, mock_db
    ):
        stored: dict = {}

        def on_add(**kwargs):
            doc_id = kwargs["ids"][0]
            stored["id"] = doc_id
            stored["document"] = kwargs["documents"][0]
            stored["metadata"] = dict(kwargs["metadatas"][0])
            return [doc_id]

        def on_get(ids=None, **kwargs):
            if ids and stored.get("id") in ids:
                return {
                    "ids": [stored["id"]],
                    "documents": [stored["document"]],
                    "metadatas": [dict(stored["metadata"])],
                }
            return {"ids": [], "documents": [], "metadatas": []}

        def on_update(**kwargs):
            if kwargs.get("documents"):
                stored["document"] = kwargs["documents"][0]
            if kwargs.get("metadatas"):
                stored["metadata"] = dict(kwargs["metadatas"][0])

        mock_db.add.side_effect = on_add
        mock_db.get.side_effect = on_get
        mock_db.update.side_effect = on_update

        doc_id = manager.add_memory(
            content="initial body",
            title="Initial",
            tags=["alpha"],
            doc_type="knowledge",
        )
        mock_embedder.encode_single.reset_mock()

        assert manager.update_memory(doc_id, content="revised body") is True
        mock_embedder.encode_single.assert_called_once_with("revised body")
        mock_embedder.encode_single.reset_mock()

        assert (
            manager.update_memory(
                doc_id, metadata={"related_to": ["peer-id"], "next": "peer-id"}
            )
            is True
        )
        mock_embedder.encode_single.assert_not_called()

        result = manager.get_memory(doc_id)
        assert result is not None
        assert result["id"] == doc_id
        assert result["document"] == "revised body"
        assert result["metadata"]["title"] == "Initial"
        assert result["metadata"]["related_to"] == ["peer-id"]
        assert result["metadata"]["next"] == "peer-id"
        assert "updated_at" in result["metadata"]
