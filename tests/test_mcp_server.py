"""Unit tests for MCP tool handlers with mocked dependencies."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from mcp.types import TextContent

from mcp_server import server
from mcp_server.config import ServerConfig


@pytest.fixture(autouse=True)
def reset_globals():
    server.embedder = MagicMock()
    server.embedder.encode_single.return_value = [0.0] * 768
    server.embedder.encode.return_value = [[0.0] * 768]
    server.db_client = MagicMock()
    server.server_config = ServerConfig()
    yield


class TestInitializeServicesStoresServerConfigModuleLevel:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#652-startup-stdio
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d2-canonical-factory-store-config-at-startup-reuse-shared-embedder
    def test_initialize_services_stores_server_config_module_level(self):
        test_config = ServerConfig(
            chromadb_host="remote",
            chromadb_port=9999,
            collection_name="custom_coll",
            embedding_model="custom-model",
        )
        mock_embedder = MagicMock()
        mock_db = MagicMock()
        with patch(
            "mcp_server.server.EmbeddingModel", return_value=mock_embedder
        ) as mock_emb_cls, patch(
            "mcp_server.server.ChromaDBClient", return_value=mock_db
        ) as mock_db_cls, patch("mcp_server.server.configure_hf_env"):
            returned = server.initialize_services(test_config)

        assert returned is test_config
        assert server.server_config is test_config
        mock_emb_cls.assert_called_once_with("custom-model")
        mock_db_cls.assert_called_once_with("http://remote:9999", "custom_coll")
        assert server.embedder is mock_embedder
        assert server.db_client is mock_db


class TestMemoryManagerFromConfigUsesServerConfigChromadbUrlCollectionAndEmbeddingModel:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#652-startup-stdio
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d2-canonical-factory-store-config-at-startup-reuse-shared-embedder
    def test_memory_manager_from_config_uses_server_config_chromadb_url_collection_and_embedding_model(
        self,
    ):
        server.server_config = ServerConfig(
            chromadb_host="remote",
            chromadb_port=8888,
            collection_name="my_coll",
            embedding_model="my-model",
        )
        server.embedder = MagicMock()

        with patch("memory_manager.MemoryManager") as mock_cls:
            mock_cls.return_value = MagicMock()
            server._memory_manager_from_config()

        mock_cls.assert_called_once_with(
            chromadb_url="http://remote:8888",
            collection_name="my_coll",
            embedding_model="my-model",
            persist_directory="./data/chroma_db",
            embedder=server.embedder,
        )


class TestMemoryManagerFromConfigReusesStartupEmbedder:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#652-startup-stdio
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d2-canonical-factory-store-config-at-startup-reuse-shared-embedder
    def test_memory_manager_from_config_reuses_startup_embedder(self):
        server.server_config = ServerConfig()
        startup_embedder = MagicMock()
        server.embedder = startup_embedder

        with patch("memory_manager.MemoryManager") as mock_cls:
            mock_cls.return_value = MagicMock()
            server._memory_manager_from_config()

        assert mock_cls.call_args.kwargs["embedder"] is startup_embedder


class TestMemoryManagerFromConfigPassesPersistDirectoryDefault:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#652-startup-stdio
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d3-persist_directory-for-mcp-backup_memory
    def test_memory_manager_from_config_passes_persist_directory_default(self):
        server.server_config = ServerConfig()
        server.embedder = MagicMock()

        with patch("memory_manager.MemoryManager") as mock_cls:
            mock_cls.return_value = MagicMock()
            server._memory_manager_from_config()

        assert mock_cls.call_args.kwargs["persist_directory"] == "./data/chroma_db"


class TestHandleUpdateMemoryWiresMemoryManagerWithServerConfig:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#arguments
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d1-manager-handlers-use-startup-serverconfig
    @pytest.mark.asyncio
    async def test_handle_update_memory_wires_memory_manager_with_server_config(self):
        server.server_config = ServerConfig(
            chromadb_host="remote",
            chromadb_port=7777,
            collection_name="prod",
            embedding_model="prod-model",
        )
        server.embedder = MagicMock()
        mock_manager = MagicMock()
        mock_manager.update_memory.return_value = True
        mock_manager.get_memory.return_value = {
            "id": "doc-1",
            "document": "body",
            "metadata": {"title": "T", "tags": []},
        }

        with patch("memory_manager.MemoryManager", return_value=mock_manager) as mock_cls:
            await server.handle_update_memory({"doc_id": "doc-1", "title": "T"})

        mock_cls.assert_called_once_with(
            chromadb_url="http://remote:7777",
            collection_name="prod",
            embedding_model="prod-model",
            persist_directory="./data/chroma_db",
            embedder=server.embedder,
        )
        mock_manager.close.assert_called_once()


class TestHandleBackupMemoryWiresPersistDirectoryDefault:
    # Spec-Anchor: proj-spec/chapters/07.6-tool-backup-memory.md#behavior
    # Change-Anchor: proj-spec/change-specs/mcp-manager-config-parity.md#d3-persist_directory-for-mcp-backup_memory
    @pytest.mark.asyncio
    async def test_handle_backup_memory_wires_persist_directory_default(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        server.server_config = ServerConfig()
        server.embedder = MagicMock()
        mock_manager = MagicMock()
        mock_manager.backup.return_value = str(tmp_path / "backups" / "test.tar.gz")

        with patch("memory_manager.MemoryManager", return_value=mock_manager) as mock_cls:
            await server.handle_backup_memory({"backup_name": "test"})

        assert mock_cls.call_args.kwargs["persist_directory"] == "./data/chroma_db"
        mock_manager.close.assert_called_once()


class TestListToolsReturnsAllSevenToolNames:
    # Spec-Anchor: proj-spec/chapters/07-mcp-tool-interface.md#sub-chapters
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d5-mcp-tool-surface
    @pytest.mark.asyncio
    async def test_list_tools_returns_all_seven_tool_names(self):
        tools = await server.list_tools()
        names = {tool.name for tool in tools}
        assert names == {
            "add_memory",
            "search_memory",
            "list_by_tags",
            "get_memory",
            "delete_memory",
            "backup_memory",
            "update_memory",
        }


class TestHandleUpdateMemoryReturnsConfirmationOnSuccess:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#returns
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d5-mcp-tool-surface
    @pytest.mark.asyncio
    async def test_handle_update_memory_returns_confirmation_on_success(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.return_value = True
        mock_manager.get_memory.return_value = {
            "id": "doc-1",
            "document": "body",
            "metadata": {"title": "Updated Title", "tags": ["x", "y"]},
        }

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            result = await server.handle_update_memory(
                {"doc_id": "doc-1", "title": "Updated Title"}
            )

        assert result == (
            "✓ Memory updated: doc-1\n"
            "Title: Updated Title\n"
            "Tags: x, y"
        )


class TestHandleUpdateMemoryReturnsNotFoundMessageWhenMissing:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#returns
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d5-mcp-tool-surface
    @pytest.mark.asyncio
    async def test_handle_update_memory_returns_not_found_message_when_missing(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.return_value = False

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            result = await server.handle_update_memory(
                {"doc_id": "missing-id", "title": "X"}
            )

        assert result == "Memory not found: missing-id"


class TestHandleUpdateMemoryRejectsDocIdOnlyWithExactErrorMessage:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#returns
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d5-mcp-tool-surface
    @pytest.mark.asyncio
    async def test_handle_update_memory_rejects_doc_id_only_with_exact_error_message(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.side_effect = ValueError(
            "at least one of content, title, tags, doc_type, metadata required"
        )

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            result = await server.handle_update_memory({"doc_id": "doc-1"})

        assert (
            result
            == "Error: at least one of content, title, tags, doc_type, metadata required"
        )
        mock_manager.close.assert_called_once()


class TestHandleUpdateMemoryRejectsNullContentAsNotProvided:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#arguments
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    @pytest.mark.asyncio
    async def test_handle_update_memory_rejects_null_content_as_not_provided(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.side_effect = ValueError(
            "at least one of content, title, tags, doc_type, metadata required"
        )

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            result = await server.handle_update_memory(
                {"doc_id": "doc-1", "content": None}
            )

        assert (
            result
            == "Error: at least one of content, title, tags, doc_type, metadata required"
        )


class TestHandleUpdateMemoryRejectsEmptyAndWhitespaceContent:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#arguments
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    @pytest.mark.asyncio
    async def test_handle_update_memory_rejects_empty_and_whitespace_content(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.side_effect = ValueError(
            "at least one of content, title, tags, doc_type, metadata required"
        )

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            for content in ["", " "]:
                result = await server.handle_update_memory(
                    {"doc_id": "doc-1", "content": content}
                )
                assert (
                    result
                    == "Error: at least one of content, title, tags, doc_type, metadata required"
                )


class TestHandleUpdateMemoryMetadataOnlyWhenContentNull:
    # Spec-Anchor: proj-spec/chapters/07.7-tool-update-memory.md#arguments
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    @pytest.mark.asyncio
    async def test_handle_update_memory_metadata_only_when_content_null(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.return_value = True
        mock_manager.get_memory.return_value = {
            "id": "doc-1",
            "document": "body",
            "metadata": {"title": "T", "tags": ["a"]},
        }

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            result = await server.handle_update_memory(
                {
                    "doc_id": "doc-1",
                    "content": None,
                    "metadata": {"related_to": ["peer"]},
                }
            )

        assert result.startswith("✓ Memory updated:")
        mock_manager.update_memory.assert_called_once()
        call_kwargs = mock_manager.update_memory.call_args.kwargs
        assert call_kwargs["metadata"] == {"related_to": ["peer"]}
        assert "content" not in call_kwargs


class TestHandleUpdateMemoryMetadataOnlyDelegatesToMemoryManager:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#mutating-tools
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d5-mcp-tool-surface
    @pytest.mark.asyncio
    async def test_handle_update_memory_metadata_only_delegates_to_memory_manager(self):
        mock_manager = MagicMock()
        mock_manager.update_memory.return_value = True
        mock_manager.get_memory.return_value = {
            "id": "doc-1",
            "document": "body",
            "metadata": {"title": "New", "tags": []},
        }

        with patch("memory_manager.MemoryManager", return_value=mock_manager) as mock_cls:
            await server.handle_update_memory(
                {"doc_id": "doc-1", "title": "New", "tags": []}
            )

        mock_cls.assert_called_once()
        mock_manager.update_memory.assert_called_once_with(
            "doc-1", title="New", tags=[]
        )
        mock_manager.close.assert_called_once()


class TestHandleAddMemoryReturnsConfirmationWithId:
    # Spec-Anchor: proj-spec/chapters/07.1-tool-add-memory.md#returns
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#654-output-prefixes
    @pytest.mark.asyncio
    async def test_handle_add_memory_returns_confirmation_with_id(self):
        server.db_client.add.return_value = ["new-id-123"]

        result = await server.handle_add_memory(
            {
                "content": "Body",
                "title": "Title",
                "tags": ["a", "b"],
                "doc_type": "knowledge",
            }
        )

        assert result.startswith("✓")
        assert "new-id-123" in result
        assert "Title" in result
        server.db_client.add.assert_called_once()


class TestHandleSearchMemoryReturnsNoResultsMessageWhenEmpty:
    # Spec-Anchor: proj-spec/chapters/07.2-tool-search-memory.md#returns
    @pytest.mark.asyncio
    async def test_handle_search_memory_returns_no_results_message_when_empty(self):
        server.db_client.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]],
        }

        result = await server.handle_search_memory({"query": "nothing here"})

        assert result == "No results found."


class TestHandleGetMemoryReturnsNotFoundWhenMissing:
    # Spec-Anchor: proj-spec/chapters/07.4-tool-get-memory.md#returns
    @pytest.mark.asyncio
    async def test_handle_get_memory_returns_not_found_when_missing(self):
        server.db_client.get.return_value = {"ids": [], "documents": [], "metadatas": []}

        result = await server.handle_get_memory({"doc_id": "missing"})

        assert "not found" in result.lower()


class TestHandleGetMemoryReturnsContentWhenFound:
    # Spec-Anchor: proj-spec/chapters/07.4-tool-get-memory.md#returns
    @pytest.mark.asyncio
    async def test_handle_get_memory_returns_content_when_found(self):
        server.db_client.get.return_value = {
            "ids": ["id-1"],
            "documents": ["Full content"],
            "metadatas": [{"title": "T", "tags": ["a"], "doc_type": "knowledge"}],
        }

        result = await server.handle_get_memory({"doc_id": "id-1"})

        assert "Full content" in result
        assert "id-1" in result


class TestHandleDeleteMemoryReturnsConfirmation:
    # Spec-Anchor: proj-spec/chapters/07.5-tool-delete-memory.md#returns
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#654-output-prefixes
    @pytest.mark.asyncio
    async def test_handle_delete_memory_returns_confirmation(self):
        result = await server.handle_delete_memory({"doc_id": "id-1"})

        assert result.startswith("✓")
        server.db_client.delete.assert_called_once_with(["id-1"])


class TestCallToolReturnsErrorPrefixWhenHandlerRaises:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#653-error-handling
    @pytest.mark.asyncio
    async def test_call_tool_returns_error_prefix_when_handler_raises(self):
        async def failing_handler(arguments):
            raise RuntimeError("boom")

        with patch.dict(server.TOOL_HANDLERS, {"add_memory": failing_handler}):
            result = await server.call_tool(
                "add_memory", {"content": "x", "title": "t", "tags": ["a"]}
            )

        assert len(result) == 1
        assert isinstance(result[0], TextContent)
        assert result[0].text.startswith("Error:")


class TestCallToolReturnsUnknownToolWithErrorPrefix:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#653-error-handling
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d6-mcp-error-consistency
    @pytest.mark.asyncio
    async def test_call_tool_returns_unknown_tool_with_error_prefix(self):
        result = await server.call_tool("nonexistent", {})

        assert result[0].text == "Error: Unknown tool: nonexistent"


class TestImportingServerDoesNotConfigureLogging:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#http-logging
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d6-mcp-error-consistency
    def test_importing_server_does_not_configure_logging(self):
        repo_root = Path(__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONPATH": str(repo_root)}
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import logging; import mcp_server.server; "
                "print(len(logging.getLogger().handlers))",
            ],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout.strip() == "0"


class TestHandleBackupMemoryCreatesArchive:
    # Spec-Anchor: proj-spec/chapters/07.6-tool-backup-memory.md#behavior
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d11-testing
    @pytest.mark.asyncio
    async def test_handle_backup_memory_creates_archive(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        mock_manager = MagicMock()
        mock_manager.backup.return_value = str(tmp_path / "backups" / "test.tar.gz")

        with patch("memory_manager.MemoryManager", return_value=mock_manager):
            result = await server.handle_backup_memory({"backup_name": "test"})

        assert result.startswith("✓")
        mock_manager.backup.assert_called_once()
        mock_manager.close.assert_called_once()
