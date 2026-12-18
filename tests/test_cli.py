"""Unit tests for the Click CLI with mocked MemoryManager."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest
from click.testing import CliRunner

from memory_cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def mock_manager():
    manager = MagicMock()
    manager.add_memory.return_value = "12345678-abcd-efgh-ijkl-1234567890ab"
    manager.search_memory.return_value = []
    manager.filter_memories.return_value = []
    manager.get_by_type.return_value = []
    manager.get_memory.return_value = None
    manager.update_memory.return_value = True
    manager.count_memories.return_value = 7
    manager.backup.return_value = "/tmp/backup.tar.gz"
    manager.export_json.return_value = "/tmp/export.json"
    manager.import_json.return_value = 3
    return manager


@pytest.fixture
def manager_patch(mock_manager):
    with patch("memory_cli.MemoryManager", return_value=mock_manager):
        yield mock_manager


class TestCliCountPrintsTotalFromManager:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_count_prints_total_from_manager(self, runner, manager_patch):
        result = runner.invoke(cli, ["count"])

        assert result.exit_code == 0
        assert result.output.strip() == "7"
        manager_patch.count_memories.assert_called_once()
        manager_patch.close.assert_called_once()


class TestCliAddCallsManagerWithParsedTags:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_add_calls_manager_with_parsed_tags(self, runner, manager_patch):
        result = runner.invoke(
            cli,
            [
                "add",
                "--title",
                "My Title",
                "--tags",
                "python, testing",
                "--content",
                "Body text",
            ],
        )

        assert result.exit_code == 0
        manager_patch.add_memory.assert_called_once_with(
            content="Body text",
            title="My Title",
            tags=["python", "testing"],
            doc_type="knowledge",
        )


class TestCliListRequiresTagsOrType:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_list_requires_tags_or_type(self, runner, manager_patch):
        result = runner.invoke(cli, ["list"])

        assert result.exit_code == 1
        assert "Provide --tags and/or --type" in result.output
        manager_patch.filter_memories.assert_not_called()


class TestCliListAppliesTagsAndTypeWhenBothGiven:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d3-cli-honors-global-options
    def test_cli_list_applies_tags_and_type_when_both_given(
        self, runner, manager_patch
    ):
        result = runner.invoke(
            cli,
            ["list", "--tags", "python", "--type", "knowledge", "--tag-mode", "all"],
        )

        assert result.exit_code == 0
        manager_patch.filter_memories.assert_called_once_with(
            filter_tags=["python"],
            filter_doc_type="knowledge",
            tag_mode="all",
            limit=None,
        )
        manager_patch.get_by_type.assert_not_called()


class TestCliListUsesTypeWhenOnlyTypeGiven:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_list_uses_type_when_only_type_given(self, runner, manager_patch):
        result = runner.invoke(cli, ["list", "--type", "preference"])

        assert result.exit_code == 0
        manager_patch.get_by_type.assert_called_once_with("preference", limit=None)
        manager_patch.filter_memories.assert_not_called()


class TestCliSearchPassesFiltersToManager:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_search_passes_filters_to_manager(self, runner, manager_patch):
        result = runner.invoke(
            cli,
            [
                "search",
                "query text",
                "-n",
                "3",
                "--tags",
                "a,b",
                "--type",
                "knowledge",
                "--tag-mode",
                "all",
            ],
        )

        assert result.exit_code == 0
        manager_patch.search_memory.assert_called_once_with(
            query="query text",
            n_results=3,
            filter_tags=["a", "b"],
            filter_doc_type="knowledge",
            tag_mode="all",
        )


class TestCliGetExitsNonZeroWhenMemoryMissing:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_get_exits_non_zero_when_memory_missing(self, runner, manager_patch):
        result = runner.invoke(cli, ["get", "missing-id"])

        assert result.exit_code == 1
        assert "not found" in result.output.lower()


class TestCliDeleteSkipsWhenNotConfirmed:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_delete_skips_when_not_confirmed(self, runner, manager_patch):
        result = runner.invoke(cli, ["delete", "some-id"], input="n\n")

        assert result.exit_code == 0
        manager_patch.delete_memory.assert_not_called()


class TestCliDeleteCallsManagerWhenConfirmed:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_delete_calls_manager_when_confirmed(self, runner, manager_patch):
        result = runner.invoke(cli, ["delete", "some-id"], input="y\n")

        assert result.exit_code == 0
        manager_patch.delete_memory.assert_called_once_with("some-id")


class TestCliStatusUsesChromadbUrlFromGlobalOptions:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#global-options
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d3-cli-honors-global-options
    def test_cli_status_uses_chromadb_url_from_global_options(self, runner):
        mock_response = MagicMock()
        mock_response.status_code = 200

        with patch("memory_cli.httpx.get", return_value=mock_response) as mock_get:
            result = runner.invoke(
                cli,
                ["--chromadb-url", "http://other:9999", "status"],
            )

        assert result.exit_code == 0
        assert "running" in result.output.lower()
        mock_get.assert_called_once_with(
            "http://other:9999/api/v2/heartbeat", timeout=5.0
        )


class TestCliStatusExitsNonZeroWhenUnreachable:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    def test_cli_status_exits_non_zero_when_unreachable(self, runner):
        with patch(
            "memory_cli.httpx.get",
            side_effect=httpx.ConnectError("connection refused"),
        ):
            result = runner.invoke(cli, ["status"])

        assert result.exit_code == 1
        assert "not reachable" in result.output.lower()


class TestCliListShowsFullIds:
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d3-cli-honors-global-options
    def test_cli_list_shows_full_ids(self, runner, manager_patch):
        full_id = "12345678-abcd-efgh-ijkl-1234567890ab"
        manager_patch.filter_memories.return_value = [
            {
                "id": full_id,
                "document": "doc",
                "metadata": {
                    "title": "T",
                    "doc_type": "knowledge",
                    "tags": ["a"],
                },
            }
        ]

        result = runner.invoke(cli, ["list", "--tags", "a"])

        assert result.exit_code == 0
        assert full_id in result.output
        assert "12345678..." not in result.output


class TestCliUpdateCallsManagerWithContentAndParsedTags:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d2-cli-ux-and-exit-codes
    def test_cli_update_calls_manager_with_content_and_parsed_tags(
        self, runner, manager_patch
    ):
        doc_id = "12345678-abcd-efgh-ijkl-1234567890ab"
        manager_patch.update_memory.return_value = True

        result = runner.invoke(
            cli,
            [
                "update",
                doc_id,
                "--title",
                "My Title",
                "--tags",
                "python, testing",
                "--content",
                "Body text",
            ],
        )

        assert result.exit_code == 0
        manager_patch.update_memory.assert_called_once_with(
            doc_id,
            title="My Title",
            tags=["python", "testing"],
            content="Body text",
        )
        assert f"Updated memory {doc_id}" in result.output
        assert "Title: My Title" in result.output
        assert "Tags: python, testing" in result.output
        manager_patch.close.assert_called_once()


class TestCliUpdateExitsNonZeroWhenMemoryMissing:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d2-cli-ux-and-exit-codes
    def test_cli_update_exits_non_zero_when_memory_missing(self, runner, manager_patch):
        doc_id = "missing-id"
        manager_patch.update_memory.return_value = False

        result = runner.invoke(cli, ["update", doc_id, "--title", "X"])

        assert result.exit_code == 1
        assert f"Memory not found: {doc_id}" in result.output
        manager_patch.close.assert_called_once()


class TestCliUpdateRejectsDocIdOnly:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    def test_cli_update_rejects_doc_id_only(self, runner, manager_patch):
        result = runner.invoke(cli, ["update", "some-id"])

        assert result.exit_code == 1
        assert (
            "Provide at least one of --title, --tags, --type, --content, --file, --metadata"
            in result.output
        )
        manager_patch.update_memory.assert_not_called()


class TestCliUpdateAllowsMetadataOnly:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d3-delegation-to-memorymanagerupdate_memory
    # Change-Anchor: proj-spec/change-specs/update-memory-metadata.md#d1-update_memory-preserves-document-id
    def test_cli_update_allows_metadata_only(self, runner, manager_patch):
        doc_id = "12345678-abcd-efgh-ijkl-1234567890ab"
        manager_patch.update_memory.return_value = True

        result = runner.invoke(cli, ["update", doc_id, "--metadata", "{}"])

        assert result.exit_code == 0
        manager_patch.update_memory.assert_called_once_with(doc_id, metadata={})
        call_kwargs = manager_patch.update_memory.call_args.kwargs
        assert "content" not in call_kwargs


class TestCliUpdateRejectsInvalidMetadataJson:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    def test_cli_update_rejects_invalid_metadata_json(self, runner, manager_patch):
        result = runner.invoke(
            cli, ["update", "some-id", "--metadata", "{not-json"]
        )

        assert result.exit_code == 1
        assert "Invalid JSON for --metadata:" in result.output
        manager_patch.update_memory.assert_not_called()


class TestCliUpdateRejectsNonObjectMetadataJson:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    def test_cli_update_rejects_non_object_metadata_json(self, runner, manager_patch):
        result = runner.invoke(cli, ["update", "some-id", "--metadata", "[]"])

        assert result.exit_code == 1
        assert "--metadata must be a JSON object" in result.output
        manager_patch.update_memory.assert_not_called()


class TestCliUpdatePassesDocTypeFromTypeFlag:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    def test_cli_update_passes_doc_type_from_type_flag(self, runner, manager_patch):
        doc_id = "12345678-abcd-efgh-ijkl-1234567890ab"
        manager_patch.update_memory.return_value = True

        result = runner.invoke(
            cli, ["update", doc_id, "--type", "preference", "--title", "T"]
        )

        assert result.exit_code == 0
        manager_patch.update_memory.assert_called_once_with(
            doc_id, doc_type="preference", title="T"
        )


class TestCliUpdateReadsContentFromFileWhenFileGiven:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    def test_cli_update_reads_content_from_file_when_file_given(
        self, runner, manager_patch, tmp_path
    ):
        doc_id = "12345678-abcd-efgh-ijkl-1234567890ab"
        content_file = tmp_path / "body.md"
        content_file.write_text("File body text")
        manager_patch.update_memory.return_value = True

        result = runner.invoke(
            cli,
            [
                "update",
                doc_id,
                "--file",
                str(content_file),
                "--content",
                "Inline ignored",
                "--title",
                "T",
            ],
        )

        assert result.exit_code == 0
        assert "Warning: both --file and --content given; using --file" in result.output
        manager_patch.update_memory.assert_called_once_with(
            doc_id, title="T", content="File body text"
        )


class TestCliUpdateSurfacesValueErrorWithoutTraceback:
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d2-cli-ux-and-exit-codes
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d3-delegation-to-memorymanagerupdate_memory
    def test_cli_update_surfaces_value_error_without_traceback(
        self, runner, manager_patch
    ):
        error_message = "at least one of content, title, tags, doc_type, metadata required"
        manager_patch.update_memory.side_effect = ValueError(error_message)

        result = runner.invoke(cli, ["update", "some-id", "--content", ""])

        assert result.exit_code == 1
        assert error_message in result.output
        assert "Traceback" not in result.output
        manager_patch.close.assert_called_once()
