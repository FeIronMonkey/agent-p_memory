"""End-to-end CLI smoke tests against live ChromaDB (§14 #4)."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from memory_cli import cli
from memory_manager import MemoryManager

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


pytestmark = pytest.mark.skipif(
    not chromadb_available(),
    reason="ChromaDB not reachable at localhost:8001",
)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def cli_collection() -> str:
    return f"cli_smoke_{uuid.uuid4().hex[:8]}"


class TestCliEndToEndSmokeCoversAllCommands:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-4-cli-end-to-end
    # Spec-Anchor: proj-spec/chapters/06.7-cli.md#commands
    # Change-Anchor: proj-spec/change-specs/cli-update-memory.md#d1-command-surface
    def test_cli_end_to_end_smoke_covers_all_commands(
        self,
        runner: CliRunner,
        cli_collection: str,
        tmp_path: Path,
    ):
        base = ["--collection", cli_collection]
        import_collection = f"{cli_collection}_import"

        status = runner.invoke(cli, ["status"])
        assert status.exit_code == 0, status.output

        add = runner.invoke(
            cli,
            [
                *base,
                "add",
                "--title",
                "CLI Smoke Alpha",
                "--tags",
                "cli-smoke,alpha",
                "--content",
                "CLI smoke test content for semantic search.",
            ],
        )
        assert add.exit_code == 0, add.output

        add_second = runner.invoke(
            cli,
            [
                *base,
                "add",
                "--title",
                "CLI Smoke Beta",
                "--tags",
                "cli-smoke,beta",
                "--content",
                "Second memory for delete verification.",
            ],
        )
        assert add_second.exit_code == 0, add_second.output
        time.sleep(0.5)

        export_path = tmp_path / "exports" / "cli-smoke.json"
        export_result = runner.invoke(
            cli,
            [*base, "export", "-o", str(export_path)],
        )
        assert export_result.exit_code == 0, export_result.output
        export_data = json.loads(export_path.read_text())
        doc_ids = [memory["id"] for memory in export_data["memories"]]
        assert len(doc_ids) >= 2
        delete_id = doc_ids[0]

        search = runner.invoke(
            cli,
            [*base, "search", "semantic search smoke", "-n", "3", "--tags", "cli-smoke"],
        )
        assert search.exit_code == 0, search.output

        list_result = runner.invoke(
            cli,
            [*base, "list", "--tags", "cli-smoke", "--tag-mode", "any"],
        )
        assert list_result.exit_code == 0, list_result.output

        get_result = runner.invoke(cli, [*base, "get", delete_id])
        assert get_result.exit_code == 0, get_result.output
        assert "CLI Smoke" in get_result.output

        metadata_update_id = doc_ids[0]
        content_update_id = doc_ids[1]
        metadata_update = runner.invoke(
            cli,
            [
                *base,
                "update",
                metadata_update_id,
                "--metadata",
                "{}",
            ],
        )
        assert metadata_update.exit_code == 0, metadata_update.output
        assert f"Updated memory {metadata_update_id}" in metadata_update.output

        content_update = runner.invoke(
            cli,
            [
                *base,
                "update",
                content_update_id,
                "--content",
                "Second memory updated via CLI update command.",
            ],
        )
        assert content_update.exit_code == 0, content_update.output

        get_updated = runner.invoke(cli, [*base, "get", content_update_id])
        assert get_updated.exit_code == 0, get_updated.output
        assert "Second memory updated via CLI update command." in get_updated.output

        count_before = runner.invoke(cli, [*base, "count"])
        assert count_before.exit_code == 0, count_before.output
        assert int(count_before.output.strip()) >= 2

        import_result = runner.invoke(
            cli,
            [
                "--collection",
                import_collection,
                "import-cmd",
                "-i",
                str(export_path),
            ],
        )
        assert import_result.exit_code == 0, import_result.output
        imported = MemoryManager(collection_name=import_collection)
        try:
            assert imported.count_memories() == len(doc_ids)
        finally:
            imported.close()

        delete_result = runner.invoke(
            cli,
            [*base, "delete", delete_id],
            input="y\n",
        )
        assert delete_result.exit_code == 0, delete_result.output

        get_deleted = runner.invoke(cli, [*base, "get", delete_id])
        assert get_deleted.exit_code == 1, get_deleted.output

        count_after = runner.invoke(cli, [*base, "count"])
        assert count_after.exit_code == 0, count_after.output
        assert int(count_after.output.strip()) == int(count_before.output.strip()) - 1

        backup_result = runner.invoke(
            cli,
            [*base, "backup", "-o", str(tmp_path / "backup" / cli_collection)],
        )
        assert backup_result.exit_code == 0, backup_result.output
        assert Path(f"{tmp_path / 'backup' / cli_collection}.tar.gz").exists()
