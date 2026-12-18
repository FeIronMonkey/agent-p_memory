"""Integration tests for export/import and backup/restore round-trips (§14 #9)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import time
import uuid
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

from memory_cli import cli
from memory_manager import MemoryManager

REPO_ROOT = Path(__file__).resolve().parents[1]
CHROMA_DATA = REPO_ROOT / "data" / "chroma_db"
COMPOSE_FILE = REPO_ROOT / "docker" / "docker-compose.yaml"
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


def _docker_command() -> list[str]:
    docker = shutil.which("docker")
    if docker is None:
        rancher_docker = "/opt/rancher-desktop/resources/resources/linux/bin/docker"
        docker = rancher_docker if os.path.isfile(rancher_docker) else "docker"
    return [docker]


def _docker_env() -> dict[str, str]:
    env = os.environ.copy()
    if "DOCKER_HOST" not in env and os.path.exists(os.path.expanduser("~/.rd/docker.sock")):
        env["DOCKER_HOST"] = f"unix://{os.path.expanduser('~/.rd/docker.sock')}"
    rancher_bin = "/opt/rancher-desktop/resources/resources/linux/bin"
    if os.path.isdir(rancher_bin):
        env["PATH"] = f"{rancher_bin}:{env.get('PATH', '')}"
    return env


def _compose(*args: str) -> subprocess.CompletedProcess[str]:
    cmd = [*_docker_command(), "compose", "-f", str(COMPOSE_FILE), *args]
    return subprocess.run(cmd, capture_output=True, text=True, env=_docker_env(), check=False)


def _wait_for_chromadb(timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(V2_HEARTBEAT, timeout=2.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    pytest.fail("ChromaDB did not become reachable after restore")


def _clear_chroma_data_dir() -> None:
    CHROMA_DATA.mkdir(parents=True, exist_ok=True)
    for child in CHROMA_DATA.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


pytestmark = pytest.mark.skipif(
    not chromadb_available(),
    reason="ChromaDB not reachable at localhost:8001",
)


@pytest.fixture
def unique_collection() -> str:
    return f"roundtrip_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def chroma_data_snapshot():
    """Preserve chroma_db across the destructive backup-restore test."""
    snapshot = REPO_ROOT / "data" / ".test_chroma_snapshot"
    if snapshot.exists():
        shutil.rmtree(snapshot)
    if CHROMA_DATA.exists():
        shutil.copytree(CHROMA_DATA, snapshot)
    yield snapshot
    _compose("stop", "chromadb")
    _clear_chroma_data_dir()
    if snapshot.exists():
        for item in snapshot.iterdir():
            dest = CHROMA_DATA / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)
    _compose("up", "-d", "chromadb")
    _wait_for_chromadb()
    if snapshot.exists():
        shutil.rmtree(snapshot)


def _seed_memories(collection: str) -> tuple[MemoryManager, dict[str, dict]]:
    manager = MemoryManager(collection_name=collection)
    doc_ids = [
        manager.add_memory(
            content="Round-trip alpha content for export verification.",
            title="Round-trip Alpha",
            tags=["roundtrip", "alpha"],
            doc_type="knowledge",
        ),
        manager.add_memory(
            content="Round-trip beta content for export verification.",
            title="Round-trip Beta",
            tags=["roundtrip", "beta"],
            doc_type="project",
        ),
    ]
    time.sleep(0.5)
    expected = {
        doc_id: manager.get_memory(doc_id)
        for doc_id in doc_ids
    }
    assert all(item is not None for item in expected.values())
    return manager, expected


class TestExportImportRoundTripReproducesStore:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-9-backup-and-export-round-trip
    # Spec-Anchor: proj-spec/chapters/10.6-backup-and-restore.md#portable-json-exportimport
    def test_export_import_round_trip_reproduces_store(
        self, unique_collection: str, tmp_path: Path
    ):
        source_collection = unique_collection
        import_collection = f"{source_collection}_import"
        _, expected = _seed_memories(source_collection)

        export_path = tmp_path / "exports" / "memories.json"
        runner = CliRunner()

        export_result = runner.invoke(
            cli,
            ["--collection", source_collection, "export", "-o", str(export_path)],
        )
        assert export_result.exit_code == 0, export_result.output
        assert export_path.exists()

        import_result = runner.invoke(
            cli,
            ["--collection", import_collection, "import-cmd", "-i", str(export_path)],
        )
        assert import_result.exit_code == 0, import_result.output

        restored = MemoryManager(collection_name=import_collection)
        try:
            assert restored.count_memories() == len(expected)
            for doc_id, original in expected.items():
                actual = restored.get_memory(doc_id)
                assert actual is not None
                assert actual["document"] == original["document"]
                assert actual["metadata"]["title"] == original["metadata"]["title"]
                assert actual["metadata"]["tags"] == original["metadata"]["tags"]
                assert actual["metadata"]["doc_type"] == original["metadata"]["doc_type"]
        finally:
            restored.close()


class TestBackupRestoreRoundTripReproducesStore:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-9-backup-and-export-round-trip
    # Spec-Anchor: proj-spec/chapters/10.6-backup-and-restore.md#file-backup-targz
    def test_backup_restore_round_trip_reproduces_store(
        self,
        unique_collection: str,
        tmp_path: Path,
        chroma_data_snapshot: Path,
    ):
        del chroma_data_snapshot  # fixture side-effect only
        manager, expected = _seed_memories(unique_collection)

        backup_base = tmp_path / "backup" / unique_collection
        archive_path = manager.backup(str(backup_base))
        manager.close()
        assert Path(archive_path).exists()

        stop = _compose("stop", "chromadb")
        assert stop.returncode == 0, stop.stderr

        _clear_chroma_data_dir()
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(path=REPO_ROOT / "data", filter="data")

        start = _compose("up", "-d", "chromadb")
        assert start.returncode == 0, start.stderr
        _wait_for_chromadb()
        time.sleep(1.0)

        restored = MemoryManager(collection_name=unique_collection)
        try:
            assert restored.count_memories() == len(expected)
            for doc_id, original in expected.items():
                actual = restored.get_memory(doc_id)
                assert actual is not None
                assert actual["document"] == original["document"]
                assert actual["metadata"]["title"] == original["metadata"]["title"]
                assert actual["metadata"]["tags"] == original["metadata"]["tags"]
                assert actual["metadata"]["doc_type"] == original["metadata"]["doc_type"]
        finally:
            restored.close()
