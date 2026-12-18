"""Tests for operation scripts (§10.3)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
V2_HEARTBEAT = "http://localhost:8001/api/v2/heartbeat"


def _run_script(name: str, *args: str, env: dict | None = None, cwd: Path | None = None):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        ["bash", str(SCRIPTS / name), *args],
        cwd=cwd or REPO_ROOT,
        env=merged,
        capture_output=True,
        text=True,
    )


def chromadb_available() -> bool:
    try:
        response = httpx.get(V2_HEARTBEAT, timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


class TestAllScriptsPassBashSyntaxCheck:
    # Impl-Only: structural — all operation scripts parse under bash -n
    @pytest.mark.parametrize(
        "script_name",
        [
            "install.sh",
            "setup.sh",
            "start.sh",
            "stop.sh",
            "restart.sh",
            "full_restart.sh",
            "uninstall.sh",
            "common.sh",
        ],
    )
    def test_script_passes_bash_syntax_check(self, script_name: str):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPTS / script_name)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


class TestInstallRequiresClaudeJson:
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#installsh
    def test_install_exits_non_zero_when_claude_json_missing(self, tmp_path: Path):
        fake_home = tmp_path / "home"
        fake_home.mkdir()
        result = _run_script("install.sh", env={"HOME": str(fake_home)})
        assert result.returncode != 0
        assert "claude.json" in (result.stdout + result.stderr).lower()


class TestSetupIsPathAgnostic:
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#setupsh
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d8-operation-scripts
    def test_setup_script_resolves_repo_root_from_script_location(self):
        content = (SCRIPTS / "setup.sh").read_text()
        assert 'dirname "$0"' in content
        assert "download_model.py" in content


class TestInstallInstallsCoreAndMcpRequirements:
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-2-installation-requirements
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#installsh
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d8-operation-scripts
    def test_install_script_installs_both_requirements_files(self):
        content = (SCRIPTS / "install.sh").read_text()
        assert "requirements.txt" in content
        assert "requirements-mcp.txt" in content
        assert "Python 3.11+" in content
        assert "docker info" in content
        assert "mkdir -p backups logs" in content


class TestFullRestartWaitsForHttpHealth:
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#full_restartsh
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d8-operation-scripts
    def test_full_restart_script_waits_for_http_health(self):
        content = (SCRIPTS / "full_restart.sh").read_text()
        assert "wait_for_http_health" in content


class TestUninstallStopsHttpServer:
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#uninstallsh
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d8-operation-scripts
    def test_uninstall_script_stops_http_server_and_removes_pid_file(self):
        content = (SCRIPTS / "uninstall.sh").read_text()
        assert ".http_server.pid" in content
        assert "kill_listeners_on_port" in content


class TestStartScriptRequiresVenv:
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#startsh
    def test_start_script_checks_for_venv_before_launch(self):
        content = (SCRIPTS / "start.sh").read_text()
        assert ".venv/bin/python" in content
        assert ".venv not found" in content


@pytest.fixture(scope="module")
def restore_chromadb_after_script_tests():
    was_available = chromadb_available()
    yield
    if not was_available or not shutil.which("docker"):
        return
    env = os.environ.copy()
    if "DOCKER_HOST" not in env and os.path.exists(os.path.expanduser("~/.rd/docker.sock")):
        env["DOCKER_HOST"] = f"unix://{os.path.expanduser('~/.rd/docker.sock')}"
    subprocess.run(
        ["bash", str(SCRIPTS / "stop.sh")],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
    )
    subprocess.run(
        ["docker", "compose", "-f", str(REPO_ROOT / "docker" / "docker-compose.yaml"), "up", "-d"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            if httpx.get(V2_HEARTBEAT, timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)


@pytest.mark.skipif(not chromadb_available(), reason="ChromaDB not reachable")
@pytest.mark.skipif(
    not (REPO_ROOT / ".venv" / "bin" / "python").is_file(),
    reason=".venv not found",
)
class TestStartStopScriptLifecycle:
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#startsh
    # Spec-Anchor: proj-spec/chapters/10.3-operation-scripts.md#stopsh
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#655-http-entry-serve_httppy
    def test_start_script_brings_up_http_health_and_stop_tears_down(
        self, restore_chromadb_after_script_tests
    ):
        del restore_chromadb_after_script_tests
        pid_file = REPO_ROOT / ".http_server.pid"
        if pid_file.exists():
            pid_file.unlink()

        port = 8012
        start = _run_script(
            "start.sh",
            env={
                "AGENT_MEMORY_HTTP_PORT": str(port),
                "AGENT_MEMORY_HTTP_HOST": "127.0.0.1",
            },
        )
        assert start.returncode == 0, start.stdout + start.stderr
        assert pid_file.exists()

        health = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5.0)
        assert health.status_code == 200
        assert health.json()["service"] == "agent-memory-mcp"

        stop = _run_script(
            "stop.sh",
            env={"AGENT_MEMORY_HTTP_PORT": str(port)},
        )
        assert stop.returncode == 0, stop.stdout + stop.stderr
        assert not pid_file.exists()

        # Bring ChromaDB back for the rest of the suite (stop.sh runs compose down)
        env = os.environ.copy()
        if "DOCKER_HOST" not in env and os.path.exists(os.path.expanduser("~/.rd/docker.sock")):
            env["DOCKER_HOST"] = f"unix://{os.path.expanduser('~/.rd/docker.sock')}"
        subprocess.run(
            ["docker", "compose", "-f", str(REPO_ROOT / "docker" / "docker-compose.yaml"), "up", "-d"],
            cwd=REPO_ROOT,
            env=env,
            check=True,
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if httpx.get(V2_HEARTBEAT, timeout=1.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        else:
            pytest.fail("ChromaDB did not come back after stop.sh test")
