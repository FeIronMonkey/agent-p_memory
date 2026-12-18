"""Repository structure, packaging, and gitignore (§5, §10.5)."""

from __future__ import annotations

from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSpecFileStructureExists:
    # Spec-Anchor: proj-spec/chapters/05-file-and-directory-structure.md#5-file-directory-structure
    # Spec-Anchor: proj-spec/chapters/14-acceptance-criteria.md#criterion-1-directory-and-file-structure
    def test_spec_file_structure_exists(self):
        required = [
            "memory_manager.py",
            "memory_cli.py",
            "serve_http.py",
            "download_model.py",
            "mcp_server/server.py",
            "docker/docker-compose.yaml",
            "scripts/install.sh",
            "scripts/setup.sh",
            "scripts/start.sh",
            "scripts/stop.sh",
            "data/chroma_db/.gitkeep",
            "data/backups/.gitkeep",
            "data/logs/.gitkeep",
            "data/models/.gitkeep",
            "backups/.gitkeep",
            "logs/.gitkeep",
        ]
        for rel in required:
            assert (REPO_ROOT / rel).exists(), rel


class TestGitignoreIgnoresRuntimeArtifacts:
    # Spec-Anchor: proj-spec/chapters/05-file-and-directory-structure.md#52-gitignore-behavior
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d10-gitignore
    def test_gitignore_ignores_http_server_pid_and_venv(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text()
        ignore_rules = [
            line.strip()
            for line in gitignore.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        assert ".http_server.pid" in ignore_rules
        assert ".venv/" in ignore_rules
        assert "exports/**" in ignore_rules
        assert ".cursor/" in ignore_rules

    # Spec-Anchor: proj-spec/chapters/05-file-and-directory-structure.md#52-gitignore-behavior
    def test_gitignore_keeps_runtime_gitkeep_files(self):
        gitignore = (REPO_ROOT / ".gitignore").read_text()
        for marker in (
            "!data/chroma_db/.gitkeep",
            "!data/backups/.gitkeep",
            "!data/logs/.gitkeep",
            "!data/models/.gitkeep",
            "!backups/.gitkeep",
            "!logs/.gitkeep",
            "!models/.gitkeep",
        ):
            assert marker in gitignore


class TestRequirementsIncludeChromadbAndHttpDeps:
    # Spec-Anchor: proj-spec/chapters/10.5-packaging.md#requirements-files
    # Spec-Anchor: proj-spec/chapters/04-technology-stack.md#41-core-dependencies
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d7-dependencies-and-packaging
    def test_requirements_include_chromadb_and_http_deps(self):
        core = (REPO_ROOT / "requirements.txt").read_text()
        mcp = (REPO_ROOT / "requirements-mcp.txt").read_text()
        dev = (REPO_ROOT / "requirements-dev.txt").read_text()

        assert "chromadb" in core
        assert "uvicorn" in mcp
        assert "starlette" in mcp
        assert "pytest" in dev
        assert "pytest-asyncio" in dev


class TestPyprojectDeclaresRootPyModules:
    # Spec-Anchor: proj-spec/chapters/10.5-packaging.md#105-packaging
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d7-dependencies-and-packaging
    def test_pyproject_declares_root_py_modules(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        py_modules = data["tool"]["setuptools"]["py-modules"]
        assert "memory_manager" in py_modules
        assert "memory_cli" in py_modules
        assert "serve_http" in py_modules
        assert "download_model" in py_modules

    # Spec-Anchor: proj-spec/chapters/10.5-packaging.md#105-packaging
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d7-dependencies-and-packaging
    def test_pyproject_declares_chromadb_dependency(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        deps = data["project"]["dependencies"]
        assert any(dep.startswith("chromadb") for dep in deps)
