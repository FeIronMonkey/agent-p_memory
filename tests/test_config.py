"""Unit tests for ServerConfig defaults."""

import logging

from mcp_server.config import ServerConfig
from mcp_server.server import configure_logging


class TestServerConfigDefaultsMatchSpec:
    # Spec-Anchor: proj-spec/chapters/06.4-server-config.md#environment-overrides
    def test_server_config_defaults_match_spec(self):
        config = ServerConfig()

        assert config.chromadb_host == "localhost"
        assert config.chromadb_port == 8001
        assert config.embedding_model == "sentence-transformers/all-mpnet-base-v2"
        assert config.collection_name == "agent_memory"
        assert config.log_level == "INFO"
        assert config.chromadb_url == "http://localhost:8001"


class TestServerConfigReadsEnvironmentVariables:
    # Spec-Anchor: proj-spec/chapters/06.4-server-config.md#environment-overrides
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d2-configuration-from-environment
    def test_server_config_reads_environment_variables(self, monkeypatch):
        monkeypatch.setenv("CHROMADB_HOST", "remote")
        monkeypatch.setenv("CHROMADB_PORT", "9999")
        monkeypatch.setenv("EMBEDDING_MODEL", "other-model")
        monkeypatch.setenv("COLLECTION_NAME", "other_collection")
        monkeypatch.setenv("LOG_LEVEL", "DEBUG")

        config = ServerConfig.from_env()

        assert config.chromadb_host == "remote"
        assert config.chromadb_port == 9999
        assert config.embedding_model == "other-model"
        assert config.collection_name == "other_collection"
        assert config.log_level == "DEBUG"
        assert config.chromadb_url == "http://remote:9999"


class TestConfigureLoggingUsesConfigLogLevel:
    # Spec-Anchor: proj-spec/chapters/06.5-mcp-server-and-http-entry.md#http-logging
    # Change-Anchor: proj-spec/change-specs/quirk-remediation.md#d2-configuration-from-environment
    def test_configure_logging_uses_config_log_level(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        config = ServerConfig(log_level="DEBUG")
        configure_logging(config)
        root_logger = logging.getLogger()
        assert root_logger.level == logging.DEBUG
