"""MCP server configuration defaults."""

from __future__ import annotations

import os

from pydantic import BaseModel, computed_field, field_validator


class ServerConfig(BaseModel):
    """Configuration for the agent-memory MCP server."""

    chromadb_host: str = "localhost"
    chromadb_port: int = 8001
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    collection_name: str = "agent_memory"
    log_level: str = "INFO"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def chromadb_url(self) -> str:
        return f"http://{self.chromadb_host}:{self.chromadb_port}"

    @field_validator("chromadb_port", mode="before")
    @classmethod
    def _coerce_port(cls, value: object) -> object:
        if isinstance(value, str) and value.isdigit():
            return int(value)
        return value

    @classmethod
    def from_env(cls) -> "ServerConfig":
        """Build config from defaults with optional environment overrides."""
        overrides: dict[str, object] = {}
        if host := os.environ.get("CHROMADB_HOST"):
            overrides["chromadb_host"] = host
        if port := os.environ.get("CHROMADB_PORT"):
            overrides["chromadb_port"] = port
        if model := os.environ.get("EMBEDDING_MODEL"):
            overrides["embedding_model"] = model
        if collection := os.environ.get("COLLECTION_NAME"):
            overrides["collection_name"] = collection
        if log_level := os.environ.get("LOG_LEVEL"):
            overrides["log_level"] = log_level
        return cls(**overrides)
