"""Thin HTTP client wrapper over chromadb.HttpClient."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import chromadb


class ChromaDBClient:
    """ChromaDB HTTP client used by the MCP server."""

    def __init__(self, chromadb_url: str, collection_name: str):
        parsed = urlparse(chromadb_url)
        host = parsed.hostname or "localhost"
        port = parsed.port or 8001
        self.collection_name = collection_name
        self._client = chromadb.HttpClient(host=host, port=port)
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def add(
        self,
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
        ids: list[str] | None = None,
    ) -> list[str]:
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in documents]
        enriched: list[dict[str, Any]] = []
        for meta in metadatas:
            entry = dict(meta)
            if "timestamp" not in entry:
                entry["timestamp"] = (
                    datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
                )
            enriched.append(entry)
        self._collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=enriched,
        )
        return ids

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._collection.query(
            query_embeddings=query_embeddings,
            n_results=n_results,
            where=where,
        )

    def get(
        self,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        return self._collection.get(ids=ids, where=where, limit=limit)

    def update(
        self,
        ids: list[str],
        metadatas: list[dict[str, Any]],
        documents: list[str] | None = None,
        embeddings: list[list[float]] | None = None,
    ) -> None:
        if documents is not None and embeddings is not None:
            self._collection.update(
                ids=ids,
                metadatas=metadatas,
                documents=documents,
                embeddings=embeddings,
            )
        elif documents is None and embeddings is None:
            self._collection.update(ids=ids, metadatas=metadatas)
        else:
            raise ValueError(
                "documents and embeddings must both be provided or both omitted"
            )

    def delete(self, ids: list[str]) -> None:
        self._collection.delete(ids=ids)

    def count(self) -> int:
        return self._collection.count()

    def close(self) -> None:
        pass
