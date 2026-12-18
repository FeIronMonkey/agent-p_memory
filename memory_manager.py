"""Core Python API for agent memory CRUD and export."""

from __future__ import annotations

import json
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp_server.embeddings import EmbeddingModel
from mcp_server.filters import build_where_filter
from mcp_server.memory_client import ChromaDBClient

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
_OMITTED = object()


def normalize_update_optional_fields(
    *,
    content: Any = _OMITTED,
    title: Any = _OMITTED,
    tags: Any = _OMITTED,
    doc_type: Any = _OMITTED,
    metadata: Any = _OMITTED,
) -> dict[str, Any]:
    """Normalize optional update fields per null-and-omission rules (D1)."""
    provided: dict[str, Any] = {}
    if content is not _OMITTED and content is not None:
        if isinstance(content, str) and content.strip():
            provided["content"] = content
    if title is not _OMITTED and title is not None:
        provided["title"] = title
    if tags is not _OMITTED and tags is not None:
        provided["tags"] = tags
    if doc_type is not _OMITTED and doc_type is not None:
        provided["doc_type"] = doc_type
    if metadata is not _OMITTED and metadata is not None:
        provided["metadata"] = metadata
    return provided


def similarity_from_distance(distance: float) -> float:
    """Convert ChromaDB squared-L2 distance to 0-1 similarity."""
    return 1 / (1 + distance)


class MemoryManager:
    """High-level synchronous API for agent memory storage and retrieval."""

    def __init__(
        self,
        chromadb_url: str = "http://localhost:8001",
        collection_name: str = "agent_memory",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        persist_directory: str = "./data/chroma_db",
        embedder: EmbeddingModel | None = None,
    ):
        self.chromadb_url = chromadb_url
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        if embedder is not None:
            self.embedder = embedder
        else:
            self.embedder = EmbeddingModel(embedding_model)
        self._db = ChromaDBClient(chromadb_url, collection_name)

    def add_memory(
        self,
        content: str,
        title: str,
        tags: list[str],
        doc_type: str = "knowledge",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        doc_id = str(uuid.uuid4())
        meta: dict[str, Any] = {
            "title": title,
            "tags": tags,
            "doc_type": doc_type,
            "timestamp": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        }
        if metadata:
            meta.update(metadata)
        embedding = self.embedder.encode_single(content)
        self._db.add(
            documents=[content],
            embeddings=[embedding],
            metadatas=[meta],
            ids=[doc_id],
        )
        return doc_id

    def search_memory(
        self,
        query: str,
        n_results: int = 5,
        filter_tags: list[str] | None = None,
        filter_doc_type: str | None = None,
        tag_mode: str = "any",
    ) -> list[dict[str, Any]]:
        where = build_where_filter(filter_tags, filter_doc_type, tag_mode)
        embedding = self.embedder.encode_single(query)
        results = self._db.query(
            query_embeddings=[embedding],
            n_results=n_results,
            where=where,
        )
        return self._format_query_results(results)

    def get_by_tags(
        self,
        tags: list[str],
        limit: int | None = None,
        tag_mode: str = "any",
    ) -> list[dict[str, Any]]:
        return self.filter_memories(filter_tags=tags, tag_mode=tag_mode, limit=limit)

    def get_by_type(self, doc_type: str, limit: int | None = None) -> list[dict[str, Any]]:
        return self.filter_memories(filter_doc_type=doc_type, limit=limit)

    def filter_memories(
        self,
        filter_tags: list[str] | None = None,
        filter_doc_type: str | None = None,
        tag_mode: str = "any",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        where = build_where_filter(filter_tags, filter_doc_type, tag_mode)
        results = self._db.get(where=where, limit=limit)
        return self._format_get_results(results)

    def get_memory(self, doc_id: str) -> dict[str, Any] | None:
        results = self._db.get(ids=[doc_id])
        if not results["ids"]:
            return None
        return {
            "id": results["ids"][0],
            "document": results["documents"][0],
            "metadata": results["metadatas"][0],
        }

    def update_memory(
        self,
        doc_id: str,
        content: Any = _OMITTED,
        title: Any = _OMITTED,
        tags: Any = _OMITTED,
        doc_type: Any = _OMITTED,
        metadata: dict[str, Any] | None = _OMITTED,
    ) -> bool:
        provided = normalize_update_optional_fields(
            content=content,
            title=title,
            tags=tags,
            doc_type=doc_type,
            metadata=metadata,
        )
        if not provided:
            raise ValueError(
                "at least one of content, title, tags, doc_type, metadata required"
            )

        results = self._db.get(ids=[doc_id])
        if not results["ids"]:
            return False

        existing_meta = dict(results["metadatas"][0])
        original_timestamp = existing_meta.get("timestamp")

        merged = dict(existing_meta)
        if "title" in provided:
            merged["title"] = provided["title"]
        if "tags" in provided:
            merged["tags"] = provided["tags"]
        if "doc_type" in provided:
            merged["doc_type"] = provided["doc_type"]
        if "metadata" in provided:
            merged.update(provided["metadata"])
        if original_timestamp is not None:
            merged["timestamp"] = original_timestamp
        merged["updated_at"] = (
            datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        )

        if "content" in provided:
            new_content = provided["content"]
            embedding = self.embedder.encode_single(new_content)
            self._db.update(
                ids=[doc_id],
                metadatas=[merged],
                documents=[new_content],
                embeddings=[embedding],
            )
        else:
            self._db.update(ids=[doc_id], metadatas=[merged])

        return True

    def delete_memory(self, doc_id: str) -> bool:
        self._db.delete([doc_id])
        return True

    def count_memories(self) -> int:
        return self._db.count()

    def backup(self, backup_path: str) -> str:
        source = Path(self.persist_directory)
        archive_path = f"{backup_path}.tar.gz"
        Path(archive_path).parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "w:gz") as tar:
            if source.exists():
                tar.add(source, arcname=source.name)
        return archive_path

    def export_json(self, output_path: str, limit: int | None = None) -> str:
        results = self._db.get(limit=limit)
        memories = []
        for idx, doc_id in enumerate(results.get("ids", [])):
            memories.append(
                {
                    "id": doc_id,
                    "document": results["documents"][idx],
                    "metadata": results["metadatas"][idx],
                }
            )
        payload = {
            "collection_name": self.collection_name,
            "export_timestamp": datetime.now(timezone.utc)
            .replace(tzinfo=None)
            .isoformat(),
            "count": len(memories),
            "memories": memories,
        }
        path = Path(output_path)
        if path.parent != Path("."):
            path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))
        return str(path)

    def import_json(self, input_path: str) -> int:
        data = json.loads(Path(input_path).read_text())
        memories = data.get("memories", [])
        if not memories:
            return 0

        ids = [m["id"] for m in memories]
        existing = set(self._db.get(ids=ids).get("ids", []))
        new_memories = [m for m in memories if m["id"] not in existing]
        if not new_memories:
            return 0

        documents = [m["document"] for m in new_memories]
        embeddings = self.embedder.encode(documents)
        new_ids = [m["id"] for m in new_memories]
        metadatas = [m["metadata"] for m in new_memories]
        self._db.add(
            ids=new_ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(new_memories)

    def close(self) -> None:
        self._db.close()

    def _format_query_results(self, results: dict[str, Any]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for idx, doc_id in enumerate(ids):
            distance = distances[idx]
            formatted.append(
                {
                    "id": doc_id,
                    "document": documents[idx],
                    "metadata": metadatas[idx],
                    "distance": distance,
                    "similarity": similarity_from_distance(distance),
                }
            )
        return formatted

    def _format_get_results(self, results: dict[str, Any]) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for idx, doc_id in enumerate(results.get("ids", [])):
            formatted.append(
                {
                    "id": doc_id,
                    "document": results["documents"][idx],
                    "metadata": results["metadatas"][idx],
                }
            )
        return formatted
