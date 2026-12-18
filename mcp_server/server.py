"""Agent Memory MCP server — tool handlers and stdio entry point."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from pydantic import BaseModel, Field

from mcp_server.config import ServerConfig
from mcp_server.embeddings import EmbeddingModel, configure_hf_env
from mcp_server.filters import build_where_filter, get_matched_tags
from mcp_server.memory_client import ChromaDBClient

SERVER_NAME = "agent-memory"

# Globals initialized at startup (patched in unit tests)
embedder: Any = None
db_client: Any = None
server_config: ServerConfig | None = None

DEFAULT_PERSIST_DIRECTORY = "./data/chroma_db"

LOG_PATH = Path("logs/mcp_server.log")
server = Server(SERVER_NAME)


class AddMemoryArgs(BaseModel):
    content: str
    title: str
    tags: list[str]
    doc_type: str = "knowledge"
    metadata: dict[str, Any] | None = None


class SearchMemoryArgs(BaseModel):
    query: str
    n_results: int = 5
    filter_tags: list[str] | None = None
    filter_doc_type: str | None = None
    tag_mode: str = "any"


class ListByTagsArgs(BaseModel):
    tags: list[str]
    limit: int | None = None
    tag_mode: str = "any"


class DocIdArgs(BaseModel):
    doc_id: str


class BackupMemoryArgs(BaseModel):
    backup_name: str


class UpdateMemoryArgs(BaseModel):
    doc_id: str
    content: str | None = None
    title: str | None = None
    tags: list[str] | None = None
    doc_type: str | None = None
    metadata: dict[str, Any] | None = None


def _similarity(distance: float) -> float:
    return 1 / (1 + distance)


def _format_tags(tags: list[str] | None) -> str:
    if not tags:
        return ""
    return ", ".join(tags)


async def handle_add_memory(arguments: dict[str, Any]) -> str:
    args = AddMemoryArgs.model_validate(arguments)
    meta: dict[str, Any] = {
        "title": args.title,
        "tags": args.tags,
        "doc_type": args.doc_type,
    }
    if args.metadata:
        meta.update(args.metadata)
    embedding = embedder.encode_single(args.content)
    ids = db_client.add(
        documents=[args.content],
        embeddings=[embedding],
        metadatas=[meta],
    )
    doc_id = ids[0]
    return (
        f"✓ Memory added: {doc_id}\n"
        f"Title: {args.title}\n"
        f"Tags: {_format_tags(args.tags)}\n"
        f"Type: {args.doc_type}"
    )


async def handle_search_memory(arguments: dict[str, Any]) -> str:
    args = SearchMemoryArgs.model_validate(arguments)
    where = build_where_filter(args.filter_tags, args.filter_doc_type, args.tag_mode)
    embedding = embedder.encode_single(args.query)
    results = db_client.query(
        query_embeddings=[embedding],
        n_results=args.n_results,
        where=where,
    )

    ids = results.get("ids", [[]])[0]
    if not ids:
        return "No results found."

    lines: list[str] = []
    if args.filter_tags or args.filter_doc_type:
        filter_parts = []
        if args.filter_tags:
            filter_parts.append(f"tags={args.filter_tags} (mode={args.tag_mode})")
        if args.filter_doc_type:
            filter_parts.append(f"type={args.filter_doc_type}")
        lines.append(f"Filters: {', '.join(filter_parts)}")
        lines.append("")

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for idx, doc_id in enumerate(ids):
        meta = metadatas[idx] or {}
        distance = distances[idx]
        sim_pct = _similarity(distance) * 100
        title = meta.get("title", "Untitled")
        doc_type = meta.get("doc_type", "unknown")
        tags = meta.get("tags", [])
        preview = documents[idx][:500]
        if len(documents[idx]) > 500:
            preview += "..."

        lines.append(f"{idx + 1}. [{sim_pct:.1f}%] {title}")
        lines.append(f"   Type: {doc_type} | Tags: {_format_tags(tags)} | ID: {doc_id}")
        if args.filter_tags and args.tag_mode != "all" and len(args.filter_tags) > 1:
            matched = get_matched_tags(tags, args.filter_tags)
            if matched:
                lines.append(
                    f"   Matched tags: {', '.join(matched)} "
                    f"({len(matched)}/{len(args.filter_tags)})"
                )
        lines.append(f"   {preview}")
        lines.append("")

    return "\n".join(lines).rstrip()


async def handle_list_by_tags(arguments: dict[str, Any]) -> str:
    args = ListByTagsArgs.model_validate(arguments)
    where = build_where_filter(filter_tags=args.tags, tag_mode=args.tag_mode)
    results = db_client.get(where=where, limit=args.limit)

    ids = results.get("ids", [])
    if not ids:
        tag_list = ", ".join(args.tags)
        if args.tag_mode == "all":
            return f"No memories found with all tags: {tag_list}"
        return f"No memories found with any of these tags: {tag_list}"

    metadatas = results.get("metadatas", [])

    lines: list[str] = []
    for idx, doc_id in enumerate(ids):
        meta = metadatas[idx] or {}
        title = meta.get("title", "Untitled")
        doc_type = meta.get("doc_type", "unknown")
        memory_tags = meta.get("tags", [])
        line = (
            f"{idx + 1}. {title} | Type: {doc_type} | "
            f"Tags: {_format_tags(memory_tags)} | ID: {doc_id}"
        )
        if args.tag_mode != "all" and len(args.tags) > 1:
            matched = get_matched_tags(memory_tags, args.tags)
            if matched:
                line += f"\n   Matched: {', '.join(matched)} ({len(matched)}/{len(args.tags)})"
        lines.append(line)

    return "\n".join(lines)


async def handle_get_memory(arguments: dict[str, Any]) -> str:
    args = DocIdArgs.model_validate(arguments)
    results = db_client.get(ids=[args.doc_id])
    if not results.get("ids"):
        return f"Memory not found: {args.doc_id}"

    meta = results["metadatas"][0] or {}
    document = results["documents"][0]
    lines = [
        f"ID: {args.doc_id}",
        f"Title: {meta.get('title', 'Untitled')}",
        f"Type: {meta.get('doc_type', 'unknown')}",
        f"Tags: {_format_tags(meta.get('tags', []))}",
        f"Timestamp: {meta.get('timestamp', 'unknown')}",
        "",
        document,
    ]
    return "\n".join(lines)


async def handle_delete_memory(arguments: dict[str, Any]) -> str:
    args = DocIdArgs.model_validate(arguments)
    db_client.delete([args.doc_id])
    return f"✓ Memory deleted: {args.doc_id}"


def _strip_null_update_keys(arguments: dict[str, Any]) -> dict[str, Any]:
    raw = dict(arguments)
    for key in ("content", "title", "tags", "doc_type", "metadata"):
        if key in raw and raw[key] is None:
            del raw[key]
    return raw


def _build_update_memory_kwargs(
    raw: dict[str, Any], args: UpdateMemoryArgs
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if "content" in raw:
        kwargs["content"] = args.content
    if "title" in raw:
        kwargs["title"] = args.title
    if "tags" in raw:
        kwargs["tags"] = args.tags
    if "doc_type" in raw:
        kwargs["doc_type"] = args.doc_type
    if "metadata" in raw:
        kwargs["metadata"] = args.metadata
    return kwargs


async def handle_update_memory(arguments: dict[str, Any]) -> str:
    raw = _strip_null_update_keys(arguments)
    args = UpdateMemoryArgs.model_validate(raw)
    optional = _build_update_memory_kwargs(raw, args)

    manager = _memory_manager_from_config()
    try:
        try:
            success = manager.update_memory(args.doc_id, **optional)
        except ValueError:
            return (
                "Error: at least one of content, title, tags, doc_type, metadata required"
            )
        if not success:
            return f"Memory not found: {args.doc_id}"

        memory = manager.get_memory(args.doc_id)
        meta = memory["metadata"] if memory else {}
        title = meta.get("title", "")
        tags = meta.get("tags", [])
        return (
            f"✓ Memory updated: {args.doc_id}\n"
            f"Title: {title}\n"
            f"Tags: {_format_tags(tags)}"
        )
    finally:
        manager.close()


async def handle_backup_memory(arguments: dict[str, Any]) -> str:
    args = BackupMemoryArgs.model_validate(arguments)

    backup_dir = Path("backups")
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / args.backup_name
    manager = _memory_manager_from_config()
    archive = manager.backup(str(backup_path))
    manager.close()
    return f"✓ Backup created: {archive}"


TOOL_HANDLERS = {
    "add_memory": handle_add_memory,
    "search_memory": handle_search_memory,
    "list_by_tags": handle_list_by_tags,
    "get_memory": handle_get_memory,
    "delete_memory": handle_delete_memory,
    "backup_memory": handle_backup_memory,
    "update_memory": handle_update_memory,
}


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="add_memory",
            description="Store a new memory",
            inputSchema=AddMemoryArgs.model_json_schema(),
        ),
        types.Tool(
            name="search_memory",
            description="Semantic search over stored memories",
            inputSchema=SearchMemoryArgs.model_json_schema(),
        ),
        types.Tool(
            name="list_by_tags",
            description="List memories matching tag criteria",
            inputSchema=ListByTagsArgs.model_json_schema(),
        ),
        types.Tool(
            name="get_memory",
            description="Fetch one memory by id",
            inputSchema=DocIdArgs.model_json_schema(),
        ),
        types.Tool(
            name="delete_memory",
            description="Delete a memory by id",
            inputSchema=DocIdArgs.model_json_schema(),
        ),
        types.Tool(
            name="backup_memory",
            description="Create a tar.gz backup of the memory store",
            inputSchema=BackupMemoryArgs.model_json_schema(),
        ),
        types.Tool(
            name="update_memory",
            description="Update an existing memory in place (preserve id)",
            inputSchema=UpdateMemoryArgs.model_json_schema(),
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return [types.TextContent(type="text", text=f"Error: Unknown tool: {name}")]
    try:
        result = await handler(arguments)
        return [types.TextContent(type="text", text=result)]
    except Exception as exc:
        logging.exception("Tool %s failed", name)
        return [types.TextContent(type="text", text=f"Error: {exc}")]


def _memory_manager_from_config():
    from memory_manager import MemoryManager

    return MemoryManager(
        chromadb_url=server_config.chromadb_url,
        collection_name=server_config.collection_name,
        embedding_model=server_config.embedding_model,
        persist_directory=DEFAULT_PERSIST_DIRECTORY,
        embedder=embedder,
    )


def configure_logging(config: ServerConfig | None = None) -> None:
    """Send MCP stdio server log output to logs/mcp_server.log."""
    config = config or ServerConfig.from_env()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    level = getattr(logging, config.log_level.upper(), logging.INFO)
    logging.basicConfig(
        filename=str(LOG_PATH),
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    for logger_name in ("httpx", "sentence_transformers"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def initialize_services(config: ServerConfig | None = None) -> ServerConfig:
    global embedder, db_client, server_config
    config = config or ServerConfig.from_env()
    configure_hf_env()
    embedder = EmbeddingModel(config.embedding_model)
    db_client = ChromaDBClient(config.chromadb_url, config.collection_name)
    server_config = config
    return config


async def run_stdio_server() -> None:
    config = initialize_services()
    configure_logging(config)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    asyncio.run(run_stdio_server())


if __name__ == "__main__":
    main()
