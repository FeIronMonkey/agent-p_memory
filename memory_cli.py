"""Click-based CLI for agent memory management."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import click
import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from memory_manager import MemoryManager

console = Console(stderr=True)


def _parse_tags(tags: str) -> list[str]:
    return [tag.strip() for tag in tags.split(",") if tag.strip()]


def _heartbeat_url(chromadb_url: str) -> str:
    parsed = urlparse(chromadb_url)
    base = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        base = f"{base}:{parsed.port}"
    return f"{base}/api/v2/heartbeat"


@click.group()
@click.option("--chromadb-url", default="http://localhost:8001", help="ChromaDB URL")
@click.option("--collection", default="agent_memory", help="Collection name")
@click.option("--persist-dir", default="./data/chroma_db", help="Persist directory for backup")
@click.pass_context
def cli(ctx, chromadb_url: str, collection: str, persist_dir: str):
    """Agent Memory CLI — manage local vector memories."""
    ctx.ensure_object(dict)
    ctx.obj["chromadb_url"] = chromadb_url
    ctx.obj["collection"] = collection
    ctx.obj["persist_dir"] = persist_dir


def _manager(ctx) -> MemoryManager:
    return MemoryManager(
        chromadb_url=ctx.obj["chromadb_url"],
        collection_name=ctx.obj["collection"],
        persist_directory=ctx.obj["persist_dir"],
    )


@cli.command()
@click.pass_context
def status(ctx):
    """Check ChromaDB reachability."""
    chromadb_url = ctx.obj["chromadb_url"]
    heartbeat = _heartbeat_url(chromadb_url)
    v1_heartbeat = heartbeat.replace("/api/v2/heartbeat", "/api/v1/heartbeat")
    try:
        response = httpx.get(heartbeat, timeout=5.0)
        if response.status_code == 200:
            console.print(f"[green]ChromaDB server is running at {chromadb_url}[/green]")
            return
        response = httpx.get(v1_heartbeat, timeout=5.0)
        if response.status_code == 200:
            console.print(f"[green]ChromaDB server is running at {chromadb_url}[/green]")
            return
    except httpx.HTTPError:
        pass
    console.print(f"[red]ChromaDB server is not reachable at {chromadb_url}[/red]")
    console.print("Start it with: cd docker && docker-compose up -d")
    sys.exit(1)


@cli.command()
@click.option("--title", required=True)
@click.option("--tags", required=True, help="Comma-separated tags")
@click.option("--type", "doc_type", default="knowledge")
@click.option("--file", type=click.Path(exists=True))
@click.option("--content", default=None)
@click.pass_context
def add(ctx, title, tags, doc_type, file, content):
    """Add a new memory."""
    if file and content:
        console.print("[yellow]Warning: both --file and --content given; using --file[/yellow]")
        content = Path(file).read_text()
    elif file:
        content = Path(file).read_text()
    elif not content:
        console.print("[red]Provide --content or --file[/red]")
        sys.exit(1)

    manager = _manager(ctx)
    doc_id = manager.add_memory(
        content=content,
        title=title,
        tags=_parse_tags(tags),
        doc_type=doc_type,
    )
    manager.close()
    console.print(f"[green]Added memory {doc_id}[/green]")


@cli.command()
@click.argument("doc_id")
@click.option("--title", default=None)
@click.option("--tags", default=None, help="Comma-separated tags")
@click.option("--type", "doc_type", default=None)
@click.option("--file", type=click.Path(exists=True))
@click.option("--content", default=None)
@click.option("--metadata", default=None, help="JSON object string")
@click.pass_context
def update(ctx, doc_id, title, tags, doc_type, file, content, metadata):
    """Update an existing memory in place."""
    kwargs: dict = {}
    if title is not None:
        kwargs["title"] = title
    if tags is not None:
        kwargs["tags"] = _parse_tags(tags)
    if doc_type is not None:
        kwargs["doc_type"] = doc_type
    if metadata is not None:
        try:
            parsed_metadata = json.loads(metadata)
        except json.JSONDecodeError as exc:
            console.print(f"Invalid JSON for --metadata: {exc}")
            sys.exit(1)
        if not isinstance(parsed_metadata, dict):
            console.print("--metadata must be a JSON object")
            sys.exit(1)
        kwargs["metadata"] = parsed_metadata
    if file and content:
        console.print("[yellow]Warning: both --file and --content given; using --file[/yellow]")
        kwargs["content"] = Path(file).read_text()
    elif file:
        kwargs["content"] = Path(file).read_text()
    elif content is not None:
        kwargs["content"] = content

    if not kwargs:
        console.print(
            "Provide at least one of --title, --tags, --type, --content, --file, --metadata"
        )
        sys.exit(1)

    manager = _manager(ctx)
    try:
        ok = manager.update_memory(doc_id, **kwargs)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        sys.exit(1)
    finally:
        manager.close()

    if not ok:
        console.print(f"[red]Memory not found: {doc_id}[/red]")
        sys.exit(1)

    console.print(f"[green]Updated memory {doc_id}[/green]")
    if title is not None:
        console.print(f"Title: {title}")
    if tags is not None:
        console.print(f"Tags: {tags}")


@cli.command()
@click.argument("query")
@click.option("-n", "--n-results", default=5)
@click.option("--tags", default=None)
@click.option("--type", "doc_type", default=None)
@click.option("--tag-mode", type=click.Choice(["any", "all"]), default="any")
@click.option("--full", is_flag=True)
@click.pass_context
def search(ctx, query, n_results, tags, doc_type, tag_mode, full):
    """Semantic search over memories."""
    manager = _manager(ctx)
    results = manager.search_memory(
        query=query,
        n_results=n_results,
        filter_tags=_parse_tags(tags) if tags else None,
        filter_doc_type=doc_type,
        tag_mode=tag_mode,
    )
    manager.close()

    if not results:
        console.print("No results found.")
        return

    table = Table(title=f"Search: {query}")
    table.add_column("Similarity")
    table.add_column("Title")
    table.add_column("Tags")
    table.add_column("ID")

    for result in results:
        preview = result["document"] if full else result["document"][:300]
        if not full and len(result["document"]) > 300:
            preview += "..."
        table.add_row(
            f"{result['similarity'] * 100:.1f}%",
            result["metadata"].get("title", ""),
            ", ".join(result["metadata"].get("tags", [])),
            result["id"],
        )
        if full:
            console.print(Panel(preview, title=result["metadata"].get("title", "")))

    if not full:
        console.print(table)
        for result in results:
            preview = result["document"][:300]
            if len(result["document"]) > 300:
                preview += "..."
            console.print(Panel(preview, title=result["metadata"].get("title", "")))


@cli.command("list")
@click.option("--tags", default=None)
@click.option("--type", "doc_type", default=None)
@click.option("--tag-mode", type=click.Choice(["any", "all"]), default="any")
@click.option("--limit", default=None, type=int)
@click.pass_context
def list_cmd(ctx, tags, doc_type, tag_mode, limit):
    """List memories by tags and/or type."""
    if not tags and not doc_type:
        console.print("[red]Provide --tags and/or --type[/red]")
        sys.exit(1)

    manager = _manager(ctx)
    if tags:
        results = manager.filter_memories(
            filter_tags=_parse_tags(tags),
            filter_doc_type=doc_type,
            tag_mode=tag_mode,
            limit=limit,
        )
    else:
        results = manager.get_by_type(doc_type, limit=limit)
    manager.close()

    if not results:
        console.print("No memories found.")
        return

    table = Table(title="Memories")
    table.add_column("#")
    table.add_column("Title")
    table.add_column("Type")
    table.add_column("Tags")
    table.add_column("ID")

    for idx, result in enumerate(results, 1):
        meta = result["metadata"]
        table.add_row(
            str(idx),
            meta.get("title", ""),
            meta.get("doc_type", ""),
            ", ".join(meta.get("tags", [])),
            result["id"],
        )
    console.print(table)


@cli.command()
@click.argument("doc_id")
@click.pass_context
def get(ctx, doc_id):
    """Show a single memory."""
    manager = _manager(ctx)
    result = manager.get_memory(doc_id)
    manager.close()

    if not result:
        console.print(f"[red]Memory not found: {doc_id}[/red]")
        sys.exit(1)

    meta = result["metadata"]
    console.print(
        Panel(
            result["document"],
            title=f"{meta.get('title', 'Untitled')} ({result['id']})",
            subtitle=f"Type: {meta.get('doc_type')} | Tags: {', '.join(meta.get('tags', []))}",
        )
    )


@cli.command()
@click.argument("doc_id")
@click.pass_context
def delete(ctx, doc_id):
    """Delete a memory."""
    if not click.confirm(f"Delete memory {doc_id}?"):
        return
    manager = _manager(ctx)
    manager.delete_memory(doc_id)
    manager.close()
    console.print(f"[green]Deleted {doc_id}[/green]")


@cli.command()
@click.option("-o", "--output", required=True, help="Backup path without extension")
@click.pass_context
def backup(ctx, output):
    """Create a tar.gz backup of the persist directory."""
    manager = _manager(ctx)
    path = manager.backup(output)
    manager.close()
    console.print(f"[green]Backup created: {path}[/green]")


@cli.command()
@click.option("-o", "--output", required=True)
@click.option("--limit", default=None, type=int)
@click.pass_context
def export(ctx, output, limit):
    """Export memories to JSON."""
    manager = _manager(ctx)
    path = manager.export_json(output, limit=limit)
    manager.close()
    console.print(f"[green]Exported to {path}[/green]")


@cli.command("import-cmd")
@click.option("-i", "--input", "input_path", required=True)
@click.pass_context
def import_cmd(ctx, input_path):
    """Import memories from JSON export."""
    manager = _manager(ctx)
    count = manager.import_json(input_path)
    manager.close()
    console.print(f"[green]Imported {count} memories[/green]")


@cli.command()
@click.pass_context
def count(ctx):
    """Print total memory count."""
    manager = _manager(ctx)
    total = manager.count_memories()
    manager.close()
    console.print(str(total))


if __name__ == "__main__":
    cli()
