# Agent Memory

Local vector store for AI-agent long-term memory. Markdown notes (title, tags, type) are embedded on the host with `sentence-transformers/all-mpnet-base-v2` (768-d, cached in `models/`) and stored in **ChromaDB** (Docker on `127.0.0.1:8001`, data in `./data/chroma_db`). Search is semantic similarity, optionally filtered by tags and type. Nothing is sent off-machine at query time.

**Requires** Python 3.11+ and Docker Compose. `install.sh` requires `uv`. System `pip` is `./scripts/setup.sh`. Version **0.1.6**, [MIT](LICENSE).

## Quick start

```bash
./scripts/install.sh
.venv/bin/python memory_cli.py status   # Chroma heartbeat only (v2, then v1); not the model or MCP
```

`install.sh` needs `~/.claude.json`. If `jq` is present it writes the stdio MCP block; otherwise it prints the block and waits for Enter after you paste it.

To skip auto MCP registration, use **Manual install** below. `./scripts/setup.sh` installs with system `pip` (no `.venv`, no MCP client config; prompts for `requirements-mcp.txt`, or set `SETUP_INSTALL_MCP=y`). Scripts that expect `.venv` (`start.sh`, `restart.sh`, `full_restart.sh`) will fail after `setup.sh` — use `python3 memory_cli.py` and `docker compose` from `docker/`.

### Manual install

```bash
uv venv
uv pip install -r requirements.txt -r requirements-mcp.txt
uv pip install -r requirements-dev.txt   # optional; pytest
mkdir -p backups logs

.venv/bin/python download_model.py       # ~418 MB, once
cd docker && docker compose up -d && cd ..   # or docker-compose if the plugin is missing

.venv/bin/python memory_cli.py status
.venv/bin/python memory_cli.py add --title "Example" --tags "demo" --content "Hello memory"
.venv/bin/python memory_cli.py search "hello"
```

Editable install: `uv pip install -e ".[mcp,dev]"` then `.venv/bin/memory` (or `source .venv/bin/activate` so `memory` is on `PATH`). MCP still needs **repo root as cwd** so `logs/`, `backups/`, and `data/` resolve. `PYTHONPATH` is for imports (stdio config sets it; HTTP inherits the shell).

## Architecture

```
AI Agent (MCP client)
        | MCP (stdio or Streamable HTTP)
        v
MCP / CLI / Python (host; embedding model in-process)
        | HTTP localhost:8001
        v
ChromaDB (container agent-memory-chromadb, HNSW)
        | volume
        v
./data/chroma_db
```

Similarity: Chroma squared-L2 → `1 / (1 + distance)` (0–1).

| Surface | Entry |
|---------|-------|
| CLI | `.venv/bin/python memory_cli.py` or `.venv/bin/memory` after editable install |
| Python API | `from memory_manager import MemoryManager` |
| MCP (stdio) | `python -m mcp_server.server` — server name `agent-memory` (`mcp__agent-memory__<tool>`) |
| MCP (HTTP) | `python serve_http.py` — Streamable HTTP `/mcp`, `/health`, default port **8002** |

## CLI

Globals (all commands): `--chromadb-url` (`http://localhost:8001`), `--collection` (`agent_memory`), `--persist-dir` (`./data/chroma_db` — **backup archive root only**, not a local Chroma path). No embedding-model flag.

Prefix commands with `.venv/bin/python` unless the venv is active.

```bash
python memory_cli.py add --title "React Hooks" --tags "react,hooks" --type knowledge --content "Call hooks at the top level."
python memory_cli.py add --title "Deploy Runbook" --tags "ops,deploy" --file ./notes/deploy.md

python memory_cli.py search "react hooks" -n 3 --full
python memory_cli.py search "pytest fixtures" --tags "python,testing" --tag-mode all
python memory_cli.py list --tags "react,docker" --tag-mode any --limit 20

python memory_cli.py get <doc-id>
python memory_cli.py update <doc-id> --content "Revised body."
python memory_cli.py update <doc-id> --metadata '{"related_to":["peer-uuid"]}'
python memory_cli.py update <doc-id> --title "New Title" --tags "react,updated" --file ./notes/revised.md
python memory_cli.py delete <doc-id>          # confirmation prompt

python memory_cli.py backup -o ./backups/backup-2026-06-04   # writes .tar.gz; Chroma must be up (client init)
python memory_cli.py export -o ./exports/memories.json --limit 100
python memory_cli.py import-cmd -i ./exports/memories.json   # re-embeds; skips existing IDs
python memory_cli.py count
python memory_cli.py status
```

| Command | Notes |
|---------|-------|
| `add` | `--title` and `--tags` required; `--content` or `--file` (`--file` wins if both). `--type` default `knowledge`. |
| `search` | `--tags`, `--type`, `--tag-mode {any,all}`, `-n` (default 5). Without `--full`: table plus panels, bodies truncated to 300 chars. MCP search truncates at 500. |
| `list` | `--tags` and/or `--type` required (both → `$and`). `--limit`. Full IDs. |
| `update` | At least one of `--title`, `--tags`, `--type`, `--content`, `--file`, `--metadata` (inline JSON object). |
| `export` | `--limit` optional. |

## Python API

Keep the repo root on `PYTHONPATH`. Chroma must be running.

```python
from memory_manager import MemoryManager

memory = MemoryManager(collection_name="agent_memory")
doc_id = memory.add_memory(
    content="# Frontend preference\n\nUser prefers React over Vue.",
    title="Frontend Framework Preference",
    tags=["preferences", "react", "frontend"],
    doc_type="preference",
)
for r in memory.search_memory("What frontend framework does the user like?", n_results=5,
                              filter_tags=["preferences"], tag_mode="any"):
    print(f"{r['similarity']*100:.1f}% {r['metadata']['title']}")
memory.close()
```

Constructor: `chromadb_url`, `collection_name`, `embedding_model`, `persist_directory`, optional injected `embedder`. CRUD matches the CLI plus `filter_memories` / `get_by_tags` / `get_by_type`. `update_memory` preserves id (content re-embeds; metadata-only does not; `False` if missing). `delete_memory` returns `True` even if absent. `add_memory(..., metadata=)` is **API/MCP only** — CLI `add` has no `--metadata`. Always `close()`. Search hits: `{id, document, metadata, distance, similarity}` (`get`/`list` omit distance/similarity). Example: [examples/example_usage.py](examples/example_usage.py).

## MCP

Seven tools. Mutating replies start with `✓`. Prefer `update_memory` so `memory://<uuid>` links keep working.

| Tool | Arguments |
|------|-----------|
| `add_memory` | required `content`, `title`, `tags`; `doc_type` default `knowledge`; optional `metadata` |
| `search_memory` | required `query`; optional `n_results` (default 5), `filter_tags`, `filter_doc_type`, `tag_mode` (default `any`) |
| `list_by_tags` | required `tags`; optional `limit`, `tag_mode`. **No type filter** (CLI `list --type`, or `filter_memories`) |
| `get_memory` / `delete_memory` | `doc_id` |
| `update_memory` | `doc_id` plus at least one of `content`, `title`, `tags`, `doc_type`, `metadata` |
| `backup_memory` | **required** `backup_name` (base name, no extension). Writes `./backups/{backup_name}.tar.gz` from **server cwd**; archives `./data/chroma_db` (not CLI `--persist-dir`). Constructs `MemoryManager` — Chroma must be up. |

### stdio (default)

Do not write to stdout/stderr (protocol streams). Logs: `logs/mcp_server.log`. Template: [examples/example_mcp_config.json](examples/example_mcp_config.json). After moving the repo, re-run `install.sh` or fix absolute paths.

```json
{
  "mcpServers": {
    "agent-memory": {
      "type": "stdio",
      "command": "/ABSOLUTE/PATH/agent-memory/.venv/bin/python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/ABSOLUTE/PATH/agent-memory",
      "env": { "PYTHONPATH": "/ABSOLUTE/PATH/agent-memory" }
    }
  }
}
```

### HTTP (Streamable HTTP)

```bash
./scripts/start.sh
# or: .venv/bin/python serve_http.py --host 0.0.0.0 --port 8002

curl http://localhost:8002/health
# {"status":"ok","service":"agent-memory-mcp"}
```

MCP URL: `http://localhost:8002/mcp` (Streamable HTTP, **stateless**). Run HTTP and stdio MCP with **repo root as cwd** (`logs/`, `backups/`, `data/` are cwd-relative). `AGENT_MEMORY_HTTP_HOST` is used by `start.sh` and `full_restart.sh` (passed as `--host`). `AGENT_MEMORY_HTTP_PORT` is used by those plus `stop.sh` and `uninstall.sh` (port-based shutdown). Direct `serve_http.py` takes `--host`/`--port` only (defaults `0.0.0.0` / `8002`); it does not read those env vars. Default HTTP bind is `0.0.0.0:8002` with **no auth** (Chroma stays on localhost). If 8002 is already in use, or `.http_server.pid` is already running, `start.sh` exits 0.

MCP process env (`ServerConfig.from_env()`): `CHROMADB_HOST` (`localhost`), `CHROMADB_PORT` (`8001`), `EMBEDDING_MODEL` (`sentence-transformers/all-mpnet-base-v2`), `COLLECTION_NAME` (`agent_memory`), `LOG_LEVEL` (`INFO`). `AGENT_MEMORY_MODELS_DIR` (CLI and MCP; `mcp_server/embeddings.py`, default `models/`).

## Tags and types

`tag_mode`: `any` (OR, default) or `all` (AND). Tags stored as a **list**. Tag + type → `$and`. Invalid `tag_mode` raises `ValueError` only when **more than one** tag is filtered.

`doc_type` is free-form. Conventional: `knowledge`, `conversation`, `code_snippet`, `preference`, `project`, `lesson` (also `procedure`, `history`). Link related notes with `memory://<uuid>`.

## Backup and restore

File backup (CLI `--persist-dir` tree as `.tar.gz`). Still constructs `MemoryManager` (loads the embedder and opens a Chroma client), so Chroma must be up.

```bash
python memory_cli.py backup -o ./backups/<name>
# archive contains top-level chroma_db/ (arcname of persist-dir)
cd docker && docker compose down   # or docker-compose
rm -rf ../data/chroma_db/*
tar xzf ../backups/<name>.tar.gz -C ../data
docker compose up -d && cd ..
```

JSON (re-embeds; skips existing IDs): `export` / `import-cmd` as above. Agents: `backup_memory`.

## Operation scripts

`scripts/` (`scripts/common.sh` helpers). Chroma needs **8001**. HTTP MCP defaults to **8002** (`start.sh` exits 0 if that port is already listening).

| Script | What it does |
|--------|----------------|
| `install.sh` | `.venv`, deps, model, Chroma, MCP registration in `~/.claude.json` |
| `setup.sh` | System `pip`, no `.venv`, no MCP config (see Quick start) |
| `start.sh` | Needs `.venv`. Chroma up; HTTP MCP in background (`.http_server.pid`, `logs/http_server.log`) |
| `stop.sh` | Stop HTTP MCP and Chroma; does **not** kill agent-managed stdio MCP |
| `restart.sh` | Restarts Chroma first, then requires `.venv` for a client smoke test (compose already ran if `.venv` is missing). Does not touch HTTP or stdio MCP — restart the MCP client yourself |
| `full_restart.sh` | Needs `.venv`. `pkill` stdio MCP (not auto-restarted — restart the MCP client) + HTTP MCP, restart Chroma, restart HTTP only |
| `uninstall.sh` | Stop HTTP MCP and container; remove `agent-memory` from `~/.claude.json` (`jq`, else Python `json`). Keeps venv, data, logs |

## Tests

```bash
uv pip install -r requirements-dev.txt
# unit / no live Chroma
.venv/bin/pytest tests --ignore-glob='tests/test_integration_*' --ignore=tests/test_docker.py --ignore=tests/test_scripts.py
# full suite — needs Chroma up. roundtrip/scripts/docker tests stop Chroma, write collections, or clear data/chroma_db
.venv/bin/pytest tests/
```

Live tests skip when Chroma (`localhost:8001`) is down. Missing model: download or fail (not skip). 

## What this is not

Not a document store or full-text engine. No auth, multi-tenant access, automatic chat extraction, or cloud sync. Chroma is localhost-bound; Docker network `internal` is **false** 
