# Agent Memory

Local, sandboxed vector database for AI-agent long-term memory. Stores markdown memories with semantic search, tag filtering, and MCP integration.

## Quick start

```bash
uv venv
uv pip install -r requirements.txt -r requirements-mcp.txt
uv pip install uvicorn starlette pytest pytest-asyncio

python download_model.py
cd docker && docker-compose up -d && cd ..

python memory_cli.py status
python memory_cli.py add --title "Example" --tags "demo" --content "Hello memory"
python memory_cli.py search "hello"
```

## Interfaces

| Surface | Entry |
|---------|-------|
| CLI | `python memory_cli.py` or `memory` after install |
| Python API | `from memory_manager import MemoryManager` |
| MCP (stdio) | `python -m mcp_server.server` |
| MCP (HTTP) | `python serve_http.py` → `/health`, `/mcp` on port 8002 |


## Tests

```bash
pytest tests/                           # unit tests (no Docker)
pytest tests/test_integration_tag_filtering.py  # requires ChromaDB + model
```
