#!/usr/bin/env bash
# Full install script — see proj-spec/chapters/10.3-operation-scripts.md
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=common.sh
source "$ROOT/scripts/common.sh"
cd "$ROOT"
configure_docker_env

command -v python3 >/dev/null || { echo "python3 required" >&2; exit 1; }
python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
  || { echo "Python 3.11+ required" >&2; exit 1; }
command -v uv >/dev/null || { echo "uv required" >&2; exit 1; }
command -v docker >/dev/null || { echo "docker required" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker daemon not running" >&2; exit 1; }

if [[ ! -f "$HOME/.claude.json" ]]; then
  echo "~/.claude.json required for MCP registration" >&2
  exit 1
fi

mkdir -p backups logs
uv venv
uv pip install -r requirements.txt -r requirements-mcp.txt

MODEL_DIR="$ROOT/models/models--sentence-transformers--all-mpnet-base-v2"
if [[ ! -d "$MODEL_DIR" ]]; then
  .venv/bin/python download_model.py
fi

docker_compose "$ROOT" up -d
wait_for_chromadb 30

VENV_PYTHON="$ROOT/.venv/bin/python"
if command -v jq >/dev/null; then
  tmp="$(mktemp)"
  jq \
    --arg cmd "$VENV_PYTHON" \
    --arg cwd "$ROOT" \
    --arg pp "$ROOT" \
    '.mcpServers["agent-memory"] = {
      "type": "stdio",
      "command": $cmd,
      "args": ["-m", "mcp_server.server"],
      "cwd": $cwd,
      "env": {"PYTHONPATH": $pp}
    }' "$HOME/.claude.json" > "$tmp"
  mv "$tmp" "$HOME/.claude.json"
  echo "Registered agent-memory in ~/.claude.json"
else
  print_mcp_config_block "$ROOT"
  echo
  echo "Press Enter after adding the MCP config block..."
  read -r _
fi

.venv/bin/python -c "import chromadb; chromadb.HttpClient(host='localhost', port=8001)"

clear_python_caches "$ROOT"
echo "Install complete. Run: .venv/bin/python memory_cli.py status"
