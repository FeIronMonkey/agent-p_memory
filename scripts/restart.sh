#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=common.sh
source "$ROOT/scripts/common.sh"
cd "$ROOT"
configure_docker_env

docker_compose "$ROOT" down
clear_python_caches "$ROOT"
docker_compose "$ROOT" up -d
wait_for_chromadb_v2 30

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo ".venv not found — run scripts/install.sh or create a venv first" >&2
  exit 1
fi

.venv/bin/python -c "
import chromadb
client = chromadb.HttpClient(host='localhost', port=8001)
client.heartbeat()
print('ChromaDB Python client OK')
"

echo "ChromaDB restarted (stdio MCP server unchanged — restart your MCP client to recycle it)"
