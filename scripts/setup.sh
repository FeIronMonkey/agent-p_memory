#!/usr/bin/env bash
# Lightweight setup — see proj-spec/chapters/10.3-operation-scripts.md
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=common.sh
source "$ROOT/scripts/common.sh"
cd "$ROOT"
configure_docker_env

python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
  || { echo "Python 3.11+ required" >&2; exit 1; }
command -v docker >/dev/null || { echo "docker required" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker daemon not running" >&2; exit 1; }

python3 -m pip install -r requirements.txt
if [[ "${SETUP_INSTALL_MCP:-}" =~ ^[Yy] ]]; then
  python3 -m pip install -r requirements-mcp.txt
else
  read -r -p "Install requirements-mcp.txt? [y/N] " install_mcp
  if [[ "$install_mcp" =~ ^[Yy]$ ]]; then
    python3 -m pip install -r requirements-mcp.txt
  fi
fi

mkdir -p data/chroma_db backups logs
python3 download_model.py

docker_compose "$ROOT" up -d
wait_for_chromadb 30

PYTHONPATH="$ROOT" python3 -c "
from memory_manager import MemoryManager
manager = MemoryManager(collection_name='setup_smoke_test')
print(f'Setup smoke test: {manager.count_memories()} memories')
manager.close()
"

echo "Setup complete"
