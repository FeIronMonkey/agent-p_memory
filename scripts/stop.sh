#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=common.sh
source "$ROOT/scripts/common.sh"
cd "$ROOT"
configure_docker_env

PORT="${AGENT_MEMORY_HTTP_PORT:-8002}"

if [[ -f .http_server.pid ]]; then
  pid="$(cat .http_server.pid)"
  if pid_is_running "$pid"; then
    kill "$pid" 2>/dev/null || true
  fi
  rm -f .http_server.pid
fi

kill_listeners_on_port "$PORT"
docker_compose "$ROOT" down
echo "Stopped HTTP MCP server and ChromaDB"
