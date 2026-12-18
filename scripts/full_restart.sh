#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=common.sh
source "$ROOT/scripts/common.sh"
cd "$ROOT"
configure_docker_env

HOST="${AGENT_MEMORY_HTTP_HOST:-0.0.0.0}"
PORT="${AGENT_MEMORY_HTTP_PORT:-8002}"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo ".venv not found — run scripts/install.sh or create a venv first" >&2
  exit 1
fi

pkill -f "mcp_server.server" 2>/dev/null || true

if [[ -f .http_server.pid ]]; then
  pid="$(cat .http_server.pid)"
  if pid_is_running "$pid"; then
    kill "$pid" 2>/dev/null || true
  fi
  rm -f .http_server.pid
fi
kill_listeners_on_port "$PORT"

docker_compose "$ROOT" down
clear_python_caches "$ROOT"
docker_compose "$ROOT" up -d
wait_for_chromadb 30

mkdir -p logs
nohup .venv/bin/python serve_http.py --host "$HOST" --port "$PORT" \
  > logs/http_server.log 2>&1 &
echo $! > .http_server.pid

if wait_for_http_health "$PORT" 30; then
  echo "Full restart complete — HTTP MCP server running on port ${PORT}"
else
  echo "Warning: HTTP health check did not succeed within 30s" >&2
  exit 1
fi
