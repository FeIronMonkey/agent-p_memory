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

mkdir -p logs
docker_compose "$ROOT" up -d

if [[ -f .http_server.pid ]] && pid_is_running "$(cat .http_server.pid)"; then
  echo "HTTP server already running (PID $(cat .http_server.pid))"
  exit 0
fi

if port_is_listening "$PORT"; then
  echo "HTTP server already listening on port ${PORT}"
  exit 0
fi

nohup .venv/bin/python serve_http.py --host "$HOST" --port "$PORT" \
  > logs/http_server.log 2>&1 &
echo $! > .http_server.pid

if wait_for_http_health "$PORT" 30; then
  echo "HTTP MCP server running on port ${PORT}"
else
  echo "Warning: health check did not succeed within 30s" >&2
  exit 1
fi
