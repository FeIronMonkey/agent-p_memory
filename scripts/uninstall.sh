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

if [[ -f "$HOME/.claude.json" ]]; then
  if command -v jq >/dev/null; then
    tmp="$(mktemp)"
    jq 'del(.mcpServers["agent-memory"])' "$HOME/.claude.json" > "$tmp"
    mv "$tmp" "$HOME/.claude.json"
    echo "Removed agent-memory from ~/.claude.json"
  else
    python3 - <<'PY'
import json
import os
from pathlib import Path

config_path = Path(os.environ["HOME"]) / ".claude.json"
data = json.loads(config_path.read_text())
servers = data.get("mcpServers", {})
servers.pop("agent-memory", None)
data["mcpServers"] = servers
config_path.write_text(json.dumps(data, indent=2) + "\n")
print("Removed agent-memory from ~/.claude.json")
PY
  fi
else
  echo "No ~/.claude.json found — nothing to remove from MCP config"
fi
