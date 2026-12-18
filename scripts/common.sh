#!/usr/bin/env bash
# Shared helpers for agent-memory operation scripts.

configure_docker_env() {
  if [[ -z "${DOCKER_HOST:-}" && -S "$HOME/.rd/docker.sock" ]]; then
    export DOCKER_HOST="unix://$HOME/.rd/docker.sock"
  fi
  local rancher_bin="/opt/rancher-desktop/resources/resources/linux/bin"
  if [[ -d "$rancher_bin" ]]; then
    export PATH="$rancher_bin:$PATH"
  fi
}

docker_compose() {
  local root="${1:?repo root required}"
  shift
  configure_docker_env
  if docker compose version >/dev/null 2>&1; then
    docker compose -f "$root/docker/docker-compose.yaml" "$@"
  else
    docker-compose -f "$root/docker/docker-compose.yaml" "$@"
  fi
}

wait_for_chromadb() {
  local timeout="${1:-30}"
  for _ in $(seq 1 "$timeout"); do
    if curl -sf http://localhost:8001/api/v2/heartbeat >/dev/null; then
      return 0
    fi
    if curl -sf http://localhost:8001/api/v1/heartbeat >/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "ChromaDB heartbeat not reachable on localhost:8001" >&2
  return 1
}

wait_for_chromadb_v2() {
  wait_for_chromadb "$@"
}

wait_for_chromadb_v1() {
  wait_for_chromadb "$@"
}

clear_python_caches() {
  find "${1:-.}" -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
}

pid_is_running() {
  local pid="$1"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

port_is_listening() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn "sport = :$port" 2>/dev/null | grep -q ":$port"
    return $?
  fi
  if command -v lsof >/dev/null 2>&1; then
    lsof -iTCP:"$port" -sTCP:LISTEN -t >/dev/null 2>&1
    return $?
  fi
  return 1
}

kill_listeners_on_port() {
  local port="$1"
  local pids=""
  if command -v lsof >/dev/null 2>&1; then
    pids="$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true)"
  elif command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
    return 0
  fi
  if [[ -n "$pids" ]]; then
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null || true
  fi
}

wait_for_http_health() {
  local port="${1:-8002}"
  local timeout="${2:-30}"
  for _ in $(seq 1 "$timeout"); do
    if curl -sf "http://localhost:${port}/health" >/dev/null; then
      return 0
    fi
    sleep 1
  done
  echo "HTTP MCP health check failed on port ${port}" >&2
  return 1
}

print_mcp_config_block() {
  local root="$1"
  cat <<EOF
Add this block to ~/.claude.json under "mcpServers":

{
  "agent-memory": {
    "type": "stdio",
    "command": "${root}/.venv/bin/python",
    "args": ["-m", "mcp_server.server"],
    "cwd": "${root}",
    "env": { "PYTHONPATH": "${root}" }
  }
}
EOF
}
