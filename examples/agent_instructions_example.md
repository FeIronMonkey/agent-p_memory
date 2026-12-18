# Agent Memory Instructions

Use the `agent-memory` MCP server proactively during every session.

## Session start

1. Search for user **preferences** related to the current task.
2. Search for **procedures** for similar work.
3. Search for **lessons** about technologies in use.
4. Review recent **history** entries for context.

## During work

- Add memories when the user states preferences, makes decisions, or completes significant work.
- Use specific tags (`python`, `docker-compose`, `project-<name>`, `session-YYYY-MM-DD`).
- Link related memories with `memory://<uuid>` references or metadata fields (`related_to`, `supersedes`).

## Document types

| Type | Use for |
|------|---------|
| `preference` | User habits, tooling, environment |
| `procedure` | Setup and runbooks |
| `history` | Session logs and completed work |
| `knowledge` | Technical facts and architecture |
| `conversation` | Requirements and decisions |
| `code_snippet` | Reusable patterns |
| `project` | Project-specific context |
| `lesson` | Gotchas and workarounds |

## When information changes

- **Prefer `update_memory`** when fixing or extending a memory and existing `memory://` links must keep working (same id).
- Use **add + `supersedes` + delete** only when you intentionally want a new id (major semantic break). Add the replacement with `metadata.supersedes` set to the old id; optionally keep the old entry readable until satisfied; delete when done. Export or back up first if you may need the old body later.
- For ordered sequences, wire `previous` / `next` via metadata-only `update_memory` calls after both memories exist.
