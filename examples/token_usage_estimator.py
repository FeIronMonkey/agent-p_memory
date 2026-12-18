"""Estimate token cost of exported memories using a chars/4 heuristic."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_export(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text())
    memories = data.get("memories", [])
    document_tokens = sum(estimate_tokens(m.get("document", "")) for m in memories)
    metadata_tokens = sum(
        estimate_tokens(json.dumps(m.get("metadata", {}), sort_keys=True))
        for m in memories
    )
    return {
        "memories": len(memories),
        "document_tokens": document_tokens,
        "metadata_tokens": metadata_tokens,
        "total_tokens": document_tokens + metadata_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate token usage of a memory export")
    parser.add_argument("export_path", type=Path, help="Path to memories JSON export")
    args = parser.parse_args()

    stats = estimate_export(args.export_path)
    print(f"Memories: {stats['memories']}")
    print(f"Document tokens (est.): {stats['document_tokens']}")
    print(f"Metadata tokens (est.): {stats['metadata_tokens']}")
    print(f"Total tokens (est.): {stats['total_tokens']}")


if __name__ == "__main__":
    main()
