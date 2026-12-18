"""Shared ChromaDB where-clause construction for tags and document types."""

from __future__ import annotations

from typing import Any

VALID_TAG_MODES = frozenset({"any", "all"})


def build_where_filter(
    filter_tags: list[str] | None = None,
    filter_doc_type: str | None = None,
    tag_mode: str = "any",
) -> dict[str, Any] | None:
    """Build a ChromaDB where filter from tag and doc_type criteria."""
    conditions: list[dict[str, Any]] = []

    if filter_tags:
        if len(filter_tags) > 1 and tag_mode not in VALID_TAG_MODES:
            raise ValueError(
                f"tag_mode must be one of {sorted(VALID_TAG_MODES)}, got {tag_mode!r}"
            )
        if len(filter_tags) == 1:
            tag_clause: dict[str, Any] = {"tags": {"$contains": filter_tags[0]}}
        elif tag_mode == "all":
            tag_clause = {
                "$and": [{"tags": {"$contains": tag}} for tag in filter_tags]
            }
        else:
            tag_clause = {
                "$or": [{"tags": {"$contains": tag}} for tag in filter_tags]
            }
        conditions.append(tag_clause)

    if filter_doc_type:
        conditions.append({"doc_type": filter_doc_type})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def get_matched_tags(memory_tags: list[str], filter_tags: list[str]) -> list[str]:
    """Return filter tags that appear on a memory (OR-mode presentation helper)."""
    memory_tag_set = set(memory_tags)
    return [tag for tag in filter_tags if tag in memory_tag_set]
