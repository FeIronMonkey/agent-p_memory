"""Tests for token usage estimator heuristic."""

import json
from pathlib import Path

from examples.token_usage_estimator import estimate_export, estimate_tokens


class TestEstimateTokensUsesCharsDividedByFour:
    # Impl-Only: example utility — char/4 token heuristic not in product spec
    def test_estimate_tokens_uses_chars_divided_by_four(self):
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("abcdefgh") == 2


class TestEstimateExportAggregatesDocumentAndMetadataTokens:
    # Impl-Only: example utility — export token aggregation not in product spec
    def test_estimate_export_aggregates_document_and_metadata_tokens(self, tmp_path: Path):
        export_path = tmp_path / "export.json"
        export_path.write_text(
            json.dumps(
                {
                    "memories": [
                        {
                            "document": "12345678",
                            "metadata": {"title": "T"},
                        }
                    ]
                }
            )
        )

        stats = estimate_export(export_path)

        assert stats["memories"] == 1
        assert stats["document_tokens"] == 2
        assert stats["total_tokens"] == stats["document_tokens"] + stats["metadata_tokens"]
