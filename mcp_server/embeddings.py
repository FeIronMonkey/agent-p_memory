"""Local sentence-transformers wrapper for vector generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"


def get_models_dir() -> Path:
    """Return the repo-local directory used to cache Hugging Face model weights."""
    return Path(os.environ.get("AGENT_MEMORY_MODELS_DIR", "models")).resolve()


def hf_cache_subdirectory(model_name: str) -> str:
    """HuggingFace Hub cache folder name for a model id (e.g. models--org--name)."""
    return f"models--{model_name.replace('/', '--')}"


def is_model_cached(model_name: str = DEFAULT_MODEL, models_dir: Path | None = None) -> bool:
    """Return True when model weights are present under the local models/ cache."""
    root = models_dir or get_models_dir()
    return (root / hf_cache_subdirectory(model_name)).is_dir()


def configure_hf_env(
    models_dir: Path | None = None,
    *,
    model_name: str = DEFAULT_MODEL,
    offline_if_cached: bool = True,
) -> Path:
    """Configure Hugging Face env vars: suppress stdout noise and use local models/ cache."""
    root = (models_dir or get_models_dir()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    # Keep all Hugging Face Hub downloads under the repo's models/ directory (§6.2).
    os.environ.setdefault("HF_HUB_CACHE", str(root))
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(root))
    # Cached weights are local; skip Hub metadata checks (avoids unauthenticated-request warnings).
    if offline_if_cached and is_model_cached(model_name, root):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return root


configure_hf_env()


class EmbeddingModel:
    """Thin wrapper over SentenceTransformer."""

    def __init__(self, model_name: str = DEFAULT_MODEL, models_dir: Path | None = None):
        from sentence_transformers import SentenceTransformer

        cache_root = configure_hf_env(models_dir, model_name=model_name)
        self.model_name = model_name
        self.models_dir = cache_root
        self._model = SentenceTransformer(
            model_name,
            device="cpu",
            cache_folder=str(cache_root),
        )

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(list(texts), convert_to_numpy=True)
        return [vector.tolist() for vector in vectors]

    def encode_single(self, text: str) -> list[float]:
        return self.encode([text])[0]
