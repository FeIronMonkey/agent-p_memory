"""Download and cache the default embedding model from Hugging Face."""

from __future__ import annotations

from mcp_server.embeddings import (
    DEFAULT_MODEL,
    EmbeddingModel,
    configure_hf_env,
    get_models_dir,
    hf_cache_subdirectory,
    is_model_cached,
)


def main() -> None:
    # Allow Hub access when the model is not yet cached.
    models_dir = configure_hf_env(offline_if_cached=False)
    cache_path = models_dir / hf_cache_subdirectory(DEFAULT_MODEL)

    if is_model_cached(DEFAULT_MODEL, models_dir):
        print(f"Model already cached at {cache_path}")
    else:
        print(f"Downloading model from Hugging Face: {DEFAULT_MODEL}")
        print(f"Cache directory: {get_models_dir()}")

    model = EmbeddingModel(DEFAULT_MODEL, models_dir=models_dir)
    dimension = model.dimension
    print(f"Embedding dimension: {dimension}")
    vector = model.encode_single("verification sentence")
    print(f"Verification embedding length: {len(vector)}")
    print(f"Cached at: {cache_path}")
    print("Model ready.")


if __name__ == "__main__":
    main()
