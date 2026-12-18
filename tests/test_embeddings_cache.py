"""Unit tests for Hugging Face model cache configuration."""

import os
from pathlib import Path

from mcp_server.embeddings import (
    DEFAULT_MODEL,
    configure_hf_env,
    get_models_dir,
    hf_cache_subdirectory,
    is_model_cached,
)


class TestHfCacheSubdirectoryMatchesSpecNaming:
    # Spec-Anchor: proj-spec/chapters/06.2-embedding-model.md#constructor-behavior
    def test_hf_cache_subdirectory_matches_spec_naming(self):
        assert hf_cache_subdirectory(DEFAULT_MODEL) == (
            "models--sentence-transformers--all-mpnet-base-v2"
        )


class TestConfigureHfEnvSetsLocalHubCache:
    # Spec-Anchor: proj-spec/chapters/06.2-embedding-model.md#huggingface-environment-suppression
    def test_configure_hf_env_sets_local_hub_cache(self, tmp_path: Path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)

        cache_root = configure_hf_env(tmp_path)

        assert cache_root == tmp_path.resolve()
        assert os.environ["HF_HUB_CACHE"] == str(tmp_path.resolve())
        assert os.environ["SENTENCE_TRANSFORMERS_HOME"] == str(tmp_path.resolve())


class TestIsModelCachedChecksHfStyleDirectory:
    # Spec-Anchor: proj-spec/chapters/06.2-embedding-model.md#constructor-behavior
    def test_is_model_cached_checks_hf_style_directory(self, tmp_path: Path):
        cache_dir = tmp_path / hf_cache_subdirectory(DEFAULT_MODEL)
        cache_dir.mkdir(parents=True)

        assert is_model_cached(DEFAULT_MODEL, tmp_path) is True
        assert is_model_cached("other/model", tmp_path) is False


class TestConfigureHfEnvSetsOfflineModeWhenModelCached:
    # Spec-Anchor: proj-spec/chapters/06.2-embedding-model.md#huggingface-environment-suppression
    def test_configure_hf_env_sets_offline_mode_when_model_cached(
        self, tmp_path: Path, monkeypatch
    ):
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
        (tmp_path / hf_cache_subdirectory(DEFAULT_MODEL)).mkdir()

        configure_hf_env(tmp_path, offline_if_cached=True)

        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert os.environ["TRANSFORMERS_OFFLINE"] == "1"


class TestGetModelsDirDefaultsToRepoModelsFolder:
    # Spec-Anchor: proj-spec/chapters/06.2-embedding-model.md#constructor-behavior
    def test_get_models_dir_defaults_to_repo_models_folder(self, monkeypatch):
        monkeypatch.delenv("AGENT_MEMORY_MODELS_DIR", raising=False)
        assert get_models_dir().name == "models"
