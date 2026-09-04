"""Tests for model-provider configuration (OpenRouter vs local Ollama)."""

import pytest

from dotnet_skills_evals.config import (
    MODELS,
    OLLAMA_MODEL,
    build_lm,
    configure_dspy,
    get_model_id,
    is_ollama_model,
)


class TestModelResolution:
    def test_openrouter_aliases_resolve(self):
        assert get_model_id("haiku").startswith("openrouter/")
        assert get_model_id("sonnet").startswith("openrouter/")
        assert get_model_id("opus").startswith("openrouter/")

    def test_ollama_aliases_resolve_to_ollama_prefix(self):
        for alias in ("ollama", "deepseek"):
            assert get_model_id(alias).startswith("ollama/")

    def test_full_model_id_pass_through(self):
        full = "ollama/deepseek-v4-flash:cloud"
        assert get_model_id(full) == full

    def test_ollama_detection(self):
        assert is_ollama_model("ollama")
        assert is_ollama_model("deepseek")
        assert is_ollama_model("ollama/deepseek-v4-flash:cloud")
        assert not is_ollama_model("sonnet")
        assert not is_ollama_model("openrouter/anthropic/claude-sonnet-4-5")

    def test_ollama_model_env_overrides_alias(self, monkeypatch):
        monkeypatch.setattr("dotnet_skills_evals.config.OLLAMA_MODEL", "qwen3.8:27b-mlx")
        assert get_model_id("ollama") == "ollama/qwen3.8:27b-mlx"

    def test_missing_env_has_sensible_default(self):
        assert OLLAMA_MODEL  # non-empty default


class TestLmBuild:
    def test_build_lm_ollama_uses_local_base(self, monkeypatch):
        monkeypatch.setattr("dotnet_skills_evals.config.OLLAMA_API_BASE", "http://localhost:11434")
        lm = build_lm("ollama")
        assert lm.model == get_model_id("ollama")


    def test_configure_dspy_does_not_require_api_key(self, monkeypatch):
        """Configuring DSPy for an ollama model must not raise without an API key."""
        monkeypatch.setattr("dotnet_skills_evals.config.OPENROUTER_API_KEY", "")
        configure_dspy("ollama")
        import dspy

        assert dspy.settings.lm is not None
