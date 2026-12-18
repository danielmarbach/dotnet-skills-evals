"""Configuration for model providers, paths, and eval settings."""

import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

SKILLS_REPO_URL = "https://github.com/Aaronontheweb/dotnet-skills.git"

# --- Model Provider Configuration ---
# Uses OpenRouter by default. Set OPENROUTER_API_KEY in .env.
# DSPy uses LiteLLM under the hood, which supports OpenRouter with the
# "openrouter/" prefix on model names.
#
# Local/cloud models served by a local Ollama daemon can be used instead by
# passing a model alias ("ollama", "deepseek") or a full LiteLLM model ID
# like "ollama/deepseek-v4-flash:cloud". No API key is required for those.
#
# "claude-code/<model>" (for example "claude-code/sonnet") runs prompts
# through the Claude Code CLI, so a logged-in Claude subscription works
# without an API key. The CLI has no temperature setting.

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

# Local Ollama daemon (default endpoint). Override with OLLAMA_API_BASE.
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
# Model served by the local Ollama daemon (local or :cloud variants).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-v4-flash:cloud")

# Model name mapping - OpenRouter models. Ollama aliases ("ollama"/"deepseek")
# are resolved dynamically in get_model_id() so OLLAMA_MODEL is honored.
MODELS = {
    "haiku": "openrouter/anthropic/claude-haiku-4-5",
    "sonnet": "openrouter/anthropic/claude-sonnet-4-5",
    "opus": "openrouter/anthropic/claude-opus-4.6",
}

# Judge model for effectiveness evaluation (should differ from subject model)
DEFAULT_JUDGE_MODEL = "sonnet"

# --- Paths ---
DEFAULT_SKILLS_REPO = Path(
    os.getenv("DOTNET_SKILLS_REPO", Path.home() / "repositories" / "dotnet-skills")
)

SKILLS_DIR = DEFAULT_SKILLS_REPO / "skills"
AGENTS_DIR = DEFAULT_SKILLS_REPO / "agents"
PLUGIN_JSON = DEFAULT_SKILLS_REPO / ".claude-plugin" / "plugin.json"

# Datasets
DATASETS_DIR = Path(__file__).parent.parent.parent / "datasets"
ACTIVATION_DATASET_DIR = DATASETS_DIR / "activation"
EFFECTIVENESS_DATASET_DIR = DATASETS_DIR / "effectiveness"
RUBRICS_DIR = DATASETS_DIR / "rubrics"

# --- Eval Settings ---
# Maximum lines for truncated skill variants (Claude best practice recommendation)
SKILL_LINE_LIMIT = 500

# Temperature for reproducible evals
EVAL_TEMPERATURE = 0.0

# Number of runs to average for final scores
DEFAULT_NUM_RUNS = 1


def ensure_skills_repo(repo_path: Path | None = None) -> Path:
    """Ensure the dotnet-skills repo exists locally, cloning if needed.

    Args:
        repo_path: Explicit path override. Defaults to DEFAULT_SKILLS_REPO.

    Returns:
        The validated repo path.

    Raises:
        RuntimeError: If the repo can't be cloned or is missing expected structure.
    """
    path = repo_path or DEFAULT_SKILLS_REPO

    if not path.exists():
        parent = path.parent
        parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", SKILLS_REPO_URL, str(path)],
            check=True,
        )

    # Validate expected structure
    plugin_json = path / ".claude-plugin" / "plugin.json"
    if not plugin_json.exists():
        raise RuntimeError(
            f"dotnet-skills repo at {path} is missing .claude-plugin/plugin.json. "
            f"Expected a clone of {SKILLS_REPO_URL}"
        )

    skills_dir = path / "skills"
    if not skills_dir.exists() or not any(skills_dir.iterdir()):
        raise RuntimeError(
            f"dotnet-skills repo at {path} has no skills/ directory or it's empty."
        )

    return path


def get_model_id(model_name: str) -> str:
    """Resolve a short model name to its full LiteLLM model ID."""
    if model_name in MODELS:
        return MODELS[model_name]
    # Ollama aliases resolve dynamically so OLLAMA_MODEL is honored at call time
    if model_name in ("ollama", "deepseek"):
        return f"ollama/{OLLAMA_MODEL}"
    # Allow passing full model IDs directly (e.g. "ollama/deepseek-v4-flash:cloud")
    return model_name


def is_ollama_model(model_name: str) -> bool:
    """Whether the given model name/alias is served by the local Ollama daemon."""
    if model_name in ("ollama", "deepseek"):
        return True
    return model_name.startswith("ollama/")


def build_lm(model_name: str, temperature: float | None = None) -> "dspy.LM":
    """Construct a DSPy LM for the given model name.

    Resolves short aliases via MODELS, routes Ollama models to the local
    daemon (no API key), and everything else to OpenRouter.
    """
    import dspy

    from dotnet_skills_evals import claude_code_provider

    model_id = get_model_id(model_name)
    temp = EVAL_TEMPERATURE if temperature is None else temperature

    if claude_code_provider.is_claude_code_model(model_id):
        claude_code_provider.register()
        return dspy.LM(model_id, temperature=temp, max_tokens=None)
    if is_ollama_model(model_name):
        return dspy.LM(model_id, api_base=OLLAMA_API_BASE, temperature=temp)
    return dspy.LM(
        model_id,
        api_key=OPENROUTER_API_KEY,
        api_base="https://openrouter.ai/api/v1",
        temperature=temp,
    )


def configure_dspy(model_name: str) -> None:
    """Configure DSPy to use the specified model."""
    import dspy

    dspy.configure(lm=build_lm(model_name))
