"""LiteLLM provider that runs prompts through the Claude Code CLI (`claude -p`).

Lets evals use a Claude subscription instead of an API key. Each call runs
Claude Code in print mode with user and project settings, CLAUDE.md files,
MCP servers, tools, and skills disabled, so the model sees only the prompt
the harness sends.
"""

import asyncio
import json
import os
import subprocess
import tempfile

import litellm
from litellm import CustomLLM

PROVIDER = "claude-code"
CLI = os.getenv("CLAUDE_CODE_CLI", "claude")
TIMEOUT_SECONDS = int(os.getenv("CLAUDE_CODE_TIMEOUT", "900"))

# An empty working directory keeps project CLAUDE.md files out of the context.
_WORKDIR = tempfile.mkdtemp(prefix="claude-code-evals-")


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return "" if content is None else str(content)


def _split_messages(messages: list[dict]) -> tuple[str, str]:
    system = "\n\n".join(_content_text(m["content"]) for m in messages if m.get("role") == "system")
    rest = [m for m in messages if m.get("role") != "system"]
    if len(rest) == 1 and rest[0].get("role") == "user":
        return system, _content_text(rest[0]["content"])
    prompt = "\n\n".join(f"[{m.get('role', 'user')}]\n{_content_text(m.get('content'))}" for m in rest)
    return system, prompt


def run_claude(model: str, messages: list[dict]) -> str:
    """Run one completion through `claude -p` and return the response text."""
    system, prompt = _split_messages(messages)
    command = [
        CLI,
        "-p",
        "--model", model,
        "--system-prompt", system or "You are a helpful assistant.",
        "--setting-sources", "",
        "--strict-mcp-config",
        "--tools", "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--output-format", "json",
    ]
    completed = subprocess.run(
        command,
        input=prompt,
        capture_output=True,
        text=True,
        cwd=_WORKDIR,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"claude -p returned exit code {completed.returncode} and no JSON: "
            f"{(completed.stderr or completed.stdout)[:500]}"
        ) from error
    if result.get("is_error"):
        raise RuntimeError(f"claude -p failed: {str(result.get('result'))[:500]}")
    return result.get("result") or ""


class ClaudeCodeLLM(CustomLLM):
    """`claude-code/<model>`, where <model> is any value `claude --model` accepts."""

    def completion(self, model: str, messages: list, *args, **kwargs) -> litellm.ModelResponse:
        name = model.split("/", 1)[1] if model.startswith(f"{PROVIDER}/") else model
        text = run_claude(name, messages)
        return litellm.ModelResponse(
            model=f"{PROVIDER}/{name}",
            choices=[litellm.Choices(index=0, finish_reason="stop", message=litellm.Message(role="assistant", content=text))],
        )

    async def acompletion(self, model: str, messages: list, *args, **kwargs) -> litellm.ModelResponse:
        return await asyncio.to_thread(self.completion, model, messages, *args, **kwargs)


_registered = False


def register() -> None:
    """Register the provider with LiteLLM once per process."""
    global _registered
    if _registered:
        return
    litellm.custom_provider_map = [
        *[entry for entry in litellm.custom_provider_map if entry.get("provider") != PROVIDER],
        {"provider": PROVIDER, "custom_handler": ClaudeCodeLLM()},
    ]
    _registered = True


def is_claude_code_model(model_name: str) -> bool:
    return model_name.startswith(f"{PROVIDER}/")
