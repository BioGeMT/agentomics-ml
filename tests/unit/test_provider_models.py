from types import SimpleNamespace

import pytest
import requests
from pydantic_ai.models import ModelRequestParameters

from agentomics.agents.steps.iteration_plan import IterationPlanStep
from agentomics.utils.providers.anthropic_provider import AnthropicProvider
from agentomics.utils.providers.codex_auth import CodexAuthStore
from agentomics.utils.providers.codex_provider import CodexProvider
from agentomics.utils.providers.ollama_provider import OllamaProvider
from agentomics.utils.providers.openai_provider import OpenAiProvider
from agentomics.utils.providers.openrouter_provider import OpenRouterProvider
from agentomics.utils.providers.provider import Provider


@pytest.mark.parametrize(
    ("create_provider", "model_name"),
    [
        (lambda: OpenAiProvider("test-key", "https://openai.test/v1", ""), "gpt-5.4"),
        (CodexProvider, "gpt-6.1-sol"),
        (lambda: AnthropicProvider("test-key", "https://anthropic.test", ""), "claude-opus-4-7"),
        (lambda: OpenRouterProvider("test-key", "https://openrouter.test/api/v1", ""), "openai/gpt-5.4"),
        (lambda: Provider("custom", "https://custom.test/v1", "test-key"), "gpt-5.4"),
        (lambda: Provider("custom", "https://custom.test/v1", "test-key"), "my-reasoning-model"),
    ],
    ids=["openai", "codex", "anthropic", "openrouter", "custom", "custom-unknown-model"],
)
def test_planning_agent_asks_for_high_reasoning(monkeypatch, create_provider, model_name):
    monkeypatch.setattr(CodexAuthStore, "get_account_id", lambda self: "test-account")
    config = SimpleNamespace(max_validation_retries=1, temperature=0.7, max_steps=1)
    provider = create_provider()
    model = provider.create_model(model_name, use_proxy=False, llm_response_timeout=30)

    model_settings = IterationPlanStep(config, model, model, model, provider, tools=[]).high_reasoning_model_settings()
    _, parameters = model.prepare_request(model_settings, ModelRequestParameters())

    if isinstance(provider, CodexProvider):
        # The Codex Responses API carries reasoning effort as a model setting,
        # rather than the generic `thinking` request parameter.
        assert agent.model_settings["openai_reasoning_effort"] == "high"
    else:
        assert parameters.thinking == "high"


@pytest.mark.parametrize(
    ("capabilities", "expected_thinking"),
    [(["completion", "tools", "thinking"], "high"), (["completion", "tools"], None)],
    ids=["reasoning-model", "non-reasoning-model"],
)
def test_ollama_planning_agent_asks_for_high_reasoning_only_if_the_model_can_think(monkeypatch, capabilities, expected_thinking):
    monkeypatch.setattr(requests, "post", lambda url, json, timeout: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"capabilities": capabilities}))
    config = SimpleNamespace(max_validation_retries=1, temperature=0.7, max_steps=1)
    provider = OllamaProvider("http://ollama.test/v1", "http://ollama.test/api/tags")
    model = provider.create_model("some-model", use_proxy=False, llm_response_timeout=30)

    model_settings = IterationPlanStep(config, model, model, model, provider, tools=[]).high_reasoning_model_settings()
    _, parameters = model.prepare_request(model_settings, ModelRequestParameters())

    assert parameters.thinking == expected_thinking
