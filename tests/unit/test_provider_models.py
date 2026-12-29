from types import SimpleNamespace

import pytest
import requests
from pydantic_ai.models import ModelRequestParameters

from agentomics.agents.steps.iteration_plan import IterationPlanStep
from agentomics.utils.providers.anthropic_provider import AnthropicProvider
from agentomics.utils.providers.codex_provider import CodexProvider
from agentomics.utils.providers.ollama_provider import OllamaProvider
from agentomics.utils.providers.openai_provider import OpenAiProvider
from agentomics.utils.providers.openrouter_provider import OpenRouterProvider
from agentomics.utils.providers.provider import Provider, get_provider_and_api_key
from agentomics.utils.providers.trustedrouter_provider import TrustedRouterProvider


@pytest.mark.parametrize(
    ("create_provider", "model_name"),
    [
        (lambda: OpenAiProvider("test-key", "https://openai.test/v1", ""), "gpt-5.4"),
        (lambda: AnthropicProvider("test-key", "https://anthropic.test", ""), "claude-opus-4-7"),
        (lambda: CodexProvider(""), "gpt-6-sol"),
        (lambda: OpenRouterProvider("test-key", "https://openrouter.test/api/v1", ""), "openai/gpt-5.4"),
        (lambda: TrustedRouterProvider("test-key", "https://trustedrouter.test/v1", ""), "z-ai/glm-5.3"),
        (lambda: Provider("custom", "https://custom.test/v1", "test-key"), "gpt-5.4"),
        (lambda: Provider("custom", "https://custom.test/v1", "test-key"), "my-reasoning-model"),
    ],
    ids=["openai", "anthropic", "codex", "openrouter", "trustedrouter", "custom", "custom-unknown-model"],
)
def test_planning_agent_asks_for_high_reasoning(create_provider, model_name, monkeypatch):
    config = SimpleNamespace(max_validation_retries=1, temperature=0.7, max_steps=1)
    provider = create_provider()
    if isinstance(provider, CodexProvider):
        monkeypatch.setattr(provider.auth_store, "get_account_id", lambda: "test-account")
    model = provider.create_model(model_name, use_proxy=False, llm_response_timeout=30)

    model_settings = IterationPlanStep(config, model, model, model, provider, tools=[]).high_reasoning_model_settings()
    _, parameters = model.prepare_request(model_settings, ModelRequestParameters())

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


def _listed_model(model_id):
    return {"id": model_id, "context_length": 1000, "pricing": {"prompt": "0.000001", "completion": "0.000002"}, "supported_parameters": ["tools"]}


@pytest.mark.parametrize(
    ("provider_name", "own_routes", "other_routes"),
    [("OpenRouter", "openrouter/auto", "trustedrouter/auto"), ("TrustedRouter", "trustedrouter/auto", "openrouter/auto")],
)
def test_gateway_lists_models_without_its_own_routing_models(monkeypatch, provider_name, own_routes, other_routes):
    listed = [_listed_model(model_id) for model_id in (own_routes, other_routes, "some-vendor/some-model")]
    monkeypatch.setattr(requests, "get", lambda url, headers, timeout: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"data": listed}))

    models = Provider.create_provider(provider_name, "test-key").get_filtered_models()

    assert [model["id"] for model in models] == [other_routes, "some-vendor/some-model"]


def test_trustedrouter_is_selected_by_its_own_key(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, "other-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "test-key")

    api_key, provider_name = get_provider_and_api_key("trustedrouter")
    model = Provider.create_provider(provider_name, api_key).create_model("trustedrouter/confidential", use_proxy=False, llm_response_timeout=30)

    assert model.model_name == "trustedrouter/confidential"
    assert str(model.client.base_url) == "https://api.trustedrouter.com/v1/"
    assert model.client.api_key == "test-key"
    assert model.client.default_headers["X-Title"] == "Agentomics"
