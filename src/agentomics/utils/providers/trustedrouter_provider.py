from pydantic_ai.models import Model

from .openrouter_provider import OpenRouterProvider
from .provider import Provider


class TrustedRouterProvider(OpenRouterProvider):
    """Lists models in OpenRouter's format, but answers in the plain OpenAI chat format."""

    NAME = "TrustedRouter"
    BROWSE_MODELS_URL = "https://trustedrouter.com/models"
    ROUTING_MODEL_PREFIX = "trustedrouter/"
    EXCLUDED_VENDORS = ["nousresearch", "cognitivecomputations"]
    REQUIRED_MODELS = {
        "z-ai/glm-5.3",
        "moonshotai/kimi-k3.1-pro",
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4.1-flash",
        "qwen/qwen3-coder-next",
        "openai/gpt-oss-120b",
        "openai/gpt-5.1",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-haiku-5.5",
    }

    def create_model(self, model_name: str, use_proxy: bool, llm_response_timeout: int) -> Model:
        return Provider.create_model(self, model_name, use_proxy, llm_response_timeout)

    def _create_openai_client(self, use_proxy: bool, llm_response_timeout: int):
        client = super()._create_openai_client(use_proxy, llm_response_timeout)
        return client.with_options(default_headers={"X-Title": "Agentomics"})
