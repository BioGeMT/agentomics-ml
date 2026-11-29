from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from pydantic_ai import Agent, InstrumentationSettings

_current_step: ContextVar[str | None] = ContextVar("agentomics_step_id", default=None)


@contextmanager
def step_scope(step_id: str):
    token = _current_step.set(step_id)
    try:
        yield
    finally:
        _current_step.reset(token)


class TokenUsageProcessor(SpanProcessor):
    def __init__(self) -> None:
        self._by_step: dict[str, Counter] = defaultdict(Counter)

    def on_start(self, span, parent_context=None) -> None:
        step_id = _current_step.get()
        if step_id:
            span.set_attribute("agentomics.step_id", step_id)

    def on_end(self, span: ReadableSpan) -> None:
        attributes = span.attributes or {}
        step_id = attributes.get("agentomics.step_id", "outside_steps")
        operation = attributes.get("gen_ai.operation.name")
        if operation == "chat":
            self._by_step[step_id]["input_tokens"] += attributes.get("gen_ai.usage.input_tokens", 0)
            self._by_step[step_id]["output_tokens"] += attributes.get("gen_ai.usage.output_tokens", 0)
            cost = attributes.get("operation.cost")
            if cost is not None:
                self._by_step[step_id]["cost"] += cost
            # not all providers report prices; such answers make the cost unknown
            elif "gen_ai.usage.input_tokens" in attributes:
                self._by_step[step_id]["unpriced_requests"] += 1
        elif operation == "execute_tool":
            self._by_step[step_id]["tool_calls"] += 1

    def take(self) -> dict[str, Counter]:
        usage, self._by_step = self._by_step, defaultdict(Counter)
        return usage


def enable_token_tracing() -> TokenUsageProcessor:
    """Hook OpenTelemetry into pydantic-ai's native instrumentation to count agent usage."""
    token_usage = TokenUsageProcessor()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(token_usage)
    Agent.instrument_all(InstrumentationSettings(tracer_provider=tracer_provider))
    return token_usage
