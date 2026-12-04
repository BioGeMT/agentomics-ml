from collections import Counter, defaultdict
from pathlib import Path

from pydantic import TypeAdapter, ValidationError
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart

_MESSAGE_ADAPTER = TypeAdapter(ModelMessage)


def read_trace_usage(traces_dir: Path) -> dict[str, Counter]:
    """Sums the usage of the model responses in a directory of agent traces, per trace name.

    A trace's name is its file name up to the first dot, so `<step_id>.jsonl` and `<step_id>.lessons.jsonl`
    count under `<step_id>`.
    """
    usage_by_name: dict[str, Counter] = defaultdict(Counter)
    for trace_path in sorted(traces_dir.glob("*.jsonl")):
        usage = usage_by_name[trace_path.name.split(".")[0]]
        for line in trace_path.read_bytes().splitlines():
            try:
                message = _MESSAGE_ADAPTER.validate_json(line)
            except ValidationError:
                # e.g. the process was killed while writing the line
                print(f"WARNING: skipped a line that is not a model message in {trace_path}.")
                continue
            if not isinstance(message, ModelResponse):
                continue
            usage["input_tokens"] += message.usage.input_tokens
            usage["output_tokens"] += message.usage.output_tokens
            usage["tool_calls"] += sum(isinstance(part, ToolCallPart) for part in message.parts)
            if message.usage.cost is not None:
                usage["cost"] += float(message.usage.cost)
            # not all providers report prices; such answers make the cost unknown
            elif message.usage.has_values():
                usage["unpriced_requests"] += 1
    return dict(usage_by_name)
