from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Callable

import weave
from pydantic_ai import Tool

from .bash_tool import create_bash_tool
from .paper_fetch_tool import create_paper_fetch_tool
from .paper_qa_tool import create_paper_qa_tool
from .replace_tool import create_replace_tool
from .run_python_tool import create_run_python_tool
from .write_python_tool import create_write_python_tool

from agentomics.utils.config import Config

TOOL_FACTORY_REGISTRY: dict[str, Callable[[Config], Tool[Any]]] = {
    "paper_fetch": create_paper_fetch_tool,
    "paper_qa": create_paper_qa_tool,
    "bash": lambda config: create_bash_tool(
        working_dir=config.current_step_dir,
        environment_path=config.shared_environment_path,
        agent_user=config.AGENT_USER,
        timeout=config.bash_tool_timeout,
    ),
    "write_python": lambda config: create_write_python_tool(working_dir=config.current_step_dir),
    "run_python": lambda config: create_run_python_tool(
        working_dir=config.current_step_dir,
        scripts_dir=config.current_iteration_dir,
        environment_path=config.shared_environment_path,
        agent_user=config.AGENT_USER,
        timeout=config.run_python_tool_timeout,
    ),
    "replace": lambda config: create_replace_tool(working_dir=config.current_step_dir),
}

def create_tool(config: Config, tool_id: str) -> Tool[Any]:
    tool = TOOL_FACTORY_REGISTRY[tool_id](config)
    tool.function = weave.op(tool.function, call_display_name=tool.name)
    return tool

def create_tools(config: Config, tool_ids: Iterable[str]) -> list[Tool[Any]]:
    return [create_tool(config, tool_id) for tool_id in tool_ids]

def get_tool_names(config: Config, tool_ids: Iterable[str]) -> list[str]:
    return [tool.name for tool in create_tools(config, tool_ids)]
