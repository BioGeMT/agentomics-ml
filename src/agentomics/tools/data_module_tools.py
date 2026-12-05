from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic_ai import Tool

from agentomics.tools.bash_tool import create_bash_tool
from agentomics.tools.replace_tool import create_replace_tool
from agentomics.tools.run_python_tool import create_run_python_tool
from agentomics.tools.write_python_tool import create_write_python_tool
from agentomics.utils.config import Config
from agentomics.utils.data_module_config import DataModuleConfig


def create_code_tools(config: DataModuleConfig, working_dir: Path) -> list[Tool[Any]]:
    return [
        create_bash_tool(
            working_dir=working_dir,
            environment_path=config.agent_environment_path,
            agent_user=Config.AGENT_USER,
            timeout=config.bash_tool_timeout,
        ),
        create_write_python_tool(working_dir=working_dir),
        create_run_python_tool(
            working_dir=working_dir,
            scripts_dir=working_dir,
            environment_path=config.agent_environment_path,
            agent_user=Config.AGENT_USER,
            timeout=config.run_python_tool_timeout,
        ),
        create_replace_tool(working_dir=working_dir),
    ]
