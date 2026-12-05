from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from pydantic_ai.models import Model

from agentomics.agents.data_collection.collector import DataCollectionStep
from agentomics.agents.data_collection.spec import DataCollectionSpec
from agentomics.agents.data_processing.processor import DataProcessingStep
from agentomics.cli.run import CONTAINER_CODEX_DIRECTORY
from agentomics.runtime.collected_data_directory import (
    initialize_collected_data_directory,
    validate_collected_data_directory,
)
from agentomics.runtime.conda_utils import initialize_shared_environment
from agentomics.runtime.filesystem import restore_host_ownership
from agentomics.utils.config import Config
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.providers.codex_auth import prepare_codex_credentials
from agentomics.utils.providers.provider import Provider, get_provider_and_api_key


def run_data_module_workflow(
    spec_path: Path,
    workspace_dir: Path,
    provider_name: str | None,
    collector_model_name: str,
    processor_model_name: str,
    reviewer_model_name: str,
) -> None:
    try:
        spec = DataCollectionSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
        config = DataModuleConfig(
            workspace_dir=workspace_dir,
            collector_model_name=collector_model_name,
            processor_model_name=processor_model_name,
            reviewer_model_name=reviewer_model_name,
            max_download_gb=spec.max_download_gb,
        )
        prepare_codex_credentials(Path(CONTAINER_CODEX_DIRECTORY))
        api_key, provider_name = get_provider_and_api_key(provider_name)
        provider = Provider.create_provider(provider_name, api_key)
        collector_model = provider.create_model(config.collector_model_name, config.use_proxy, config.llm_response_timeout)
        processor_model = provider.create_model(config.processor_model_name, config.use_proxy, config.llm_response_timeout)
        reviewer_model = provider.create_model(config.reviewer_model_name, config.use_proxy, config.llm_response_timeout)
        initialize_collected_data_directory(config)
        validate_collected_data_directory(config)
        asyncio.run(_run_steps(
            config=config,
            spec=spec,
            collector_model=collector_model,
            processor_model=processor_model,
            reviewer_model=reviewer_model,
        ))
    finally:
        restore_host_ownership(workspace_dir)


async def _run_steps(
    config: DataModuleConfig,
    spec: DataCollectionSpec,
    collector_model: Model,
    processor_model: Model,
    reviewer_model: Model,
) -> None:
    # The steps run in one event loop, because a model keeps its connections to the provider between the steps.
    await DataCollectionStep(config, spec, collector_model=collector_model, reviewer_model=reviewer_model).run()
    initialize_shared_environment(config.agent_environment_path, Config.AGENT_USER)
    await DataProcessingStep(config, spec, processor_model=processor_model, reviewer_model=reviewer_model).run()


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect and process public data for a machine-learning task.")
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--workspace-dir", type=Path, required=True)
    parser.add_argument("--provider")
    parser.add_argument("--collector-model", required=True)
    parser.add_argument("--processor-model", required=True)
    parser.add_argument("--reviewer-model", required=True)
    arguments = parser.parse_args()
    run_data_module_workflow(
        spec_path=arguments.spec,
        workspace_dir=arguments.workspace_dir,
        provider_name=arguments.provider,
        collector_model_name=arguments.collector_model,
        processor_model_name=arguments.processor_model,
        reviewer_model_name=arguments.reviewer_model,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
