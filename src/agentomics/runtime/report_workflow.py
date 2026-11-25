from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from agentomics.runtime.filesystem import restore_host_ownership
from agentomics.runtime.iteration_reports import write_exported_run_reports
from agentomics.runtime.read_write_utils import load_config_from_run_dir
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task


def _write_outputs_readme(workspace_directory: Path, agent_id: str) -> None:
    metadata_path = Config.best_snapshot_metadata_path(workspace_directory)
    best_iteration = "No best iteration found"
    if Config.has_best_snapshot(workspace_directory):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        best_iteration = str(metadata.get("iteration", best_iteration))
    config = load_config_from_run_dir(workspace_directory / Config.RUN_DIRNAME, missing_ok=True)
    prediction_filename = get_task(config.task_type).prediction_filename if config else "predictions.csv"

    content = f"""# Agentomics Run

**Agent ID:** `{agent_id}`

**Best iteration:** `{best_iteration}`

- Best model and code: `best_iteration_snapshot/`
- Iteration archives: `run/iteration_N/`
- Reports: `reports/`
- All-iteration summary: `reports/all_iterations.pdf` and `reports/all_iterations.md`
- Best-iteration detail: `reports/best_iteration.pdf` and `reports/best_iteration.md`
- Logs and diagnostics: `logs/`

## Inference

```bash
agentomics-inference --agent-dir {workspace_directory} --input <input> --output {prediction_filename}
```
"""
    (workspace_directory / "README.md").write_text(content, encoding="utf-8")


def _generate_reports(workspace_directory: Path) -> None:
    try:
        write_exported_run_reports(workspace_directory)
    except Exception as error:
        print(f"Warning: Failed to generate iteration reports: {error}", file=sys.stderr)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "agentomics.runtime.generate_final_reports",
                "--agent-dir",
                str(workspace_directory),
            ],
            check=True,
        )
    except Exception as error:
        print(f"Warning: Failed to generate PDF reports: {error}", file=sys.stderr)


def run_report_workflow(workspace_directory: Path, agent_id: str) -> None:
    try:
        _generate_reports(workspace_directory)
        _write_outputs_readme(workspace_directory, agent_id)
    finally:
        restore_host_ownership(workspace_directory)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate final Agentomics reports.")
    parser.add_argument("--workspace-dir", type=Path, required=True)
    parser.add_argument("--agent-id", required=True)
    arguments = parser.parse_args()
    run_report_workflow(arguments.workspace_dir, arguments.agent_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
