from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentomics.run_logging.wandb_setup import resume_wandb_run
from agentomics.runtime.filesystem import restore_host_ownership
from agentomics.runtime.read_write_utils import load_config_from_run_dir_and_reroot
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task


def evaluate_predictions(
    agent_dir: Path,
    predictions_path: Path,
    split_dir: Path,
    output_path: Path,
    wandb_prefix: str | None = None,
) -> dict:
    config = load_config_from_run_dir_and_reroot(agent_dir / Config.RUN_DIRNAME)

    task = get_task(config.task_type)
    metrics = task.score_predictions(split_dir, predictions_path, config.task_metadata)
    task.save_references(split_dir, predictions_path, config.task_metadata)

    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if wandb_prefix:
        wandb_run = resume_wandb_run(config)
        if wandb_run is not None:
            wandb_run.log({
                f"{wandb_prefix}/{metric_name}": value
                for metric_name, value in metrics.items()
            })
            wandb_run.finish()
    print(json.dumps(metrics, indent=2))
    print(f"Metrics written to {output_path}")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute evaluation metrics for a trained model's predictions.")
    ap.add_argument("--agent-dir", type=Path, required=True, help="Path to the run output dir (e.g. outputs/<agent_id>)")
    ap.add_argument("--predictions", type=Path, required=True, help="Path to the inference output artifact")
    ap.add_argument("--split", type=Path, required=True, help="Path to the split folder with the reference file")
    ap.add_argument("--wandb-prefix", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--output", type=Path, default=None, help="Where to write the metrics JSON (default: <predictions dir>/metrics.json)")
    args = ap.parse_args()

    output_path = args.output or (args.predictions.parent / "metrics.json")
    evaluate_predictions(args.agent_dir, args.predictions, args.split, output_path, args.wandb_prefix)
    task = get_task(load_config_from_run_dir_and_reroot(args.agent_dir / Config.RUN_DIRNAME).task_type)
    for path in (output_path, task.saved_reference_path(args.predictions)):
        if path is not None:
            restore_host_ownership(path)


if __name__ == "__main__":
    main()
