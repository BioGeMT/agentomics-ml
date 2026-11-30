from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from agentomics.datasets.data_contract import (
    LABEL_COLUMN_NAME,
    NUMERIC_LABEL_COLUMN_NAME,
    validate_and_read_labels,
)
from agentomics.datasets.generation_split import generation_split_directory
from agentomics.run_logging.wandb_setup import resume_wandb_run
from agentomics.runtime.evaluate_result import get_metrics
from agentomics.runtime.filesystem import restore_host_ownership
from agentomics.runtime.read_write_utils import load_config_from_run_dir_and_reroot
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task


def _read_numeric_labels(labels_path: Path, config: Config) -> pd.DataFrame:
    columns = list(pd.read_csv(labels_path, nrows=0).columns)
    if NUMERIC_LABEL_COLUMN_NAME in columns:
        return validate_and_read_labels(
            labels_path, NUMERIC_LABEL_COLUMN_NAME, require_numeric_values=True
        )
    labels = validate_and_read_labels(labels_path, LABEL_COLUMN_NAME)
    converted, _ = get_task(config.task_type).validate_and_numericalize_labels(
        {"eval": labels}, config.task_metadata,
    )
    return converted["eval"]


def evaluate_predictions(
    agent_dir: Path,
    predictions_path: Path,
    labels_path: Path,
    output_path: Path,
    wandb_prefix: str | None = None,
) -> dict:
    config = load_config_from_run_dir_and_reroot(agent_dir / Config.RUN_DIRNAME)

    task = get_task(config.task_type)
    if task.uses_request_manifests:
        split_dir = generation_split_directory(labels_path)
        metrics = task.score_artifacts(split_dir, predictions_path, config.task_metadata)
    else:
        numeric_labels = _read_numeric_labels(labels_path, config)
        numeric_labels_path = predictions_path.parent / f"{predictions_path.stem}.numeric_labels.csv"
        numeric_labels.to_csv(numeric_labels_path, index=False)
        metrics = get_metrics(
            results_file=predictions_path,
            test_file=numeric_labels_path,
            task_type=config.task_type,
            numeric_label_col=NUMERIC_LABEL_COLUMN_NAME,
        )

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
    ap.add_argument("--labels", type=Path, required=True, help="Path to the labels or reference manifest")
    ap.add_argument("--wandb-prefix", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--output", type=Path, default=None, help="Where to write the metrics JSON (default: <predictions dir>/metrics.json)")
    args = ap.parse_args()

    output_path = args.output or (args.predictions.parent / "metrics.json")
    evaluate_predictions(args.agent_dir, args.predictions, args.labels, output_path, args.wandb_prefix)
    restore_host_ownership(output_path)


if __name__ == "__main__":
    main()
