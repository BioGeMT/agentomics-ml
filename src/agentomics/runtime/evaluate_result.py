import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from agentomics.datasets.data_contract import ID_COLUMN_NAME, NUMERIC_LABEL_COLUMN_NAME, PREDICTION_COLUMN_NAME
from agentomics.datasets.generation_split import generation_split_directory
from agentomics.utils.ml_tasks import get_task, get_task_names


def get_metrics(
    results_file,
    test_file,
    task_type,
    numeric_label_col=NUMERIC_LABEL_COLUMN_NAME,
    pred_col=PREDICTION_COLUMN_NAME,
    task_metadata=None,
):
    task = get_task(task_type)
    if task.uses_request_manifests:
        split_dir = generation_split_directory(Path(test_file))
        return task.score_artifacts(split_dir, Path(results_file), task_metadata or {})

    predictions = pd.read_csv(results_file, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
    labels = pd.read_csv(test_file, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
    if pred_col != PREDICTION_COLUMN_NAME:
        predictions[PREDICTION_COLUMN_NAME] = predictions[pred_col]
    if numeric_label_col != NUMERIC_LABEL_COLUMN_NAME:
        labels[NUMERIC_LABEL_COLUMN_NAME] = labels[numeric_label_col]

    # Join row indices so labels and predictions keep their own column names.
    matched = predictions[[ID_COLUMN_NAME]].reset_index(names="prediction_row").merge(
        labels[[ID_COLUMN_NAME]].reset_index(names="label_row"),
        on=ID_COLUMN_NAME,
        how="inner",
    )
    if len(matched) != len(labels):
        print('WARNING: PREDICTIONS LENGTH DOESNT MATCH TEST DATASET')

    labels = labels.iloc[matched["label_row"]].reset_index(drop=True)
    predictions = predictions.iloc[matched["prediction_row"]].reset_index(drop=True)
    return task.score(labels, predictions)


def main():
    parser = argparse.ArgumentParser(description="Evaluate metrics for model predictions.")
    parser.add_argument("-r", "--results", required=True, help="Path to the predictions artifact.")
    parser.add_argument("-t", "--test", required=True, help="Path to the labels or references artifact.")
    parser.add_argument("--pred-col", default="prediction", help="Name of the prediction column in the results file.")
    parser.add_argument("--numeric-label-col", default="numeric_label", help="Name of the numeric label column in the file.")
    parser.add_argument("--task-type", choices=sorted(get_task_names()), required=True, help="Type of task.")
    parser.add_argument("--task-metadata", type=Path, help="JSON file with task metadata for scoring.")

    args = parser.parse_args()

    try:
        metrics = get_metrics(
            results_file=args.results,
            test_file=args.test,
            pred_col=args.pred_col,
            numeric_label_col=args.numeric_label_col,
            task_type=args.task_type,
            task_metadata=json.loads(args.task_metadata.read_text(encoding="utf-8")) if args.task_metadata else None,
        )
        print(json.dumps(metrics, indent=2))
    except Exception as e:
        sys.exit(f"Error: {e}")

if __name__ == '__main__':
    main()
