import argparse
import json
import sys

import pandas as pd

from agentomics.datasets.data_contract import ID_COLUMN_NAME, NUMERIC_LABEL_COLUMN_NAME, PREDICTION_COLUMN_NAME
from agentomics.utils.ml_tasks import get_task, get_task_names


def validate_predictions(predictions: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Validate prediction columns and sample-ID alignment against labels."""
    required_columns = {ID_COLUMN_NAME, PREDICTION_COLUMN_NAME}
    missing_columns = sorted(required_columns - set(predictions.columns))
    if missing_columns:
        raise ValueError(f"Predictions file is missing required columns: {missing_columns}")
    if ID_COLUMN_NAME not in labels.columns:
        raise ValueError(f"Labels file is missing required column: '{ID_COLUMN_NAME}'")

    raw_ids = predictions[ID_COLUMN_NAME].astype(str)
    stripped_ids = raw_ids.str.strip()
    if (stripped_ids == "").any():
        raise ValueError("Predictions file contains an empty id.")
    if (raw_ids != stripped_ids).any():
        padded = raw_ids[raw_ids != stripped_ids].drop_duplicates().head(20).tolist()
        raise ValueError(
            f"Predictions file contains ids with leading or trailing whitespace. "
            f"First (up to 20) padded ids: {padded}"
        )

    duplicates = raw_ids[raw_ids.duplicated()].drop_duplicates().head(20).tolist()
    if duplicates:
        raise ValueError(
            f"Predictions file contains duplicate ids. "
            f"First (up to 20) duplicates: {duplicates}"
        )

    missing_ids = sorted(set(labels[ID_COLUMN_NAME].astype(str)) - set(raw_ids))[:20]
    if missing_ids:
        raise ValueError(
            "Predictions must include every labeled sample. "
            f"First (up to 20) label ids missing from predictions: {missing_ids}"
        )


def get_metrics(
    results_file,
    test_file,
    task_type,
    numeric_label_col=NUMERIC_LABEL_COLUMN_NAME,
    pred_col=PREDICTION_COLUMN_NAME,
):
    predictions = pd.read_csv(results_file, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
    labels = pd.read_csv(test_file, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
    if numeric_label_col not in labels.columns:
        raise ValueError(f"Labels file is missing required column: '{numeric_label_col}'")
    if pred_col != PREDICTION_COLUMN_NAME:
        if pred_col not in predictions.columns:
            raise ValueError(f"Predictions file is missing required column: '{pred_col}'")
        predictions[PREDICTION_COLUMN_NAME] = predictions[pred_col]
    if numeric_label_col != NUMERIC_LABEL_COLUMN_NAME:
        labels[NUMERIC_LABEL_COLUMN_NAME] = labels[numeric_label_col]

    validate_predictions(predictions, labels)

    # Join row indices so labels and predictions keep their own column names.
    matched = predictions[[ID_COLUMN_NAME]].reset_index(names="prediction_row").merge(
        labels[[ID_COLUMN_NAME]].reset_index(names="label_row"),
        on=ID_COLUMN_NAME,
        how="inner",
    )

    labels = labels.iloc[matched["label_row"]].reset_index(drop=True)
    predictions = predictions.iloc[matched["prediction_row"]].reset_index(drop=True)
    return get_task(task_type).score(labels, predictions)


def main():
    parser = argparse.ArgumentParser(description="Evaluate metrics for model predictions.")
    parser.add_argument("-r", "--results", required=True, help="Path to the results CSV file.")
    parser.add_argument("-t", "--test", required=True, help="Path to the CSV file with labels.")
    parser.add_argument("--pred-col", default="prediction", help="Name of the prediction column in the results file.")
    parser.add_argument("--numeric-label-col", default="numeric_label", help="Name of the numeric label column in the file.")
    parser.add_argument("--task-type", choices=sorted(get_task_names()), required=True, help="Type of task.")

    args = parser.parse_args()

    try:
        metrics = get_metrics(
            results_file=args.results,
            test_file=args.test,
            pred_col=args.pred_col,
            numeric_label_col=args.numeric_label_col,
            task_type=args.task_type,
        )
        print(json.dumps(metrics, indent=2))
    except Exception as e:
        sys.exit(f"Error: {e}")

if __name__ == '__main__':
    main()
