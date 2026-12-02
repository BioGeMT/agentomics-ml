import argparse
import json
import sys
from pathlib import Path

from agentomics.utils.ml_tasks import get_task, get_task_names


def get_metrics(results_file: Path, split_dir: Path, task_type: str, task_metadata: dict) -> dict[str, float]:
    return get_task(task_type).score_predictions(Path(split_dir), Path(results_file), task_metadata)


def main():
    parser = argparse.ArgumentParser(description="Evaluate metrics for model predictions.")
    parser.add_argument("-r", "--results", type=Path, required=True, help="Path to the predictions file.")
    parser.add_argument("-s", "--split", type=Path, required=True, help="Path to the split folder with the reference file.")
    parser.add_argument("--task-type", choices=sorted(get_task_names()), required=True, help="Type of task.")
    parser.add_argument("--task-metadata", type=Path, help="JSON file with the prepared dataset's task_metadata.")

    args = parser.parse_args()

    try:
        metrics = get_metrics(
            results_file=args.results,
            split_dir=args.split,
            task_type=args.task_type,
            task_metadata=json.loads(args.task_metadata.read_text(encoding="utf-8")) if args.task_metadata else {},
        )
        print(json.dumps(metrics, indent=2))
    except Exception as e:
        sys.exit(f"Error: {e}")

if __name__ == '__main__':
    main()
