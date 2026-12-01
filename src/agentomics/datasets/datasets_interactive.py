import json
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from agentomics.datasets.data_contract import (
    INPUT_DIR_NAME,
    LABEL_COLUMN_NAME,
    LABELS_FILE_NAME,
    METADATA_FILE_NAME,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)
from agentomics.datasets.generation_manifest import REQUESTS_FILE_NAME
from agentomics.datasets.generation_split import read_generation_requests
from agentomics.utils.ml_tasks import get_task, get_tasks
from agentomics.utils.user_input import get_user_input_for_int

console = Console()

def _get_single_dataset_info(dataset_dir: Path) -> dict | None:
    if not dataset_dir.is_dir():
        return None

    base = {"name": dataset_dir.name, "path": dataset_dir}
    metadata_path = dataset_dir / METADATA_FILE_NAME
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        task_type = metadata.get("task_type")
        uses_request_manifests = get_task(task_type).uses_request_manifests if task_type is not None else None
    except Exception as exc:
        return {**base, "status": f"Invalid metadata.json: {exc}"}

    try:
        train_rows, validation_rows = (
            _count_split_rows(dataset_dir / split, uses_request_manifests)
            for split in (TRAIN_SPLIT, VALIDATION_SPLIT)
        )
    except Exception as exc:
        return {**base, "status": f"Invalid dataset records: {exc}"}

    return {
        **base,
        "train_rows": train_rows,
        "validation_rows": validation_rows,
        "status": "Prepared" if metadata.get("prepared") is True else "Unprepared",
    }


def _count_split_rows(split_dir: Path, uses_request_manifests: bool | None) -> int | None:
    labels_path = split_dir / LABELS_FILE_NAME
    if uses_request_manifests is not True and labels_path.is_file():
        return len(pd.read_csv(labels_path))

    input_dir = split_dir / INPUT_DIR_NAME
    if uses_request_manifests is not False and (input_dir / REQUESTS_FILE_NAME).is_file():
        return len(read_generation_requests(input_dir))
    return None

def get_all_datasets_info(datasets_dir: Path) -> list[dict]:
    if not datasets_dir.exists():
        return []

    datasets_info = []
    for dataset_dir in datasets_dir.iterdir():
        dataset_info = _get_single_dataset_info(dataset_dir)
        if dataset_info:
            datasets_info.append(dataset_info)

    datasets_info.sort(key=lambda x: x["name"])
    return datasets_info

def print_datasets_table(datasets: list[dict], skip_status_column: bool = False) -> None:
    if not datasets:
        console.print("[red]No datasets found[/red]")
        return

    table = Table(border_style="cyan")
    table.add_column("#", style="dim")
    table.add_column("Dataset Name", style="white")
    table.add_column("Train", justify="right")
    table.add_column("Validation", justify="right")
    if not skip_status_column:
        table.add_column("Status")

    for i, dataset in enumerate(datasets, 1):
        train = f"{dataset['train_rows']:,}" if dataset.get('train_rows') else "[dim]-[/dim]"
        val = f"{dataset['validation_rows']:,}" if dataset.get('validation_rows') else "[dim]-[/dim]"

        row = [str(i), dataset['name'], train, val]

        if not skip_status_column:
            status = dataset["status"]
            if status == "Prepared":
                row.append(f"[green]✓ {status}[/green]")
            else:
                row.append(f"[red]⚠ {status}[/red]")

        table.add_row(*row)

    console.print(table)

def interactive_dataset_selection(datasets: list[dict]) -> str | None:
    if not datasets:
        console.print("[red]No datasets available[/red]")
        return None

    print_datasets_table(datasets, skip_status_column=True)
    dataset_indices = list(range(1, len(datasets) + 1))

    choice = get_user_input_for_int(
        "Select a dataset",
        valid_options=dataset_indices,
        default=dataset_indices[0],
    )
    selected_dataset = datasets[choice - 1]["name"]
    console.print(f"[cyan]Selected: {selected_dataset}[/cyan]")
    return selected_dataset

def select_task_type(train_labels: pd.DataFrame, interactive=False):
    task_names = [task.name for task in get_tasks() if not task.uses_request_manifests]
    if not interactive or not sys.stdin.isatty():
        raise ValueError(
            "Task type is required for non-interactive terminals. "
            "Pass --task-type or add 'task_type' to your metadata.json. "
            f"Available task types: {', '.join(task_names)}."
        )

    print_label_summary(train_labels)
    print("Action needed: Select the task type for this dataset.")
    print('Tip: Add "task_type" to your metadata.json to skip this prompt in the future.')

    while True:
        choice = input(f"Select task type ({'/'.join(task_names)}): ").strip().lower()
        if choice in task_names:
            return choice
        print(f"Please enter one of: {', '.join(task_names)}.")

def select_positive_class(unique_labels) -> str:
    label_options = [str(label) for label in unique_labels]
    print("Binary classification labels detected.")
    print(f"Available labels: {', '.join(label_options)}")
    print('Tip: Add "positive_class" and "negative_class" to your metadata.json to skip this prompt.')
    while True:
        positive_class = input("Enter the positive class label: ").strip()
        if positive_class in label_options:
            return positive_class
        print(f"Label '{positive_class}' not found. Please enter one of: {', '.join(label_options)}")

def select_csv_label_column(columns) -> str:
    column_options = [str(column) for column in columns]
    print("CSV dataset detected.")
    print(f"Available columns: {', '.join(column_options)}")
    print('Tip: Add "label_column" to metadata.json to skip this prompt next time.')
    while True:
        label_column = input("Enter the label column name: ").strip()
        if label_column in column_options:
            return label_column
        print(f"Column '{label_column}' not found. Please enter one of: {', '.join(column_options)}")


def print_label_summary(labels_df: pd.DataFrame) -> None:
    label_values = labels_df[LABEL_COLUMN_NAME]
    unique_values = label_values.unique()
    unique_preview = _format_unique_values_preview(unique_values)
    print(
        "\nLabel summary\n"
        f"- Column: {LABEL_COLUMN_NAME} ({label_values.dtype})\n"
        f"- Rows: {len(labels_df):,}\n"
        f"- Unique values: {len(unique_values):,}\n"
        f"- Unique labels: {unique_preview}"
    )

def _format_unique_values_preview(values, limit=20):
    preview = _format_preview_values(values[:limit])
    if len(values) > limit:
        return f"{preview}, ..."
    return preview

def _format_preview_values(values):
    formatted_values = []
    for value in values:
        if hasattr(value, "item"):
            value = value.item()
        formatted_values.append(repr(value))
    return ", ".join(formatted_values)
