import asyncio
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from agentomics.agents.steps.data_split import DataSplitOutput, DataSplitStep
from agentomics.datasets.dataset_preparation import prepare_dataset
from agentomics.datasets.generation_manifest import GenerationRequest, ManifestRecord, Payload, write_manifest
from agentomics.datasets.generation_split import read_generation_split
from agentomics.run_agent import initialize_run
from agentomics.runtime.read_write_utils import (
    archive_current_iteration,
    load_iteration_state,
    update_current_iteration_state,
)
from agentomics.runtime.run_lifecycle import prepare_iteration_workspace
from agentomics.runtime.step_outputs import load_step_output, save_step_output
from agentomics.utils.config import Config
from tests.helpers import create_model_calling_output_tool, create_runtime_step, write_split_folder


def _create_versioned_split(config: Config, version: int) -> Path:
    split_dir = config.splits_dir / f"split_{version}"
    write_split_folder(split_dir / "train", row_id="train-row")
    write_split_folder(split_dir / "validation", row_id="validation-row")
    write_split_folder(split_dir / "mini_train", row_id="train-row")
    return split_dir


def create_archived_iteration_with_split_output(
    step: DataSplitStep,
    *,
    iteration: int,
    split_version: int,
    status: str,
    strategy: str | None = None,
) -> None:
    config = step.config
    prepare_iteration_workspace(config, iteration=iteration)
    update_current_iteration_state(config, status=status, ended_at=time.time())
    split_dir = config.splits_dir / f"split_{split_version}"
    save_step_output(
        config.current_step_dir,
        step.step_id,
        DataSplitOutput(
            train_path=str(split_dir / "train"),
            val_path=str(split_dir / "validation"),
            mini_train_path=str(split_dir / "mini_train"),
            splitting_strategy=(
                strategy or f"strategy for split {split_version}"
            ),
            split_changed=False,
            split_version=split_version,
        ),
    )
    step.archive_step_folder()
    archive_current_iteration(config, iteration)


@pytest.fixture
def prepared_dataset_run_config(
    config_factory: Callable[..., Config],
    default_dataset_dir: Path,
    tmp_path: Path,
) -> Config:
    """Initialize a run on a prepared dataset that has no validation split."""
    prepared_dir = tmp_path / "prepared" / default_dataset_dir.name
    metadata = prepare_dataset(source_dir=default_dataset_dir, destination_dir=prepared_dir)
    config = config_factory(dataset=prepared_dir.name, datasets_dir=str(prepared_dir.parent))
    initialize_run(config, metadata)
    return config


@pytest.fixture
def prepared_dataset_with_validation_run_config(
    config_factory: Callable[..., Config],
    default_prepared_dataset_dir: Path,
) -> Config:
    """Initialize a run on a prepared dataset that has a validation split."""
    config = config_factory(
        dataset=default_prepared_dataset_dir.name,
        datasets_dir=str(default_prepared_dataset_dir.parent),
    )
    metadata = json.loads((default_prepared_dataset_dir / "metadata.json").read_text(encoding="utf-8"))
    initialize_run(config, metadata)
    return config


@pytest.fixture
def prepared_generation_dataset_run_config(
    config_factory: Callable[..., Config],
    tmp_path: Path,
) -> Config:
    """Initialize a run on a prepared generation dataset that has no validation split."""
    source_dir = tmp_path / "datasets" / "commands"
    input_dir = source_dir / "train" / "input"
    input_dir.mkdir(parents=True)
    write_manifest(
        input_dir / "requests.jsonl",
        [GenerationRequest(id=f"train-{index}", input=Payload(value=f"request {index}")) for index in range(2)],
    )
    write_manifest(
        source_dir / "train" / "references.jsonl",
        [
            ManifestRecord(id=f"reference-{index}", request_id=f"train-{index}", value=f"answer {index}")
            for index in range(2)
        ],
    )
    (source_dir / "metadata.json").write_text(
        json.dumps({"task_type": "generation", "task_metadata": {"scorer": "exact_match"}}),
        encoding="utf-8",
    )
    prepared_dir = tmp_path / "prepared" / source_dir.name
    metadata = prepare_dataset(source_dir=source_dir, destination_dir=prepared_dir)
    config = config_factory(
        dataset=prepared_dir.name,
        datasets_dir=str(prepared_dir.parent),
        task_type=metadata["task_type"],
        task_metadata=metadata["task_metadata"],
        input_structure=metadata["input_structure"],
        val_metric="EXACT_MATCH",
    )
    initialize_run(config, metadata)
    return config


def _create_symlink_now(link: Path, target: Path) -> None:
    """Create a symlink whose mtime is the precise current time.

    The kernel stamps new files with a coarse clock that can lag datetime.now() by milliseconds,
    so a symlink created right after the step starts could otherwise look older than the step.
    """
    link.symlink_to(target)
    now = time.time()
    os.utime(link, (now, now), follow_symlinks=False)


def _write_generated_split(split_path: Path, dataset_dir: Path, labels_csv: str) -> None:
    """Write a split folder as the split prompt asks: input/ symlinks to dataset files and a new labels.csv."""
    (split_path / "input").mkdir(parents=True)
    _create_symlink_now(split_path / "input" / "data.csv", dataset_dir / "train" / "input" / "data.csv")
    (split_path / "labels.csv").write_text(labels_csv, encoding="utf-8")


def _write_generated_full_split(parent_dir: Path, dataset_dir: Path) -> None:
    _write_generated_split(parent_dir / "train", dataset_dir, "id,numeric_label\ntrain-0,1\n")
    _write_generated_split(parent_dir / "validation", dataset_dir, "id,numeric_label\ntrain-1,0\n")
    _write_generated_split(parent_dir / "mini_train", dataset_dir, "id,numeric_label\ntrain-0,1\n")


def _split_output(train_and_validation_dir: Path, mini_train_dir: Path) -> DataSplitOutput:
    return DataSplitOutput(
        train_path=str(train_and_validation_dir / "train"),
        val_path=str(train_and_validation_dir / "validation"),
        mini_train_path=str(mini_train_dir / "mini_train"),
        splitting_strategy="random split",
    )


def _create_model_writing_files_then_calling_output_tool(
    file_writes_per_attempt: list[Callable[[], None]],
    output: DataSplitOutput,
) -> FunctionModel:
    """Create a local model that, on each attempt, does that attempt's file writes and then returns output.

    The writes happen inside the model call because only files written after the step starts count as new.
    """
    remaining_file_writes = iter(file_writes_per_attempt)

    def respond(_messages, agent_info):
        next(remaining_file_writes)()
        return ModelResponse(
            parts=[ToolCallPart(tool_name=agent_info.output_tools[0].name, args=output.model_dump())]
        )

    return FunctionModel(respond)


def _run_split_step(config: Config, model: FunctionModel, iteration: int = 0) -> DataSplitOutput:
    split_step = create_runtime_step(DataSplitStep, config, model=model)
    split_step.on_iteration_start(iteration)
    asyncio.run(split_step.run())
    return load_step_output(config, DataSplitStep.step_id, config.current_iteration_dir)


@pytest.mark.parametrize(
    (
        "has_reusable_split",
        "has_provided_validation",
        "iteration",
        "split_budget",
        "expected_full_split",
        "expected_only_mini_split",
        "expected_simulated",
    ),
    [
        pytest.param(False, False, 3, 0, True, False, False, id="initial-split"),
        pytest.param(True, False, 0, 1, True, False, False, id="budget-remains"),
        pytest.param(True, False, 1, 1, False, False, True, id="budget-exhausted"),
        pytest.param(False, True, 0, 1, False, True, False, id="mini-train-only"),
        pytest.param(True, True, 0, 1, False, False, True, id="provided-reusable"),
    ],
)
def test_iteration_start_selects_available_split_mode(
    initialized_run_config: Config,
    prepared_iteration,
    has_reusable_split: bool,
    has_provided_validation: bool,
    iteration: int,
    split_budget: int,
    expected_full_split: bool,
    expected_only_mini_split: bool,
    expected_simulated: bool,
):
    split_step = create_runtime_step(
        DataSplitStep,
        initialized_run_config,
        model=Mock(),
    )
    config = split_step.config
    config.split_allowed_iterations = split_budget
    if has_reusable_split:
        _create_versioned_split(config, version=0)
    if has_provided_validation:
        write_split_folder(
            config.dataset_dir / "validation",
            row_id="validation-row",
        )

    split_step.on_iteration_start(iteration)

    state = load_iteration_state(config.current_iteration_dir)
    assert state["full_split_allowed_at_start"] is expected_full_split
    assert state["only_mini_split_allowed_at_start"] is expected_only_mini_split
    assert split_step.should_be_simulated() is expected_simulated


@pytest.mark.parametrize(
    ("deadline_offset", "iteration", "split_budget", "expected_full_split"),
    [
        pytest.param(3600, 5, 0, True, id="future-deadline"),
        pytest.param(-3600, 0, 10, False, id="past-deadline"),
    ],
)
def test_split_deadline_overrides_iteration_budget(
    initialized_run_config: Config,
    prepared_iteration,
    deadline_offset: int,
    iteration: int,
    split_budget: int,
    expected_full_split: bool,
):
    split_step = create_runtime_step(
        DataSplitStep,
        initialized_run_config,
        model=Mock(),
    )
    config = split_step.config
    _create_versioned_split(config, version=0)
    config.split_allowed_iterations = split_budget
    config.split_time_deadline = int(time.time()) + deadline_offset

    split_step.on_iteration_start(iteration)

    state = load_iteration_state(config.current_iteration_dir)
    assert state["full_split_allowed_at_start"] is expected_full_split
    assert split_step.should_be_simulated() is not expected_full_split


def test_simulated_output_reuses_latest_split_and_its_strategy(
    initialized_run_config: Config,
):
    split_step = create_runtime_step(
        DataSplitStep,
        initialized_run_config,
        model=Mock(),
    )
    config = split_step.config
    _create_versioned_split(config, version=0)
    latest_split_dir = _create_versioned_split(config, version=1)
    create_archived_iteration_with_split_output(
        split_step,
        iteration=0,
        split_version=0,
        status="success",
    )
    create_archived_iteration_with_split_output(
        split_step,
        iteration=1,
        split_version=1,
        status="success",
    )
    create_archived_iteration_with_split_output(
        split_step,
        iteration=2,
        split_version=0,
        status="failed",
        strategy="failed iteration strategy",
    )

    output = split_step.build_simulated_output()

    assert Path(output.train_path) == latest_split_dir / "train"
    assert Path(output.val_path) == latest_split_dir / "validation"
    assert Path(output.mini_train_path) == latest_split_dir / "mini_train"
    assert output.splitting_strategy == "strategy for split 1"
    assert output.split_version == 1
    assert not output.split_changed


def test_simulated_output_creates_symlinks_to_provided_dataset_splits(
    initialized_run_config: Config,
):
    split_step = create_runtime_step(
        DataSplitStep,
        initialized_run_config,
        model=Mock(),
    )
    config = split_step.config
    write_split_folder(
        config.dataset_dir / "validation",
        row_id="validation-row",
    )
    write_split_folder(config.dataset_dir / "mini_train", row_id="train-row")

    output = split_step.build_simulated_output()

    split_paths = {
        "train": Path(output.train_path),
        "validation": Path(output.val_path),
        "mini_train": Path(output.mini_train_path),
    }
    for split_name, split_path in split_paths.items():
        assert split_path.is_symlink()
        assert split_path.resolve() == (config.dataset_dir / split_name).resolve()
    assert output.split_version == 0
    assert not output.split_changed
    assert output.splitting_strategy == ""


@pytest.mark.parametrize("missing_split", ["validation", "mini_train"])
def test_simulated_output_requires_complete_provided_dataset_splits(
    initialized_run_config: Config,
    missing_split: str,
):
    split_step = create_runtime_step(
        DataSplitStep,
        initialized_run_config,
        model=Mock(),
    )
    provided_split = "mini_train" if missing_split == "validation" else "validation"
    write_split_folder(split_step.config.dataset_dir / provided_split)

    with pytest.raises(AssertionError, match="ensure split folders are available"):
        split_step.build_simulated_output()


def test_generated_split_with_input_symlinks_moves_to_versioned_split_dir(
    prepared_dataset_run_config: Config,
):
    config = prepared_dataset_run_config
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [lambda: _write_generated_full_split(step_dir, config.dataset_dir)],
            _split_output(train_and_validation_dir=step_dir, mini_train_dir=step_dir),
        ),
    )

    split_dir = config.splits_dir / "split_0"
    assert output.train_path == str(split_dir / "train")
    assert output.val_path == str(split_dir / "validation")
    assert output.mini_train_path == str(split_dir / "mini_train")
    assert output.split_version == 0
    assert output.split_changed
    for split_name in ["train", "validation", "mini_train"]:
        data_link = split_dir / split_name / "input" / "data.csv"
        assert data_link.is_symlink()
        assert data_link.readlink().is_absolute()


def test_generated_split_returned_with_unnormalised_paths_is_accepted(
    prepared_dataset_run_config: Config,
):
    config = prepared_dataset_run_config
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir
    unnormalised_step_dir = step_dir / ".." / step_dir.name

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [lambda: _write_generated_full_split(step_dir, config.dataset_dir)],
            _split_output(train_and_validation_dir=unnormalised_step_dir, mini_train_dir=unnormalised_step_dir),
        ),
    )

    assert output.train_path == str(config.splits_dir / "split_0" / "train")


def test_split_rejected_for_symlink_outside_split_folders_moves_to_versioned_split_dir_once_after_retry(
    prepared_dataset_run_config: Config,
):
    config = prepared_dataset_run_config
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir
    stray_link = step_dir / "stray_link.csv"

    def first_attempt() -> None:
        _write_generated_full_split(step_dir, config.dataset_dir)
        _create_symlink_now(stray_link, config.dataset_dir / "train" / "input" / "data.csv")

    def second_attempt() -> None:
        stray_link.unlink()

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [first_attempt, second_attempt],
            _split_output(train_and_validation_dir=step_dir, mini_train_dir=step_dir),
        ),
    )

    assert [path.name for path in config.splits_dir.iterdir()] == ["split_0"]
    assert output.train_path == str(config.splits_dir / "split_0" / "train")


def test_generation_split_rejected_for_symlink_outside_split_folders_is_written_after_retry(
    prepared_generation_dataset_run_config: Config,
):
    config = prepared_generation_dataset_run_config
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir
    stray_link = step_dir / "stray_link.jsonl"

    def first_attempt() -> None:
        selections = {"train": ["train-0"], "validation": ["train-1"], "mini_train": ["train-0"]}
        for split_name, request_ids in selections.items():
            (step_dir / split_name).mkdir()
            (step_dir / split_name / "request_ids.json").write_text(json.dumps(request_ids), encoding="utf-8")
        _create_symlink_now(stray_link, config.dataset_dir / "train" / "input" / "requests.jsonl")

    def second_attempt() -> None:
        stray_link.unlink()

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [first_attempt, second_attempt],
            _split_output(train_and_validation_dir=step_dir, mini_train_dir=step_dir),
        ),
    )

    split_dir = config.splits_dir / "split_0"
    assert output.val_path == str(split_dir / "validation")
    validation_split = read_generation_split(split_dir / "validation")
    assert set(validation_split.requests) == {"train-1"}
    assert set(validation_split.references) == {"reference-1"}


def test_mini_train_only_split_is_reused_after_first_iteration_fails(
    prepared_dataset_with_validation_run_config: Config,
):
    config = prepared_dataset_with_validation_run_config
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir

    def write_mini_train() -> None:
        _write_generated_split(
            step_dir / "mini_train", config.dataset_dir, "id,numeric_label\ntrain-0,1\ntrain-1,0\n"
        )

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [write_mini_train],
            _split_output(train_and_validation_dir=config.dataset_dir, mini_train_dir=step_dir),
        ),
    )

    split_dir = config.splits_dir / "split_0"
    assert output.mini_train_path == str(split_dir / "mini_train")
    assert (split_dir / "mini_train" / "labels.csv").is_file()
    for split_name, output_path in [("train", output.train_path), ("validation", output.val_path)]:
        assert output_path == str(split_dir / split_name)
        assert Path(output_path).is_symlink()
        assert Path(output_path).resolve() == (config.dataset_dir / split_name).resolve()
    assert not output.split_changed

    split_step = create_runtime_step(DataSplitStep, config, model=Mock())
    split_step.on_iteration_fail(0)
    update_current_iteration_state(config, status="failed", ended_at=time.time())
    archive_current_iteration(config, iteration=0)
    prepare_iteration_workspace(config, iteration=1)
    reused_output = _run_split_step(config, model=Mock(), iteration=1)

    assert reused_output.model_dump(exclude={"files_created"}) == output.model_dump(exclude={"files_created"})
    assert (split_dir / "mini_train" / "labels.csv").is_file()


def test_reused_split_keeps_version_and_latest_successful_strategy(
    prepared_dataset_run_config: Config,
):
    config = prepared_dataset_run_config
    config.split_allowed_iterations = 2
    existing_split_dir = config.splits_dir / "split_0"
    _write_generated_full_split(existing_split_dir, config.dataset_dir)
    create_archived_iteration_with_split_output(
        create_runtime_step(DataSplitStep, config, model=Mock()),
        iteration=0,
        split_version=0,
        status="success",
        strategy="existing strategy",
    )
    prepare_iteration_workspace(config, iteration=1)

    output = _run_split_step(
        config,
        model=create_model_calling_output_tool(
            _split_output(train_and_validation_dir=existing_split_dir, mini_train_dir=existing_split_dir)
        ),
        iteration=1,
    )

    assert output.train_path == str(existing_split_dir / "train")
    assert output.split_version == 0
    assert output.splitting_strategy == "existing strategy"
    assert not output.split_changed
    assert [path.name for path in config.splits_dir.iterdir()] == ["split_0"]
    assert "split_changed" not in DataSplitOutput.model_json_schema()["properties"]


def test_by_sample_generation_split_rejects_underpopulated_mini_train_and_materializes_after_retry(
    config_factory: Callable[..., Config],
    tmp_path: Path,
):
    source_dir = tmp_path / "datasets" / "unconditional_vectors"
    input_dir = source_dir / "train" / "input"
    input_dir.mkdir(parents=True)
    write_manifest(input_dir / "requests.jsonl", [GenerationRequest(id="u", output_count=2)])
    write_manifest(
        source_dir / "train" / "references.jsonl",
        [ManifestRecord(id=f"s{i}", request_id="u", value=[float(i), float(i) * 0.5]) for i in range(6)],
    )
    (source_dir / "metadata.json").write_text(
        json.dumps({
            "task_type": "generation",
            "task_metadata": {
                "scorer": "distribution",
                "split_mode": "by_sample",
                "output_count": 2,
                "distribution_scale": 1.0,
            },
        }),
        encoding="utf-8",
    )
    prepared_dir = tmp_path / "prepared" / source_dir.name
    metadata = prepare_dataset(source_dir=source_dir, destination_dir=prepared_dir)
    config = config_factory(
        dataset=prepared_dir.name,
        datasets_dir=str(prepared_dir.parent),
        task_type=metadata["task_type"],
        task_metadata=metadata["task_metadata"],
        input_structure=metadata["input_structure"],
        val_metric="MMD",
    )
    initialize_run(config, metadata)
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir

    def write_selections(selections: dict[str, list[str]]) -> None:
        for split_name, sample_ids in selections.items():
            (step_dir / split_name).mkdir(exist_ok=True)
            (step_dir / split_name / "sample_ids.json").write_text(json.dumps(sample_ids), encoding="utf-8")

    # First attempt puts only 1 reference in mini_train (invalid for distribution scorer -> ModelRetry).
    def first_attempt() -> None:
        write_selections({"train": ["s0", "s1", "s2", "s3"], "validation": ["s4", "s5"], "mini_train": ["s0"]})

    def second_attempt() -> None:
        write_selections({"train": ["s0", "s1", "s2", "s3"], "validation": ["s4", "s5"], "mini_train": ["s0", "s1"]})

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [first_attempt, second_attempt],
            _split_output(train_and_validation_dir=step_dir, mini_train_dir=step_dir),
        ),
    )

    split_dir = config.splits_dir / "split_0"
    assert output.split_changed
    train_split = read_generation_split(split_dir / "train")
    val_split = read_generation_split(split_dir / "validation")
    mini_split = read_generation_split(split_dir / "mini_train")
    assert set(train_split.requests) == {"u"}
    assert set(val_split.requests) == {"u"}
    assert set(train_split.references) == {"s0", "s1", "s2", "s3"}
    assert set(val_split.references) == {"s4", "s5"}
    assert set(mini_split.references) == {"s0", "s1"}


def test_omitted_split_mode_rejects_mixed_selection_files_then_materializes_and_reuses_sample_split(
    config_factory: Callable[..., Config],
    tmp_path: Path,
):
    source_dir = tmp_path / "datasets" / "unconditional_auto_mode"
    input_dir = source_dir / "train" / "input"
    input_dir.mkdir(parents=True)
    write_manifest(input_dir / "requests.jsonl", [GenerationRequest(id="u", output_count=2)])
    write_manifest(
        source_dir / "train" / "references.jsonl",
        [ManifestRecord(id=f"s{i}", request_id="u", value=[float(i), float(i) * 0.5]) for i in range(6)],
    )
    (source_dir / "metadata.json").write_text(
        json.dumps({
            "task_type": "generation",
            "task_metadata": {
                "scorer": "distribution",
                "output_count": 2,
                "distribution_scale": 1.0,
            },
        }),
        encoding="utf-8",
    )
    prepared_dir = tmp_path / "prepared" / source_dir.name
    metadata = prepare_dataset(source_dir=source_dir, destination_dir=prepared_dir)
    assert "split_mode" not in metadata["task_metadata"]
    config = config_factory(
        dataset=prepared_dir.name,
        datasets_dir=str(prepared_dir.parent),
        task_type=metadata["task_type"],
        task_metadata=metadata["task_metadata"],
        input_structure=metadata["input_structure"],
        val_metric="MMD",
        split_allowed_iterations=2,
    )
    initialize_run(config, metadata)
    prepare_iteration_workspace(config, iteration=0)
    step_dir = config.current_step_dir

    # First attempt mixes request_ids.json and sample_ids.json across split folders -> ModelRetry.
    def first_attempt() -> None:
        for split_name in ("train", "validation", "mini_train"):
            (step_dir / split_name).mkdir(exist_ok=True)
        (step_dir / "train" / "request_ids.json").write_text(json.dumps(["u"]), encoding="utf-8")
        (step_dir / "validation" / "sample_ids.json").write_text(json.dumps(["s4", "s5"]), encoding="utf-8")
        (step_dir / "mini_train" / "sample_ids.json").write_text(json.dumps(["s0", "s1"]), encoding="utf-8")

    # Second attempt removes the stray request_ids.json and uses sample_ids.json everywhere.
    def second_attempt() -> None:
        (step_dir / "train" / "request_ids.json").unlink()
        (step_dir / "train" / "sample_ids.json").write_text(json.dumps(["s0", "s1", "s2", "s3"]), encoding="utf-8")

    output = _run_split_step(
        config,
        model=_create_model_writing_files_then_calling_output_tool(
            [first_attempt, second_attempt],
            _split_output(train_and_validation_dir=step_dir, mini_train_dir=step_dir),
        ),
    )

    split_dir = config.splits_dir / "split_0"
    assert output.split_changed
    assert set(read_generation_split(split_dir / "train").references) == {"s0", "s1", "s2", "s3"}
    assert set(read_generation_split(split_dir / "validation").references) == {"s4", "s5"}
    assert set(read_generation_split(split_dir / "mini_train").references) == {"s0", "s1"}

    # Reusing the materialized by_sample split in iteration 1 must validate cleanly with split_mode omitted.
    update_current_iteration_state(config, status="success", ended_at=time.time())
    archive_current_iteration(config, iteration=0)
    prepare_iteration_workspace(config, iteration=1)
    reused_output = _run_split_step(
        config,
        model=create_model_calling_output_tool(
            _split_output(train_and_validation_dir=split_dir, mini_train_dir=split_dir)
        ),
        iteration=1,
    )
    assert not reused_output.split_changed
    assert reused_output.split_version == 0
    assert reused_output.train_path == str(split_dir / "train")
