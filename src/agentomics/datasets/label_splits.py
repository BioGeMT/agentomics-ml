"""Check and prepare split folders that hold input/ and labels.csv."""

from pathlib import Path

from agentomics.datasets.data_contract import INPUT_DIR_NAME, TRAIN_SPLIT
from agentomics.runtime.filesystem import validate_symlinks_targets_in


def validate_generated_split(split_path: Path, dataset_dir: Path) -> None:
    """Check that a split the agent wrote links to the dataset files instead of copying them."""
    validate_symlinks_targets_in(split_path, dataset_dir)

    dataset_train_input = dataset_dir / TRAIN_SPLIT / INPUT_DIR_NAME
    split_input = split_path / INPUT_DIR_NAME
    copied_files = []
    for path in split_input.rglob("*"):
        if path.is_symlink() or path.is_dir():
            continue
        # Assumes split mirrors the original structure.
        # If the agent reorganized files, original.is_file() is False and we skip — no false positives but could have some false negatives.
        original = dataset_train_input / path.relative_to(split_input)
        if original.is_file() and path.stat().st_size == original.stat().st_size:
            copied_files.append(path)
    if copied_files:
        names = [str(c.relative_to(split_path)) for c in copied_files[:10]]
        raise ValueError(
            f"Files in {split_path.name}/input/ that exist unchanged in the source dataset "
            f"must be symbolic links, not copies. Up to first 10: {names}"
        )
