import pytest

from agentomics.utils.ml_tasks import get_task
from tests.helpers import write_split_folder


@pytest.mark.parametrize(
    ("predictions", "error"),
    [
        ("id,prediction\nrow-1,0\n", None),
        ("", "is not a valid CSV file"),
        ("id\nrow-1\n", "missing required columns"),
        ("id,prediction\n ,0\n", "empty id"),
        ("id,prediction\nrow-1,0\nrow-1,1\n", "duplicate ids"),
        ("id,prediction\nrow-2,0\n", "label ids missing from predictions"),
    ],
)
def test_tabular_predictions_are_checked_against_the_labeled_split(tmp_path, predictions, error):
    split = tmp_path / "split"
    write_split_folder(split)
    predictions_path = tmp_path / "predictions.csv"
    predictions_path.write_text(predictions, encoding="utf-8")

    if error is None:
        get_task("regression").validate_predictions(split, predictions_path, {})
    else:
        with pytest.raises(ValueError, match=error):
            get_task("regression").validate_predictions(split, predictions_path, {})


def test_tabular_predictions_for_an_unlabeled_split_skip_the_coverage_check(tmp_path):
    split = tmp_path / "split"
    write_split_folder(split)
    (split / "labels.csv").unlink()
    predictions_path = tmp_path / "predictions.csv"
    predictions_path.write_text("id,prediction\nrow-2,0\n", encoding="utf-8")

    get_task("regression").validate_predictions(split, predictions_path, {})
