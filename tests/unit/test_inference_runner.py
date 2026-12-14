from subprocess import CompletedProcess

import pytest

from agentomics.runtime import inference_runner
from agentomics.utils.ml_tasks import get_task
from tests.helpers import write_jsonl


@pytest.mark.parametrize("output_format", ["inline", "file"])
def test_internal_inference_validates_before_publishing_payloads(tmp_path, monkeypatch, output_format):
    task = get_task("conditional_generation")
    split = tmp_path / "split"
    write_jsonl(split / "input/requests.jsonl", [{"id": "q", "value": "input"}])
    output = tmp_path / task.prediction_filename

    def generate(*, output_path, **kwargs):
        (output_path.parent / "sample.bin").write_bytes(b"sample")
        write_jsonl(output_path, [{"id": "p", "request_id": "q", "path": "sample.bin"}])
        return CompletedProcess(["inference.py"], 0)

    monkeypatch.setattr(inference_runner, "run_inference_script", generate)

    def run():
        return inference_runner.run_inference_on_split(
            split_path=split,
            output_path=output,
            conda_env_path=tmp_path,
            inference_script_path=tmp_path / "inference.py",
            training_artifacts_dir=tmp_path,
            task=task,
            task_metadata={"output_count": 1, "output_format": output_format},
        )

    if output_format == "inline":
        with pytest.raises(ValueError, match="must have an inline value"):
            run()
        assert list(tmp_path.iterdir()) == [split]
    else:
        assert run().returncode == 0
        task.validate_predictions(split, output, {"output_count": 1, "output_format": "file"})
