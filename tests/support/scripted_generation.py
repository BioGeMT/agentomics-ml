from pathlib import Path
from shlex import quote

from tests.support.scripted_workflow import _previous_step_output, build_default_step_response


def build_generation_step_response(fields, messages, config):
    step = config.current_step_dir
    dataset = config.dataset_dir
    if "data_exploration_instructions" in fields:
        _, plan = build_default_step_response(fields, messages, config)
        return [], {key: "Use the JSON Lines request and reference manifests." for key in plan}
    if "data_description" in fields:
        return [], {
            "data_description": "Text requests and text targets stored as inline values.",
            "feature_analysis": "Use the first token to select candidate completions.",
            "domain_insights": "This experiment checks integration with exact-match scoring.",
            "id_to_sample_info": "Reference records link to request IDs through request_id.",
        }
    if "mini_train_path" in fields:
        train, validation, mini_train = dataset / "train", dataset / "validation", step / "mini_train"
        script = [
            "import json",
            "from pathlib import Path",
            f"ids = [json.loads(row)['id'] for row in Path({str(train / 'input/requests.jsonl')!r}).read_text().splitlines()]",
        ]
        selections = {mini_train: "ids[:2]"}
        if not validation.exists():
            train, validation = step / "train", step / "validation"
            selections.update({train: "ids[:-1]", validation: "ids[-1:]"})
        for path, selection in selections.items():
            script.extend([
                f"Path({str(path)!r}).mkdir()",
                f"Path({str(path / 'request_ids.json')!r}).write_text(json.dumps({selection}))",
            ])
        script.append("print('Request IDs selected')")
        command = "python -c " + quote("\n".join(script))
        return [("bash", {"command": command}, "Request IDs selected")], {
            "train_path": str(train), "val_path": str(validation), "mini_train_path": str(mini_train),
            "splitting_strategy": "Use a separate validation split and a two-request mini-train subset.",
        }
    if "representation" in fields:
        return [], {"representation": "First token of the input text."}
    if "architecture" in fields:
        return [], {
            "architecture_description": "Most frequent response per first token.",
            "hyperparameters": "None.",
            "architecture": "other",
        }
    if "training_summary" in fields:
        split = _previous_step_output(messages, "mini_train_path")
        script = step / "train.py"
        artifacts = step / "training_artifacts"
        arguments = (
            f"--train-data {quote(split['train_path'])} "
            f"--validation-data {quote(split['val_path'])} "
            f"--artifacts-dir {quote(str(artifacts))}"
        )
        return [
            _write_script(script, "scripted_generation_train.py"),
            ("run_python", {"python_file_path": str(script), "args": arguments}, "Training completed"),
        ], {
            "path_to_train_file": str(script), "path_to_model_file": str(artifacts / "model.json"),
            "path_to_artifacts_dir": str(artifacts), "training_summary": "Fit a first-token baseline.",
            "trained_architecture": "other",
            "unresolved_issues": None,
        }
    if "inference_summary" in fields:
        script = step / "inference.py"
        return [_write_script(script, "scripted_generation_inference.py")], {
            "path_to_inference_file": str(script),
            "inference_summary": "Generate the requested number of text samples using learned frequency tables.",
            "unresolved_issues": None,
        }
    if "statistics" in fields:
        return [], {"statistics": "All requests received predictions.", "insights": "Exact match is measured separately."}
    return build_default_step_response(fields, messages, config)


def _write_script(path, filename):
    code = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    return "write_python", {"file_path": str(path), "code": code}, f"Code syntax OK, written to {path}"
