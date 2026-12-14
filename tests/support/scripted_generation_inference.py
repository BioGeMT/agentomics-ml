import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.input.parent == Path("/inference-input"):
        assert {child.name for child in args.input.parent.iterdir()} == {"input"}

    model = json.loads((args.artifacts_dir / "model.json").read_text(encoding="utf-8"))
    with (args.input / "requests.jsonl").open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as output:
        for row in map(json.loads, source):
            value = model["lookup"].get(row["input"]["value"].split()[0], model["default"])
            for index in range(row.get("output_count", 1)):
                output.write(json.dumps({"id": f"{row['id']}-{index}", "request_id": row["id"], "value": value}) + "\n")
    print("Predictions generated using trained artifacts")


if __name__ == "__main__":
    main()
