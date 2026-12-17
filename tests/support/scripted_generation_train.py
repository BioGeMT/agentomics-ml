import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    args = parser.parse_args()

    with (args.train_data / "input/requests.jsonl").open(encoding="utf-8") as stream:
        tokens = {row["id"]: row["input"]["value"].split()[0] for row in map(json.loads, stream)}
    counts = defaultdict(Counter)
    totals = Counter()
    with (args.train_data / "references.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            counts[tokens[row["request_id"]]][row["value"]] += 1
            totals[row["value"]] += 1

    model = {
        "lookup": {token: count.most_common(1)[0][0] for token, count in counts.items()},
        "default": totals.most_common(1)[0][0],
    }
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    (args.artifacts_dir / "model.json").write_text(json.dumps(model), encoding="utf-8")
    print("Training completed")


if __name__ == "__main__":
    main()
