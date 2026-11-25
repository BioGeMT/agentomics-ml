import json
import tempfile
import unittest
from pathlib import Path

from agentomics.datasets.generation_manifest import read_manifest, validate_output_counts


class GenerationManifestTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def read(self, name, records, *, requests=False):
        path = self.root / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return read_manifest(path, requests=requests)

    def test_output_counts_and_request_links(self):
        requests = self.read("requests.jsonl", [
            {"id": "a", "value": None, "output_count": 2},
            {"id": "b", "value": None},
        ], requests=True)
        rows = [
            {"id": "a1", "request_id": "a", "value": {"x": 1}},
            {"id": "a2", "request_id": "a", "value": False},
            {"id": "b1", "request_id": "b", "value": "text"},
        ]
        predictions = self.read("predictions.jsonl", rows)
        validate_output_counts(requests, predictions, 1)
        predictions.pop("a2")
        with self.assertRaisesRegex(ValueError, "requires 2 outputs, found 1"):
            validate_output_counts(requests, predictions, 1)
        rows[1]["request_id"] = "missing"
        with self.assertRaisesRegex(ValueError, "unknown request 'missing'"):
            validate_output_counts(requests, self.read("predictions.jsonl", rows), 1)

    def test_duplicate_ids_and_escaping_payload_are_rejected(self):
        row = {"id": "a", "value": "hello"}
        with self.assertRaisesRegex(ValueError, r"requests\.jsonl:2: duplicate id"):
            self.read("requests.jsonl", [row, row], requests=True)
        with self.assertRaisesRegex(ValueError, "path must stay within"):
            self.read("requests.jsonl", [{"id": "a", "path": "../private"}], requests=True)

    def test_file_backed_records_keep_relative_paths_and_keys(self):
        (self.root / "samples.json").write_text('{"one": [1]}', encoding="utf-8")
        predictions = self.read("predictions.jsonl", [
            {"id": "p", "request_id": "a", "path": "samples.json", "record_key": "one"},
        ])
        self.assertEqual(predictions["p"].path, Path("samples.json"))
        self.assertEqual(predictions["p"].record_key, "one")
