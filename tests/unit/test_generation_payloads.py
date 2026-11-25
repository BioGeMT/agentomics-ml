import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from agentomics.datasets.generation_manifest import read_manifest
from agentomics.datasets.generation_payloads import validate_payloads
from agentomics.datasets.generation_split import read_generation_split, write_generation_split
from tests.unit.test_conditional_generation_task import write_manifest


class GenerationPayloadTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_inline_schema_and_image_contents_are_enforced(self):
        manifest = self.root / "predictions.jsonl"
        write_manifest(manifest, [{"id": "p", "request_id": "a", "value": [1]}])
        with self.assertRaisesRegex(ValueError, "violates output_schema"):
            validate_payloads(read_manifest(manifest).values(), self.root, {
                "output_schema": {"type": "array", "minItems": 2},
            })

        image = self.root / "sample.png"
        Image.new("RGB", (4, 3)).save(image, format="JPEG")
        write_manifest(manifest, [{"id": "p", "request_id": "a", "path": image.name}])
        samples = read_manifest(manifest).values()
        with self.assertRaisesRegex(ValueError, "expected PNG, found JPEG"):
            validate_payloads(samples, self.root, {"output_format": "png"})
        validate_payloads(samples, self.root, {"output_format": "jpeg", "output_width": 4})
        with self.assertRaisesRegex(ValueError, "dimensions 4x3"):
            validate_payloads(samples, self.root, {"output_format": "jpeg", "output_height": 2})

    def test_split_subsets_shared_reference_payload(self):
        source = self.root / "train"
        write_manifest(source / "input/requests.jsonl", [
            {"id": "a", "value": "a"}, {"id": "b", "value": "b"},
        ])
        (source / "answers.json").write_text('{"first": [1], "second": [2]}', encoding="utf-8")
        write_manifest(source / "references.jsonl", [
            {"id": "1", "request_id": "a", "path": "answers.json", "record_key": "first"},
            {"id": "2", "request_id": "b", "path": "answers.json", "record_key": "second"},
        ])
        destination = self.root / "validation"
        write_generation_split(read_generation_split(source), {"b"}, destination)
        subset = read_generation_split(destination)
        self.assertEqual(set(subset.requests), {"b"})
        self.assertEqual(set(subset.references), {"2"})
        self.assertEqual(json.loads((destination / "answers.json").read_text()), {"second": [2]})
        self.assertIn("first", (source / "answers.json").read_text())
        self.assertFalse((destination / "input/answers.json").exists())

    def test_unknown_key_is_rejected(self):
        (self.root / "answers.json").write_text('{"first": 1}', encoding="utf-8")
        manifest = self.root / "predictions.jsonl"
        write_manifest(manifest, [
            {"id": "p", "request_id": "a", "path": "answers.json", "record_key": "missing"},
        ])
        with self.assertRaisesRegex(ValueError, "missing record keys"):
            validate_payloads(read_manifest(manifest).values(), self.root)
