import tempfile
import unittest
from pathlib import Path

from agentomics.datasets.generation_manifest import read_manifest
from agentomics.datasets.generation_output_schema import validate_output_values
from agentomics.datasets.generation_split import read_generation_split, read_request_selection, write_generation_split
from tests.unit.test_conditional_generation_task import write_manifest


class GenerationPayloadTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_request_selection_requires_unique_ids_and_a_local_file(self):
        split = self.root / "validation"
        split.mkdir()
        selection = split / "request_ids.json"
        selection.write_text('["a", "b"]', encoding="utf-8")
        self.assertEqual(read_request_selection(split, self.root), {"a", "b"})

        selection.write_text('["a", "a"]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "request IDs must be unique"):
            read_request_selection(split, self.root)

        selection.unlink()
        outside_split = self.root / "external.json"
        outside_split.write_text('["a"]', encoding="utf-8")
        selection.symlink_to(outside_split)
        with self.assertRaisesRegex(ValueError, "Write request_ids.json directly"):
            read_request_selection(split, self.root)

    def test_inline_schema_is_enforced(self):
        manifest = self.root / "predictions.jsonl"
        write_manifest(manifest, [{"id": "p", "request_id": "a", "value": [1]}])
        with self.assertRaisesRegex(ValueError, "violates output_schema"):
            validate_output_values(read_manifest(manifest).values(), {
                "output_schema": {"type": "array", "minItems": 2},
            })

    def test_split_keeps_only_the_selected_requests_and_their_references(self):
        source = self.root / "train"
        write_manifest(source / "input/requests.jsonl", [
            {"id": "a", "value": "a"}, {"id": "b", "value": "b"},
        ])
        write_manifest(source / "references.jsonl", [
            {"id": "1", "request_id": "a", "value": [1]},
            {"id": "2", "request_id": "b", "value": [2]},
        ])
        destination = self.root / "validation"
        write_generation_split(read_generation_split(source), {"b"}, destination)
        subset = read_generation_split(destination)
        self.assertEqual(set(subset.requests), {"b"})
        self.assertEqual(set(subset.references), {"2"})
