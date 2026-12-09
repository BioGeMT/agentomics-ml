"""Validate generated values against the output schema in the task metadata."""

from collections.abc import Iterable

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from agentomics.datasets.generation_manifest import ManifestRecord


def _validate_schema_references(resource: Resource, resolver) -> None:
    # Each subschema resolves its references against its own $id, as a validator does.
    resolver = resolver.in_subresource(resource)
    if isinstance(resource.contents, dict):
        for keyword in ("$ref", "$dynamicRef"):
            if keyword in resource.contents:
                reference = resource.contents[keyword]
                try:
                    resolver.lookup(reference)
                except Unresolvable as error:
                    raise ValueError(f"output_schema reference {reference!r} does not resolve within the schema") from error
    for subresource in resource.subresources():
        _validate_schema_references(subresource, resolver)


def validate_output_requirements(metadata: dict) -> None:
    if "output_schema" in metadata:
        schema = metadata["output_schema"]
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"invalid output_schema: {error.message}") from error
        resource = DRAFT202012.create_resource(schema)
        _validate_schema_references(resource, Registry().resolver_with_root(resource))


def validate_output_values(records: Iterable[ManifestRecord], metadata: dict) -> None:
    schema = metadata.get("output_schema")
    if schema is None:
        return
    # Resolve local schema references without retrieving external schemas.
    validator = Draft202012Validator(schema, registry=Registry())
    for record in records:
        if record.path is not None:
            raise ValueError(f"sample {record.id!r} must have an inline value to satisfy output_schema")
        try:
            validator.validate(record.value)
        except ValidationError as error:
            raise ValueError(f"sample {record.id!r} violates output_schema: {error.message}") from error
