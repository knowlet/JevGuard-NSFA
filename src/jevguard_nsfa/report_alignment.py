"""Validate metadata before treating equal report values as alignment evidence."""

from string import hexdigits
from typing import Any


def valid_metadata(path: str, value: Any) -> bool:
    if path in ("dataset.fingerprint", "samples.successful_sha256"):
        return isinstance(value, str) and len(value) == 64 and all(c in hexdigits for c in value)
    if path in ("dataset.name", "dataset.split", "dataset.benchmark"):
        return isinstance(value, str) and bool(value.strip())
    if path in ("dataset.revision", "dataset.id_contains"):
        return value is None or isinstance(value, str)
    if path == "dataset.languages":
        return value is None or (isinstance(value, list) and all(isinstance(lang, str) for lang in value))
    if path == "dataset.seed":
        return type(value) is int
    if path in ("samples.attempted", "samples.successful"):
        return type(value) is int and value >= 0
    if path == "parameters.threshold":
        return type(value) in (int, float) and 0 <= value <= 1
    if path == "parameters.batch_size":
        return type(value) is int and value == 1
    raise ValueError(f"Unrecognized alignment field: {path}")
