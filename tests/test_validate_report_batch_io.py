"""Malformed individual reports cannot erase independent results in a CLI batch."""
import json
import subprocess
import sys

import pytest
from test_validate_report_shapes import SCRIPT, valid_report, write_report


def check_batch(tmp_path, invalid, required_error):
    valid = write_report(tmp_path, valid_report(), "valid.json")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--report", str(valid), "--report", str(invalid),
         "--report", str(valid)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert result.stderr == ""
    summary = json.loads(result.stdout, parse_constant=lambda value: pytest.fail(value))
    assert summary["ok"] is False
    assert [item["ok"] for item in summary["reports"]] == [True, False, True]
    assert [item["report"] for item in summary["reports"]] == [
        str(valid), str(invalid), str(valid),
    ]
    assert any(required_error in error for error in summary["reports"][1]["errors"])
    return summary["reports"][1]


@pytest.mark.parametrize("kind", ["missing", "directory", "invalid-utf8", "truncated-json"])
def test_unreadable_or_unparseable_report_keeps_batch(tmp_path, kind):
    invalid = tmp_path / "invalid.json"
    if kind == "directory":
        invalid.mkdir()
    elif kind == "invalid-utf8":
        invalid.write_bytes(b"\xff")
    elif kind == "truncated-json":
        invalid.write_text('{"samples":', encoding="utf-8")
    expected = {
        "missing": "read report",
        "directory": "read report",
        "invalid-utf8": "UTF-8",
        "truncated-json": "JSON",
    }[kind]
    rejected = check_batch(tmp_path, invalid, expected)
    assert all(rejected[field] is None for field in (
        "engine", "benchmark", "attempted", "successful", "failed", "fingerprint",
    ))


@pytest.mark.parametrize("section,field,error", [
    ("samples", "attempted", "must be integers"),
    ("samples", "successful", "must be integers"),
    ("samples", "failed", "must be integers"),
    ("dataset", "fingerprint", "not a SHA-256 hex digest"),
    (None, "engine", "engine"),
    ("dataset", "benchmark", "dataset.benchmark"),
])
def test_nonfinite_nested_invalid_summary_field_keeps_batch(tmp_path, section, field, error):
    data = valid_report()
    target = data if section is None else data[section]
    target[field] = {"nested": [float("inf")]}
    invalid = write_report(tmp_path, data, "invalid.json")
    rejected = check_batch(tmp_path, invalid, error)
    assert rejected[field] is None
