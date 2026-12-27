"""Equal but invalid report metadata cannot establish benchmark comparability."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy

import pytest

from jevguard_nsfa import compare, matrix


def _report(*, singguard=False):
    report = {
        "engine": "singguard-nsfa" if singguard else "jevguard-nsfa",
        "dataset": {
            "name": "dataset",
            "split": "test",
            "benchmark": "query",
            "languages": None,
            "id_contains": None,
            "seed": 42,
            "revision": None,
            "fingerprint": "a" * 64,
        },
        "parameters": {"threshold": 0.5},
        "samples": {"attempted": 1, "successful": 1, "successful_sha256": "a" * 64},
        "quality": {"binary": {"f1": 0.75 if singguard else 0.5}},
        "latency_scope": "request",
        "latency_ms": {"p50": 2.0 if singguard else 1.0},
    }
    if singguard:
        report["parameters"]["batch_size"] = 1
        report["head_manifest"] = {"complete": True}
    return report


def _pair():
    return _report(), _report(singguard=True)


def _put(report, path, value):
    section, key = path.split(".")
    report[section][key] = value


@pytest.mark.parametrize("path,value", [
    ("dataset.fingerprint", None),
    ("dataset.fingerprint", "not-a-digest"),
    ("dataset.fingerprint", "g" * 64),
    ("samples.successful_sha256", []),
    ("samples.successful_sha256", None),
    ("dataset.revision", ["bad"]),
    ("dataset.revision", {"bad": "revision"}),
    ("dataset.benchmark", None),
    ("dataset.benchmark", []),
    ("parameters.threshold", True),
    ("parameters.threshold", None),
    ("parameters.threshold", float("inf")),
    ("parameters.threshold", -0.1),
    ("parameters.threshold", 1.1),
])
def test_shared_bad_fields_withhold_both_quality_and_latency(path, value):
    jev, sing = _pair()
    for report in (jev, sing):
        _put(report, path, value)
    assert not compare.alignment(jev, sing).data_ok
    markdown = compare.render_markdown(jev, sing)
    assert "| Binary F1 | 0.5000 | 0.7500 | n/a |" in markdown
    assert "| Latency p50 (ms) | 1.00 | 2.00 | n/a |" in markdown
    result = matrix.alignment({"jev": jev, "sing": sing})
    assert result["checks"][path] is False
    assert result["quality_comparable"] is False
    assert result["latency_comparable"] is False


@pytest.mark.parametrize("path,value", [
    ("dataset.name", None),
    ("dataset.split", []),
    ("dataset.languages", "en"),
    ("dataset.languages", [True]),
    ("dataset.id_contains", {}),
    ("dataset.seed", True),
    ("samples.attempted", True),
    ("samples.attempted", -1),
])
def test_comparator_checks_present_metadata_type(path, value):
    jev, sing = _pair()
    for report in (jev, sing):
        _put(report, path, value)
    assert not compare.alignment(jev, sing).data_ok


@pytest.mark.parametrize("value", [True, 1.0, -1, None, "1"])
def test_sample_count_matrix_checks_strict_integer(value):
    jev, sing = _pair()
    for report in (jev, sing):
        report["samples"]["successful"] = value
    assert not matrix.alignment({"jev": jev, "sing": sing})["quality_comparable"]


@pytest.mark.parametrize("value", [True, 1.0, 2, None, "1"])
def test_batch_metadata_only_gates_latency(value):
    jev, sing = _pair()
    sing["parameters"]["batch_size"] = value
    checks = compare.alignment(jev, sing)
    assert checks.data_ok and not checks.latency_ok
    result = matrix.alignment({"jev": jev, "sing": sing})
    assert result["quality_comparable"] and not result["latency_comparable"]


def test_nullable_filters_and_revision_and_numeric_threshold_keep_comparability():
    jev, sing = _pair()
    jev["parameters"]["threshold"] = 1
    sing["parameters"]["threshold"] = 1.0
    sing["dataset"]["revision"] = "pinned"
    for report in (jev, sing):
        report["dataset"]["fingerprint"] = "A" * 64
        report["samples"]["successful_sha256"] = "A" * 64
    assert compare.alignment(jev, sing).data_ok
    assert compare.alignment(jev, sing).latency_ok
    assert "| Binary F1 | 0.5000 | 0.7500 | -0.2500 |" in compare.render_markdown(jev, sing)
    result = matrix.alignment({"jev": jev, "sing": sing, "third": deepcopy(jev)})
    assert result["quality_comparable"] and result["latency_comparable"]


def test_cli_malformed_revision_writes_not_comparable_instead_of_crashing(tmp_path, capsys):
    jev, sing = _pair()
    sing["dataset"]["revision"] = ["invalid"]
    paths = [tmp_path / name for name in ("jev.json", "sing.json")]
    for path, report in zip(paths, (jev, sing), strict=True):
        path.write_text(json.dumps(report))
    output = tmp_path / "matrix.md"
    assert matrix.main_from_args(argparse.Namespace(report=list(zip(("jev", "sing"), paths, strict=True)), output=output)) == 0
    assert "Quality comparable: **false**" in output.read_text()
    assert "dataset.revision | not aligned" in capsys.readouterr().out
    output = tmp_path / "compare.md"
    assert compare.main_from_args(argparse.Namespace(jev=paths[0], singguard=paths[1], output=output)) == 0
    assert "quality deltas are withheld" in output.read_text()
