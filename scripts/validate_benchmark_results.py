"""Independently validate emitted benchmark result JSON reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from string import hexdigits
from typing import Any


def _finite_number(value: Any) -> float | None:
    """A JSON number, excluding booleans, that fits in a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _close(actual: float, reported: Any) -> bool:
    number = _finite_number(reported)
    return number is not None and math.isclose(actual, number, rel_tol=1e-10, abs_tol=1e-12)


def _summary_scalar(value: Any) -> Any:
    """Keep diagnostic summary fields scalar and serializable as strict JSON."""
    if isinstance(value, (dict, list)) or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def _unreadable_report(path: Path, error: str) -> dict[str, Any]:
    return {
        "report": str(path),
        "engine": None,
        "benchmark": None,
        "attempted": None,
        "successful": None,
        "failed": None,
        "fingerprint": None,
        "ok": False,
        "errors": [error],
    }


def _object(value: Any, field: str, errors: list[str]) -> dict[str, Any]:
    """Record invalid JSON object shapes before accessing their fields."""
    if not isinstance(value, dict):
        errors.append(f"{field} must be a JSON object")
        return {}
    return value


def validate_report(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        return _unreadable_report(path, f"Cannot read report: {exc.strerror or type(exc).__name__}")
    except UnicodeError:
        return _unreadable_report(path, "Report is not valid UTF-8")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return _unreadable_report(path, "Report is not readable JSON")
    errors: list[str] = []
    data = _object(data, "report", errors)
    samples = _object(data.get("samples", {}), "samples", errors)
    attempted = samples.get("attempted")
    successful = samples.get("successful")
    failed = samples.get("failed")
    if not all(type(value) is int for value in (attempted, successful, failed)):
        errors.append("samples.attempted/successful/failed must be integers")
    elif any(value < 0 for value in (attempted, successful, failed)):
        errors.append("samples.attempted/successful/failed must be non-negative")
    elif attempted != successful + failed:
        errors.append(
            f"sample accounting mismatch: attempted={attempted}, "
            f"successful={successful}, failed={failed}"
        )

    dataset = _object(data.get("dataset", {}), "dataset", errors)
    fingerprint = dataset.get("fingerprint")
    successful_digest = samples.get("successful_sha256")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 or any(c not in hexdigits for c in fingerprint):
        errors.append("dataset.fingerprint is not a SHA-256 hex digest")
    if (not isinstance(successful_digest, str) or len(successful_digest) != 64
            or any(c not in hexdigits for c in successful_digest)):
        errors.append("samples.successful_sha256 is not a SHA-256 hex digest")
    if failed == 0 and fingerprint != successful_digest:
        errors.append("dataset.fingerprint differs from samples.successful_sha256")

    quality = data.get("quality")
    binary = quality.get("binary") if isinstance(quality, dict) else None
    if not isinstance(binary, dict):
        errors.append("quality.binary is missing")
    else:
        try:
            counts = [binary[name] for name in ("tp", "tn", "fp", "fn")]
            if any(type(value) is not int or value < 0 for value in counts):
                raise ValueError("counts must be non-negative JSON integers")
            tp, tn, fp, fn = counts
            total = tp + tn + fp + fn
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            accuracy = (tp + tn) / total if total else 0.0
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"invalid quality.binary confusion matrix: {exc}")
        else:
            if successful != total:
                errors.append(
                    f"confusion matrix total {total} differs from successful count {successful}"
                )
            for name, actual in (
                ("accuracy", accuracy),
                ("precision", precision),
                ("recall", recall),
                ("f1", f1),
            ):
                if not _close(actual, binary.get(name)):
                    errors.append(f"quality.binary.{name} does not match TP/FP/TN/FN")

            for name in ("brier", "log_loss"):
                value = binary.get(name)
                number = _finite_number(value)
                if value is not None and (number is None or number < 0):
                    errors.append(f"quality.binary.{name} must be a finite non-negative number")
            ece = binary.get("expected_calibration_error")
            number = _finite_number(ece)
            if ece is not None and (number is None or not 0.0 <= number <= 1.0):
                errors.append("quality.binary.expected_calibration_error must be in [0, 1]")

    engine = data.get("engine")
    benchmark = dataset.get("benchmark")
    for field, value in (("engine", engine), ("dataset.benchmark", benchmark)):
        if value is not None and _summary_scalar(value) is None:
            errors.append(f"{field} must be a finite JSON scalar")

    if engine == "singguard-nsfa":
        manifest = data.get("head_manifest")
        if not isinstance(manifest, dict) or manifest.get("complete") is not True:
            errors.append("SingGuard head_manifest.complete is not true")
        if data.get("baseline_complete") is not True:
            errors.append("SingGuard baseline_complete is not true")
        model_revision = _object(data.get("model_revision", {}), "model_revision", errors)
        revision = model_revision.get("resolved")
        if not isinstance(revision, str) or not revision:
            errors.append("SingGuard model_revision.resolved is missing")

    return {
        "report": str(path),
        "engine": _summary_scalar(engine),
        "benchmark": _summary_scalar(benchmark),
        "attempted": _summary_scalar(attempted),
        "successful": _summary_scalar(successful),
        "failed": _summary_scalar(failed),
        "fingerprint": _summary_scalar(fingerprint),
        "ok": not errors,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", type=Path, required=True)
    args = parser.parse_args()
    reports = [validate_report(path) for path in args.report]
    result = {"ok": all(report["ok"] for report in reports), "reports": reports}
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
