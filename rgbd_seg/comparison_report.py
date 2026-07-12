from __future__ import annotations

from typing import Any, Mapping


COMPARISON_REPORT_SCHEMA_VERSION = 1
VALID_RESULT_STATUSES = {"pass", "fail", "blocked", "inconclusive"}
VALID_RUNTIME_STATUSES = {"measured", "unavailable", "blocked", "missing"}


class ComparisonReportValidationError(ValueError):
    """Raised when a comparison report does not satisfy schema constraints."""


REQUIRED_REPORT_FIELDS = {
    "schema_version",
    "target",
    "source",
    "comparison",
}

REQUIRED_SYSTEM_FIELDS = {
    "system",
    "result_status",
    "configuration",
    "dataset_manifest_hash",
    "git_sha",
    "device",
    "runtime",
    "raw_mdice",
    "ema_mdice",
    "speed",
    "failure_reasons",
}

REQUIRED_COMPARISON_FIELDS = {
    "status",
    "reason",
}


def _raise_if(condition: bool, message: str) -> None:
    if condition:
        raise ComparisonReportValidationError(message)


def _ensure_dict(value: object, name: str) -> dict[str, Any]:
    _raise_if(not isinstance(value, dict), f"{name} must be an object")
    return value


def _ensure_list(value: object, name: str) -> list[Any]:
    _raise_if(not isinstance(value, list), f"{name} must be an array")
    return value


def _ensure_str(value: object, name: str) -> str:
    _raise_if(not isinstance(value, str), f"{name} must be a string")
    return value


def _ensure_numeric_or_none(value: object, name: str) -> float | None:
    if value is None:
        return None
    _raise_if(
        not isinstance(value, (int, float)) or isinstance(value, bool),
        f"{name} must be numeric or null",
    )
    return float(value)


def _ensure_status(value: object, name: str) -> str:
    value = _ensure_str(value, name)
    _raise_if(
        value not in VALID_RESULT_STATUSES, f"{name} must be one of {sorted(VALID_RESULT_STATUSES)}"
    )
    return value


def _ensure_runtime_status(value: object, name: str) -> str:
    value = _ensure_str(value, name)
    _raise_if(
        value not in VALID_RUNTIME_STATUSES,
        f"{name} must be one of {sorted(VALID_RUNTIME_STATUSES)}",
    )
    return value


def _ensure_optional_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    _raise_if(not isinstance(value, str), f"{name} must be a string or null")
    return value


def _ensure_optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    _raise_if(
        not isinstance(value, int) or isinstance(value, bool), f"{name} must be an integer or null"
    )
    return value


def validate_system_payload(payload: Mapping[str, Any], side: str) -> None:
    report_side = _ensure_dict(payload, f"{side}")
    missing = REQUIRED_SYSTEM_FIELDS - report_side.keys()
    _raise_if(bool(missing), f"{side} missing required fields: {', '.join(sorted(missing))}")

    _ensure_str(report_side["system"], f"{side}.system")
    _ensure_status(report_side["result_status"], f"{side}.result_status")

    configuration = report_side["configuration"]
    _raise_if(
        not isinstance(configuration, dict),
        f"{side}.configuration must be an object",
    )

    runtime = report_side["runtime"]
    runtime_payload = _ensure_dict(runtime, f"{side}.runtime")
    _ensure_runtime_status(runtime_payload.get("status"), f"{side}.runtime.status")

    _ensure_optional_str(report_side.get("dataset_manifest_hash"), f"{side}.dataset_manifest_hash")
    _ensure_optional_str(report_side.get("git_sha"), f"{side}.git_sha")

    device = report_side.get("device")
    _ensure_optional_str(device, f"{side}.device")

    _ensure_numeric_or_none(report_side["raw_mdice"], f"{side}.raw_mdice")
    _ensure_numeric_or_none(report_side["ema_mdice"], f"{side}.ema_mdice")

    speed = report_side["speed"]
    speed_payload = _ensure_dict(speed, f"{side}.speed")
    _ensure_runtime_status(speed_payload.get("status"), f"{side}.speed.status")
    if "value" in speed_payload:
        _ensure_numeric_or_none(speed_payload.get("value"), f"{side}.speed.value")
    if "throughput" in speed_payload:
        _ensure_numeric_or_none(speed_payload.get("throughput"), f"{side}.speed.throughput")

    failure_reasons = report_side["failure_reasons"]
    reasons = _ensure_list(failure_reasons, f"{side}.failure_reasons")
    for index, reason in enumerate(reasons):
        _ensure_str(reason, f"{side}.failure_reasons[{index}]")


def validate_comparison_report(payload: Mapping[str, Any]) -> None:
    report = _ensure_dict(payload, "comparison report")
    missing = REQUIRED_REPORT_FIELDS - report.keys()
    _raise_if(
        bool(missing), f"comparison report missing required fields: {', '.join(sorted(missing))}"
    )

    _ensure_optional_int(report["schema_version"], "schema_version")
    _raise_if(
        report["schema_version"] != COMPARISON_REPORT_SCHEMA_VERSION,
        (
            f"schema_version mismatch: expected {COMPARISON_REPORT_SCHEMA_VERSION}, "
            f"got {report['schema_version']!r}"
        ),
    )

    comparison = _ensure_dict(report["comparison"], "comparison")
    comparison_missing = REQUIRED_COMPARISON_FIELDS - comparison.keys()
    _raise_if(
        bool(comparison_missing),
        f"comparison missing required fields: {', '.join(sorted(comparison_missing))}",
    )
    _ensure_status(comparison["status"], "comparison.status")
    _ensure_str(comparison["reason"], "comparison.reason")

    validate_system_payload(_ensure_dict(report["target"], "target"), "target")
    validate_system_payload(_ensure_dict(report["source"], "source"), "source")

    target_status = report["target"]["result_status"]
    comparison_status = comparison["status"]
    if target_status == comparison_status:
        raise ComparisonReportValidationError(
            "target.result_status must differ from comparison.status to keep execution status distinct"
        )


def _extract_mdice(payload: Mapping[str, Any], key: str) -> float | None:
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        return None
    stats = metrics.get(key)
    if not isinstance(stats, dict):
        return None
    return _ensure_numeric_or_none(stats.get("mean_dice"), f"metrics.{key}.mean_dice")


def build_target_report_payload(run_manifest: Mapping[str, Any]) -> dict[str, Any]:
    run = _ensure_dict(run_manifest, "run_manifest")
    configuration: dict[str, Any] = {
        "seed": run.get("seed"),
        "iteration_budget": run.get("iterations"),
        "config_overrides": run.get("config_overrides", []),
    }

    return {
        "system": "target",
        "result_status": "pass" if run.get("status") == "ok" else "fail",
        "configuration": configuration,
        "dataset_manifest_hash": run.get("dataset_manifest_hash"),
        "git_sha": run.get("target_git_sha"),
        "device": run.get("device"),
        "runtime": {
            "status": "unavailable",
            "details": "runtime metrics were not persisted in existing target manifest",
        },
        "raw_mdice": _extract_mdice(run, "raw"),
        "ema_mdice": _extract_mdice(run, "ema"),
        "speed": {
            "status": "unavailable",
            "details": "speed metrics were not persisted in existing target manifest",
        },
        "failure_reasons": [],
    }


def build_comparison_report(
    run_manifest: Mapping[str, Any],
    source_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    target = build_target_report_payload(run_manifest)

    source = dict(_ensure_dict(source_metadata, "source metadata"))

    return {
        "schema_version": COMPARISON_REPORT_SCHEMA_VERSION,
        "target": target,
        "source": source,
        "comparison": {
            "status": "inconclusive",
            "reason": "numerical reproduction blocked by missing source second-stage reference",
        },
    }
