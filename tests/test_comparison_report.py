from __future__ import annotations

import pytest

from rgbd_seg.comparison_report import (
    ComparisonReportValidationError,
    build_comparison_report,
    validate_comparison_report,
)


def _build_source_reference_payload() -> dict:
    return {
        "system": "source_reference",
        "result_status": "blocked",
        "configuration": {
            "seed": None,
            "iteration_budget": None,
            "metric": None,
        },
        "dataset_manifest_hash": None,
        "git_sha": None,
        "device": None,
        "runtime": {
            "status": "blocked",
            "details": "required source second-stage checkpoint missing",
        },
        "raw_mdice": None,
        "ema_mdice": None,
        "speed": {
            "status": "blocked",
            "details": "runtime unavailable",
        },
        "failure_reasons": ["source second-stage checkpoint is absent"],
    }


def _build_target_manifest_payload() -> dict:
    return {
        "seed": 1234,
        "iterations": 1,
        "dataset_manifest_hash": "target_manifest_hash",
        "target_git_sha": "target_git_sha",
        "device": "cuda:0",
        "status": "ok",
        "config_overrides": ["train=max_iterations=1"],
        "metrics": {
            "raw": {"mean_dice": 0.12},
            "ema": {"mean_dice": 0.11},
        },
    }


def test_build_comparison_report_inconclusive_with_blocked_source() -> None:
    report = build_comparison_report(
        run_manifest=_build_target_manifest_payload(),
        source_metadata=_build_source_reference_payload(),
    )
    validate_comparison_report(report)

    assert report["comparison"]["status"] == "inconclusive"
    assert report["target"]["result_status"] == "pass"
    assert report["source"]["result_status"] == "blocked"
    assert report["target"]["result_status"] != report["comparison"]["status"]
    assert report["source"]["failure_reasons"]


def test_compare_report_validation_rejects_missing_required_field() -> None:
    report = build_comparison_report(
        run_manifest=_build_target_manifest_payload(),
        source_metadata=_build_source_reference_payload(),
    )
    report["source"].pop("dataset_manifest_hash")

    with pytest.raises(ComparisonReportValidationError, match="source missing required fields"):
        validate_comparison_report(report)


def test_builder_does_not_fill_missing_source_fields() -> None:
    source = {"system": "source_reference", "result_status": "blocked"}
    report = build_comparison_report(_build_target_manifest_payload(), source)

    assert "dataset_manifest_hash" not in report["source"]
    with pytest.raises(ComparisonReportValidationError, match="source missing required fields"):
        validate_comparison_report(report)
