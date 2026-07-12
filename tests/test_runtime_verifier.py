from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnx.helper as onnx_helper
import pytest
import torch

from rgbd_seg.checkpoints import save_best_raw_checkpoint
from rgbd_seg.export import (
    EVALUATION_LOGITS_PROFILE,
    RELEASE_MASK_PROFILE,
    export_evaluation_logits_profile,
    export_release_mask_profile,
)
from rgbd_seg.trainer import build_rgbd_model
from tools.train_rgbd import compose_rgbd_config
import tools.verify_rgbd_runtime as verifier


def _build_deterministic_best_raw_checkpoint(tmp_path: Path, cfg) -> Path:
    checkpoint_path = tmp_path / "checkpoints" / "best_raw_mDice.pth"
    model = build_rgbd_model(
        backbone=str(cfg.model.backbone),
        n_classes=int(cfg.model.n_classes),
        in_channels=int(cfg.model.in_channels),
    )
    for parameter in model.parameters():
        if torch.is_floating_point(parameter):
            torch.nn.init.zeros_(parameter)

    original_rng_state = torch.random.get_rng_state()
    torch.manual_seed(12345)
    try:
        save_best_raw_checkpoint(
            checkpoint_path,
            model=model,
            metric_name="mDice",
            metric_value=1.0,
            iteration=1,
            in_channels=int(cfg.model.in_channels),
            n_classes=int(cfg.model.n_classes),
        )
    finally:
        torch.random.set_rng_state(original_rng_state)

    return checkpoint_path


def _export_profile_onnx(tmp_path: Path, profile_alias: str) -> Path:
    if profile_alias not in {"logits", "mask"}:
        raise ValueError(f"unsupported profile alias: {profile_alias}")

    cfg = compose_rgbd_config([f"export={profile_alias}", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)
    output_dir = tmp_path / "artifacts" / profile_alias

    if profile_alias == "logits":
        summary = export_evaluation_logits_profile(
            checkpoint=checkpoint_path,
            cfg=cfg,
            output_dir=output_dir,
            command="pytest runtime verifier",
        )
    else:
        summary = export_release_mask_profile(
            checkpoint=checkpoint_path,
            cfg=cfg,
            output_dir=output_dir,
            command="pytest runtime verifier",
        )

    return Path(summary["artifacts"]["onnx"])


@pytest.mark.parametrize(
    ("profile_alias", "expected_profile", "requires_mask_metric"),
    [
        ("logits", EVALUATION_LOGITS_PROFILE, False),
        ("mask", RELEASE_MASK_PROFILE, True),
    ],
)
def test_verify_rgbd_runtime_cpu_success(
    tmp_path: Path,
    profile_alias: str,
    expected_profile: str,
    requires_mask_metric: bool,
) -> None:
    artifact_path = _export_profile_onnx(tmp_path, profile_alias)
    output = tmp_path / "runtime_report.json"
    summary = verifier.verify_rgbd_runtime(
        [f"artifact={artifact_path}", "device=CPU", f"output={output}"],
    )

    assert summary["status"] == "pass"
    assert summary["profile"] == expected_profile
    assert summary["requested_device"] == "CPU"
    assert summary["actual_device"] == "CPU"
    assert summary["runtime_comparison"]["ort"]["provider"] == "CPUExecutionProvider"
    assert summary["runtime_comparison"]["openvino"]["provider"] == "CPU"
    assert summary["runtime_comparison"]["openvino"]["partial_shape"]["input"] == [1, 4, 512, 736]

    if requires_mask_metric:
        assert float(summary["mask_exact_match_rate"]) == 1.0
        assert float(summary["profile_errors"]["torch_to_ort_exact_match_rate"]) == 1.0
        assert float(summary["profile_errors"]["torch_to_openvino_exact_match_rate"]) == 1.0
    else:
        assert summary["profile_errors"]["profile"] == "evaluation_logits"

    assert summary["runtime_comparison"]["ort"]["status"] == "pass"
    assert summary["runtime_comparison"]["openvino"]["status"] == "pass"
    assert summary["runtime_comparison"]["ort"]["max_abs_error"] <= float(
        summary["runtime_comparison"]["ort"]["tolerance"]
    )
    assert summary["runtime_comparison"]["openvino"]["max_abs_error"] <= float(
        summary["runtime_comparison"]["openvino"]["tolerance"]
    )
    assert summary["fail_reasons"] == []
    assert output.with_suffix(".csv").is_file()

    csv_payload = (output.with_suffix(".csv")).read_text(encoding="utf-8")
    assert "mask_exact_match_rate" in csv_payload
    assert "requested_device" in csv_payload

    report = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["status"] == "pass"


def test_verify_rgbd_runtime_rejects_missing_artifact() -> None:
    with pytest.raises(FileNotFoundError, match="artifact not found"):
        verifier.verify_rgbd_runtime(["artifact=/missing/path/model.onnx", "device=CPU"])


def test_verify_rgbd_runtime_rejects_missing_device(tmp_path: Path) -> None:
    artifact_path = _export_profile_onnx(tmp_path, "mask")
    with pytest.raises(ValueError, match="device"):
        verifier.verify_rgbd_runtime([f"artifact={artifact_path}"])


def _build_shape_mismatch_artifact(tmp_path: Path) -> tuple[Path, Path]:
    mismatched_onnx = tmp_path / "shape_mismatch.onnx"
    mismatched_summary = tmp_path / "export_summary.json"

    input_desc = onnx_helper.make_tensor_value_info(
        "input", onnx.TensorProto.FLOAT, [1, 4, 256, 736]
    )
    output_desc = onnx_helper.make_tensor_value_info(
        "logits",
        onnx.TensorProto.FLOAT,
        [1, 3, 256, 736],
    )
    weights = np.ones((3, 4, 1, 1), dtype=np.float32)
    bias = np.zeros((3,), dtype=np.float32)
    init = [
        onnx_helper.make_tensor(
            "W",
            onnx.TensorProto.FLOAT,
            list(weights.shape),
            weights.reshape(-1).tolist(),
        ),
        onnx_helper.make_tensor(
            "B",
            onnx.TensorProto.FLOAT,
            list(bias.shape),
            bias.tolist(),
        ),
    ]
    node = onnx_helper.make_node("Conv", ["input", "W", "B"], ["logits"])
    graph = onnx_helper.make_graph([node], "shape_mismatch", [input_desc], [output_desc], init)
    opset = [onnx_helper.make_operatorsetid("", 11)]
    model = onnx_helper.make_model(
        graph,
        producer_name="runtime-verifier-test",
        opset_imports=opset,
    )
    model.ir_version = 11
    onnx.save(model, mismatched_onnx)

    cfg = compose_rgbd_config(["export=logits", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)

    mismatched_summary.write_text(
        json.dumps(
            {
                "profile": "evaluation_logits",
                "checkpoint": {
                    "path": str(checkpoint_path),
                },
            },
            sort_keys=True,
            indent=2,
        ),
        encoding="utf-8",
    )
    return mismatched_onnx, mismatched_summary


def test_verify_rgbd_runtime_rejects_shape_mismatch(tmp_path: Path) -> None:
    mismatched_onnx, mismatched_summary = _build_shape_mismatch_artifact(tmp_path)
    with pytest.raises(ValueError, match="input shape mismatch"):
        verifier.verify_rgbd_runtime(
            [f"artifact={mismatched_onnx}", "device=CPU", f"summary={mismatched_summary}"]
        )


def _write_runtime_summary(
    summary_path: Path,
    checkpoint_path: Path,
    profile: str,
    *,
    tolerance: float = 1e-5,
) -> None:
    summary_path.write_text(
        json.dumps(
            {
                "profile": profile,
                "checkpoint": {"path": str(checkpoint_path)},
                "runtime_comparison": {"tolerance": float(tolerance)},
            },
            sort_keys=True,
            indent=2,
        ),
        encoding="utf-8",
    )


def _build_faulty_logits_profile_onnx(tmp_path: Path, value: float) -> tuple[Path, Path]:
    cfg = compose_rgbd_config(["export=logits", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)
    onnx_path = tmp_path / "bad_logits.onnx"
    summary_path = tmp_path / "bad_logits_summary.json"

    input_desc = onnx_helper.make_tensor_value_info(
        "input",
        onnx.TensorProto.FLOAT,
        [1, 4, 512, 736],
    )
    output_desc = onnx_helper.make_tensor_value_info(
        "logits",
        onnx.TensorProto.FLOAT,
        [1, 3, 512, 736],
    )
    weights = np.zeros((3, 4, 1, 1), dtype=np.float32)
    biases = np.full((3,), value, dtype=np.float32)
    init = [
        onnx_helper.make_tensor(
            "weights",
            onnx.TensorProto.FLOAT,
            list(weights.shape),
            weights.reshape(-1).tolist(),
        ),
        onnx_helper.make_tensor(
            "biases",
            onnx.TensorProto.FLOAT,
            list(biases.shape),
            biases.reshape(-1).tolist(),
        ),
    ]
    node = onnx_helper.make_node("Conv", ["input", "weights", "biases"], ["logits"])
    graph = onnx_helper.make_graph([node], "bad_logits", [input_desc], [output_desc], init)
    model = onnx_helper.make_model(
        graph,
        producer_name="runtime-verifier-test",
        opset_imports=[onnx_helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 11
    onnx.save(model, onnx_path)
    _write_runtime_summary(summary_path, checkpoint_path, EVALUATION_LOGITS_PROFILE)
    return onnx_path, summary_path


def _build_faulty_mask_profile_onnx(tmp_path: Path, value: int) -> tuple[Path, Path]:
    cfg = compose_rgbd_config(["export=mask", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)
    onnx_path = tmp_path / "bad_mask.onnx"
    summary_path = tmp_path / "bad_mask_summary.json"

    input_desc = onnx_helper.make_tensor_value_info(
        "input",
        onnx.TensorProto.FLOAT,
        [1, 4, 512, 736],
    )
    output_desc = onnx_helper.make_tensor_value_info(
        "mask",
        onnx.TensorProto.INT64,
        [1, 1, 512, 736],
    )
    weights = np.zeros((1, 4, 1, 1), dtype=np.float32)
    biases = np.full((1,), float(value), dtype=np.float32)
    init = [
        onnx_helper.make_tensor(
            "weights",
            onnx.TensorProto.FLOAT,
            list(weights.shape),
            weights.reshape(-1).tolist(),
        ),
        onnx_helper.make_tensor(
            "biases",
            onnx.TensorProto.FLOAT,
            list(biases.shape),
            biases.reshape(-1).tolist(),
        ),
    ]
    logits_node = onnx_helper.make_node("Conv", ["input", "weights", "biases"], ["logits"])
    cast_node = onnx_helper.make_node(
        "Cast",
        ["logits"],
        ["mask"],
        to=onnx.TensorProto.INT64,
    )
    graph = onnx_helper.make_graph(
        [logits_node, cast_node],
        "bad_mask",
        [input_desc],
        [output_desc],
        init,
    )
    model = onnx_helper.make_model(
        graph,
        producer_name="runtime-verifier-test",
        opset_imports=[onnx_helper.make_operatorsetid("", 11)],
    )
    model.ir_version = 11
    onnx.save(model, onnx_path)
    _write_runtime_summary(summary_path, checkpoint_path, RELEASE_MASK_PROFILE)
    return onnx_path, summary_path


def test_verify_rgbd_runtime_fails_logits_profile_when_max_abs_error_above_tolerance(
    tmp_path: Path,
) -> None:
    artifact_path, summary_path = _build_faulty_logits_profile_onnx(tmp_path, value=2.0)
    summary = verifier.verify_rgbd_runtime(
        [f"artifact={artifact_path}", "device=CPU", f"summary={summary_path}"]
    )

    assert summary["status"] == "failed"
    assert "torch_to_ort_max_abs_error_exceeds_tolerance" in summary["fail_reasons"]
    assert summary["runtime_comparison"]["ort"]["status"] == "fail"


def test_verify_rgbd_runtime_fails_logits_profile_when_non_finite_error(
    tmp_path: Path,
) -> None:
    artifact_path, summary_path = _build_faulty_logits_profile_onnx(tmp_path, value=np.nan)
    summary = verifier.verify_rgbd_runtime(
        [f"artifact={artifact_path}", "device=CPU", f"summary={summary_path}"]
    )

    assert summary["status"] == "failed"
    assert (
        "torch_to_ort_max_abs_error_non_finite" in summary["fail_reasons"]
        or "torch_to_openvino_max_abs_error_non_finite" in summary["fail_reasons"]
    )


def test_verify_rgbd_runtime_fails_mask_profile_when_exact_match_rate_is_not_full(
    tmp_path: Path,
) -> None:
    artifact_path, summary_path = _build_faulty_mask_profile_onnx(tmp_path, value=2)
    summary = verifier.verify_rgbd_runtime(
        [f"artifact={artifact_path}", "device=CPU", f"summary={summary_path}"]
    )

    assert summary["status"] == "failed"
    assert float(summary["profile_errors"]["mask_exact_match_rate"]) < 1.0
    assert summary["mask_exact_match_rate"] == summary["profile_errors"]["mask_exact_match_rate"]
    assert summary["runtime_comparison"]["ort"]["status"] == "fail"
    assert summary["runtime_comparison"]["openvino"]["status"] == "fail"
