from __future__ import annotations

import json
import numpy as np
from pathlib import Path
import onnxruntime as ort

import hashlib
import onnx
import pytest
import torch

from rgbd_seg.export import (
    _EvaluationLogitsModule,
    RELEASE_MASK_OUTPUT_NAME,
    RELEASE_MASK_PROFILE,
    EVALUATION_LOGITS_PROFILE,
    EXPECTED_INPUT_NAME,
    EXPECTED_ONNX_OPSET,
    SUMMARY_FILENAME,
    _extract_unsupported_op,
    export_release_mask_profile,
    export_evaluation_logits_profile,
    release_mask_wrapper,
)
from rgbd_seg.checkpoints import save_best_raw_checkpoint
from rgbd_seg.trainer import build_rgbd_model
from tools.train_rgbd import compose_rgbd_config


class _TupleModel(torch.nn.Module):
    def forward(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return tensor, tensor * 0


class _TupleConstantClassLogits(torch.nn.Module):
    def forward(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shape = tensor.shape
        logits = torch.zeros(
            (shape[0], 3, shape[2], shape[3]), dtype=tensor.dtype, device=tensor.device
        )
        logits[:, 2, ...] = 1.0
        return logits, logits


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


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


def test_evaluation_logits_wrapper_selects_main_output() -> None:
    module = _EvaluationLogitsModule(_TupleModel())
    input_tensor = torch.ones((1, 4, 512, 736), dtype=torch.float32)
    output = module(input_tensor)
    assert output.shape == (1, 4, 512, 736)
    assert torch.all(output == 1)


def test_release_mask_wrapper_uses_argmax_and_unsqueeze() -> None:
    module = release_mask_wrapper(_TupleConstantClassLogits())
    input_tensor = torch.ones((1, 4, 512, 736), dtype=torch.float32)
    output = module(input_tensor)
    assert output.shape == (1, 1, 512, 736)
    assert output.dtype == torch.int64
    assert set(torch.unique(output).tolist()) <= {0, 1, 2}
    assert torch.equal(output, torch.full((1, 1, 512, 736), 2, dtype=torch.int64))


def test_export_evaluation_logits_profile_records_static_contract_and_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", str(tmp_path))
    cfg = compose_rgbd_config(["export=logits", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)
    output_dir = tmp_path / "onnx_exports"

    summary = export_evaluation_logits_profile(
        checkpoint=checkpoint_path,
        cfg=cfg,
        output_dir=output_dir,
        command="pytest contract",
    )

    assert summary["status"] == "ok"
    assert summary["profile"] == EVALUATION_LOGITS_PROFILE
    assert summary["opset"] == EXPECTED_ONNX_OPSET
    assert summary["io"]["input"]["name"] == EXPECTED_INPUT_NAME
    assert summary["io"]["input"]["shape"] == [1, 4, 512, 736]
    assert summary["io"]["input"]["dtype"] == "float32"
    assert summary["io"]["output"]["shape"] == [1, 3, 512, 736]
    assert summary["io"]["output"]["dtype"] == "float32"
    assert summary["profile"] == EVALUATION_LOGITS_PROFILE
    assert summary["checkpoint"]["hash"]["value"] == _sha256(checkpoint_path)

    runtime = summary["runtime_comparison"]
    assert runtime["status"] == "pass"
    assert runtime["max_abs_error"] <= runtime["tolerance"]
    assert summary["runtime_comparison"]["provider"] == "CPUExecutionProvider"
    assert summary["preprocess"]["normalization"]["bgr_to_rgb"] is False
    assert summary["preprocess"]["target_height"] == 512
    assert summary["preprocess"]["target_width"] == 736

    onnx_path = Path(summary["artifacts"]["onnx"])
    assert onnx_path.is_file()
    loaded = onnx.load(str(onnx_path), load_external_data=False)
    input_shape = [dim.dim_value for dim in loaded.graph.input[0].type.tensor_type.shape.dim]
    output_shape = [dim.dim_value for dim in loaded.graph.output[0].type.tensor_type.shape.dim]
    assert input_shape == [1, 4, 512, 736]
    assert output_shape == [1, 3, 512, 736]

    summary_path = output_dir / SUMMARY_FILENAME
    assert summary_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"


def test_export_release_mask_profile_records_static_contract_and_mask_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", str(tmp_path))
    cfg = compose_rgbd_config(["export=mask", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)
    output_dir = tmp_path / "release_mask_exports"

    summary = export_release_mask_profile(
        checkpoint=checkpoint_path,
        cfg=cfg,
        output_dir=output_dir,
        command="pytest release mask contract",
    )

    assert summary["status"] == "ok"
    assert summary["profile"] == RELEASE_MASK_PROFILE
    assert summary["opset"] == EXPECTED_ONNX_OPSET
    assert summary["io"]["input"]["name"] == EXPECTED_INPUT_NAME
    assert summary["io"]["input"]["shape"] == [1, 4, 512, 736]
    assert summary["io"]["input"]["dtype"] == "float32"
    assert summary["io"]["output"]["name"] == RELEASE_MASK_OUTPUT_NAME
    assert summary["io"]["output"]["shape"] == [1, 1, 512, 736]
    assert summary["io"]["output"]["dtype"] == "int64"
    assert summary["checkpoint"]["hash"]["value"] == _sha256(checkpoint_path)

    runtime = summary["runtime_comparison"]
    assert runtime["status"] == "pass"
    assert runtime["provider"] == "CPUExecutionProvider"
    assert runtime["max_abs_error"] <= runtime["tolerance"]

    onnx_path = Path(summary["artifacts"]["onnx"])
    assert onnx_path.is_file()
    loaded = onnx.load(str(onnx_path), load_external_data=False)
    input_shape = [dim.dim_value for dim in loaded.graph.input[0].type.tensor_type.shape.dim]
    output_shape = [dim.dim_value for dim in loaded.graph.output[0].type.tensor_type.shape.dim]
    assert input_shape == [1, 4, 512, 736]
    assert output_shape == [1, 1, 512, 736]
    assert loaded.graph.output[0].type.tensor_type.elem_type == onnx.TensorProto.INT64

    torch.manual_seed(0)
    sample = torch.randn((1, 4, 512, 736), dtype=torch.float32)
    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    onnx_output = session.run(None, {EXPECTED_INPUT_NAME: sample.numpy()})[0]
    assert onnx_output.dtype == np.int64
    unique_values = np.unique(onnx_output).tolist()
    assert set(unique_values).issubset({0, 1, 2})

    summary_path = output_dir / SUMMARY_FILENAME
    assert summary_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"


def test_export_evaluation_logits_records_unsupported_ops(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import rgbd_seg.export as export_module

    def _failing_export(*args, **kwargs) -> None:
        raise RuntimeError("Unsupported operator: FakeOp")

    monkeypatch.setattr(export_module.torch.onnx, "export", _failing_export)

    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", str(tmp_path))
    cfg = compose_rgbd_config(["export=logits", f"data.root={tmp_path}"])
    checkpoint_path = _build_deterministic_best_raw_checkpoint(tmp_path, cfg)
    output_dir = tmp_path / "onnx_exports_failed"
    command = (
        f"python tools/export_rgbd_onnx.py checkpoint={checkpoint_path} export=evaluation_logits"
    )

    with pytest.raises(RuntimeError, match="unsupported ONNX operation"):
        export_module.export_evaluation_logits_profile(
            checkpoint=checkpoint_path,
            cfg=cfg,
            output_dir=output_dir,
            command=command,
        )

    summary = json.loads((output_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["unsupported_ops"]
    assert summary["unsupported_ops"][0]["op"] == "FakeOp"
    assert summary["unsupported_ops"][0]["opset"] == 17
    assert summary["unsupported_ops"][0]["command"] == command
    assert _extract_unsupported_op("Unsupported operator: FakeOp") == "FakeOp"


def test_extract_unsupported_op_fallback() -> None:
    assert _extract_unsupported_op("something unknown") is None
