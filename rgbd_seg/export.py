from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence
import hashlib
import json
import re

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import checker
from omegaconf import DictConfig
from torch import nn

from rgbd_seg.checkpoints import (
    load_best_ema_checkpoint,
    load_best_raw_checkpoint,
    load_load_from_checkpoint,
)
from rgbd_seg.ema import ExponentialMovingAverage
from rgbd_seg.trainer import build_rgbd_model


EXPECTED_INPUT_NAME = "input"
EXPECTED_OUTPUT_NAME = "logits"
RELEASE_MASK_OUTPUT_NAME = "release_mask"
EXPECTED_ONNX_OPSET = 17
EVALUATION_LOGITS_PROFILE = "evaluation_logits"
RELEASE_MASK_PROFILE = "release_mask"
SUMMARY_FILENAME = "export_summary.json"

_INPUT_SHAPE = (1, 4, 512, 736)
_OUTPUT_SHAPE = (1, 3, 512, 736)
_RELEASE_MASK_OUTPUT_SHAPE = (1, 1, 512, 736)


class _EvaluationLogitsModule(nn.Module):
    def __init__(self, model: nn.Module, ema: ExponentialMovingAverage | None = None) -> None:
        super().__init__()
        self.model = model
        self.ema = ema

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ema is None:
            outputs = self.model(tensor)
        else:
            with self.ema.swap_in():
                outputs = self.model(tensor)

        if not isinstance(outputs, (tuple, list)):
            raise TypeError("model output must be a tuple/list")
        if not outputs:
            raise ValueError("model output must not be empty")
        return outputs[0]


class _EvaluationReleaseMaskModule(nn.Module):
    def __init__(self, model: nn.Module, ema: ExponentialMovingAverage | None = None) -> None:
        super().__init__()
        self.model = model
        self.ema = ema

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.ema is None:
            outputs = self.model(tensor)
        else:
            with self.ema.swap_in():
                outputs = self.model(tensor)

        if not isinstance(outputs, (tuple, list)):
            raise TypeError("model output must be a tuple/list")
        if not outputs:
            raise ValueError("model output must not be empty")

        logits = outputs[0]
        return logits.argmax(dim=1, keepdim=True)


def evaluation_logits_wrapper(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    module = _EvaluationLogitsModule(model)

    def _forward(input_tensor: torch.Tensor) -> torch.Tensor:
        return module(input_tensor)

    return _forward


def release_mask_wrapper(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    module = _EvaluationReleaseMaskModule(model)

    def _forward(input_tensor: torch.Tensor) -> torch.Tensor:
        return module(input_tensor)

    return _forward


def _to_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_checkpoint_type(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise TypeError("checkpoint payload is not a mapping")
    checkpoint_type = payload.get("checkpoint_type")
    if not isinstance(checkpoint_type, str):
        raise ValueError("checkpoint is missing checkpoint_type")
    return checkpoint_type


def _dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).split(".")[-1]


def _load_model_and_emawrapper(
    checkpoint_path: Path,
    *,
    cfg: DictConfig,
) -> tuple[nn.Module, ExponentialMovingAverage | None, str]:
    model = build_rgbd_model(
        backbone=str(cfg.model.backbone),
        n_classes=int(cfg.model.n_classes),
        in_channels=int(cfg.model.in_channels),
    )

    payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_type = _extract_checkpoint_type(payload)
    in_channels = int(cfg.model.in_channels)
    n_classes = int(cfg.model.n_classes)

    if checkpoint_type == "best_raw":
        load_best_raw_checkpoint(
            checkpoint_path,
            model=model,
            in_channels=in_channels,
            n_classes=n_classes,
        )
        return model, None, "best_raw"

    if checkpoint_type == "best_ema":
        ema = ExponentialMovingAverage(model)
        load_best_ema_checkpoint(
            checkpoint_path,
            model=model,
            ema=ema,
            in_channels=in_channels,
            n_classes=n_classes,
        )
        return model, ema, "best_ema"

    if checkpoint_type == "load_from":
        load_load_from_checkpoint(
            checkpoint_path,
            model=model,
            in_channels=in_channels,
            n_classes=n_classes,
        )
        return model, None, "load_from"

    raise ValueError(f"unsupported checkpoint_type: {checkpoint_type!r}")


def _build_preprocess_summary(cfg: DictConfig) -> dict[str, Any]:
    normalization = {
        "mean": [float(v) for v in list(cfg.model.normalization.mean)],
        "std": [float(v) for v in list(cfg.model.normalization.std)],
        "bgr_to_rgb": bool(cfg.model.normalization.bgr_to_rgb),
    }
    return {
        "normalization": normalization,
        "depth_scale": float(cfg.data.depth_scale),
        "target_height": int(cfg.data.image_height),
        "target_width": int(cfg.data.image_width),
    }


def _extract_unsupported_op(message: str) -> str | None:
    patterns = [
        re.compile(r"operator\s*'([^']+)'", re.IGNORECASE),
        re.compile(r"Unsupported: '([^']+)'", re.IGNORECASE),
        re.compile(r"unsupported\s+op(?:erator)?\s*:?\s*([^\s,.;]+)", re.IGNORECASE),
        re.compile(r"ONNX.*?\b([A-Za-z0-9_]+)\b", re.IGNORECASE),
    ]

    for pattern in patterns:
        match = pattern.search(message)
        if match:
            return match.group(1)
    return None


def _normalize_shape(value: Sequence[int] | torch.Size) -> list[int]:
    return [int(item) for item in value]


def _build_base_summary(
    *,
    profile: str,
    command: str | None,
    output: Path,
    checkpoint_path: Path,
    output_name: str,
    output_shape: Sequence[int],
    output_dtype: torch.dtype,
    cfg: DictConfig,
) -> dict[str, Any]:
    return {
        "profile": profile,
        "command": command,
        "status": "started",
        "opset": EXPECTED_ONNX_OPSET,
        "io": {
            "input": {
                "name": EXPECTED_INPUT_NAME,
                "shape": list(_INPUT_SHAPE),
                "dtype": _dtype_name(torch.float32),
            },
            "output": {
                "name": output_name,
                "shape": list(output_shape),
                "dtype": _dtype_name(output_dtype),
            },
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "hash": {
                "algorithm": "sha256",
                "value": _to_sha256(checkpoint_path),
            },
        },
        "preprocess": _build_preprocess_summary(cfg),
        "artifacts": {
            "onnx": str(output),
            "summary": str(output.parent / SUMMARY_FILENAME),
        },
    }


def _run_onnx_export(
    wrapper: nn.Module,
    sample: torch.Tensor,
    onnx_path: Path,
    output_name: str,
    summary: dict[str, Any],
    *,
    command: str | None,
    checkpoint_type: str,
    cfg: DictConfig,
    enforce_tolerance: bool,
) -> dict[str, Any]:
    try:
        torch.onnx.export(
            wrapper,
            sample,
            str(onnx_path),
            input_names=[EXPECTED_INPUT_NAME],
            output_names=[output_name],
            export_params=True,
            do_constant_folding=True,
            keep_initializers_as_inputs=False,
            opset_version=EXPECTED_ONNX_OPSET,
        )
    except Exception as exc:  # noqa: BLE001
        message = f"{type(exc).__name__}: {exc}"
        unsupported = _extract_unsupported_op(message)
        summary.update(
            {
                "status": "failed",
                "checkpoint_type": checkpoint_type,
                "unsupported_ops": [
                    {
                        "op": unsupported or "unknown",
                        "opset": EXPECTED_ONNX_OPSET,
                        "command": command,
                        "message": message,
                    }
                ],
            }
        )
        summary_path = Path(summary["artifacts"]["summary"])
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError("unsupported ONNX operation") from exc

    onnx_model = onnx.load(str(onnx_path), load_external_data=False)
    checker.check_model(onnx_model)

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    with torch.no_grad():
        torch_output = wrapper(sample).numpy()

    ort_output = session.run(None, {EXPECTED_INPUT_NAME: sample.numpy()})[0]
    max_abs_error = float(
        np.max(np.abs(torch_output.astype(np.float64) - ort_output.astype(np.float64)))
    )
    tolerance = float(getattr(cfg.export, "max_abs_error", 1e-5))

    summary.update(
        {
            "status": "ok",
            "checkpoint_type": checkpoint_type,
            "onnx_checker": {"status": "ok"},
            "runtime_comparison": {
                "provider": "CPUExecutionProvider",
                "max_abs_error": max_abs_error,
                "tolerance": tolerance,
                "status": "pass" if max_abs_error <= tolerance else "fail",
                "device": "cpu",
            },
        }
    )

    summary_path = Path(summary["artifacts"]["summary"])
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if enforce_tolerance and max_abs_error > tolerance:
        raise RuntimeError(f"ORT max_abs_error {max_abs_error} exceeds tolerance {tolerance}")
    return summary


def export_evaluation_logits_profile(
    checkpoint: str | Path,
    cfg: DictConfig,
    *,
    output_dir: str | Path,
    command: str | None = None,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    onnx_path = output_dir_path / "evaluation_logits.onnx"
    summary_path = output_dir_path / SUMMARY_FILENAME

    model, ema, checkpoint_type = _load_model_and_emawrapper(checkpoint_path, cfg=cfg)

    summary: dict[str, Any] = _build_base_summary(
        profile=EVALUATION_LOGITS_PROFILE,
        command=command,
        output=onnx_path,
        checkpoint_path=checkpoint_path,
        output_name=EXPECTED_OUTPUT_NAME,
        output_shape=_OUTPUT_SHAPE,
        output_dtype=torch.float32,
        cfg=cfg,
    )

    wrapper = _EvaluationLogitsModule(model, ema=ema)
    wrapper.eval()
    model.eval()

    torch.manual_seed(0)
    sample = torch.randn(_INPUT_SHAPE, dtype=torch.float32)

    summary = _run_onnx_export(
        wrapper,
        sample,
        onnx_path,
        EXPECTED_OUTPUT_NAME,
        summary,
        command=command,
        checkpoint_type=checkpoint_type,
        cfg=cfg,
        enforce_tolerance=True,
    )

    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def export_release_mask_profile(
    checkpoint: str | Path,
    cfg: DictConfig,
    *,
    output_dir: str | Path,
    command: str | None = None,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    onnx_path = output_dir_path / "release_mask.onnx"
    summary_path = output_dir_path / SUMMARY_FILENAME

    model, ema, checkpoint_type = _load_model_and_emawrapper(checkpoint_path, cfg=cfg)

    summary: dict[str, Any] = _build_base_summary(
        profile=RELEASE_MASK_PROFILE,
        command=command,
        output=onnx_path,
        checkpoint_path=checkpoint_path,
        output_name=RELEASE_MASK_OUTPUT_NAME,
        output_shape=_RELEASE_MASK_OUTPUT_SHAPE,
        output_dtype=torch.int64,
        cfg=cfg,
    )

    wrapper = _EvaluationReleaseMaskModule(model, ema=ema)
    wrapper.eval()
    model.eval()

    torch.manual_seed(0)
    sample = torch.randn(_INPUT_SHAPE, dtype=torch.float32)

    summary = _run_onnx_export(
        wrapper,
        sample,
        onnx_path,
        RELEASE_MASK_OUTPUT_NAME,
        summary,
        command=command,
        checkpoint_type=checkpoint_type,
        cfg=cfg,
        enforce_tolerance=False,
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
