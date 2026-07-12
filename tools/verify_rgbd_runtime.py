from __future__ import annotations

import csv
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import torch
from openvino import Core

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rgbd_seg.checkpoints import (  # noqa: E402
    load_best_ema_checkpoint,
    load_best_raw_checkpoint,
    load_load_from_checkpoint,
)
from rgbd_seg.ema import ExponentialMovingAverage  # noqa: E402
from rgbd_seg.trainer import build_rgbd_model  # noqa: E402


DEFAULT_OUTPUT_DIRNAME = "runtime_verification"
CPU_ORT_PROVIDER = "CPUExecutionProvider"
DEFAULT_INPUT_SHAPE = (1, 4, 512, 736)
EXPECTED_LOGITS_SHAPE = (1, 3, 512, 736)
EXPECTED_MASK_SHAPE = (1, 1, 512, 736)
LOGITS_PROFILE = "evaluation_logits"
MASK_PROFILE = "release_mask"
EXPECTED_LOGITS_DTYPE = "float32"
EXPECTED_MASK_DTYPE = "int64"


def _normalize_shape(shape: Any) -> list[int | None]:
    values: list[int | None] = []
    for value in list(shape or []):
        if isinstance(value, int):
            values.append(int(value))
            continue
        if value is None:
            values.append(None)
            continue
        try:
            as_str = str(value)
            values.append(int(as_str))
            continue
        except ValueError:
            values.append(None)
    return values


def _dtype_from_ort_signature(value: str | None) -> str:
    if not value:
        return ""
    if "float" in value:
        return "float32"
    if "int64" in value or "int64_t" in value:
        return "int64"
    return value.replace("tensor(", "").replace(")", "")


def _max_abs_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    if not np.isfinite(reference).all() or not np.isfinite(candidate).all():
        return float("inf")
    return float(np.max(np.abs(reference.astype(np.float64) - candidate.astype(np.float64))))


def _build_reference_output(profile: str, torch_output: np.ndarray) -> np.ndarray:
    if profile != MASK_PROFILE:
        return torch_output
    return torch_output.argmax(axis=1, keepdims=True).astype(np.int64)


def _partial_shape_to_list(value: Any) -> list[int | None]:
    values: list[int | None] = []
    for dim in value:
        is_dynamic = False
        dynamic_attr = getattr(dim, "is_dynamic", None)
        if callable(dynamic_attr):
            is_dynamic = bool(dynamic_attr())
        elif isinstance(dynamic_attr, bool):
            is_dynamic = bool(dynamic_attr)
        if is_dynamic:
            values.append(None)
            continue
        if hasattr(dim, "get_length"):
            values.append(int(dim.get_length()))
        else:
            try:
                values.append(int(dim))
            except Exception:
                values.append(None)
    return values


def _required_arg(args: Sequence[str], key: str) -> str:
    for arg in args:
        if arg.startswith(f"{key}="):
            return arg.split("=", 1)[1]
    raise ValueError(f"{key} is required")


def _optional_arg(args: Sequence[str], key: str) -> str | None:
    for arg in args:
        if arg.startswith(f"{key}="):
            return arg.split("=", 1)[1]
    return None


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise TypeError(f"{path} does not contain a JSON object")
    return payload


def _resolve_checkpoint_path(artifact_path: Path, checkpoint_hint: str | None) -> Path:
    if checkpoint_hint is None:
        raise ValueError("checkpoint path missing from export summary")
    candidate = Path(checkpoint_hint)

    if candidate.is_absolute():
        if not candidate.is_file():
            raise FileNotFoundError(f"checkpoint not found at {candidate}")
        return candidate

    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.is_file():
        return cwd_candidate

    artifact_candidate = artifact_path.parent / candidate
    if artifact_candidate.is_file():
        return artifact_candidate

    raise FileNotFoundError(f"checkpoint not found at {candidate}")


def _build_model_from_checkpoint(
    checkpoint_path: Path, cfg: dict[str, int]
) -> tuple[torch.Tensor, np.ndarray, str]:
    in_channels = int(cfg["in_channels"])
    n_classes = int(cfg["n_classes"])

    model = build_rgbd_model(
        backbone="STDCNet1446",
        n_classes=n_classes,
        in_channels=in_channels,
    ).eval()
    sample = _build_fixed_sample()
    payload = torch.load(checkpoint_path, map_location="cpu")
    checkpoint_type = payload.get("checkpoint_type")

    if checkpoint_type == "best_raw":
        load_best_raw_checkpoint(
            checkpoint_path,
            model=model,
            in_channels=in_channels,
            n_classes=n_classes,
        )
        swap_context = nullcontext()
    elif checkpoint_type == "best_ema":
        ema = ExponentialMovingAverage(model)
        load_best_ema_checkpoint(
            checkpoint_path,
            model=model,
            ema=ema,
            in_channels=in_channels,
            n_classes=n_classes,
        )
        swap_context = ema.swap_in()
    elif checkpoint_type == "load_from":
        load_load_from_checkpoint(
            checkpoint_path,
            model=model,
            in_channels=in_channels,
            n_classes=n_classes,
        )
        swap_context = nullcontext()
    else:
        raise ValueError(f"unsupported checkpoint_type: {checkpoint_type!r}")

    with torch.no_grad():
        with swap_context:
            outputs = model(sample)
    if not isinstance(outputs, (list, tuple)):
        raise TypeError("PyTorch model output must be tuple/list")
    if not outputs:
        raise ValueError("PyTorch model output must not be empty")
    output = outputs[0].detach().cpu().numpy()
    return output, sample.numpy(), checkpoint_type


def _build_fixed_sample() -> torch.Tensor:
    # Match the deterministic sample used by the ONNX exporter without changing
    # the caller's global RNG state.
    original_rng_state = torch.random.get_rng_state()
    torch.manual_seed(0)
    try:
        return torch.randn(DEFAULT_INPUT_SHAPE, dtype=torch.float32)
    finally:
        torch.random.set_rng_state(original_rng_state)


def _infer_profile(output_shape: list[int | None], output_dtype: str) -> str:
    if output_shape == list(map(int, EXPECTED_LOGITS_SHAPE)) and output_dtype.startswith("float"):
        return LOGITS_PROFILE
    if output_shape == list(map(int, EXPECTED_MASK_SHAPE)) and output_dtype == EXPECTED_MASK_DTYPE:
        return MASK_PROFILE
    raise ValueError(f"unsupported output signature shape={output_shape} dtype={output_dtype}")


def _expected_profile_fields(profile: str) -> tuple[list[int], str]:
    if profile == LOGITS_PROFILE:
        return list(EXPECTED_LOGITS_SHAPE), EXPECTED_LOGITS_DTYPE
    if profile == MASK_PROFILE:
        return list(EXPECTED_MASK_SHAPE), EXPECTED_MASK_DTYPE
    raise ValueError(f"unsupported profile: {profile!r}")


def _compare_outputs(
    profile: str, torch_output: np.ndarray, ort_output: np.ndarray, ov_output: np.ndarray
) -> dict[str, Any]:
    reference_output = _build_reference_output(profile, torch_output)
    max_abs_error_ort = _max_abs_error(reference_output, ort_output)
    max_abs_error_ov = _max_abs_error(reference_output, ov_output)
    payload: dict[str, Any] = {
        "profile": profile,
        "torch_to_ort_max_abs_error": max_abs_error_ort,
        "torch_to_openvino_max_abs_error": max_abs_error_ov,
        "torch_to_ort_finite": bool(np.isfinite(max_abs_error_ort)),
        "torch_to_openvino_finite": bool(np.isfinite(max_abs_error_ov)),
    }
    if profile == MASK_PROFILE:
        payload["torch_to_ort_exact_match_rate"] = float(np.mean(reference_output == ort_output))
        payload["torch_to_openvino_exact_match_rate"] = float(
            np.mean(reference_output == ov_output)
        )
        payload["mask_exact_match_rate"] = float(
            min(
                payload["torch_to_ort_exact_match_rate"],
                payload["torch_to_openvino_exact_match_rate"],
            )
        )
    return payload


def _configured_tolerance(artifact_summary: dict[str, Any], artifact_path: Path) -> float:
    runtime_summary = artifact_summary.get("runtime_comparison")
    if not isinstance(runtime_summary, dict):
        raise ValueError(
            f"export summary missing runtime_comparison section for {artifact_path}: {artifact_path}"
        )
    tolerance = runtime_summary.get("tolerance")
    if tolerance is None:
        raise ValueError(
            f"runtime_comparison.tolerance missing from export summary: {artifact_path}"
        )
    try:
        return float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid runtime_comparison.tolerance value in export summary: {tolerance!r}"
        ) from exc


def _evaluate_parity_failures(
    profile: str,
    profile_errors: dict[str, Any],
    configured_tolerance: float,
) -> tuple[list[str], str, str, str]:
    ort_status = "pass"
    openvino_status = "pass"
    fail_reasons: list[str] = []

    if profile == LOGITS_PROFILE:
        if not bool(profile_errors["torch_to_ort_finite"]):
            fail_reasons.append("torch_to_ort_max_abs_error_non_finite")
            ort_status = "fail"
        if not bool(profile_errors["torch_to_openvino_finite"]):
            fail_reasons.append("torch_to_openvino_max_abs_error_non_finite")
            openvino_status = "fail"
        if profile_errors["torch_to_ort_max_abs_error"] > configured_tolerance:
            fail_reasons.append("torch_to_ort_max_abs_error_exceeds_tolerance")
            ort_status = "fail"
        if profile_errors["torch_to_openvino_max_abs_error"] > configured_tolerance:
            fail_reasons.append("torch_to_openvino_max_abs_error_exceeds_tolerance")
            openvino_status = "fail"
    elif profile == MASK_PROFILE:
        if profile_errors["mask_exact_match_rate"] < 1.0:
            fail_reasons.append("mask_exact_match_rate_below_one")
            if profile_errors["torch_to_ort_exact_match_rate"] < 1.0:
                ort_status = "fail"
            if profile_errors["torch_to_openvino_exact_match_rate"] < 1.0:
                openvino_status = "fail"
            if ort_status == "pass":
                ort_status = "fail"
            if openvino_status == "pass":
                openvino_status = "fail"
    else:
        raise ValueError(f"unsupported profile: {profile!r}")

    required_status = "pass" if not fail_reasons else "failed"
    return fail_reasons, required_status, ort_status, openvino_status


def _run_runtime_checks(
    artifact_path: Path,
    requested_device: str,
    output_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    requested_device = requested_device.strip()
    if not requested_device:
        raise ValueError("device must be explicitly provided")

    if not artifact_path.is_file():
        raise FileNotFoundError(f"artifact not found: {artifact_path}")
    if artifact_path.suffix.lower() != ".onnx":
        raise ValueError(f"unsupported artifact extension: {artifact_path.suffix!r}")

    summary_file = summary_path or artifact_path.parent / "export_summary.json"
    if not summary_file.is_file():
        raise FileNotFoundError(f"export summary not found: {summary_file}")
    artifact_summary = _read_json(summary_file)
    profile = artifact_summary.get("profile")

    checkpoint_path = _resolve_checkpoint_path(
        artifact_path,
        str(artifact_summary.get("checkpoint", {}).get("path", "")),
    )
    model_metadata = artifact_summary.get("checkpoint", {}).get("metadata", {})
    model_cfg = dict(
        model_metadata.get("model", {}) or artifact_summary.get("metadata", {}).get("model", {})
    )
    if not model_cfg:
        model_cfg = {
            "in_channels": 4,
            "n_classes": 3,
        }
    in_channels = int(model_cfg.get("in_channels", 4))
    n_classes = int(model_cfg.get("n_classes", 3))
    if in_channels <= 0 or n_classes <= 0:
        raise ValueError(f"invalid model metadata in_channels={in_channels}, n_classes={n_classes}")

    torch_output, sample_np, checkpoint_type = _build_model_from_checkpoint(
        checkpoint_path,
        {"in_channels": in_channels, "n_classes": n_classes},
    )

    session = ort.InferenceSession(str(artifact_path), providers=[CPU_ORT_PROVIDER])
    ort_inputs = session.get_inputs()
    ort_outputs = session.get_outputs()
    if len(ort_inputs) != 1:
        raise RuntimeError(f"unexpected number of ORT inputs: {len(ort_inputs)}")
    if len(ort_outputs) != 1:
        raise RuntimeError(f"unexpected number of ORT outputs: {len(ort_outputs)}")

    onnx_input_shape = _normalize_shape(ort_inputs[0].shape)
    if onnx_input_shape != list(DEFAULT_INPUT_SHAPE):
        raise ValueError(
            f"input shape mismatch: expected {list(DEFAULT_INPUT_SHAPE)}, got {onnx_input_shape}"
        )

    ort_output = session.run(None, {ort_inputs[0].name: sample_np})[0]
    onnx_output_shape = list(ort_output.shape)
    onnx_output_dtype = _dtype_from_ort_signature(ort_outputs[0].type)

    if profile is None:
        profile = _infer_profile(onnx_output_shape, onnx_output_dtype)
    if profile == LOGITS_PROFILE and onnx_output_dtype != "float32":
        raise TypeError(f"logits profile requires float output, got {onnx_output_dtype!r}")
    if profile == MASK_PROFILE and onnx_output_dtype != "int64":
        raise TypeError(f"release mask profile requires int64 output, got {onnx_output_dtype!r}")

    expected_output_shape, _ = _expected_profile_fields(str(profile))
    if onnx_output_shape != expected_output_shape:
        raise ValueError(
            f"output shape mismatch for {profile}: expected {expected_output_shape}, got {onnx_output_shape}"
        )

    core = Core()
    available_devices = sorted(set(core.get_available_devices()))
    normalized_device = requested_device.upper()
    if normalized_device not in available_devices:
        raise RuntimeError(
            f"requested OpenVINO device {normalized_device!r} is not available. "
            f"available_devices={available_devices}"
        )

    compiled = core.compile_model(str(artifact_path), device_name=normalized_device)
    ov_inputs = compiled.inputs
    ov_outputs = compiled.outputs
    if len(ov_inputs) != 1 or len(ov_outputs) != 1:
        raise RuntimeError(
            f"unexpected OpenVINO model signature: inputs={len(ov_inputs)}, outputs={len(ov_outputs)}"
        )

    ov_input_name = ov_inputs[0].get_any_name()
    ov_output_name = ov_outputs[0].get_any_name()
    ov_result = compiled({ov_input_name: sample_np})
    if not hasattr(ov_result, "get"):
        ov_array = np.asarray(ov_result[0])
    else:
        ov_array = np.asarray(ov_result.get(ov_output_name))

    profile_errors = _compare_outputs(profile, torch_output, ort_output, ov_array)
    configured_tolerance = _configured_tolerance(artifact_summary, artifact_path)
    fail_reasons, status, ort_status, openvino_status = _evaluate_parity_failures(
        profile, profile_errors, configured_tolerance
    )
    summary: dict[str, Any] = {
        "artifact": str(artifact_path),
        "profile": profile,
        "status": status,
        "checkpoint_type": checkpoint_type,
        "requested_device": normalized_device,
        "available_devices": available_devices,
        "actual_device": normalized_device,
        "fail_reasons": fail_reasons,
        "io": {
            "input": {
                "name": ort_inputs[0].name,
                "shape": list(DEFAULT_INPUT_SHAPE),
                "dtype": "float32",
            },
            "output": {
                "name": ov_output_name,
                "shape": onnx_output_shape,
                "dtype": onnx_output_dtype,
            },
        },
        "runtime_comparison": {
            "ort": {
                "status": ort_status,
                "provider": CPU_ORT_PROVIDER,
                "max_abs_error": profile_errors["torch_to_ort_max_abs_error"],
                "tolerance": configured_tolerance,
            },
            "openvino": {
                "status": openvino_status,
                "provider": normalized_device,
                "max_abs_error": profile_errors["torch_to_openvino_max_abs_error"],
                "tolerance": configured_tolerance,
                "partial_shape": {
                    "input": _partial_shape_to_list(compiled.input(0).get_partial_shape()),
                    "output": _partial_shape_to_list(compiled.output(0).get_partial_shape()),
                },
            },
        },
        "profile_errors": profile_errors,
        "mask_exact_match_rate": profile_errors.get("mask_exact_match_rate"),
    }

    if output_path is None:
        output_dir = artifact_path.parent / DEFAULT_OUTPUT_DIRNAME
        output_path = output_dir / f"{artifact_path.stem}_runtime_verification"
    output_dir: Path | None = None
    if output_path.is_dir():
        output_dir = output_path
        json_path = output_dir / "runtime_verification.json"
        csv_path = output_dir / "runtime_verification.csv"
    elif output_path.suffix:
        normalized_suffix = output_path.suffix.lower()
        if normalized_suffix == ".json":
            json_path = output_path
            csv_path = output_path.with_suffix(".csv")
        elif normalized_suffix == ".csv":
            csv_path = output_path
            json_path = output_path.with_suffix(".json")
        else:
            json_path = output_path.with_suffix(".json")
            csv_path = output_path.with_suffix(".csv")
    else:
        output_dir = output_path.parent
        json_path = output_path.with_suffix(".json")
        csv_path = output_path.with_suffix(".csv")
        output_dir = json_path.parent

    output_dir = output_dir if output_dir else json_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, sort_keys=True, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["key", "value"])
        for key, value in summary.items():
            if isinstance(value, (dict, list)):
                writer.writerow([key, json.dumps(value, sort_keys=True)])
            else:
                writer.writerow([key, value])

    return summary


def verify_rgbd_runtime(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = list(argv if argv is not None else sys.argv[1:])
    artifact = _required_arg(args, "artifact")
    device = _required_arg(args, "device")
    output = _optional_arg(args, "output")
    output_path = Path(output) if output else None
    summary_path = _optional_arg(args, "summary")
    return _run_runtime_checks(
        artifact_path=Path(artifact),
        requested_device=device,
        output_path=output_path,
        summary_path=Path(summary_path) if summary_path else None,
    )


def main() -> int:
    try:
        summary = verify_rgbd_runtime(sys.argv[1:])
        print(json.dumps(summary, sort_keys=True, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001
        payload = {
            "status": "failed",
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
            },
        }
        print(json.dumps(payload, sort_keys=True, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
