from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

SCHEMA_VERSION = 1


def best_filename(
    output_dir: str | Path,
    source: str,
    *,
    metric_name: str,
) -> Path:
    if source not in {"raw", "ema"}:
        raise ValueError("source must be either 'raw' or 'ema'")
    if not metric_name:
        raise ValueError("metric_name is required")
    return Path(output_dir) / f"best_{source}_{metric_name}.pth"


def should_update_best(
    current: float | None,
    candidate: float,
    *,
    maximize: bool = True,
) -> bool:
    if current is None:
        return True
    return candidate > current if maximize else candidate < current


def choose_best_source(
    raw_metric: float | None,
    ema_metric: float | None,
    *,
    prefer: str = "ema",
) -> str | None:
    if raw_metric is None and ema_metric is None:
        return None
    if raw_metric is None:
        return "best_ema"
    if ema_metric is None:
        return "best_raw"
    if raw_metric == ema_metric:
        return "best_ema" if prefer == "ema" else "best_raw"
    return "best_raw" if raw_metric > ema_metric else "best_ema"


class CheckpointSchemaError(ValueError):
    """Raised when checkpoint schema or model metadata checks fail."""


def _validate_positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _normalize_stateful(obj: object | None, *, kind: str) -> dict[str, Any] | None:
    if obj is None:
        return None
    state_dict = getattr(obj, "state_dict", None)
    if not callable(state_dict):
        raise TypeError(f"{kind} must implement state_dict")
    payload = state_dict()
    if not isinstance(payload, dict):
        raise TypeError(f"{kind}.state_dict() must return a dict")
    return payload


def _apply_stateful(obj: object | None, payload: Any, *, kind: str) -> None:
    if obj is None:
        return
    load_state_dict = getattr(obj, "load_state_dict", None)
    if not callable(load_state_dict):
        raise TypeError(f"{kind} must implement load_state_dict")
    load_state_dict(payload)


def _snapshot_rng() -> dict[str, Any]:
    rng: dict[str, Any] = {
        "torch_cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_rng(payload: object) -> None:
    if not isinstance(payload, dict):
        raise TypeError("rng must be a mapping")

    torch_state = payload.get("torch_cpu")
    if not isinstance(torch_state, torch.Tensor):
        raise TypeError("rng.torch_cpu must be a tensor")
    torch.random.set_rng_state(torch_state)

    if "torch_cuda" in payload and torch.cuda.is_available():
        cuda_payload = payload["torch_cuda"]
        if not isinstance(cuda_payload, list):
            raise TypeError("rng.torch_cuda must be a list of tensors")
        cuda_state = [state for state in cuda_payload]
        if cuda_state:
            torch.cuda.set_rng_state_all(cuda_state)


def _path(
    path: str | Path,
    *,
    ensure_new: bool = False,
    overwrite: bool = False,
) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if ensure_new and checkpoint_path.exists() and not overwrite:
        raise FileExistsError(f"checkpoint path already exists: {checkpoint_path}")
    return checkpoint_path


def _collect_mismatches(
    payload: dict[str, Any],
    *,
    checkpoint_type: str,
    expected_in_channels: int,
    expected_n_classes: int,
) -> list[str]:
    mismatches: list[str] = []

    schema_version = payload.get("schema_version")
    if schema_version != SCHEMA_VERSION:
        mismatches.append(f"schema_version: expected {SCHEMA_VERSION}, got {schema_version!r}")

    if payload.get("checkpoint_type") != checkpoint_type:
        mismatches.append(
            f"checkpoint_type: expected {checkpoint_type!r}, got {payload.get('checkpoint_type')!r}"
        )

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        mismatches.append("metadata: missing or invalid")
        return mismatches

    model_metadata = metadata.get("model")
    if not isinstance(model_metadata, dict):
        mismatches.append("metadata.model: missing or invalid")
        return mismatches

    in_channels = model_metadata.get("in_channels")
    n_classes = model_metadata.get("n_classes")
    if in_channels != expected_in_channels:
        mismatches.append(
            f"metadata.model.in_channels: expected {expected_in_channels!r}, got {in_channels!r}"
        )
    if n_classes != expected_n_classes:
        mismatches.append(
            f"metadata.model.n_classes: expected {expected_n_classes!r}, got {n_classes!r}"
        )

    if checkpoint_type == "last":
        iteration = metadata.get("iteration")
        if not isinstance(iteration, int) or iteration < 0:
            mismatches.append(f"metadata.iteration: expected a non-negative int, got {iteration!r}")
    elif checkpoint_type in {"best_raw", "best_ema"}:
        metric_name = metadata.get("metric_name")
        metric_value = metadata.get("metric_value")
        if not isinstance(metric_name, str) or not metric_name:
            mismatches.append("metadata.metric_name: required and must be non-empty")
        if not isinstance(metric_value, (int, float)):
            mismatches.append("metadata.metric_value: required and must be numeric")
        iteration = metadata.get("iteration")
        if not isinstance(iteration, int) or iteration < 0:
            mismatches.append(f"metadata.iteration: expected a non-negative int, got {iteration!r}")

    state = payload.get("state")
    if not isinstance(state, dict):
        mismatches.append("state: missing or invalid")
        return mismatches

    if checkpoint_type == "last":
        if "model" not in state:
            mismatches.append("state.model: missing")
        if "optimizer" not in state:
            mismatches.append("state.optimizer: missing")
        if "scheduler" not in state:
            mismatches.append("state.scheduler: missing")
        if "scaler" not in state:
            mismatches.append("state.scaler: missing")
        if "ema" not in state:
            mismatches.append("state.ema: missing")
        if "rng" not in state:
            mismatches.append("state.rng: missing")
    elif checkpoint_type in {"best_raw", "best_ema", "load_from"}:
        if "model" not in state:
            mismatches.append("state.model: missing")
        if checkpoint_type == "best_ema" and "ema" not in state:
            mismatches.append("state.ema: missing")
        if checkpoint_type == "best_ema" and state.get("ema") is None:
            mismatches.append("state.ema: required and must be a mapping")

    if "model" in state and not isinstance(state["model"], dict):
        mismatches.append("state.model: must be a mapping")
    if checkpoint_type == "last":
        if "optimizer" in state and not isinstance(state["optimizer"], dict):
            mismatches.append("state.optimizer: must be a mapping")
        if "scheduler" in state and not isinstance(state["scheduler"], dict):
            mismatches.append("state.scheduler: must be a mapping")
        if "scaler" in state and not isinstance(state["scaler"], dict):
            mismatches.append("state.scaler: must be a mapping")
        if "ema" in state and not isinstance(state["ema"], dict):
            mismatches.append("state.ema: must be a mapping")
    elif checkpoint_type == "best_ema":
        if "ema" in state and not isinstance(state["ema"], dict):
            mismatches.append("state.ema: must be a mapping")

    if checkpoint_type == "last":
        rng = state.get("rng")
        if not isinstance(rng, dict):
            mismatches.append("state.rng: must be a mapping")
        else:
            if "torch_cpu" not in rng:
                mismatches.append("state.rng.torch_cpu: missing")
            elif not isinstance(rng["torch_cpu"], torch.Tensor):
                mismatches.append("state.rng.torch_cpu: must be a tensor")

            if torch.cuda.is_available():
                if "torch_cuda" not in rng:
                    mismatches.append("state.rng.torch_cuda: missing")
                elif not isinstance(rng["torch_cuda"], list):
                    mismatches.append("state.rng.torch_cuda: must be a list")
                else:
                    for i, cuda_state in enumerate(rng["torch_cuda"]):
                        if not isinstance(cuda_state, torch.Tensor):
                            mismatches.append(f"state.rng.torch_cuda[{i}]: must be a tensor")
            elif "torch_cuda" in rng and not isinstance(rng["torch_cuda"], list):
                mismatches.append("state.rng.torch_cuda: must be a list")

    return mismatches


def _raise_if_invalid(
    payload: dict[str, Any],
    *,
    checkpoint_type: str,
    expected_in_channels: int,
    expected_n_classes: int,
) -> None:
    mismatches = _collect_mismatches(
        payload,
        checkpoint_type=checkpoint_type,
        expected_in_channels=expected_in_channels,
        expected_n_classes=expected_n_classes,
    )
    if mismatches:
        message = "strict checkpoint mismatch: " + "; ".join(mismatches)
        raise CheckpointSchemaError(message)


def _save(
    path: str | Path,
    payload: dict[str, Any],
    *,
    ensure_new: bool = False,
    overwrite: bool = False,
) -> None:
    checkpoint_path = _path(
        path,
        ensure_new=ensure_new,
        overwrite=overwrite,
    )
    torch.save(payload, checkpoint_path)


def save_last_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: object,
    scheduler: object,
    scaler: object,
    ema: object,
    in_channels: int,
    n_classes: int,
    iteration: int,
) -> None:
    _validate_positive_int("in_channels", in_channels)
    _validate_positive_int("n_classes", n_classes)
    _validate_positive_int("iteration", iteration)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_type": "last",
        "metadata": {
            "iteration": iteration,
            "model": {
                "in_channels": in_channels,
                "n_classes": n_classes,
            },
        },
        "state": {
            "model": model.state_dict(),
            "optimizer": _normalize_stateful(optimizer, kind="optimizer"),
            "scheduler": _normalize_stateful(scheduler, kind="scheduler"),
            "scaler": _normalize_stateful(scaler, kind="scaler"),
            "ema": _normalize_stateful(ema, kind="ema"),
            "rng": _snapshot_rng(),
        },
    }
    _save(path, payload)


def load_last_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: object,
    scheduler: object,
    scaler: object,
    ema: object,
    in_channels: int,
    n_classes: int,
) -> dict[str, Any]:
    payload = torch.load(_path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise CheckpointSchemaError("checkpoint payload must be a dict")

    _raise_if_invalid(
        payload,
        checkpoint_type="last",
        expected_in_channels=in_channels,
        expected_n_classes=n_classes,
    )

    state = payload["state"]
    model.load_state_dict(state["model"])
    _apply_stateful(optimizer, state.get("optimizer"), kind="optimizer")
    _apply_stateful(scheduler, state.get("scheduler"), kind="scheduler")
    _apply_stateful(scaler, state.get("scaler"), kind="scaler")
    _apply_stateful(ema, state.get("ema"), kind="ema")
    _restore_rng(state.get("rng"))

    return {
        "iteration": payload["metadata"]["iteration"],
        "schema_version": payload["schema_version"],
        "checkpoint_type": payload["checkpoint_type"],
    }


def save_best_raw_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    metric_name: str,
    metric_value: float,
    iteration: int,
    in_channels: int,
    n_classes: int,
    overwrite: bool = False,
) -> None:
    _validate_positive_int("iteration", iteration)
    if not isinstance(metric_name, str) or not metric_name:
        raise ValueError("metric_name is required")

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_type": "best_raw",
        "metadata": {
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "iteration": iteration,
            "model": {
                "in_channels": in_channels,
                "n_classes": n_classes,
            },
        },
        "state": {
            "model": model.state_dict(),
            "ema": None,
        },
    }
    _save(path, payload, ensure_new=True, overwrite=overwrite)


def load_best_raw_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    in_channels: int,
    n_classes: int,
) -> dict[str, Any]:
    payload = torch.load(_path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise CheckpointSchemaError("checkpoint payload must be a dict")

    _raise_if_invalid(
        payload,
        checkpoint_type="best_raw",
        expected_in_channels=in_channels,
        expected_n_classes=n_classes,
    )

    model.load_state_dict(payload["state"]["model"])
    return {
        "metric_name": payload["metadata"]["metric_name"],
        "metric_value": payload["metadata"]["metric_value"],
        "iteration": payload["metadata"]["iteration"],
        "schema_version": payload["schema_version"],
    }


def save_best_ema_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    ema: object,
    metric_name: str,
    metric_value: float,
    iteration: int,
    in_channels: int,
    n_classes: int,
    overwrite: bool = False,
) -> None:
    _validate_positive_int("iteration", iteration)
    if not isinstance(metric_name, str) or not metric_name:
        raise ValueError("metric_name is required")

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_type": "best_ema",
        "metadata": {
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "iteration": iteration,
            "model": {
                "in_channels": in_channels,
                "n_classes": n_classes,
            },
        },
        "state": {
            "model": model.state_dict(),
            "ema": _normalize_stateful(ema, kind="ema"),
        },
    }
    _save(path, payload, ensure_new=True, overwrite=overwrite)


def load_best_ema_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    ema: object,
    in_channels: int,
    n_classes: int,
) -> dict[str, Any]:
    payload = torch.load(_path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise CheckpointSchemaError("checkpoint payload must be a dict")

    _raise_if_invalid(
        payload,
        checkpoint_type="best_ema",
        expected_in_channels=in_channels,
        expected_n_classes=n_classes,
    )

    model.load_state_dict(payload["state"]["model"])
    _apply_stateful(ema, payload["state"].get("ema"), kind="ema")
    return {
        "metric_name": payload["metadata"]["metric_name"],
        "metric_value": payload["metadata"]["metric_value"],
        "iteration": payload["metadata"]["iteration"],
        "schema_version": payload["schema_version"],
    }


def save_load_from_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    in_channels: int,
    n_classes: int,
) -> None:
    _validate_positive_int("in_channels", in_channels)
    _validate_positive_int("n_classes", n_classes)

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint_type": "load_from",
        "metadata": {
            "model": {
                "in_channels": in_channels,
                "n_classes": n_classes,
            },
        },
        "state": {
            "model": model.state_dict(),
        },
    }
    _save(path, payload)


def load_load_from_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    in_channels: int,
    n_classes: int,
) -> dict[str, Any]:
    payload = torch.load(_path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise CheckpointSchemaError("checkpoint payload must be a dict")

    _raise_if_invalid(
        payload,
        checkpoint_type="load_from",
        expected_in_channels=in_channels,
        expected_n_classes=n_classes,
    )

    model.load_state_dict(payload["state"]["model"])
    return {
        "schema_version": payload["schema_version"],
        "checkpoint_type": payload["checkpoint_type"],
    }
