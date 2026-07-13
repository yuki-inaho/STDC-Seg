from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

FIRST_CONV_KEY = "features.0.conv.weight"


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError("unsupported checkpoint format: expected a mapping")


def load_pretrained_backbone(
    model: nn.Module,
    pretrain_path: str | Path,
    *,
    in_channels: int,
) -> dict[str, Any]:
    """Load an ImageNet STDCNet backbone into an RGB-D BiSeNet (non-strict).

    The pretrained backbone is 3-channel (RGB). For a 4-channel (RGB-D) model
    the first convolution is adapted by copying the RGB weights into channels
    0..2 and zero-initialising the remaining (depth) channel(s). Every other
    matching tensor is copied as-is. Non-matching / missing keys are reported
    instead of being silently dropped.
    """
    path = Path(pretrain_path)
    if not path.is_file():
        raise FileNotFoundError(f"pretrained backbone not found: {path}")

    backbone = getattr(getattr(model, "cp", None), "backbone", None)
    if backbone is None:
        raise AttributeError("model does not expose cp.backbone for pretrained loading")

    source_state = _extract_state_dict(torch.load(path, map_location="cpu"))
    target_state = backbone.state_dict()

    override: dict[str, torch.Tensor] = {}
    skipped: list[dict[str, Any]] = []
    for key, value in source_state.items():
        if key not in target_state:
            skipped.append({"key": key, "reason": "unexpected", "shape": tuple(value.shape)})
            continue
        target_value = target_state[key]
        if key == FIRST_CONV_KEY and value.shape != target_value.shape:
            adapted = torch.zeros_like(target_value)
            copy_channels = min(value.shape[1], target_value.shape[1])
            adapted[:, :copy_channels] = value[:, :copy_channels]
            override[key] = adapted
            continue
        if value.shape == target_value.shape:
            override[key] = value
            continue
        skipped.append(
            {
                "key": key,
                "reason": "shape_mismatch",
                "shape": tuple(value.shape),
                "target_shape": tuple(target_value.shape),
            }
        )

    result = backbone.load_state_dict(override, strict=False)
    missing = [key for key in result.missing_keys]
    unexpected = [key for key in result.unexpected_keys]

    return {
        "pretrain_path": str(path),
        "loaded": len(override),
        "first_conv_adapted": FIRST_CONV_KEY in override
        and override[FIRST_CONV_KEY].shape[1] == in_channels
        and in_channels != 3,
        "missing": missing,
        "unexpected": unexpected,
        "skipped": skipped,
    }


__all__ = ["load_pretrained_backbone"]
