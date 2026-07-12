from __future__ import annotations

from typing import Any

import torch


def build_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 3,
    ignore_index: int = 255,
) -> torch.Tensor:
    """Build a [num_classes x num_classes] confusion matrix."""
    if num_classes <= 0:
        raise ValueError("num_classes must be positive")

    pred = predictions
    target = targets

    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    if target.ndim == 4:
        if target.size(1) == 1:
            target = target[:, 0]
        else:
            raise ValueError("targets must be indices, not logits")
    if target.ndim == 2:
        target = target.unsqueeze(0)

    if pred.ndim == 4:
        if pred.size(1) == num_classes:
            pred = pred.argmax(dim=1)
        else:
            raise ValueError("predictions channels do not match num_classes")
    elif pred.ndim != 3:
        raise ValueError("predictions must be NxCxHxW or NxHxW")

    if pred.shape != target.shape:
        raise ValueError("predictions and targets must have same [N,H,W] shape")

    pred = pred.to(dtype=torch.long)
    # Metrics are reductions and return JSON-compatible CPU values; normalize
    # the target to the prediction device so CPU labels with CUDA predictions
    # do not fail during boolean masking/indexing.
    target = target.to(device=pred.device, dtype=torch.long)
    device = pred.device

    valid_mask = target != ignore_index
    valid_mask &= pred >= 0
    valid_mask &= pred < num_classes
    valid_mask &= target >= 0
    valid_mask &= target < num_classes

    if not torch.any(valid_mask):
        return torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)

    pred_valid = pred[valid_mask]
    target_valid = target[valid_mask]
    merged = pred_valid * num_classes + target_valid
    histogram = torch.bincount(merged, minlength=num_classes * num_classes)
    return histogram.reshape(num_classes, num_classes)


def _apply_empty_policy(denominator: float, policy: str) -> float | None:
    if policy == "skip":
        return None
    if policy == "zero":
        return 0.0
    if policy == "one":
        return 1.0
    raise ValueError(f"unknown empty class policy: {policy}")


def compute_mdice(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 3,
    ignore_index: int = 255,
    empty_class_policy: str = "skip",
) -> dict[str, Any]:
    """Return JSON-serializable Dice metrics."""
    confusion = build_confusion_matrix(
        predictions=predictions,
        targets=targets,
        num_classes=num_classes,
        ignore_index=ignore_index,
    )

    conf_float = confusion.to(dtype=torch.float64)
    true_pos = torch.diag(conf_float)
    pred_sum = conf_float.sum(dim=1)
    target_sum = conf_float.sum(dim=0)
    denom = pred_sum + target_sum

    per_class: list[float | None] = []
    include: list[float] = []

    for c in range(num_classes):
        d = float(denom[c].item())
        if d <= 0:
            dice = _apply_empty_policy(d, empty_class_policy)
            if dice is not None:
                include.append(dice)
        else:
            # Match the reference mDice definition.  Smoothing an otherwise
            # empty class would change the comparison metric, so empty classes
            # are handled only by the explicit policy above.
            dice = float((2.0 * true_pos[c]) / d)
            include.append(dice)
        per_class.append(dice)

    if include:
        mean_dice = float(sum(include) / len(include))
    else:
        mean_dice = 0.0

    return {
        "confusion_matrix": confusion.cpu().tolist(),
        "per_class_dice": per_class,
        "mean_dice": mean_dice,
        "sample_count": int(confusion.sum().item()),
        "empty_class_policy": empty_class_policy,
    }


__all__ = [
    "build_confusion_matrix",
    "compute_mdice",
]
