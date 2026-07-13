from __future__ import annotations

from typing import Iterable, Sequence

import torch
from torch import nn
import torch.nn.functional as F


def _select_ohem(losses: torch.Tensor, n_min: int, thresh: float) -> torch.Tensor:
    if losses.numel() == 0:
        return losses.new_zeros(())

    n_min = int(max(1, n_min))
    n_min = min(n_min, losses.numel())
    sorted_loss = torch.sort(losses, descending=True).values

    pivot = sorted_loss[n_min - 1]
    if pivot > thresh:
        selected = sorted_loss[sorted_loss > thresh]
    else:
        selected = sorted_loss[:n_min]

    if selected.numel() == 0:
        return losses.new_zeros(())
    return selected


def _class_weights_for_ohem(
    labels: torch.Tensor, num_classes: int, ignore_lb: int, c: float = 1.02
) -> torch.Tensor:
    valid = labels != ignore_lb
    flat = labels[valid].reshape(-1)

    if flat.numel() == 0:
        return torch.ones(num_classes, device=labels.device, dtype=torch.float32)

    if flat.min() < 0 or flat.max() >= num_classes:
        raise ValueError("labels contain invalid class index")

    class_count = torch.bincount(flat, minlength=num_classes).to(torch.float32)
    total = flat.numel()
    propensity_score = class_count / float(total)
    return 1.0 / torch.log(
        torch.tensor(c, device=labels.device, dtype=torch.float32) + propensity_score
    )


class OhemCELoss(nn.Module):
    """Online-hard-example-mining cross entropy loss."""

    def __init__(self, thresh: float, n_min: int, ignore_lb: int = 255, *args, **kwargs) -> None:
        super().__init__()
        self.thresh = float(thresh)
        self.n_min = int(n_min)
        self.ignore_lb = int(ignore_lb)
        self.criteria = nn.CrossEntropyLoss(ignore_index=self.ignore_lb, reduction="none")

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(logits):
            raise TypeError("logits must be floating point")

        labels = labels.to(device=logits.device)
        losses = self.criteria(logits, labels.long())
        losses = losses.reshape(-1)

        valid = labels.reshape(-1) != self.ignore_lb
        losses = losses[valid]

        selected_losses = _select_ohem(
            losses,
            self.n_min,
            thresh=-torch.log(torch.tensor(self.thresh, device=logits.device, dtype=logits.dtype)),
        )
        if selected_losses.numel() == 0:
            return losses.new_zeros(())
        return selected_losses.mean()


class WeightedOhemCELoss(nn.Module):
    """Weighted OHEM cross entropy loss."""

    def __init__(
        self, thresh: float, n_min: int, num_classes: int, ignore_lb: int = 255, *args, **kwargs
    ) -> None:
        super().__init__()
        self.thresh = float(thresh)
        self.n_min = int(n_min)
        self.ignore_lb = int(ignore_lb)
        self.num_classes = int(num_classes)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(logits):
            raise TypeError("logits must be floating point")

        labels = labels.to(device=logits.device).long()
        class_weights = _class_weights_for_ohem(labels, self.num_classes, self.ignore_lb).to(
            device=logits.device, dtype=logits.dtype
        )
        criteria = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=self.ignore_lb,
            reduction="none",
        )

        losses = criteria(logits, labels).reshape(-1)
        valid = labels.reshape(-1) != self.ignore_lb
        losses = losses[valid]

        selected_losses = _select_ohem(
            losses,
            self.n_min,
            thresh=-torch.log(torch.tensor(self.thresh, device=logits.device, dtype=logits.dtype)),
        )
        if selected_losses.numel() == 0:
            return losses.new_zeros(())
        return selected_losses.mean()


def dice_loss_func(input_tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    smooth = 1.0
    n = input_tensor.size(0)
    if n == 0:
        return input_tensor.new_tensor(0.0)

    iflat = input_tensor.view(n, -1)
    tflat = target.view(n, -1)
    intersection = (iflat * tflat).sum(1)
    losses = 1 - ((2.0 * intersection + smooth) / (iflat.sum(1) + tflat.sum(1) + smooth))
    return losses.mean()


class DetailAggregateLoss(nn.Module):
    """Foreground-union Laplacian boundary BCE/Dice loss."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        laplacian = torch.tensor(
            [-1, -1, -1, -1, 8, -1, -1, -1, -1],
            dtype=torch.float32,
        ).reshape(1, 1, 3, 3)
        fuse_kernel = torch.tensor(
            [6.0 / 10.0, 3.0 / 10.0, 1.0 / 10.0], dtype=torch.float32
        ).reshape(1, 3, 1, 1)
        self.register_buffer("laplacian_kernel", laplacian)
        self.register_buffer("fuse_kernel", fuse_kernel)

    def _boundary_target(self, labels: torch.Tensor, boundary_logits: torch.Tensor) -> torch.Tensor:
        return (labels > 0).to(dtype=boundary_logits.dtype, device=boundary_logits.device)

    def forward(
        self, boundary_logits: torch.Tensor, labels: torch.Tensor, *, ignore_lb: int = 255
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_floating_point(boundary_logits):
            raise TypeError("boundary_logits must be floating point")

        labels = labels.to(device=boundary_logits.device)
        kernel = self.laplacian_kernel.to(
            device=boundary_logits.device, dtype=boundary_logits.dtype
        )
        fuse_kernel = self.fuse_kernel.to(
            device=boundary_logits.device, dtype=boundary_logits.dtype
        )

        gtmasks = self._boundary_target(labels, boundary_logits)
        gtmasks = gtmasks.masked_fill(labels.to(torch.long) == ignore_lb, 0.0)

        boundary_targets = F.conv2d(gtmasks.unsqueeze(1), kernel, padding=1)
        boundary_targets = boundary_targets.clamp(min=0.0)
        boundary_targets = torch.where(
            boundary_targets > 0.1,
            torch.ones_like(boundary_targets),
            torch.zeros_like(boundary_targets),
        )

        boundary_targets_x2 = F.conv2d(gtmasks.unsqueeze(1), kernel, stride=2, padding=1)
        boundary_targets_x4 = F.conv2d(gtmasks.unsqueeze(1), kernel, stride=4, padding=1)
        boundary_targets_x8 = F.conv2d(gtmasks.unsqueeze(1), kernel, stride=8, padding=1)

        boundary_targets_x2 = boundary_targets_x2.clamp(min=0.0)
        boundary_targets_x4 = boundary_targets_x4.clamp(min=0.0)
        boundary_targets_x8 = boundary_targets_x8.clamp(min=0.0)

        boundary_targets_x8_up = F.interpolate(
            boundary_targets_x8, boundary_targets.shape[2:], mode="nearest"
        )
        boundary_targets_x4_up = F.interpolate(
            boundary_targets_x4, boundary_targets.shape[2:], mode="nearest"
        )
        boundary_targets_x2_up = F.interpolate(
            boundary_targets_x2, boundary_targets.shape[2:], mode="nearest"
        )

        boundary_targets_x2_up = torch.where(
            boundary_targets_x2_up > 0.1,
            torch.ones_like(boundary_targets_x2_up),
            torch.zeros_like(boundary_targets_x2_up),
        )
        boundary_targets_x4_up = torch.where(
            boundary_targets_x4_up > 0.1,
            torch.ones_like(boundary_targets_x4_up),
            torch.zeros_like(boundary_targets_x4_up),
        )
        boundary_targets_x8_up = torch.where(
            boundary_targets_x8_up > 0.1,
            torch.ones_like(boundary_targets_x8_up),
            torch.zeros_like(boundary_targets_x8_up),
        )

        fused = torch.stack(
            (boundary_targets, boundary_targets_x2_up, boundary_targets_x4_up),
            dim=1,
        ).squeeze(2)

        fused_targets = F.conv2d(fused, fuse_kernel)
        fused_targets = torch.where(
            fused_targets > 0.1, torch.ones_like(fused_targets), torch.zeros_like(fused_targets)
        )

        if boundary_logits.shape[-2:] != fused_targets.shape[-2:]:
            boundary_logits = F.interpolate(
                boundary_logits,
                fused_targets.shape[2:],
                mode="bilinear",
                align_corners=True,
            )

        bce_loss = F.binary_cross_entropy_with_logits(boundary_logits, fused_targets)
        dice_loss = dice_loss_func(torch.sigmoid(boundary_logits), fused_targets)
        return bce_loss, dice_loss


class AuxiliaryLoss(nn.Module):
    """Aggregate auxiliary outputs with a shared criterion."""

    def __init__(
        self, criterion: nn.Module, weights: float | Sequence[float] | None = None
    ) -> None:
        super().__init__()
        self.criterion = criterion

        if weights is None:
            self.weights = ()
        elif isinstance(weights, (int, float)):
            self.weights = (float(weights),)
        else:
            self.weights = tuple(float(v) for v in weights)

    def forward(self, logits: Iterable[torch.Tensor], labels: torch.Tensor) -> torch.Tensor:
        logits_list = list(logits)
        if not logits_list:
            return torch.zeros((), device=labels.device, dtype=torch.float32)

        if self.weights:
            if len(self.weights) != len(logits_list):
                raise ValueError("weights length must match number of logits")
            weights = self.weights
        else:
            weights = tuple(1.0 / len(logits_list) for _ in logits_list)

        device = logits_list[0].device
        total = torch.tensor(0.0, device=device)
        for weight, logit in zip(weights, logits_list):
            if not torch.is_tensor(logit):
                raise TypeError("all logits must be tensors")
            if logit.device != device:
                logit = logit.to(device)
            total += weight * self.criterion(logit, labels)
        return torch.as_tensor(total, device=device)


class MaskedDepthL1Loss(nn.Module):
    """L1 depth-regression loss restricted to valid supervised pixels.

    The prediction lives in normalised depth space; the metric ground truth is
    standardised with ``(depth - mean) / std`` before the comparison. A pixel
    contributes to the loss only when its ground-truth depth is positive, its
    label is not ``ignore_lb``, and (with ``foreground_only``) it belongs to a
    foreground class. Batches without any valid pixel yield a zero loss that
    still participates in the autograd graph.
    """

    def __init__(
        self,
        *,
        mean: float,
        std: float,
        foreground_only: bool = True,
        ignore_lb: int = 255,
    ) -> None:
        super().__init__()
        if std <= 0:
            raise ValueError("std must be positive")
        self.mean = float(mean)
        self.std = float(std)
        self.foreground_only = bool(foreground_only)
        self.ignore_lb = int(ignore_lb)

    def forward(
        self,
        depth_pred: torch.Tensor,
        depth_target: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_floating_point(depth_pred):
            raise TypeError("depth_pred must be floating point")

        if depth_pred.ndim == 4:
            if depth_pred.shape[1] != 1:
                raise ValueError("depth_pred must have a single channel")
            depth_pred = depth_pred.squeeze(1)
        if depth_target.ndim == 4:
            depth_target = depth_target.squeeze(1)

        depth_target = depth_target.to(device=depth_pred.device, dtype=depth_pred.dtype)
        labels = labels.to(device=depth_pred.device)

        if depth_pred.shape != depth_target.shape or depth_pred.shape != labels.shape:
            raise ValueError("depth_pred, depth_target, and labels must share spatial shape")

        valid = (depth_target > 0) & (labels.to(torch.long) != self.ignore_lb)
        if self.foreground_only:
            valid = valid & (labels.to(torch.long) > 0)

        if not bool(valid.any()):
            return depth_pred.sum() * 0.0

        normalized_target = (depth_target - self.mean) / self.std
        return torch.abs(depth_pred - normalized_target)[valid].mean()


__all__ = [
    "OhemCELoss",
    "WeightedOhemCELoss",
    "DetailAggregateLoss",
    "MaskedDepthL1Loss",
    "dice_loss_func",
    "AuxiliaryLoss",
]
