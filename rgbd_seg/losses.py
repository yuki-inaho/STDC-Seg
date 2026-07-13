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


class SkeletonBCEDiceLoss(nn.Module):
    """BCE + soft-Dice loss for an extremely sparse 1-channel skeleton mask.

    Skeleton pixels typically cover well under 1% of the image, so plain BCE
    collapses to the background. The BCE term uses an automatic positive-class
    weight (negative/positive pixel ratio per batch, clamped by ``max_pos_weight``)
    unless a fixed ``pos_weight`` is supplied; the Dice term is inherently
    balance-free. Targets without any positive pixel yield a finite loss that
    stays connected to the autograd graph.
    """

    def __init__(
        self,
        *,
        pos_weight: float | None = None,
        max_pos_weight: float = 200.0,
        dice_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if pos_weight is not None and pos_weight <= 0:
            raise ValueError("pos_weight must be positive when provided")
        self.pos_weight = pos_weight
        self.max_pos_weight = float(max_pos_weight)
        self.dice_smooth = float(dice_smooth)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(logits):
            raise TypeError("logits must be floating point")
        if logits.ndim == 4:
            if logits.shape[1] != 1:
                raise ValueError("skeleton logits must have a single channel")
            logits = logits.squeeze(1)
        target = target.to(device=logits.device, dtype=logits.dtype)
        if logits.shape != target.shape:
            raise ValueError("skeleton logits and target must share spatial shape")

        if self.pos_weight is not None:
            pos_weight_value = self.pos_weight
        else:
            positive = float(target.sum().item())
            negative = float(target.numel()) - positive
            pos_weight_value = min(self.max_pos_weight, max(1.0, negative / max(positive, 1.0)))
        pos_weight = torch.as_tensor(pos_weight_value, device=logits.device, dtype=logits.dtype)

        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)

        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum()
        denominator = probs.sum() + target.sum()
        dice = 1.0 - (2.0 * intersection + self.dice_smooth) / (denominator + self.dice_smooth)
        return bce + dice


class SkeletonDepthL1Loss(nn.Module):
    """MAE against a sparse reference depth, restricted to its own support.

    The reference (e.g. a refined skeleton depth image) defines the supervised
    region by its non-zero pixels; the prediction lives in standardised depth
    space and the metric reference is normalised with ``(depth - mean) / std``.
    Batches without any reference pixel yield a graph-connected zero loss.
    """

    def __init__(self, *, mean: float, std: float) -> None:
        super().__init__()
        if std <= 0:
            raise ValueError("std must be positive")
        self.mean = float(mean)
        self.std = float(std)

    def forward(self, depth_pred: torch.Tensor, depth_reference: torch.Tensor) -> torch.Tensor:
        if not torch.is_floating_point(depth_pred):
            raise TypeError("depth_pred must be floating point")
        if depth_pred.ndim == 4:
            if depth_pred.shape[1] != 1:
                raise ValueError("depth_pred must have a single channel")
            depth_pred = depth_pred.squeeze(1)
        if depth_reference.ndim == 4:
            depth_reference = depth_reference.squeeze(1)
        depth_reference = depth_reference.to(device=depth_pred.device, dtype=depth_pred.dtype)
        if depth_pred.shape != depth_reference.shape:
            raise ValueError("depth_pred and depth_reference must share spatial shape")

        valid = depth_reference > 0
        if not bool(valid.any()):
            return depth_pred.sum() * 0.0

        normalized = (depth_reference - self.mean) / self.std
        return torch.abs(depth_pred - normalized)[valid].mean()


class DepthCurvatureLoss(nn.Module):
    """Huber penalty on second differences of a depth map over a sparse band.

    Physically smooth elongated structures should have low curvature along
    their length, so this penalises horizontal/vertical second differences
    whose full 3-pixel stencil lies inside the (dilated) support band. A pure
    first-order TV term would instead promote piecewise-constant staircase
    artefacts, which is the wrong prior here. Huber keeps a bounded gradient at
    genuine depth discontinuities (crossing structures) while suppressing
    isolated spikes.
    """

    def __init__(self, *, delta: float = 0.01, dilate: int = 1) -> None:
        super().__init__()
        if delta <= 0:
            raise ValueError("delta must be positive")
        if dilate < 0:
            raise ValueError("dilate must be non-negative")
        self.delta = float(delta)
        self.dilate = int(dilate)

    def _huber(self, value: torch.Tensor) -> torch.Tensor:
        absolute = value.abs()
        quadratic = 0.5 * value * value / self.delta
        linear = absolute - 0.5 * self.delta
        return torch.where(absolute <= self.delta, quadratic, linear)

    def forward(self, depth_pred: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        if depth_pred.ndim == 3:
            depth_pred = depth_pred.unsqueeze(1)
        if depth_pred.shape[1] != 1:
            raise ValueError("depth_pred must have a single channel")
        support = support.to(device=depth_pred.device, dtype=depth_pred.dtype)
        if support.ndim == 3:
            support = support.unsqueeze(1)
        if support.shape[-2:] != depth_pred.shape[-2:]:
            raise ValueError("support and depth_pred must share spatial shape")

        band = support
        if self.dilate > 0:
            kernel = 2 * self.dilate + 1
            band = F.max_pool2d(band, kernel_size=kernel, stride=1, padding=self.dilate)

        depth = depth_pred
        d2_h = depth[..., :, :-2] - 2.0 * depth[..., :, 1:-1] + depth[..., :, 2:]
        m_h = band[..., :, :-2] * band[..., :, 1:-1] * band[..., :, 2:]
        d2_v = depth[..., :-2, :] - 2.0 * depth[..., 1:-1, :] + depth[..., 2:, :]
        m_v = band[..., :-2, :] * band[..., 1:-1, :] * band[..., 2:, :]

        weight_sum = m_h.sum() + m_v.sum()
        if float(weight_sum) <= 0:
            return depth_pred.sum() * 0.0
        total = (self._huber(d2_h) * m_h).sum() + (self._huber(d2_v) * m_v).sum()
        return total / weight_sum


class BinnedResidualLoss(nn.Module):
    """Soft cross-entropy over residual bins (DFL/FGL-style supervision).

    The ground-truth residual is projected onto the two adjacent bin values by
    linear interpolation and the predicted bin distribution is penalised with
    the interpolated soft target, restricted to supervised pixels. This is the
    dense analogue of the fine-grained localisation loss used by
    distribution-refinement detectors.
    """

    def __init__(self, *, bin_values: torch.Tensor) -> None:
        super().__init__()
        values = torch.as_tensor(bin_values, dtype=torch.float32).flatten()
        if values.numel() < 2:
            raise ValueError("bin_values must contain at least two bins")
        if not bool((values.diff() > 0).all()):
            raise ValueError("bin_values must be strictly increasing")
        self.register_buffer("bin_values", values)

    def forward(
        self,
        logits: torch.Tensor,
        residual_target: torch.Tensor,
        support: torch.Tensor,
    ) -> torch.Tensor:
        if logits.ndim != 4 or logits.shape[1] != self.bin_values.numel():
            raise ValueError("logits must be (B, num_bins, H, W)")
        residual_target = residual_target.to(device=logits.device, dtype=logits.dtype)
        support = support.to(device=logits.device)
        if residual_target.shape[-2:] != logits.shape[-2:]:
            raise ValueError("residual_target and logits must share spatial shape")

        support_mask = support.bool()
        if support_mask.ndim == 4:
            support_mask = support_mask.squeeze(1)
        if not bool(support_mask.any()):
            return logits.sum() * 0.0

        bins = self.bin_values.to(dtype=logits.dtype)
        clamped = residual_target.clamp(min=float(bins[0]), max=float(bins[-1]))
        upper = torch.bucketize(clamped, bins).clamp(min=1, max=bins.numel() - 1)
        lower = upper - 1
        span = (bins[upper] - bins[lower]).clamp(min=1e-8)
        weight_upper = ((clamped - bins[lower]) / span).clamp(0.0, 1.0)
        weight_lower = 1.0 - weight_upper

        log_probs = F.log_softmax(logits, dim=1)
        log_lower = log_probs.gather(1, lower.unsqueeze(1)).squeeze(1)
        log_upper = log_probs.gather(1, upper.unsqueeze(1)).squeeze(1)
        loss = -(weight_lower * log_lower + weight_upper * log_upper)
        return loss[support_mask].mean()


__all__ = [
    "OhemCELoss",
    "WeightedOhemCELoss",
    "DetailAggregateLoss",
    "MaskedDepthL1Loss",
    "SkeletonBCEDiceLoss",
    "SkeletonDepthL1Loss",
    "DepthCurvatureLoss",
    "BinnedResidualLoss",
    "dice_loss_func",
    "AuxiliaryLoss",
]
