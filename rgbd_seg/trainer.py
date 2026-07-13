from __future__ import annotations

from collections.abc import Callable
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from models.model_stages import BiSeNet

from .losses import DetailAggregateLoss, OhemCELoss
from .optim import (
    LeSamOptimizer,
    build_lesam_optimizer,
    build_mixed_optimizer,
    build_muon_schedulefree_optimizer,
    build_schedulefree_optimizer,
)


def build_rgbd_model(
    *,
    backbone: str = "STDCNet1446",
    n_classes: int = 3,
    in_channels: int = 4,
    use_boundary_8: bool = True,
    use_depth_head: bool = False,
    use_skeleton_head: bool = False,
    use_depth_refine: bool = False,
    refine_stages: int = 2,
    refine_bins: int = 17,
    refine_value_range: float = 0.5,
    refine_growth: float = 1.6,
) -> nn.Module:
    if n_classes <= 0:
        raise ValueError("n_classes must be a positive integer")
    if in_channels <= 0:
        raise ValueError("in_channels must be a positive integer")

    return BiSeNet(
        backbone=backbone,
        n_classes=n_classes,
        in_channels=in_channels,
        use_boundary_8=use_boundary_8,
        norm_layer=nn.BatchNorm2d,
        use_depth_head=use_depth_head,
        use_skeleton_head=use_skeleton_head,
        use_depth_refine=use_depth_refine,
        refine_stages=refine_stages,
        refine_bins=refine_bins,
        refine_value_range=refine_value_range,
        refine_growth=refine_growth,
    )


def build_rgbd_losses() -> tuple[OhemCELoss, OhemCELoss, DetailAggregateLoss]:
    """Build default segmentation loss functions."""
    ohem = OhemCELoss(thresh=0.7, n_min=4, ignore_lb=255)
    return ohem, ohem, DetailAggregateLoss()


def build_rgbd_optimizer(
    parameters: Sequence[torch.nn.Parameter],
    *,
    kind: str = "sgd",
    lr: float = 0.01,
    momentum: float = 0.9,
    weight_decay: float = 0.0005,
    base_optimizer: str = "AdamW",
    sigma: float = 0.05,
    adaptive: bool = False,
    adam_lr: float = 0.00025,
    adam_weight_decay: float | None = None,
    schedule_momentum: float = 0.9,
) -> object:
    """Build a training optimizer from canonical configs."""
    kind = kind.lower()
    if kind == "sgd":
        return torch.optim.SGD(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    if kind == "muon":
        return build_mixed_optimizer(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    if kind == "muon_schedulefree":
        return build_muon_schedulefree_optimizer(
            parameters,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adam_lr=adam_lr,
            adam_weight_decay=adam_weight_decay,
            schedule_momentum=schedule_momentum,
        )

    if kind == "schedulefree":
        base = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
        return build_schedulefree_optimizer(
            base,
            momentum=momentum,
            weight_decay_at_y=0.0,
            weight_lr_power=2.0,
            r=0.0,
        )

    if kind == "lesam":
        if not hasattr(torch.optim, base_optimizer):
            raise ValueError(f"unsupported base optimizer: {base_optimizer!r}")

        base_cls = getattr(torch.optim, base_optimizer)
        base_kwargs = {
            "lr": lr,
            "weight_decay": weight_decay,
        }
        if base_optimizer.upper() == "SGD":
            base_kwargs["momentum"] = momentum

        base_optimizer_instance = base_cls(parameters, **base_kwargs)
        return build_lesam_optimizer(
            base_optimizer_instance,
            sigma=sigma,
            adaptive=adaptive,
        )

    raise ValueError(f"unsupported optimizer type: {kind!r}")


def prepare_rgbd_batch(
    rgb: Any,
    depth: Any,
    mask: Any,
    *,
    target_height: int,
    target_width: int,
    mean: Sequence[float],
    std: Sequence[float],
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert numpy-like batches into model-ready tensors."""
    image = torch.as_tensor(rgb, dtype=torch.float32, device=device)
    depth_tensor = torch.as_tensor(depth, dtype=torch.float32, device=device)
    target_mask = torch.as_tensor(mask, dtype=torch.long, device=device)

    if image.ndim == 3:
        image = image.unsqueeze(0)
    if depth_tensor.ndim == 2:
        depth_tensor = depth_tensor.unsqueeze(0)
    if target_mask.ndim == 2:
        target_mask = target_mask.unsqueeze(0)

    if image.shape[0] != depth_tensor.shape[0] or image.shape[0] != target_mask.shape[0]:
        raise ValueError("batch-size mismatch among rgb, depth, and mask")

    image = image.permute(0, 3, 1, 2)
    data = torch.cat((image, depth_tensor.unsqueeze(1)), dim=1)

    mean_tensor = torch.as_tensor(list(mean), dtype=torch.float32, device=device).view(1, 4, 1, 1)
    std_tensor = torch.as_tensor(list(std), dtype=torch.float32, device=device).view(1, 4, 1, 1)
    data = (data - mean_tensor) / std_tensor

    if data.shape[-2:] != (target_height, target_width):
        rgb_data = F.interpolate(
            data[:, :3],
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
        )
        depth_data = F.interpolate(
            data[:, 3:4],
            size=(target_height, target_width),
            mode="nearest",
        )
        data = torch.cat((rgb_data, depth_data), dim=1)

    if target_mask.shape[-2:] != (target_height, target_width):
        target_mask = (
            F.interpolate(
                target_mask.unsqueeze(1).float(),
                size=(target_height, target_width),
                mode="nearest",
            )
            .squeeze(1)
            .to(dtype=target_mask.dtype)
        )
    return data, target_mask


def compute_rgbd_loss(
    outputs: tuple[torch.Tensor, ...],
    mask: torch.Tensor,
    main_criterion: OhemCELoss,
    aux_criterion: OhemCELoss,
    boundary_criterion: DetailAggregateLoss | None = None,
) -> torch.Tensor:
    """Assemble main, auxiliary, and optional boundary losses."""
    if not isinstance(outputs, (tuple, list)):
        raise TypeError("model output must be a tuple/list")
    if len(outputs) not in {3, 4}:
        raise ValueError("model output must be (main, aux16, aux32[, boundary])")

    main, aux16, aux32 = outputs[:3]
    boundary = outputs[3] if len(outputs) >= 4 else None

    loss = main_criterion(main, mask) + aux_criterion(aux16, mask) + aux_criterion(aux32, mask)
    if boundary is not None and boundary_criterion is not None:
        loss += sum(boundary_criterion(boundary, mask))
    return loss


def _contains_batchnorm(module: nn.Module) -> bool:
    return any(
        isinstance(child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        for child in module.modules()
    )


def _unscale_if_possible(scaler: object, optimizer: LeSamOptimizer) -> None:
    if scaler is None:
        return
    unscale = getattr(scaler, "unscale_", None)
    if not callable(unscale):
        raise TypeError("AMP scaler must provide unscale_(optimizer)")
    target_optimizer = getattr(optimizer, "base_optimizer", optimizer)
    unscale(target_optimizer)


def _backward(scaler: object, loss: torch.Tensor) -> None:
    if scaler is None:
        loss.backward()
        return
    scale = getattr(scaler, "scale", None)
    if not callable(scale):
        raise TypeError("AMP scaler must provide scale(loss)")
    scale(loss).backward()


def run_lesam_step(
    loss_fn: Callable[[], torch.Tensor],
    optimizer: LeSamOptimizer,
    *,
    scaler: object | None = None,
    grad_clip: float | None = None,
    model: nn.Module | None = None,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Execute one LE-SAM iteration with explicit two-step ordering.

    Order:
      1st forward/backward -> unscale -> clip -> first_step
      2nd forward/backward -> restore -> base_step
    """
    if batch_size is not None and model is not None:
        if batch_size < 2 and _contains_batchnorm(model) and model.training:
            raise ValueError(
                "LE-SAM requires batch_size >= 2 when BatchNorm is present; "
                "set train.batch_size >= 2 or set model to evaluation mode."
            )

    optimizer.zero_grad(set_to_none=True)

    first_loss = loss_fn()
    _backward(scaler, first_loss)
    _unscale_if_possible(scaler, optimizer)
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(
            [parameter for group in optimizer.param_groups for parameter in group["params"]],
            grad_clip,
        )

    optimizer.first_step()

    second_loss = loss_fn()
    _backward(scaler, second_loss)
    _unscale_if_possible(scaler, optimizer)
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(
            [parameter for group in optimizer.param_groups for parameter in group["params"]],
            grad_clip,
        )

    optimizer.restore()
    optimizer.base_step()
    return first_loss, second_loss


__all__ = [
    "build_rgbd_losses",
    "build_rgbd_model",
    "build_rgbd_optimizer",
    "prepare_rgbd_batch",
    "compute_rgbd_loss",
    "run_lesam_step",
]
