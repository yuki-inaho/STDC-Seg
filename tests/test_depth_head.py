from __future__ import annotations

import pytest
import torch

from models.model_stages import BiSeNet
from rgbd_seg.losses import MaskedDepthL1Loss
from rgbd_seg.trainer import build_rgbd_model
from tools.train_rgbd import compose_rgbd_config

DEPTH_NORM_MEAN = 0.8525
DEPTH_NORM_STD = 0.2744


def _build_model(*, use_depth_head: bool, use_boundary_8: bool = True) -> BiSeNet:
    torch.manual_seed(0)
    return build_rgbd_model(
        backbone="STDCNet813",
        n_classes=3,
        in_channels=4,
        use_boundary_8=use_boundary_8,
        use_depth_head=use_depth_head,
    )


def test_depth_head_appends_one_channel_output_at_input_resolution() -> None:
    model = _build_model(use_depth_head=True)
    model.eval()
    x = torch.randn(2, 4, 64, 96)
    with torch.no_grad():
        outputs = model(x)

    assert len(outputs) == 5  # main, aux16, aux32, boundary8, depth
    depth_pred = outputs[-1]
    assert depth_pred.shape == (2, 1, 64, 96)
    for logits in outputs[:3]:
        assert logits.shape == (2, 3, 64, 96)


def test_depth_head_disabled_keeps_output_arity() -> None:
    model = _build_model(use_depth_head=False)
    model.eval()
    x = torch.randn(1, 4, 64, 96)
    with torch.no_grad():
        outputs = model(x)
    assert len(outputs) == 4  # unchanged legacy contract


def test_masked_depth_l1_ignores_invalid_pixels() -> None:
    criterion = MaskedDepthL1Loss(mean=DEPTH_NORM_MEAN, std=DEPTH_NORM_STD)

    gt_depth = torch.zeros(1, 4, 4)
    labels = torch.zeros(1, 4, 4, dtype=torch.long)
    gt_depth[0, 1, 1] = 0.9
    labels[0, 1, 1] = 1  # the only valid pixel: depth>0 and foreground
    gt_depth[0, 2, 2] = 0.7
    labels[0, 2, 2] = 255  # ignore label -> invalid
    gt_depth[0, 3, 3] = 0.8
    labels[0, 3, 3] = 0  # background -> invalid under foreground_only

    pred = torch.zeros(1, 1, 4, 4)
    pred[0, 0, 1, 1] = 0.5
    base = criterion(pred, gt_depth, labels)

    expected = abs(0.5 - (0.9 - DEPTH_NORM_MEAN) / DEPTH_NORM_STD)
    assert base.item() == pytest.approx(expected, rel=1e-5)

    # perturbing invalid pixels must not change the loss
    perturbed = pred.clone()
    perturbed[0, 0, 0, 0] = 100.0
    perturbed[0, 0, 2, 2] = -50.0
    perturbed[0, 0, 3, 3] = 25.0
    assert criterion(perturbed, gt_depth, labels).item() == pytest.approx(base.item(), rel=1e-6)


def test_masked_depth_l1_foreground_only_toggle() -> None:
    gt_depth = torch.full((1, 2, 2), 1.0)
    labels = torch.zeros(1, 2, 2, dtype=torch.long)  # all background
    pred = torch.zeros(1, 1, 2, 2)

    fg_only = MaskedDepthL1Loss(mean=DEPTH_NORM_MEAN, std=DEPTH_NORM_STD)
    assert fg_only(pred, gt_depth, labels).item() == 0.0

    any_region = MaskedDepthL1Loss(mean=DEPTH_NORM_MEAN, std=DEPTH_NORM_STD, foreground_only=False)
    expected = abs(0.0 - (1.0 - DEPTH_NORM_MEAN) / DEPTH_NORM_STD)
    assert any_region(pred, gt_depth, labels).item() == pytest.approx(expected, rel=1e-5)


def test_masked_depth_l1_no_valid_pixels_gives_zero_loss_with_grad() -> None:
    criterion = MaskedDepthL1Loss(mean=DEPTH_NORM_MEAN, std=DEPTH_NORM_STD)
    pred = torch.randn(1, 1, 4, 4, requires_grad=True)
    gt_depth = torch.zeros(1, 4, 4)  # every pixel invalid (depth==0)
    labels = torch.ones(1, 4, 4, dtype=torch.long)

    loss = criterion(pred, gt_depth, labels)
    assert loss.item() == 0.0
    loss.backward()
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def test_depth_head_config_composes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", "/tmp/staged_rgbd_data_root")

    cfg_default = compose_rgbd_config()
    assert bool(cfg_default.model.depth_head.enabled) is False

    cfg_depth = compose_rgbd_config(["model=stdc2_rgbd_depth"])
    assert bool(cfg_depth.model.depth_head.enabled) is True
    assert float(cfg_depth.model.depth_head.norm_mean) == pytest.approx(DEPTH_NORM_MEAN)
    assert float(cfg_depth.model.depth_head.norm_std) == pytest.approx(DEPTH_NORM_STD)
    assert float(cfg_depth.model.depth_head.loss_weight) > 0
    assert bool(cfg_depth.model.depth_head.foreground_only) is True
