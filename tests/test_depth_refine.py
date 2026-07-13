from __future__ import annotations

import pytest
import torch

from models.model_stages import DepthRefinement, build_refine_bin_values
from rgbd_seg.losses import BinnedResidualLoss, DepthCurvatureLoss
from rgbd_seg.trainer import build_rgbd_model
from tools.train_rgbd import compose_rgbd_config


# ---------------------------------------------------------------------------
# Phase A: curvature (second-difference) penalty
# ---------------------------------------------------------------------------


def test_curvature_loss_zero_for_linear_ramp() -> None:
    criterion = DepthCurvatureLoss(delta=0.01)
    # linear ramp has zero second difference everywhere
    ramp = torch.linspace(0, 1, 16).view(1, 1, 1, 16).expand(1, 1, 8, 16).contiguous()
    support = torch.ones(1, 8, 16)
    assert criterion(ramp, support).item() == pytest.approx(0.0, abs=1e-6)


def test_curvature_loss_penalises_spike_inside_band_only() -> None:
    criterion = DepthCurvatureLoss(delta=0.01, dilate=1)
    depth = torch.zeros(1, 1, 9, 9)
    support = torch.zeros(1, 9, 9)
    support[0, 4, :] = 1.0  # horizontal skeleton line

    spike_on = depth.clone()
    spike_on[0, 0, 4, 4] = 1.0  # spike on the skeleton
    loss_on = criterion(spike_on, support)

    spike_off = depth.clone()
    spike_off[0, 0, 0, 0] = 1.0  # spike far outside the band
    loss_off = criterion(spike_off, support)

    assert loss_on.item() > 0.0
    assert loss_off.item() == pytest.approx(0.0, abs=1e-8)


def test_curvature_loss_no_support_gives_zero_with_grad() -> None:
    criterion = DepthCurvatureLoss(delta=0.01)
    pred = torch.randn(1, 1, 8, 8, requires_grad=True)
    loss = criterion(pred, torch.zeros(1, 8, 8))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# Phase B: FDR-style refinement
# ---------------------------------------------------------------------------


def test_refine_bin_values_symmetric_monotonic_fine_near_zero() -> None:
    bins = build_refine_bin_values(bins=17, value_range=0.5, growth=1.6)
    assert bins.shape == (17,)
    assert bins[8].item() == pytest.approx(0.0)
    assert torch.allclose(bins, -bins.flip(0))
    diffs = bins.diff()
    assert (diffs > 0).all()
    # non-uniform: spacing near the centre is finer than at the edges
    assert diffs[8].item() < diffs[-1].item()
    assert bins[-1].item() == pytest.approx(0.5)


def test_depth_refinement_module_shapes_and_logit_accumulation() -> None:
    torch.manual_seed(0)
    module = DepthRefinement(in_chan=32, stages=2, bins=9, value_range=0.5, mid_chan=16)
    feat = torch.randn(2, 32, 8, 12)
    d0 = torch.randn(2, 1, 64, 96)
    skel = torch.randn(2, 1, 64, 96)

    stages = module(feat, d0, skel)
    assert len(stages) == 2
    for depth_full, logits_low in stages:
        assert depth_full.shape == (2, 1, 64, 96)
        assert logits_low.shape == (2, 9, 8, 12)
    # residual must stay within the representable range
    residual = (stages[-1][0] - d0).abs()
    assert float(residual.max()) <= 0.5 + 1e-5


def test_model_output_order_with_refinement() -> None:
    torch.manual_seed(0)
    model = build_rgbd_model(
        backbone="STDCNet813",
        n_classes=3,
        in_channels=4,
        use_boundary_8=True,
        use_depth_head=True,
        use_skeleton_head=True,
        use_depth_refine=True,
        refine_stages=2,
        refine_bins=9,
    )
    model.eval()
    x = torch.randn(1, 4, 64, 96)
    with torch.no_grad():
        outputs = model(x)

    # main, aux16, aux32, boundary8, skeleton, d0, logits1, d1, logits2, d2
    assert len(outputs) == 10
    assert outputs[4].shape == (1, 1, 64, 96)  # skeleton
    assert outputs[5].shape == (1, 1, 64, 96)  # coarse depth d0
    assert outputs[6].shape[1] == 9  # stage-1 logits
    assert outputs[-1].shape == (1, 1, 64, 96)  # refined depth is LAST


def test_binned_residual_loss_prefers_correct_bin() -> None:
    bins = build_refine_bin_values(bins=9, value_range=0.5, growth=1.6)
    criterion = BinnedResidualLoss(bin_values=bins)

    target_residual = torch.full((1, 4, 4), float(bins[6]))  # exactly on bin 6
    support = torch.ones(1, 4, 4, dtype=torch.bool)

    good = torch.full((1, 9, 4, 4), -8.0)
    good[:, 6] = 8.0
    bad = torch.full((1, 9, 4, 4), -8.0)
    bad[:, 2] = 8.0

    assert (
        criterion(good, target_residual, support).item()
        < criterion(bad, target_residual, support).item()
    )


def test_binned_residual_loss_interpolates_between_bins() -> None:
    bins = build_refine_bin_values(bins=9, value_range=0.5, growth=1.6)
    criterion = BinnedResidualLoss(bin_values=bins)
    # halfway between bins 5 and 6 -> both target weights 0.5
    mid = 0.5 * (bins[5] + bins[6])
    target = torch.full((1, 2, 2), float(mid))
    support = torch.ones(1, 2, 2, dtype=torch.bool)

    both = torch.full((1, 9, 2, 2), -8.0)
    both[:, 5] = 4.0
    both[:, 6] = 4.0
    single = torch.full((1, 9, 2, 2), -8.0)
    single[:, 5] = 8.0

    assert criterion(both, target, support).item() < criterion(single, target, support).item()


def test_binned_residual_loss_empty_support_zero_with_grad() -> None:
    bins = build_refine_bin_values(bins=9, value_range=0.5, growth=1.6)
    criterion = BinnedResidualLoss(bin_values=bins)
    logits = torch.randn(1, 9, 4, 4, requires_grad=True)
    loss = criterion(logits, torch.zeros(1, 4, 4), torch.zeros(1, 4, 4, dtype=torch.bool))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_refine_config_composes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", "/tmp/staged_rgbd_data_root")

    cfg_default = compose_rgbd_config()
    assert bool(cfg_default.model.depth_refine.enabled) is False

    cfg_refine = compose_rgbd_config(["model=stdc2_rgbd_geom_refine"])
    assert bool(cfg_refine.model.depth_refine.enabled) is True
    assert int(cfg_refine.model.depth_refine.stages) == 2
    assert int(cfg_refine.model.depth_refine.bins) == 17
    assert float(cfg_refine.model.depth_refine.value_range) > 0
    assert bool(cfg_refine.model.skeleton_head.enabled) is True
    assert bool(cfg_refine.model.depth_head.enabled) is True
