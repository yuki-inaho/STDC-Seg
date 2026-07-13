from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from rgbd_seg.losses import SkeletonBCEDiceLoss, SkeletonDepthL1Loss
from rgbd_seg.trainer import build_rgbd_model
from tools.train_rgbd import compose_rgbd_config

DEPTH_NORM_MEAN = 0.8525
DEPTH_NORM_STD = 0.2744


def _build_model(*, use_skeleton_head: bool, use_depth_head: bool) -> torch.nn.Module:
    torch.manual_seed(0)
    return build_rgbd_model(
        backbone="STDCNet813",
        n_classes=3,
        in_channels=4,
        use_boundary_8=True,
        use_depth_head=use_depth_head,
        use_skeleton_head=use_skeleton_head,
    )


def test_skeleton_head_output_order_keeps_depth_last() -> None:
    model = _build_model(use_skeleton_head=True, use_depth_head=True)
    model.eval()
    x = torch.randn(2, 4, 64, 96)
    with torch.no_grad():
        outputs = model(x)

    # main, aux16, aux32, boundary8, skeleton, depth
    assert len(outputs) == 6
    skeleton_pred = outputs[-2]
    depth_pred = outputs[-1]
    assert skeleton_pred.shape == (2, 1, 64, 96)
    assert depth_pred.shape == (2, 1, 64, 96)


def test_skeleton_head_alone_appends_single_channel() -> None:
    model = _build_model(use_skeleton_head=True, use_depth_head=False)
    model.eval()
    x = torch.randn(1, 4, 64, 96)
    with torch.no_grad():
        outputs = model(x)
    assert len(outputs) == 5
    assert outputs[-1].shape == (1, 1, 64, 96)


def test_skeleton_bce_dice_prefers_matching_prediction() -> None:
    criterion = SkeletonBCEDiceLoss()
    target = torch.zeros(1, 8, 8)
    target[0, 4, 2:6] = 1.0  # sparse skeleton line

    good = torch.full((1, 1, 8, 8), -8.0)
    good[0, 0, 4, 2:6] = 8.0
    bad = torch.full((1, 1, 8, 8), -8.0)

    loss_good = criterion(good, target)
    loss_bad = criterion(bad, target)
    assert loss_good.item() < loss_bad.item()
    assert torch.isfinite(loss_good) and torch.isfinite(loss_bad)


def test_skeleton_bce_dice_empty_target_is_finite_with_grad() -> None:
    criterion = SkeletonBCEDiceLoss()
    pred = torch.randn(1, 1, 8, 8, requires_grad=True)
    target = torch.zeros(1, 8, 8)
    loss = criterion(pred, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_skeleton_depth_l1_uses_only_gt_pixels() -> None:
    criterion = SkeletonDepthL1Loss(mean=DEPTH_NORM_MEAN, std=DEPTH_NORM_STD)
    gt = torch.zeros(1, 4, 4)
    gt[0, 1, 1] = 0.9  # only supervised pixel

    pred = torch.zeros(1, 1, 4, 4)
    pred[0, 0, 1, 1] = 0.25
    base = criterion(pred, gt)
    expected = abs(0.25 - (0.9 - DEPTH_NORM_MEAN) / DEPTH_NORM_STD)
    assert base.item() == pytest.approx(expected, rel=1e-5)

    perturbed = pred.clone()
    perturbed[0, 0, 0, 0] = 55.0  # gt==0 there -> must not affect loss
    assert criterion(perturbed, gt).item() == pytest.approx(base.item(), rel=1e-6)

    empty = criterion(pred, torch.zeros(1, 4, 4))
    assert empty.item() == 0.0


def test_skeleton_head_config_composes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", "/tmp/staged_rgbd_data_root")

    cfg_default = compose_rgbd_config()
    assert bool(cfg_default.model.skeleton_head.enabled) is False

    cfg_geom = compose_rgbd_config(["model=stdc2_rgbd_geom"])
    assert bool(cfg_geom.model.skeleton_head.enabled) is True
    assert bool(cfg_geom.model.depth_head.enabled) is True
    assert float(cfg_geom.model.skeleton_head.loss_weight) > 0
    assert float(cfg_geom.model.skeleton_head.depth_loss_weight) > 0


def _write_geometry_sample(root: Path, split: str, basename: str, size=(16, 12)) -> None:
    width, height = size
    skel_dir = root / split / "skeleton"
    sdep_dir = root / split / "skeleton_depth"
    skel_dir.mkdir(parents=True, exist_ok=True)
    sdep_dir.mkdir(parents=True, exist_ok=True)
    skel = np.zeros((height, width), dtype=np.uint8)
    skel[height // 2, 2 : width - 2] = 255
    sdep = np.zeros((height, width), dtype=np.uint16)
    sdep[height // 2, 2 : width - 2] = 850  # mm
    Image.fromarray(skel, mode="L").save(skel_dir / f"{basename}_skel.png")
    Image.fromarray(sdep).save(sdep_dir / f"{basename}_skeldepth.png")


def test_geometry_dataset_returns_aligned_extras(tmp_path: Path) -> None:
    from rgbd_seg.data import RGBDDataset
    from rgbd_seg.skeleton_data import RGBDGeometryDataset

    width, height = 16, 12
    data_root = tmp_path / "data"
    (data_root / "train").mkdir(parents=True)
    records = []
    for index in range(2):
        basename = f"train_{index}"
        rgb = np.full((height, width, 3), 30 + index, dtype=np.uint8)
        depth = np.full((height, width), 900, dtype=np.uint16)
        mask = np.full((height, width), 1, dtype=np.uint8)
        Image.fromarray(rgb, mode="RGB").save(data_root / "train" / f"{basename}_rgb.jpg")
        Image.fromarray(depth).save(data_root / "train" / f"{basename}_depth.png")
        Image.fromarray(mask, mode="L").save(data_root / "train" / f"{basename}_ann.png")
        records.append(
            {
                "split": "train",
                "basename": basename,
                "rgb_relative_path": f"train/{basename}_rgb.jpg",
                "depth_relative_path": f"train/{basename}_depth.png",
                "mask_relative_path": f"train/{basename}_ann.png",
                "width": width,
                "height": height,
                "rgb_mode": "RGB",
                "rgb_dtype": "uint8",
                "depth_dtype": "uint16",
                "mask_dtype": "uint8",
                "mask_labels": [1],
            }
        )
        _write_geometry_sample(tmp_path / "geom", "train", basename, size=(width, height))

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )

    base = RGBDDataset(
        root=data_root,
        split="train",
        manifest=manifest,
        depth_scale=0.001,
        class_values=[0, 1, 2],
    )
    dataset = RGBDGeometryDataset(base, geometry_root=tmp_path / "geom", depth_scale=0.001)

    assert len(dataset) == 2
    rgb, depth, mask, skel, sdep = dataset[0]
    assert skel.shape == (height, width)
    assert sdep.shape == (height, width)
    assert skel.dtype == np.float32 and set(np.unique(skel)).issubset({0.0, 1.0})
    assert sdep.dtype == np.float32
    row = height // 2
    assert skel[row, 3] == 1.0
    assert sdep[row, 3] == pytest.approx(0.85, rel=1e-6)  # metres


def test_geometry_dataset_missing_file_fails_closed(tmp_path: Path) -> None:
    from rgbd_seg.data import RGBDDataset
    from rgbd_seg.skeleton_data import RGBDGeometryDataset

    width, height = 16, 12
    data_root = tmp_path / "data"
    (data_root / "train").mkdir(parents=True)
    basename = "train_0"
    Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8), mode="RGB").save(
        data_root / "train" / f"{basename}_rgb.jpg"
    )
    Image.fromarray(np.full((height, width), 900, dtype=np.uint16)).save(
        data_root / "train" / f"{basename}_depth.png"
    )
    Image.fromarray(np.ones((height, width), dtype=np.uint8), mode="L").save(
        data_root / "train" / f"{basename}_ann.png"
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "split": "train",
                "basename": basename,
                "rgb_relative_path": f"train/{basename}_rgb.jpg",
                "depth_relative_path": f"train/{basename}_depth.png",
                "mask_relative_path": f"train/{basename}_ann.png",
                "width": width,
                "height": height,
                "rgb_mode": "RGB",
                "rgb_dtype": "uint8",
                "depth_dtype": "uint16",
                "mask_dtype": "uint8",
                "mask_labels": [1],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    base = RGBDDataset(
        root=data_root,
        split="train",
        manifest=manifest,
        depth_scale=0.001,
        class_values=[0, 1, 2],
    )
    # Missing geometry root fails closed at construction time.
    with pytest.raises(FileNotFoundError):
        RGBDGeometryDataset(base, geometry_root=tmp_path / "geom_missing", depth_scale=0.001)

    # An existing root with a missing per-sample file fails closed at access time.
    empty_root = tmp_path / "geom_empty"
    (empty_root / "train" / "skeleton").mkdir(parents=True)
    (empty_root / "train" / "skeleton_depth").mkdir(parents=True)
    dataset = RGBDGeometryDataset(base, geometry_root=empty_root, depth_scale=0.001)
    with pytest.raises(FileNotFoundError):
        _ = dataset[0]
