import numpy as np
import torch
import torch.nn.functional as F

from rgbd_seg.augment import RGBDTransform


def test_rgbd_augment_shapes_and_reproducibility() -> None:
    transform = RGBDTransform(
        output_size=(512, 736),
        flip_prob=0.0,
        rgb_brightness_range=(0.9, 1.1),
        depth_offset_range=(0.0, 0.0),
    )
    rgb = np.full((8, 10, 3), 100, dtype=np.uint8)
    depth = np.full((8, 10), 5.0, dtype=np.float32)
    mask = np.zeros((8, 10), dtype=np.int64)
    mask[3, 4] = 2

    out1, mask1, params1 = transform(rgb, depth, mask, seed=7)
    out2, mask2, params2 = transform(rgb, depth, mask, seed=7)
    assert out1.shape == (4, 512, 736)
    assert out1.dtype == torch.float32
    assert mask1.dtype == torch.long
    assert mask1.shape == (512, 736)
    assert torch.equal(out1, out2)
    assert torch.equal(mask1, mask2)
    assert params1 == params2


def test_rgbd_augment_geometry_shared_and_marker_alignment() -> None:
    transform = RGBDTransform(
        output_size=(64, 64),
        flip_prob=1.0,
        rgb_brightness_range=(1.0, 1.0),
        depth_offset_range=(0.0, 0.0),
    )
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    depth = np.zeros((8, 8), dtype=np.float32)
    mask = np.zeros((8, 8), dtype=np.int64)

    rgb[1, 2, :] = [10, 20, 30]
    depth[1, 2] = 11.0
    mask[1, 2] = 1

    out, out_mask, params = transform(rgb, depth, mask, seed=42)
    out_depth = out[3]
    depth_area = out_depth > 0
    mask_area = out_mask == 1
    assert params.do_horizontal_flip is True
    assert torch.equal(depth_area, mask_area)
    assert out.shape == (4, 64, 64)


def test_rgbd_augment_depth_not_color_transformed() -> None:
    transform = RGBDTransform(
        output_size=(16, 16),
        flip_prob=0.0,
        rgb_brightness_range=(2.0, 2.0),
        depth_offset_range=(-0.5, -0.5),
    )
    rgb = np.full((8, 8, 3), 10, dtype=np.uint8)
    depth = np.arange(64, dtype=np.float32).reshape(8, 8)
    mask = np.zeros((8, 8), dtype=np.int64)
    mask[2:4, 2:4] = 2

    out, _, _ = transform(rgb, depth, mask, seed=2026)
    out_depth = out[3]
    expected_depth = (
        F.interpolate(
            torch.from_numpy(depth).unsqueeze(0).unsqueeze(0),
            size=(16, 16),
            mode="nearest",
        )
        .squeeze(0)
        .squeeze(0)
    )
    expected_depth = torch.clamp(expected_depth - 0.5, min=0.0)
    assert torch.equal(out_depth.cpu(), expected_depth)


def test_rgb_resize_is_bilinear_while_depth_and_mask_are_nearest() -> None:
    transform = RGBDTransform(
        output_size=(4, 4),
        flip_prob=0.0,
        bgr_mean=(0.0, 0.0, 0.0),
        bgr_std=(1.0, 1.0, 1.0),
        rgb_brightness_range=(1.0, 1.0),
        depth_offset_range=(0.0, 0.0),
    )
    rgb = np.array(
        [
            [[0, 10, 20], [30, 40, 50]],
            [[60, 70, 80], [90, 100, 110]],
        ],
        dtype=np.uint8,
    )
    depth = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mask = np.array([[0, 1], [2, 1]], dtype=np.int64)

    out, out_mask, _ = transform(rgb, depth, mask, seed=3)
    expected_rgb = F.interpolate(
        torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float(),
        size=(4, 4),
        mode="bilinear",
        align_corners=False,
        antialias=False,
    ).squeeze(0)
    expected_depth = (
        F.interpolate(
            torch.from_numpy(depth).unsqueeze(0).unsqueeze(0),
            size=(4, 4),
            mode="nearest",
        )
        .squeeze(0)
        .squeeze(0)
    )
    expected_mask = (
        F.interpolate(
            torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0),
            size=(4, 4),
            mode="nearest",
        )
        .squeeze(0)
        .squeeze(0)
        .long()
    )

    assert torch.equal(out[:3], expected_rgb)
    assert torch.equal(out[3], expected_depth)
    assert torch.equal(out_mask, expected_mask)


def test_rgbd_augment_mask_classes_preserved() -> None:
    transform = RGBDTransform(
        output_size=(32, 32),
        flip_prob=0.0,
        rgb_brightness_range=(1.0, 1.0),
        depth_offset_range=(0.0, 0.0),
    )
    rgb = np.full((16, 16, 3), 127, dtype=np.uint8)
    depth = np.zeros((16, 16), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=np.int64)
    mask[0:3, 0:3] = 1
    mask[6:9, 6:9] = 2

    _, out_mask, _ = transform(rgb, depth, mask, seed=11)
    assert set(torch.unique(out_mask).tolist()) <= {0, 1, 2}
