import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from rgbd_seg.manifest import PairManifestError, build_split_manifest


def _write_rgb_rgbd_sample(
    directory: Path,
    basename: str,
    size: tuple[int, int] = (8, 6),
    rgb_value: tuple[int, int, int] = (10, 20, 30),
    depth_value: int = 123,
    mask_values: tuple[int, ...] = (0, 1, 2),
) -> None:
    width, height = size
    rgb = np.full((height, width, 3), rgb_value, dtype=np.uint8)
    depth = np.full((height, width), depth_value, dtype=np.uint16)
    mask = np.tile(
        np.array(mask_values, dtype=np.uint8), (height * width // len(mask_values) + 1,)
    )[: height * width].reshape(height, width)
    Image.fromarray(rgb, mode="RGB").save(directory / f"{basename}_rgb.jpg")
    Image.fromarray(depth).save(directory / f"{basename}_depth.png")
    Image.fromarray(mask, mode="L").save(directory / f"{basename}_ann.png")


def test_build_split_manifest_success(tmp_path: Path) -> None:
    root = tmp_path / "sample_root"
    train_dir = root / "train"
    train_dir.mkdir(parents=True)
    _write_rgb_rgbd_sample(
        train_dir, "sample_a", size=(10, 8), rgb_value=(1, 2, 3), mask_values=(0, 1, 2)
    )
    _write_rgb_rgbd_sample(
        train_dir, "sample_b", size=(10, 8), rgb_value=(4, 5, 6), mask_values=(0, 2)
    )

    output = tmp_path / "train_manifest.jsonl"
    records = build_split_manifest(
        root=root,
        split="train",
        output=output,
        class_values=[0, 1, 2],
    )
    assert len(records) == 2
    assert output.is_file()

    lines = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(lines) == 2
    first = sorted(lines, key=lambda item: item["basename"])[0]
    assert first["width"] == 10
    assert first["height"] == 8
    assert first["rgb_mode"] == "RGB"
    assert first["rgb_dtype"] == "uint8"
    assert first["depth_dtype"] in {"uint16", "uint16"}
    assert first["mask_labels"] == [0, 1, 2]


def test_build_split_manifest_fail_missing_depth(tmp_path: Path) -> None:
    root = tmp_path / "missing_depth"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_rgb_rgbd_sample(split_dir, "sample_x", size=(10, 8))
    (split_dir / "sample_x_depth.png").unlink()

    with pytest.raises(PairManifestError, match="missing depth file"):
        build_split_manifest(root=root, split="train", output=tmp_path / "out.jsonl")


def test_build_split_manifest_fail_duplicate_basename(tmp_path: Path) -> None:
    root = tmp_path / "duplicate"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    nested = split_dir / "alias"
    nested.mkdir()
    _write_rgb_rgbd_sample(split_dir, "sample_same", size=(10, 8))
    _write_rgb_rgbd_sample(nested, "sample_same", size=(10, 8))

    with pytest.raises(PairManifestError, match="ambiguous basename"):
        build_split_manifest(root=root, split="train", output=tmp_path / "out.jsonl")

    # Provide clean data and ensure unknown label is still detected
    (nested / "sample_same_rgb.jpg").unlink()
    (nested / "sample_same_depth.png").unlink()
    (nested / "sample_same_ann.png").unlink()
    _write_rgb_rgbd_sample(nested, "sample_other", size=(10, 8), mask_values=(9, 9))
    with pytest.raises(PairManifestError, match="unknown mask labels"):
        build_split_manifest(
            root=root, split="train", output=tmp_path / "out_unknown.jsonl", class_values=[0, 1, 2]
        )


def test_build_split_manifest_fail_unknown_mask_label(tmp_path: Path) -> None:
    root = tmp_path / "unknown"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_rgb_rgbd_sample(split_dir, "sample_bad", size=(10, 8), mask_values=(0, 5))

    with pytest.raises(PairManifestError, match="unknown mask labels"):
        build_split_manifest(root=root, split="train", output=tmp_path / "out.jsonl")


def test_build_split_manifest_fail_size_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "size_mismatch"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_rgb_rgbd_sample(split_dir, "sample_bad", size=(10, 8), depth_value=1)
    _write_rgb_rgbd_sample(split_dir, "sample_depth", size=(5, 4), rgb_value=(4, 5, 6))
    (split_dir / "sample_depth_depth.png").rename(split_dir / "sample_bad_depth.png")
    (split_dir / "sample_depth_ann.png").rename(split_dir / "sample_bad_ann.png")

    with pytest.raises(PairManifestError, match="size mismatch"):
        build_split_manifest(root=root, split="train", output=tmp_path / "out.jsonl")
