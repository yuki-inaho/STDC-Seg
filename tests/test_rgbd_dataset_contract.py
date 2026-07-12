import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from rgbd_seg.data import RGBDDataset
from rgbd_seg.manifest import PairManifestError, write_manifest_records


def _write_image_pair(
    root: Path,
    basename: str,
    split: str = "train",
    size: tuple[int, int] = (10, 8),
    rgb_value: tuple[int, int, int] = (1, 2, 3),
    depth_value: int = 100,
    depth_dtype=np.uint16,
    mask_value: int = 1,
) -> tuple[Path, Path, Path]:
    split_root = root / split
    split_root.mkdir(parents=True, exist_ok=True)
    width, height = size
    rgb = np.full((height, width, 3), rgb_value, dtype=np.uint8)
    depth = np.full((height, width), depth_value, dtype=depth_dtype)
    mask = np.full((height, width), mask_value, dtype=np.uint8)
    rgb_path = split_root / f"{basename}_rgb.jpg"
    depth_path = split_root / f"{basename}_depth.png"
    mask_path = split_root / f"{basename}_ann.png"
    Image.fromarray(rgb, "RGB").save(rgb_path)
    Image.fromarray(depth).save(depth_path)
    Image.fromarray(mask, "L").save(mask_path)
    return rgb_path, depth_path, mask_path


def _write_manifest(tmp_path: Path, split: str, records: list[dict]) -> Path:
    path = tmp_path / "manifest.jsonl"
    write_manifest_records(records, path)
    return path


def test_rgbd_dataset_loads_with_expected_contract(tmp_path: Path) -> None:
    root = tmp_path / "data"
    rgb, depth, mask = _write_image_pair(root, "sample_ok", split="train", depth_value=10)
    records = [
        {
            "split": "train",
            "basename": "sample_ok",
            "rgb_relative_path": str(rgb.relative_to(root)),
            "depth_relative_path": str(depth.relative_to(root)),
            "mask_relative_path": str(mask.relative_to(root)),
            "width": 10,
            "height": 8,
            "rgb_mode": "RGB",
            "rgb_dtype": "uint8",
            "depth_dtype": "uint16",
            "mask_dtype": "uint8",
            "mask_labels": [1],
        }
    ]
    manifest = _write_manifest(tmp_path, "train", records)

    dataset = RGBDDataset(
        root=root,
        split="train",
        manifest=manifest,
        depth_scale=0.01,
        class_values=[0, 1, 2],
    )
    rgb_out, depth_out, mask_out = dataset[0]

    assert rgb_out.shape == (8, 10, 3)
    assert rgb_out.dtype == np.uint8
    assert depth_out.shape == (8, 10)
    assert depth_out.dtype == np.float32
    assert np.isclose(depth_out[0, 0], np.float32(10 * 0.01))
    assert mask_out.shape == (8, 10)
    assert mask_out.dtype == np.int64


def test_rgbd_dataset_missing_depth_raises(tmp_path: Path) -> None:
    root = tmp_path / "data"
    rgb, _, mask = _write_image_pair(root, "sample_missing", split="train", depth_value=10)
    depth = root / "train" / "sample_missing_depth.png"
    depth.unlink()
    records = [
        {
            "split": "train",
            "basename": "sample_missing",
            "rgb_relative_path": str(rgb.relative_to(root)),
            "depth_relative_path": "train/sample_missing_depth.png",
            "mask_relative_path": str(mask.relative_to(root)),
            "width": 10,
            "height": 8,
            "rgb_mode": "RGB",
            "rgb_dtype": "uint8",
            "depth_dtype": "uint16",
            "mask_dtype": "uint8",
            "mask_labels": [1],
        }
    ]
    manifest = _write_manifest(tmp_path, "train", records)

    with pytest.raises(PairManifestError, match="missing file"):
        RGBDDataset(root=root, split="train", manifest=manifest, depth_scale=0.001)


def test_rgbd_dataset_invalid_mask_class_raises(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write_image_pair(root, "sample_bad", split="train", mask_value=99)
    records = [
        {
            "split": "train",
            "basename": "sample_bad",
            "rgb_relative_path": "train/sample_bad_rgb.jpg",
            "depth_relative_path": "train/sample_bad_depth.png",
            "mask_relative_path": "train/sample_bad_ann.png",
            "width": 10,
            "height": 8,
            "rgb_mode": "RGB",
            "rgb_dtype": "uint8",
            "depth_dtype": "uint16",
            "mask_dtype": "uint8",
            "mask_labels": [99],
        }
    ]
    manifest = _write_manifest(tmp_path, "train", records)

    with pytest.raises(PairManifestError, match="manifest mask labels are invalid"):
        RGBDDataset(root=root, split="train", manifest=manifest, class_values=[0, 1, 2])


def test_rgbd_dataset_basename_mismatch_raises(tmp_path: Path) -> None:
    root = tmp_path / "data"
    rgb_path, _, mask_path = _write_image_pair(root, "sample_a", split="train", depth_value=10)
    other_depth = root / "train" / "other_depth.png"
    _write_image_pair(root, "other", split="train", depth_value=10)
    other_depth = root / "train" / "other_depth.png"

    records = [
        {
            "split": "train",
            "basename": "sample_a",
            "rgb_relative_path": str(rgb_path.relative_to(root)),
            "depth_relative_path": str(other_depth.relative_to(root)),
            "mask_relative_path": str(mask_path.relative_to(root)),
            "width": 10,
            "height": 8,
            "rgb_mode": "RGB",
            "rgb_dtype": "uint8",
            "depth_dtype": "uint16",
            "mask_dtype": "uint8",
            "mask_labels": [1],
        }
    ]
    manifest = _write_manifest(tmp_path, "train", records)

    with pytest.raises(PairManifestError, match="basename mismatch"):
        RGBDDataset(root=root, split="train", manifest=manifest)


def test_rgbd_dataset_depth_scale(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _write_image_pair(root, "sample_scale", split="train", depth_value=25)
    records = [
        {
            "split": "train",
            "basename": "sample_scale",
            "rgb_relative_path": "train/sample_scale_rgb.jpg",
            "depth_relative_path": "train/sample_scale_depth.png",
            "mask_relative_path": "train/sample_scale_ann.png",
            "width": 10,
            "height": 8,
            "rgb_mode": "RGB",
            "rgb_dtype": "uint8",
            "depth_dtype": "uint16",
            "mask_dtype": "uint8",
            "mask_labels": [1],
        }
    ]
    manifest = _write_manifest(tmp_path, "train", records)
    dataset = RGBDDataset(
        root=root,
        split="train",
        manifest=manifest,
        depth_scale=0.001,
    )
    _, depth_out, _ = dataset[0]
    assert np.isclose(depth_out[0, 0], 0.025)


@pytest.mark.parametrize("relative_path", ["/outside/file.jpg", "../outside/file.jpg"])
def test_rgbd_dataset_rejects_manifest_path_escape(tmp_path: Path, relative_path: str) -> None:
    root = tmp_path / "path_escape"
    _write_image_pair(root, "sample_escape", split="train")
    manifest = root / "manifest.jsonl"
    record = {
        "split": "train",
        "basename": "sample_escape",
        "rgb_relative_path": relative_path,
        "depth_relative_path": "train/sample_escape_depth.png",
        "mask_relative_path": "train/sample_escape_ann.png",
        "width": 10,
        "height": 8,
        "rgb_mode": "RGB",
        "rgb_dtype": "uint8",
        "depth_dtype": "uint16",
        "mask_dtype": "uint8",
        "mask_labels": [0, 1, 2],
    }
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(PairManifestError, match="must be relative|escapes root"):
        RGBDDataset(root=root, split="train", manifest=manifest)


def test_rgbd_dataset_rejects_invalid_manifest_metadata(tmp_path: Path) -> None:
    root = tmp_path / "invalid_metadata"
    _write_image_pair(root, "sample_metadata", split="train")
    manifest = root / "manifest.jsonl"
    record = {
        "split": "train",
        "basename": "sample_metadata",
        "rgb_relative_path": "train/sample_metadata_rgb.jpg",
        "depth_relative_path": "train/sample_metadata_depth.png",
        "mask_relative_path": "train/sample_metadata_ann.png",
        "width": 10,
        "height": 8,
        "rgb_mode": "RGB",
        "rgb_dtype": "uint8",
        "depth_dtype": "float32",
        "mask_dtype": "uint8",
        "mask_labels": [0, 1, 2],
    }
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(PairManifestError, match="depth metadata"):
        RGBDDataset(root=root, split="train", manifest=manifest)


def test_rgbd_dataset_rejects_invalid_mask_dtype_metadata(tmp_path: Path) -> None:
    root = tmp_path / "invalid_mask_metadata"
    _write_image_pair(root, "sample_mask_metadata", split="train")
    manifest = root / "manifest.jsonl"
    record = {
        "split": "train",
        "basename": "sample_mask_metadata",
        "rgb_relative_path": "train/sample_mask_metadata_rgb.jpg",
        "depth_relative_path": "train/sample_mask_metadata_depth.png",
        "mask_relative_path": "train/sample_mask_metadata_ann.png",
        "width": 10,
        "height": 8,
        "rgb_mode": "RGB",
        "rgb_dtype": "uint8",
        "depth_dtype": "uint16",
        "mask_dtype": "int64",
        "mask_labels": [0, 1, 2],
    }
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(PairManifestError, match="mask metadata"):
        RGBDDataset(root=root, split="train", manifest=manifest)
