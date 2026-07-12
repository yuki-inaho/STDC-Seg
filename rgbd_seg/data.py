from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .manifest import DatasetPairSuffixes, DEFAULT_SUFFIXES, PairManifestError, read_manifest


class RGBDDataset(Dataset):
    """Native RGB-D dataset using explicit manifest pairing contract."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        manifest: str | Path,
        suffixes: DatasetPairSuffixes | Sequence[str] | None = None,
        depth_scale: float = 1.0,
        class_values: Sequence[int] = (0, 1, 2),
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.depth_scale = float(depth_scale)
        self.class_values = set(int(v) for v in class_values)
        self._suffixes = _resolve_suffixes(suffixes)

        if not self.root.is_dir():
            raise FileNotFoundError(f"root directory not found: {self.root}")

        if manifest is None:
            raise ValueError("manifest is required for pairing validation")

        manifest_records = read_manifest(manifest)
        self._samples: list[tuple[Path, Path, Path, str]] = []

        for record in manifest_records:
            self._append_record(record)

        if not self._samples:
            raise PairManifestError(f"manifest has no valid records for split '{split}'")

    def _append_record(self, record: dict) -> None:
        if record.get("split") != self.split:
            return

        rgb_path = _safe_path(self.root, record.get("rgb_relative_path"))
        depth_path = _safe_path(self.root, record.get("depth_relative_path"))
        mask_path = _safe_path(self.root, record.get("mask_relative_path"))

        if record.get("basename") is None:
            raise PairManifestError("missing basename in manifest record")

        _validate_manifest_metadata(record, self.class_values)

        basename = str(record["basename"])
        rgb_stem = _strip_suffix(rgb_path.name, self._suffixes.rgb)
        depth_stem = _strip_suffix(depth_path.name, self._suffixes.depth)
        mask_stem = _strip_suffix(mask_path.name, self._suffixes.mask)

        missing = [path for path in (rgb_path, depth_path, mask_path) if not path.is_file()]
        if missing:
            raise PairManifestError(f"missing file in manifest: {[str(path) for path in missing]}")

        if None in (rgb_stem, depth_stem, mask_stem):
            raise PairManifestError(
                f"cannot derive basename for '{record.get('rgb_relative_path')}', "
                f"'{record.get('depth_relative_path')}', '{record.get('mask_relative_path')}'"
            )

        if basename != rgb_stem or basename != depth_stem or basename != mask_stem:
            raise PairManifestError(
                f"basename mismatch for split '{self.split}' record '{basename}'"
            )

        self._samples.append((rgb_path, depth_path, mask_path, basename))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgb_path, depth_path, mask_path, _ = self._samples[index]
        rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise PairManifestError(f"invalid RGB shape at '{rgb_path}': {rgb.shape}")
        rgb_bgr = rgb[:, :, ::-1].copy()

        depth_raw = np.array(Image.open(depth_path))
        if depth_raw.ndim != 2:
            raise PairManifestError(f"invalid depth shape at '{depth_path}': {depth_raw.shape}")
        if depth_raw.dtype != np.uint16:
            raise PairManifestError(
                f"depth dtype must be uint16 at '{depth_path}', got {depth_raw.dtype}"
            )

        mask = np.array(Image.open(mask_path))
        if mask.ndim != 2:
            raise PairManifestError(f"invalid mask shape at '{mask_path}': {mask.shape}")
        if mask.dtype == np.bool_:
            raise PairManifestError(f"mask dtype must not be bool at '{mask_path}'")

        if not self.class_values:
            raise PairManifestError("class_values must not be empty")

        invalid = sorted({int(v) for v in np.unique(mask).tolist()} - self.class_values)
        if invalid:
            raise PairManifestError(
                f"invalid mask label(s) in '{mask_path}': {invalid} not in {sorted(self.class_values)}"
            )

        depth = depth_raw.astype(np.float32) * self.depth_scale
        return rgb_bgr, depth, mask.astype(np.int64)


def _resolve_suffixes(suffixes: DatasetPairSuffixes | Sequence[str] | None) -> DatasetPairSuffixes:
    if suffixes is None:
        return DEFAULT_SUFFIXES
    if isinstance(suffixes, DatasetPairSuffixes):
        return suffixes
    if len(suffixes) != 3:
        raise ValueError("suffixes must contain rgb/depth/mask entries")
    return DatasetPairSuffixes(*suffixes)


def _safe_path(root: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise PairManifestError(f"manifest path is not a string: {value!r}")
    relative = Path(value)
    if relative.is_absolute():
        raise PairManifestError(f"manifest path must be relative: {value!r}")
    root_resolved = root.resolve()
    path = (root_resolved / relative).resolve()
    try:
        path.relative_to(root_resolved)
    except ValueError as exc:
        raise PairManifestError(f"manifest path escapes root: {value!r}") from exc
    return path


def _validate_manifest_metadata(record: dict, class_values: set[int]) -> None:
    width = record.get("width")
    height = record.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise PairManifestError(f"invalid manifest dimensions: {width!r}x{height!r}")
    if record.get("rgb_dtype") != "uint8" or record.get("rgb_mode") != "RGB":
        raise PairManifestError("manifest RGB metadata must be RGB/uint8")
    if record.get("depth_dtype") != "uint16":
        raise PairManifestError("manifest depth metadata must be uint16")
    if record.get("mask_dtype") != "uint8":
        raise PairManifestError("manifest mask metadata must be uint8")
    labels = record.get("mask_labels")
    if not isinstance(labels, list) or not all(isinstance(value, int) for value in labels):
        raise PairManifestError("manifest mask_labels must be a list of integers")
    invalid = sorted(set(labels) - class_values)
    if invalid:
        raise PairManifestError(f"manifest mask labels are invalid: {invalid}")


def _strip_suffix(name: str, suffix: str) -> str | None:
    if not name.endswith(suffix):
        return None
    return name[: -len(suffix)]
