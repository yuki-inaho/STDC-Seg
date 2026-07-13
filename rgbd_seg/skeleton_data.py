"""Dataset wrapper that pairs RGB-D samples with skeleton geometry ground truth.

The geometry root mirrors the dataset split layout:

    <geometry_root>/<split>/skeleton/<basename>_skel.png          uint8 0/255
    <geometry_root>/<split>/skeleton_depth/<basename>_skeldepth.png  uint16 mm

Loading is fail-closed: a missing geometry file for an existing sample raises
instead of silently substituting zeros.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .data import RGBDDataset

SKELETON_SUFFIX = "_skel.png"
SKELETON_DEPTH_SUFFIX = "_skeldepth.png"


class RGBDGeometryDataset(Dataset):
    """Wraps :class:`RGBDDataset`, appending skeleton mask and skeleton depth.

    Items are ``(rgb, depth, mask, skeleton, skeleton_depth)`` where
    ``skeleton`` is float32 in {0, 1} and ``skeleton_depth`` is float32 metres
    (reference depth scaled like the input depth; 0 = unsupervised pixel).
    """

    def __init__(
        self,
        base: RGBDDataset,
        *,
        geometry_root: str | Path,
        depth_scale: float,
    ) -> None:
        root = Path(geometry_root)
        if not root.is_dir():
            raise FileNotFoundError(f"geometry root not found: {root}")
        if depth_scale <= 0:
            raise ValueError("depth_scale must be positive")
        split = getattr(base, "split", None)
        if not split:
            raise ValueError("base dataset must expose a split name")
        self._base = base
        self._skeleton_dir = root / str(split) / "skeleton"
        self._skeleton_depth_dir = root / str(split) / "skeleton_depth"
        self._depth_scale = float(depth_scale)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, index: int):
        rgb, depth, mask = self._base[index]
        basename = self._base._samples[index][3]

        skeleton_path = self._skeleton_dir / f"{basename}{SKELETON_SUFFIX}"
        skeleton_depth_path = self._skeleton_depth_dir / f"{basename}{SKELETON_DEPTH_SUFFIX}"
        if not skeleton_path.is_file():
            raise FileNotFoundError(f"skeleton GT missing: {skeleton_path}")
        if not skeleton_depth_path.is_file():
            raise FileNotFoundError(f"skeleton depth GT missing: {skeleton_depth_path}")

        skeleton = (np.asarray(Image.open(skeleton_path)) > 0).astype(np.float32)
        skeleton_depth = (
            np.asarray(Image.open(skeleton_depth_path)).astype(np.float32) * self._depth_scale
        )
        if skeleton.shape != mask.shape or skeleton_depth.shape != mask.shape:
            raise ValueError(f"geometry GT shape mismatch for '{basename}'")

        return rgb, depth, mask, skeleton, skeleton_depth


__all__ = ["RGBDGeometryDataset"]
