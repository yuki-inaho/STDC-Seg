from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RGBDGeometryParams:
    do_horizontal_flip: bool
    brightness_factor: float
    depth_offset: float


@dataclass(frozen=True)
class RGBDOutput:
    image: torch.Tensor
    mask: torch.Tensor
    params: RGBDGeometryParams


class RGBDTransform:
    def __init__(
        self,
        output_size: tuple[int, int] = (512, 736),
        flip_prob: float = 0.5,
        bgr_mean: Sequence[float] = (103.53, 116.28, 123.675),
        bgr_std: Sequence[float] = (57.375, 57.12, 58.395),
        depth_mean: float = 0.0,
        depth_std: float = 1.0,
        rgb_brightness_range: tuple[float, float] = (0.9, 1.1),
        depth_offset_range: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self.flip_prob = float(flip_prob)
        self.bgr_mean = torch.tensor(list(bgr_mean), dtype=torch.float32)
        self.bgr_std = torch.tensor(list(bgr_std), dtype=torch.float32)
        self.depth_mean = float(depth_mean)
        self.depth_std = float(depth_std)
        self.rgb_brightness_range = tuple(float(v) for v in rgb_brightness_range)
        self.depth_offset_range = tuple(float(v) for v in depth_offset_range)

        if self.flip_prob < 0 or self.flip_prob > 1:
            raise ValueError("flip_prob must be in [0,1]")

    def __call__(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray,
        seed: int | None = None,
    ) -> torch.Tensor | RGBDOutput:
        output = self._apply(rgb, depth, mask, seed=seed)
        return output.image, output.mask, output.params

    def _apply(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray,
        seed: int | None,
    ) -> RGBDOutput:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"rgb must be HWC with 3 channels, got {rgb.shape}")
        if depth.ndim != 2:
            raise ValueError(f"depth must be HW, got {depth.shape}")
        if mask.ndim != 2:
            raise ValueError(f"mask must be HW, got {mask.shape}")

        rng = np.random.default_rng(seed)
        do_horizontal_flip = bool(rng.random() < self.flip_prob)
        brightness = float(rng.uniform(self.rgb_brightness_range[0], self.rgb_brightness_range[1]))
        depth_offset = float(rng.uniform(self.depth_offset_range[0], self.depth_offset_range[1]))

        rgb_t = torch.from_numpy(rgb.astype(np.float32)).permute(2, 0, 1)
        depth_t = torch.from_numpy(depth.astype(np.float32)).unsqueeze(0)
        mask_t = torch.from_numpy(mask.astype(np.float32))

        if do_horizontal_flip:
            rgb_t = torch.flip(rgb_t, dims=(2,))
            depth_t = torch.flip(depth_t, dims=(2,))
            mask_t = torch.flip(mask_t, dims=(1,))

        height, width = self.output_size
        rgb_t = F.interpolate(
            rgb_t.unsqueeze(0),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        ).squeeze(0)

        depth_t = F.interpolate(
            depth_t.unsqueeze(0),
            size=(height, width),
            mode="nearest",
        ).squeeze(0)

        mask_t = (
            F.interpolate(
                mask_t.unsqueeze(0).unsqueeze(0),
                size=(height, width),
                mode="nearest",
            )
            .squeeze(0)
            .squeeze(0)
            .long()
        )

        valid_depth = depth_t > 0
        if depth_offset != 0.0:
            depth_t = depth_t.clone()
            if valid_depth.any():
                depth_t = torch.where(
                    valid_depth,
                    torch.clamp(depth_t + depth_offset, min=0.0),
                    depth_t,
                )

        rgb_t = rgb_t * brightness
        rgb_t = (rgb_t - self.bgr_mean[:, None, None]) / self.bgr_std[:, None, None]
        depth_t = (depth_t - self.depth_mean) / self.depth_std

        image = torch.cat([rgb_t, depth_t], dim=0).to(dtype=torch.float32)
        return RGBDOutput(
            image=image,
            mask=mask_t,
            params=RGBDGeometryParams(do_horizontal_flip, brightness, depth_offset),
        )
