from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image


class PairManifestError(RuntimeError):
    """Raised when sample pairing or content validation fails."""

    def __init__(self, errors: Sequence[str]) -> None:
        if isinstance(errors, str):
            error_list = (errors,)
        else:
            error_list = tuple(errors)
        super().__init__("\n".join(error_list))
        self.errors = error_list


@dataclass(frozen=True)
class DatasetPairSuffixes:
    rgb: str
    depth: str
    mask: str


DEFAULT_SUFFIXES = DatasetPairSuffixes(
    rgb="_rgb.jpg",
    depth="_depth.png",
    mask="_ann.png",
)


def read_manifest(path: str | Path) -> list[dict]:
    """Read JSONL manifest records."""
    records: list[dict] = []
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest missing: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_no}: {line[:40]!r}") from exc
    return records


def write_manifest_records(records: Iterable[dict], output: str | Path) -> None:
    """Write manifest records as JSONL."""
    manifest_path = Path(output)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True))
            handle.write("\n")


def build_split_manifest(
    root: str | Path,
    split: str,
    output: str | Path,
    suffixes: DatasetPairSuffixes | Sequence[str] = DEFAULT_SUFFIXES,
    class_values: Sequence[int] = (0, 1, 2),
) -> list[dict]:
    """Build manifest records for one split and persist them as JSONL."""
    if split.strip() == "":
        raise ValueError("split is required")

    if isinstance(suffixes, DatasetPairSuffixes):
        suffix_tuple = suffixes
    elif isinstance(suffixes, Sequence):
        if len(suffixes) != 3:
            raise ValueError("suffixes must be a sequence of three strings")
        suffix_tuple = DatasetPairSuffixes(*suffixes)
    else:
        raise TypeError("suffixes must be DatasetPairSuffixes or 3-string sequence")

    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"data root not found: {root_path}")

    split_dir = root_path / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"split directory not found: {split_dir}")

    allowed_classes = set(int(v) for v in class_values)

    file_maps = {
        "rgb": _collect_suffix_map(split_dir, suffix_tuple.rgb),
        "depth": _collect_suffix_map(split_dir, suffix_tuple.depth),
        "mask": _collect_suffix_map(split_dir, suffix_tuple.mask),
    }

    all_basenames = (
        set(file_maps["rgb"].keys())
        | set(file_maps["depth"].keys())
        | set(file_maps["mask"].keys())
    )
    records: list[dict] = []
    errors: list[str] = []

    if not all_basenames:
        raise PairManifestError([f"no samples found for split '{split}' under {split_dir}"])

    for basename in sorted(all_basenames):
        rgb_path = file_maps["rgb"].get(basename)
        depth_path = file_maps["depth"].get(basename)
        mask_path = file_maps["mask"].get(basename)
        if rgb_path is None:
            errors.append(f"missing RGB file for basename '{basename}'")
            continue
        if depth_path is None:
            errors.append(f"missing depth file for basename '{basename}'")
            continue
        if mask_path is None:
            errors.append(f"missing mask file for basename '{basename}'")
            continue

        rgb_image = Image.open(rgb_path)
        depth_image = Image.open(depth_path)
        mask_image = Image.open(mask_path)

        rgb_array = np.asarray(rgb_image)
        depth_array = np.asarray(depth_image)
        mask_array = np.asarray(mask_image)
        width, height = rgb_image.size

        if (width, height) != depth_image.size:
            errors.append(
                f"size mismatch for '{basename}': rgb={width}x{height}, depth={depth_image.size}"
            )
            continue
        if (width, height) != mask_image.size:
            errors.append(
                f"size mismatch for '{basename}': rgb={width}x{height}, mask={mask_image.size}"
            )
            continue

        mask_labels = sorted(set(int(v) for v in np.unique(mask_array).tolist()))
        unknown = [value for value in mask_labels if value not in allowed_classes]
        if unknown:
            errors.append(
                f"unknown mask labels for '{basename}': {sorted(unknown)} "
                f"(allowed={sorted(allowed_classes)})"
            )
            continue

        records.append(
            {
                "split": split,
                "basename": basename,
                "rgb_relative_path": str(rgb_path.relative_to(root_path)),
                "depth_relative_path": str(depth_path.relative_to(root_path)),
                "mask_relative_path": str(mask_path.relative_to(root_path)),
                "width": width,
                "height": height,
                "rgb_mode": rgb_image.mode,
                "rgb_dtype": str(rgb_array.dtype),
                "depth_dtype": str(depth_array.dtype),
                "mask_dtype": str(mask_array.dtype),
                "mask_labels": mask_labels,
            }
        )

    if errors:
        raise PairManifestError(errors)

    write_manifest_records(records, output)
    return records


def _collect_suffix_map(split_dir: Path, suffix: str) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in split_dir.rglob(f"*{suffix}"):
        if not path.is_file():
            continue
        basename = _extract_basename(path, suffix)
        if basename is None:
            continue
        if basename in files:
            raise PairManifestError(
                [
                    f"ambiguous basename '{basename}' for suffix '{suffix}'."
                    f"Multiple files match in split {split_dir}"
                ]
            )
        files[basename] = path
    return files


def _extract_basename(path: Path, suffix: str) -> str | None:
    name = path.name
    if not name.endswith(suffix):
        return None
    return name[: -len(suffix)]
