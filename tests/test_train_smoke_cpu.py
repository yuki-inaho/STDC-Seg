from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from rgbd_seg.checkpoints import choose_best_source
from tools.train_rgbd import (
    MANIFEST_REQUIRED_FIELDS,
    REQUIRED_RUN_MANIFEST_FIELDS,
    compose_rgbd_config,
    run_rgbd_cpu_smoke,
)
from rgbd_seg.trainer import prepare_rgbd_batch


def _write_rgbd_sample(
    root: Path,
    basename: str,
    split: str = "train",
    size: tuple[int, int] = (12, 16),
    rgb_value: tuple[int, int, int] = (12, 34, 56),
    depth_value: int = 100,
    mask_value: int = 1,
) -> tuple[Path, Path, Path]:
    split_root = root / split
    split_root.mkdir(parents=True, exist_ok=True)
    width, height = size
    rgb_path = split_root / f"{basename}_rgb.jpg"
    depth_path = split_root / f"{basename}_depth.png"
    mask_path = split_root / f"{basename}_ann.png"

    rgb = np.full((height, width, 3), rgb_value, dtype=np.uint8)
    depth = np.full((height, width), depth_value, dtype=np.uint16)
    mask = np.full((height, width), mask_value, dtype=np.uint8)

    Image.fromarray(rgb, mode="RGB").save(rgb_path)
    Image.fromarray(depth).save(depth_path)
    Image.fromarray(mask, mode="L").save(mask_path)
    return rgb_path, depth_path, mask_path


def _build_synthetic_manifest(root: Path) -> tuple[Path, Path]:
    train_root = root / "train"
    train_root.mkdir(parents=True, exist_ok=True)
    width, height = 12, 16
    records: list[dict[str, object]] = []
    for split in ("train", "valid"):
        for index in range(2):
            rgb_path, depth_path, mask_path = _write_rgbd_sample(
                root,
                basename=f"{split}_{index}",
                split=split,
                size=(width, height),
                rgb_value=(
                    20 + index * 3 + (0 if split == "train" else 7),
                    30 + index * 2,
                    40 + index,
                ),
                mask_value=index,
            )
            records.append(
                {
                    "split": split,
                    "basename": f"{split}_{index}",
                    "rgb_relative_path": str(rgb_path.relative_to(root)),
                    "depth_relative_path": str(depth_path.relative_to(root)),
                    "mask_relative_path": str(mask_path.relative_to(root)),
                    "width": width,
                    "height": height,
                    "rgb_mode": "RGB",
                    "rgb_dtype": "uint8",
                    "depth_dtype": "uint16",
                    "mask_dtype": "uint8",
                    "mask_labels": sorted({index}),
                }
            )

    manifest_path = root / "train_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")

    return train_root.parent, manifest_path


def test_train_cpu_smoke_runs_one_iteration_and_writes_isolated_artifacts(tmp_path: Path) -> None:
    data_root, manifest_path = _build_synthetic_manifest(tmp_path)
    run_dir = tmp_path / "rgbd_run"
    result = run_rgbd_cpu_smoke(
        overrides=["train=smoke", "train.max_iterations=1", "train.batch_size=2"],
        data_root=data_root,
        manifest_path=manifest_path,
        run_dir=run_dir,
    )
    assert math.isfinite(result["loss"])
    assert result["iterations"] == 1

    run_dir_path = Path(result["run_dir"])
    assert run_dir_path == run_dir
    assert run_dir_path.is_dir()
    assert (run_dir_path / "resolved_config.yaml").is_file()
    assert (run_dir_path / "logs").is_dir()
    assert (run_dir_path / "checkpoints").is_dir()
    assert (run_dir_path / "manifest").is_dir()

    run_manifest_path = Path(result["run_manifest_path"])
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    assert set(REQUIRED_RUN_MANIFEST_FIELDS).issubset(run_manifest.keys())

    for artifact_path in run_manifest["artifacts"].values():
        if artifact_path is None:
            continue
        path = Path(artifact_path)
        assert path.exists()
        assert str(path).startswith(str(run_dir_path))

    manifest_path = Path(run_manifest["dataset_manifest_path"])
    manifest_records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # manifest record must contain all required contract fields
    assert manifest_records
    first_record = manifest_records[0]
    for field in MANIFEST_REQUIRED_FIELDS:
        assert field in first_record
    splits = {record["split"] for record in manifest_records}
    assert splits == {"train", "valid"}


def test_manifest_required_fields_fail_closed_for_relative_data_root(tmp_path: Path) -> None:
    _, manifest_path = _build_synthetic_manifest(tmp_path)
    with pytest.raises(ValueError, match="data.root must be an absolute path"):
        run_rgbd_cpu_smoke(
            overrides=["train=smoke"],
            data_root="relative_root",
            manifest_path=manifest_path,
            run_dir=tmp_path / "rgbd_invalid",
        )


def test_missing_valid_split_fails_closed_when_manifest_path_provided(tmp_path: Path) -> None:
    width, height = 12, 16
    train_root = tmp_path / "train_only"
    train_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for index in range(2):
        rgb_path, depth_path, mask_path = _write_rgbd_sample(
            tmp_path,
            basename=f"train_{index}",
            split="train",
            size=(width, height),
            rgb_value=(30, 40, 50),
            depth_value=100,
            mask_value=index,
        )
        records.append(
            {
                "split": "train",
                "basename": f"train_{index}",
                "rgb_relative_path": str(rgb_path.relative_to(tmp_path)),
                "depth_relative_path": str(depth_path.relative_to(tmp_path)),
                "mask_relative_path": str(mask_path.relative_to(tmp_path)),
                "width": width,
                "height": height,
                "rgb_mode": "RGB",
                "rgb_dtype": "uint8",
                "depth_dtype": "uint16",
                "mask_dtype": "uint8",
                "mask_labels": sorted({index}),
            }
        )
    manifest_path = tmp_path / "train_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False))
            handle.write("\n")

    with pytest.raises(ValueError, match="manifest missing required split"):
        run_rgbd_cpu_smoke(
            overrides=["train=smoke", "train.max_iterations=1", "train.batch_size=2"],
            data_root=tmp_path,
            manifest_path=manifest_path,
            run_dir=tmp_path / "rgbd_invalid_manifest",
        )


def test_run_manifest_contains_validation_raw_ema_mdice_and_best_selection_reason(
    tmp_path: Path,
) -> None:
    data_root, manifest_path = _build_synthetic_manifest(tmp_path)
    run_dir = tmp_path / "rgbd_val"
    result = run_rgbd_cpu_smoke(
        overrides=["train=smoke", "train.max_iterations=1", "train.batch_size=2"],
        data_root=data_root,
        manifest_path=manifest_path,
        run_dir=run_dir,
    )

    run_manifest_path = Path(result["run_manifest_path"])
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    metrics = run_manifest["metrics"]
    assert "raw" in metrics
    assert "ema" in metrics
    assert "per_class_dice" in metrics["raw"]
    assert "per_class_dice" in metrics["ema"]
    assert "best_selection_reason" in metrics

    best_source = metrics["best_source"]
    expected_best_source = choose_best_source(
        metrics["raw"]["mean_dice"],
        metrics["ema"]["mean_dice"],
        prefer=str("ema"),
    )
    if run_manifest["iterations"] == 1:
        assert best_source == expected_best_source
    reason = metrics["best_selection_reason"]
    assert reason is not None
    assert reason["selected"] == best_source
    assert reason["raw_metric"] == metrics["raw"]["mean_dice"]
    assert reason["ema_metric"] == metrics["ema"]["mean_dice"]

    artifact_hashes = run_manifest["artifact_hashes"]
    assert "last_checkpoint" in artifact_hashes
    assert "best_raw_checkpoint" in artifact_hashes
    assert "best_ema_checkpoint" in artifact_hashes
    assert "best_checkpoint" in artifact_hashes


def test_training_runs_full_budget_beyond_one_epoch(tmp_path: Path) -> None:
    # Only two train samples: with batch_size=2 that is a single batch per
    # epoch. A single-pass loop would silently stop after one iteration; the
    # cycling loader must keep going for the full requested budget.
    data_root, manifest_path = _build_synthetic_manifest(tmp_path)
    max_iterations = 5
    result = run_rgbd_cpu_smoke(
        overrides=[
            "train=smoke",
            f"train.max_iterations={max_iterations}",
            "train.batch_size=2",
        ],
        data_root=data_root,
        manifest_path=manifest_path,
        run_dir=tmp_path / "rgbd_budget",
    )
    assert result["iterations"] == max_iterations

    run_manifest = json.loads(Path(result["run_manifest_path"]).read_text(encoding="utf-8"))
    assert run_manifest["iterations"] == max_iterations
    sampling = run_manifest["train_sampling"]
    assert sampling["shuffle"] is True
    # dataset size equals batch_size here, so the drop_last guard must relax to
    # avoid dropping the only batch.
    assert sampling["drop_last"] is False
    assert sampling["batches_per_epoch"] == 1
    assert sampling["train_samples"] == 2
    assert sampling["epochs_covered"] == max_iterations


def test_val_interval_limits_evaluation_frequency(tmp_path: Path) -> None:
    # With val_interval=3 over 4 iterations, evaluation runs at iter 3 and at
    # the final iter 4 only. The optimizer "eval" mode events count the eval
    # passes, so exactly two are expected.
    data_root, manifest_path = _build_synthetic_manifest(tmp_path)
    result = run_rgbd_cpu_smoke(
        overrides=[
            "train=smoke",
            "train.max_iterations=4",
            "train.batch_size=2",
            "train.val_interval=3",
        ],
        data_root=data_root,
        manifest_path=manifest_path,
        run_dir=tmp_path / "rgbd_valint",
    )
    assert result["iterations"] == 4

    run_manifest = json.loads(Path(result["run_manifest_path"]).read_text(encoding="utf-8"))
    sampling = run_manifest["train_sampling"]
    assert sampling["val_interval"] == 3
    # Evaluation runs on the interval boundary (iter 3) and the final iter (4).
    assert sampling["evaluated_iterations"] == [3, 4]
    # best selection still produced because the final iteration evaluated
    assert math.isfinite(run_manifest["metrics"]["raw"]["mean_dice"])


def test_compose_requires_absolute_data_root() -> None:
    with pytest.raises(ValueError, match="data.root must be an absolute path"):
        compose_rgbd_config(["train=smoke", "data.root=relative/path"])


def test_prepare_batch_uses_nearest_for_depth_resize() -> None:
    rgb = np.zeros((1, 2, 2, 3), dtype=np.float32)
    depth = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
    mask = np.zeros((1, 2, 2), dtype=np.int64)

    data, _ = prepare_rgbd_batch(
        rgb,
        depth,
        mask,
        target_height=4,
        target_width=4,
        mean=(0.0, 0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0, 1.0),
    )

    assert data[0, 3].tolist() == [
        [1.0, 1.0, 2.0, 2.0],
        [1.0, 1.0, 2.0, 2.0],
        [3.0, 3.0, 4.0, 4.0],
        [3.0, 3.0, 4.0, 4.0],
    ]
