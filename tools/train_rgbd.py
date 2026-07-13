from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import random
import time
import traceback
from pathlib import Path
from typing import Any, Sequence
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from rgbd_seg.checkpoints import (
    best_filename,
    choose_best_source,
    save_best_ema_checkpoint,
    save_best_raw_checkpoint,
    save_last_checkpoint,
    should_update_best,
)
from rgbd_seg.ema import ExponentialMovingAverage
from rgbd_seg.data import RGBDDataset
from rgbd_seg.manifest import build_split_manifest, read_manifest, write_manifest_records
from rgbd_seg.metrics import build_confusion_matrix
from rgbd_seg.optim import LeSamOptimizer
from rgbd_seg.trainer import (
    build_rgbd_losses,
    build_rgbd_model,
    build_rgbd_optimizer,
    compute_rgbd_loss,
    prepare_rgbd_batch,
    run_lesam_step,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CONF_ROOT = REPO_ROOT / "conf"
MANIFEST_REQUIRED_FIELDS = (
    "split",
    "basename",
    "rgb_relative_path",
    "depth_relative_path",
    "mask_relative_path",
    "width",
    "height",
    "rgb_mode",
    "rgb_dtype",
    "depth_dtype",
    "mask_dtype",
    "mask_labels",
)

REQUIRED_RUN_MANIFEST_FIELDS = (
    "run_dir",
    "seed",
    "target_git_sha",
    "data_root",
    "dataset_manifest_path",
    "dataset_manifest_hash",
    "iterations",
    "artifacts",
    "final_loss",
    "metrics",
    "metric_artifacts",
    "artifact_hashes",
)
_VALID_SPLITS = ("train", "valid")


def _record_optimizer_mode_event(
    events: list[dict[str, Any]],
    optimizer: object,
    mode: str,
    *,
    iteration: int,
) -> None:
    events.append(
        {
            "iteration": iteration,
            "mode": mode,
            "optimizer": type(optimizer).__name__,
        }
    )


def _apply_optimizer_mode(
    optimizer: object,
    mode: str,
    events: list[dict[str, Any]],
    *,
    iteration: int,
) -> None:
    method = getattr(optimizer, mode, None)
    if not callable(method):
        return
    method()
    _record_optimizer_mode_event(events, optimizer, mode, iteration=iteration)


SUPPORTED_PRECISIONS = ("fp32", "fp16", "bf16")


def _resolve_device(value: str | torch.device) -> torch.device:
    if isinstance(value, torch.device):
        device = value
    else:
        token = str(value).strip().lower()
        if not token:
            raise ValueError("device must not be empty")
        if token == "cuda":
            token = "cuda:0"
        device = torch.device(token)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError(f"unsupported device type: {device.type!r}")
    return device


def _resolve_precision(
    precision: str,
    *,
    device: torch.device,
) -> tuple[str, torch.dtype | None]:
    normalized = str(precision).strip().lower()
    if normalized not in SUPPORTED_PRECISIONS:
        raise ValueError(f"unsupported precision {precision!r}; expected fp32, fp16, or bf16")
    if normalized == "fp32":
        return "fp32", None
    if normalized == "fp16" and device.type != "cuda":
        raise ValueError("fp16 precision requires CUDA device")
    dtype = torch.float16 if normalized == "fp16" else torch.bfloat16
    return normalized, dtype


def _resolve_scaler(
    precision: str,
    *,
    device: torch.device,
) -> "torch.cuda.amp.GradScaler | None":
    if precision != "fp16" or device.type != "cuda":
        return None
    # torch 2.1 exposes the AMP scaler under torch.cuda.amp only.
    return torch.cuda.amp.GradScaler()


def _autocast_context(
    precision: str,
    *,
    device: torch.device,
):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=True)


class _NullScheduler:
    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError("scheduler state must be a dict")


class _NullScaler:
    def unscale_(self, optimizer: object) -> None:
        return None

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def step(self, optimizer: object) -> None:
        optimizer.step()  # type: ignore[arg-type]

    def update(self) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError("scaler state must be a dict")


def compose_rgbd_config(overrides: Sequence[str] | None = None) -> DictConfig:
    prepared_overrides = [
        str(override).strip() for override in list(overrides or []) if str(override).strip()
    ]
    prepared_overrides = [override for override in prepared_overrides if override != "job"]

    with initialize_config_dir(config_dir=str(CONF_ROOT), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=prepared_overrides,
            return_hydra_config=True,
        )
    try:
        data_root = cfg.data.root
    except Exception as exc:  # noqa: BLE001
        raise ValueError("data.root is required") from exc
    if not data_root:
        raise ValueError("data.root is required")
    if not Path(data_root).is_absolute():
        raise ValueError("data.root must be an absolute path")
    return cfg


def _absolute_git_sha() -> str:
    head_path = REPO_ROOT / ".git" / "HEAD"
    if not head_path.is_file():
        raise RuntimeError("cannot resolve git SHA: .git/HEAD missing")

    head_contents = head_path.read_text(encoding="utf-8").strip()
    if head_contents.startswith("ref: "):
        ref = head_contents.split(" ", 1)[1]
        ref_path = (REPO_ROOT / ".git" / ref).resolve()
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip().splitlines()[0]
        packed_refs = REPO_ROOT / ".git" / "packed-refs"
        if packed_refs.is_file():
            for line in packed_refs.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#") or line.startswith("^"):
                    continue
                sha, target = line.split()
                if target == ref:
                    return sha
        raise RuntimeError(f"cannot resolve git SHA from ref: {ref}")

    if len(head_contents) == 40 and all(char in "0123456789abcdef" for char in head_contents):
        return head_contents
    raise RuntimeError("invalid .git/HEAD format")


def _to_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _resolve_run_directory(cfg: DictConfig, run_dir: Path | None) -> Path:
    configured = Path(str(cfg.hydra.run.dir))
    if configured.is_absolute():
        base = configured
    elif run_dir is None:
        base = REPO_ROOT / configured
    else:
        base = Path(run_dir)
    if not base.is_absolute():
        base = REPO_ROOT / base
    return base.resolve()


def _validate_dataset_manifest(records: Sequence[dict[str, Any]]) -> None:
    if not records:
        raise ValueError("manifest contains no records")
    seen_splits: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"manifest record at index {index} is not a mapping")
        missing = [field for field in MANIFEST_REQUIRED_FIELDS if field not in record]
        if missing:
            raise ValueError(f"manifest record at index {index} missing fields: {missing}")
        split = record.get("split")
        if isinstance(split, str):
            seen_splits.add(split)
    required = [split for split in _VALID_SPLITS if split not in seen_splits]
    if required:
        raise ValueError(f"manifest missing required split(s): {required}")


def _compute_mdice_from_confusion(
    confusion: Any, *, empty_class_policy: str = "skip"
) -> dict[str, Any]:
    confusion_tensor = torch.as_tensor(confusion, dtype=torch.float64)
    if confusion_tensor.ndim != 2 or confusion_tensor.size(0) != confusion_tensor.size(1):
        raise ValueError("confusion must be a square matrix")
    if confusion_tensor.size(0) == 0:
        raise ValueError("num_classes must be positive")

    true_pos = torch.diag(confusion_tensor)
    pred_sum = confusion_tensor.sum(dim=1)
    target_sum = confusion_tensor.sum(dim=0)
    denominator = pred_sum + target_sum

    per_class: list[float | None] = []
    include: list[float] = []
    for class_index in range(confusion_tensor.size(0)):
        denominator_value = float(denominator[class_index].item())
        if denominator_value <= 0:
            if empty_class_policy == "skip":
                dice = None
            elif empty_class_policy == "zero":
                dice = 0.0
            elif empty_class_policy == "one":
                dice = 1.0
            else:
                raise ValueError(f"unknown empty class policy: {empty_class_policy}")
        else:
            dice = float((2.0 * true_pos[class_index]) / denominator[class_index])
        if dice is not None:
            include.append(dice)
        per_class.append(dice)

    if include:
        mean_dice = float(sum(include) / len(include))
    else:
        mean_dice = 0.0

    return {
        "confusion_matrix": confusion_tensor.long().cpu().tolist(),
        "per_class_dice": per_class,
        "mean_dice": mean_dice,
        "sample_count": int(confusion_tensor.sum().item()),
        "empty_class_policy": empty_class_policy,
    }


def _evaluate_split(
    model: torch.nn.Module,
    ema: ExponentialMovingAverage,
    dataloader: DataLoader[tuple[Any, Any, Any]],
    *,
    device: torch.device,
    num_classes: int,
    ignore_index: int,
    target_height: int,
    target_width: int,
    mean: Sequence[float],
    std: Sequence[float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device="cpu")
    ema_confusion = torch.zeros((num_classes, num_classes), dtype=torch.long, device="cpu")

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for rgb, depth, mask in dataloader:
                data, target = prepare_rgbd_batch(
                    rgb=rgb,
                    depth=depth,
                    mask=mask,
                    target_height=target_height,
                    target_width=target_width,
                    mean=mean,
                    std=std,
                    device=device,
                )

                raw_outputs = model(data)
                raw_preds = raw_outputs[0].argmax(dim=1)
                raw_confusion += build_confusion_matrix(
                    raw_preds,
                    target,
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                ).cpu()

                with ema.swap_in():
                    ema_outputs = model(data)
                    ema_preds = ema_outputs[0].argmax(dim=1)
                    ema_confusion += build_confusion_matrix(
                        ema_preds,
                        target,
                        num_classes=num_classes,
                        ignore_index=ignore_index,
                    ).cpu()
    finally:
        if was_training:
            model.train()

    return (
        _compute_mdice_from_confusion(raw_confusion),
        _compute_mdice_from_confusion(ema_confusion),
    )


def _build_best_selection_reason(
    raw_metric: float | None,
    ema_metric: float | None,
    *,
    prefer: str,
    selected: str | None,
) -> dict[str, Any]:
    return {
        "prefer": prefer,
        "raw_metric": raw_metric,
        "ema_metric": ema_metric,
        "selected": selected,
        "rule": "best_raw if raw_metric > ema_metric; best_ema otherwise unless tie and prefer==ema",
    }


def _resolve_data_root(cfg_data_root: str | Path) -> Path:
    root = Path(cfg_data_root)
    if not root.is_absolute():
        raise ValueError("data.root must be an absolute path")
    if not root.exists():
        raise FileNotFoundError(f"data.root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"data.root is not a directory: {root}")
    return root.resolve()


def _write_resolved_config(cfg: DictConfig, path: Path) -> None:
    try:
        text = OmegaConf.to_yaml(cfg, resolve=True)
    except Exception:
        payload = OmegaConf.to_container(cfg, resolve=False)
        if isinstance(payload, dict):
            hydra_section = payload.get("hydra")
            if isinstance(hydra_section, dict):
                hydra_section = dict(hydra_section)
                hydra_section.pop("sweep", None)
                hydra_section.pop("job", None)
                hydra_run = hydra_section.get("run")
                if isinstance(hydra_run, dict):
                    hydra_run = dict(hydra_run)
                else:
                    hydra_run = {}
                hydra_run["dir"] = str(path.parent)
                hydra_section["run"] = hydra_run
                payload["hydra"] = hydra_section
        text = OmegaConf.to_yaml(payload)
    path.write_text(text, encoding="utf-8")


def _build_manifest(
    *,
    cfg: DictConfig,
    manifest_path: Path | None,
    data_root: Path,
    manifest_dir: Path,
) -> Path:
    if manifest_path is not None:
        source = manifest_path
        if not source.is_file():
            raise FileNotFoundError(f"manifest not found: {source}")
        destination = manifest_dir / source.name
        destination.write_bytes(source.read_bytes())
        return destination

    destination = manifest_dir / "dataset_manifest.jsonl"
    class_values = list(range(int(cfg.data.class_count)))
    split_records: list[dict[str, Any]] = []
    for split in _VALID_SPLITS:
        split_records.extend(
            build_split_manifest(
                root=data_root,
                split=split,
                output=manifest_dir / f"dataset_manifest_{split}.jsonl",
                class_values=class_values,
            )
        )
    write_manifest_records(split_records, destination)
    return destination


class _PhaseTimer:
    """Wall-clock accumulator for coarse training-loop phases.

    When enabled on CUDA it synchronises around each measured block so GPU
    work is attributed to the phase that launched it; when disabled every
    call is a no-op with zero overhead.
    """

    def __init__(self, *, device: torch.device, enabled: bool) -> None:
        self.enabled = bool(enabled)
        self._sync = self.enabled and device.type == "cuda"
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    @contextlib.contextmanager
    def measure(self, phase: str):
        if not self.enabled:
            yield
            return
        if self._sync:
            torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            yield
        finally:
            if self._sync:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            self.totals[phase] = self.totals.get(phase, 0.0) + elapsed
            self.counts[phase] = self.counts.get(phase, 0) + 1

    def summary(self) -> dict[str, Any] | None:
        if not self.enabled or not self.totals:
            return None
        grand_total = sum(self.totals.values())
        return {
            "total_measured_sec": round(grand_total, 3),
            "phases": {
                phase: {
                    "total_sec": round(total, 3),
                    "count": self.counts[phase],
                    "mean_ms": round(1000.0 * total / max(1, self.counts[phase]), 2),
                    "share": round(total / grand_total, 4) if grand_total > 0 else 0.0,
                }
                for phase, total in sorted(
                    self.totals.items(), key=lambda item: item[1], reverse=True
                )
            },
        }


def _cycle_batches(dataloader: DataLoader[Any]) -> Any:
    """Yield batches indefinitely, reshuffling on every epoch boundary.

    Re-iterating a shuffling DataLoader draws a fresh permutation, so the
    training loop can request any iteration budget without being capped at a
    single epoch's batch count.
    """
    while True:
        produced = False
        for batch in dataloader:
            produced = True
            yield batch
        if not produced:
            raise RuntimeError("train dataloader produced no batches during an epoch")


def run_rgbd_cpu_smoke(
    overrides: Sequence[str] | None = None,
    *,
    data_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    run_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    precision: str = "fp32",
    pretrain_backbone: str | Path | None = None,
) -> dict[str, Any]:
    compose_overrides = list(overrides or [])
    if data_root is not None:
        data_root_text = str(data_root)
        compose_overrides = [
            override for override in compose_overrides if not str(override).startswith("data.root=")
        ]
        compose_overrides.append(f"data.root={data_root_text}")
    cfg = compose_rgbd_config(overrides=compose_overrides)
    resolved_data_root = _resolve_data_root(data_root if data_root is not None else cfg.data.root)

    seed = int(cfg.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    target_device = _resolve_device(device)
    resolved_precision, _ = _resolve_precision(precision, device=target_device)
    scaler = _resolve_scaler(resolved_precision, device=target_device)

    # cudnn.benchmark trades bitwise reproducibility for faster convolution
    # algorithm selection; keep the deterministic default unless requested.
    cudnn_benchmark = bool(getattr(cfg.train, "cudnn_benchmark", False))
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.set_device(target_device)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.deterministic = not cudnn_benchmark
            torch.backends.cudnn.benchmark = cudnn_benchmark

    output_run_dir = _resolve_run_directory(cfg, Path(run_dir) if run_dir is not None else None)
    logs_dir = output_run_dir / "logs"
    checkpoints_dir = output_run_dir / "checkpoints"
    manifest_dir = output_run_dir / "manifest"

    logs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    resolved_config_path = output_run_dir / "resolved_config.yaml"
    _write_resolved_config(cfg, resolved_config_path)

    manifest_copy = _build_manifest(
        cfg=cfg,
        manifest_path=Path(manifest_path) if manifest_path is not None else None,
        data_root=resolved_data_root,
        manifest_dir=manifest_dir,
    )
    manifest_records = read_manifest(manifest_copy)
    _validate_dataset_manifest(manifest_records)
    manifest_hash = _to_sha256(manifest_copy)

    max_iterations = int(cfg.train.max_iterations)
    batch_size = int(cfg.train.batch_size)
    num_workers = int(getattr(cfg.train, "num_workers", 0) or 0)
    val_interval = int(getattr(cfg.train, "val_interval", 1) or 1)
    if val_interval <= 0:
        raise ValueError("train.val_interval must be a positive integer")

    dataset = RGBDDataset(
        root=resolved_data_root,
        split="train",
        manifest=manifest_copy,
        depth_scale=float(cfg.data.depth_scale),
        class_values=list(range(int(cfg.data.class_count))),
    )
    train_shuffle = bool(getattr(cfg.train, "shuffle", True))
    # drop_last avoids a trailing size-1 batch that would break BatchNorm and
    # the LE-SAM batch-size guard; over many epochs the cycling loader still
    # visits every sample.
    train_drop_last = bool(getattr(cfg.train, "drop_last", True)) and len(dataset) > batch_size
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    # persistent workers avoid a worker-pool respawn on every epoch boundary of
    # the cycling loader; pinned memory speeds up host-to-device copies.
    pin_memory = bool(getattr(cfg.train, "pin_memory", True)) and target_device.type == "cuda"
    persistent_workers = bool(getattr(cfg.train, "persistent_workers", True)) and num_workers > 0
    loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers,
    }
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        drop_last=train_drop_last,
        generator=train_generator if train_shuffle else None,
        **loader_kwargs,
    )
    batches_per_epoch = len(dataloader)
    if batches_per_epoch == 0:
        raise RuntimeError(
            "train dataloader yields no batches; reduce batch_size or disable drop_last"
        )
    valid_dataset = RGBDDataset(
        root=resolved_data_root,
        split="valid",
        manifest=manifest_copy,
        depth_scale=float(cfg.data.depth_scale),
        class_values=list(range(int(cfg.data.class_count))),
    )
    valid_dataloader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    depth_head_cfg = getattr(cfg.model, "depth_head", None)
    depth_head_enabled = bool(depth_head_cfg is not None and depth_head_cfg.enabled)
    skeleton_head_cfg = getattr(cfg.model, "skeleton_head", None)
    skeleton_head_enabled = bool(skeleton_head_cfg is not None and skeleton_head_cfg.enabled)

    if skeleton_head_enabled:
        geometry_root = skeleton_head_cfg.geometry_root
        if not geometry_root:
            raise ValueError(
                "model.skeleton_head.geometry_root is required when the skeleton head is enabled"
            )
        from rgbd_seg.skeleton_data import RGBDGeometryDataset

        dataset = RGBDGeometryDataset(
            dataset,
            geometry_root=str(geometry_root),
            depth_scale=float(cfg.data.depth_scale),
        )
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train_shuffle,
            drop_last=train_drop_last,
            generator=train_generator if train_shuffle else None,
            **loader_kwargs,
        )

    depth_refine_cfg = getattr(cfg.model, "depth_refine", None)
    depth_refine_enabled = bool(depth_refine_cfg is not None and depth_refine_cfg.enabled)
    if depth_refine_enabled and not (depth_head_enabled and skeleton_head_enabled):
        raise ValueError(
            "model.depth_refine.enabled requires both depth_head and skeleton_head enabled"
        )
    refine_stages_count = int(depth_refine_cfg.stages) if depth_refine_enabled else 0

    model = build_rgbd_model(
        backbone=str(cfg.model.backbone),
        n_classes=int(cfg.model.n_classes),
        in_channels=int(cfg.model.in_channels),
        use_boundary_8=bool(getattr(cfg.model, "use_boundary_8", True)),
        use_depth_head=depth_head_enabled,
        use_skeleton_head=skeleton_head_enabled,
        use_depth_refine=depth_refine_enabled,
        refine_stages=refine_stages_count if depth_refine_enabled else 2,
        refine_bins=int(depth_refine_cfg.bins) if depth_refine_enabled else 17,
        refine_value_range=(float(depth_refine_cfg.value_range) if depth_refine_enabled else 0.5),
        refine_growth=float(depth_refine_cfg.growth) if depth_refine_enabled else 1.6,
    )
    pretrain_report: dict[str, Any] | None = None
    if pretrain_backbone:
        from rgbd_seg.pretrained import load_pretrained_backbone

        pretrain_report = load_pretrained_backbone(
            model,
            pretrain_backbone,
            in_channels=int(cfg.model.in_channels),
        )
        print(
            f"[pretrain] loaded {pretrain_report['loaded']} tensors from {pretrain_backbone} "
            f"(first_conv_adapted={pretrain_report['first_conv_adapted']}, "
            f"missing={len(pretrain_report['missing'])}, skipped={len(pretrain_report['skipped'])})"
        )

    load_from = getattr(cfg.checkpoint, "load_from", None)
    if load_from:
        load_path = Path(str(load_from))
        if not load_path.is_file():
            raise FileNotFoundError(f"checkpoint.load_from not found: {load_path}")
        payload = torch.load(load_path, map_location="cpu")
        state = payload.get("state", payload)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)
        print(f"[load_from] loaded full model weights from {load_path}")

    freeze_backbone = bool(getattr(cfg.train, "freeze_backbone", False))
    if freeze_backbone:
        frozen = 0
        for parameter in model.cp.parameters():
            parameter.requires_grad = False
            frozen += 1
        print(f"[freeze] context path frozen ({frozen} tensors); heads remain trainable")

    model = model.to(target_device)
    model = model.train()

    main_criterion, aux_criterion, boundary_criterion = build_rgbd_losses()
    main_criterion = main_criterion.to(target_device)
    aux_criterion = aux_criterion.to(target_device)
    if boundary_criterion is not None:
        boundary_criterion = boundary_criterion.to(target_device)

    depth_criterion = None
    depth_loss_weight = 0.0
    if depth_head_enabled:
        from rgbd_seg.losses import MaskedDepthL1Loss

        depth_criterion = MaskedDepthL1Loss(
            mean=float(depth_head_cfg.norm_mean),
            std=float(depth_head_cfg.norm_std),
            foreground_only=bool(depth_head_cfg.foreground_only),
            ignore_lb=int(cfg.data.ignore_value),
        ).to(target_device)
        depth_loss_weight = float(depth_head_cfg.loss_weight)
    # The depth channel of the prepared batch equals metric depth only when
    # its normalisation is identity; recover meters explicitly instead.
    depth_channel_mean = float(cfg.model.normalization.mean[3])
    depth_channel_std = float(cfg.model.normalization.std[3])

    skeleton_criterion = None
    skeleton_depth_criterion = None
    skeleton_loss_weight = 0.0
    skeleton_depth_loss_weight = 0.0
    if skeleton_head_enabled:
        from rgbd_seg.losses import SkeletonBCEDiceLoss, SkeletonDepthL1Loss

        skeleton_loss_weight = float(skeleton_head_cfg.loss_weight)
        skeleton_depth_loss_weight = float(skeleton_head_cfg.depth_loss_weight)
        pos_weight_cfg = skeleton_head_cfg.pos_weight
        skeleton_criterion = SkeletonBCEDiceLoss(
            pos_weight=float(pos_weight_cfg) if pos_weight_cfg is not None else None
        ).to(target_device)
        if skeleton_depth_loss_weight > 0 and not depth_head_enabled:
            raise ValueError(
                "skeleton_head.depth_loss_weight > 0 requires model.depth_head.enabled=true"
            )
        skeleton_depth_criterion = SkeletonDepthL1Loss(
            mean=float(depth_head_cfg.norm_mean),
            std=float(depth_head_cfg.norm_std),
        ).to(target_device)

    curvature_weight = 0.0
    curvature_criterion = None
    if skeleton_head_enabled:
        curvature_weight = float(getattr(skeleton_head_cfg, "curvature_weight", 0.0) or 0.0)
        if curvature_weight > 0:
            from rgbd_seg.losses import DepthCurvatureLoss

            if not depth_head_enabled:
                raise ValueError(
                    "skeleton_head.curvature_weight > 0 requires model.depth_head.enabled=true"
                )
            curvature_criterion = DepthCurvatureLoss(
                delta=float(getattr(skeleton_head_cfg, "curvature_delta", 0.01))
            ).to(target_device)

    refine_fgl_weight = 0.0
    refine_stage_weights: list[float] = []
    refine_fgl_criterion = None
    depth_norm_mean = float(depth_head_cfg.norm_mean) if depth_head_enabled else 0.0
    depth_norm_std = float(depth_head_cfg.norm_std) if depth_head_enabled else 1.0
    if depth_refine_enabled:
        from models.model_stages import build_refine_bin_values
        from rgbd_seg.losses import BinnedResidualLoss

        refine_fgl_weight = float(depth_refine_cfg.fgl_weight)
        refine_stage_weights = [float(w) for w in depth_refine_cfg.stage_weights]
        if len(refine_stage_weights) != refine_stages_count:
            raise ValueError("depth_refine.stage_weights length must equal depth_refine.stages")
        refine_fgl_criterion = BinnedResidualLoss(
            bin_values=build_refine_bin_values(
                bins=int(depth_refine_cfg.bins),
                value_range=float(depth_refine_cfg.value_range),
                growth=float(depth_refine_cfg.growth),
            )
        ).to(target_device)
    optimizer = build_rgbd_optimizer(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        kind=str(cfg.optimizer.name),
        lr=float(cfg.optimizer.lr),
        momentum=float(getattr(cfg.optimizer, "momentum", 0.9)),
        weight_decay=float(getattr(cfg.optimizer, "weight_decay", 0.0005)),
        base_optimizer=str(getattr(cfg.optimizer, "base_optimizer", "AdamW")),
        sigma=float(getattr(cfg.optimizer, "sigma", 0.05)),
        adaptive=bool(getattr(cfg.optimizer, "adaptive", False)),
        adam_lr=float(getattr(cfg.optimizer, "adam_lr", 0.00025)),
        adam_weight_decay=float(getattr(cfg.optimizer, "adam_weight_decay", 0.01)),
        schedule_momentum=float(getattr(cfg.optimizer, "schedule_momentum", 0.9)),
    )

    ema = ExponentialMovingAverage(
        model,
        decay=float(cfg.checkpoint.ema_decay),
        warmup=int(cfg.checkpoint.ema_warmup),
    )
    scheduler = _NullScheduler()
    scaler = _resolve_scaler(resolved_precision, device=target_device) or _NullScaler()

    metric_name = "mDice"
    raw_best_metric: float | None = None
    ema_best_metric: float | None = None
    best_raw_checkpoint: Path | None = None
    best_ema_checkpoint: Path | None = None
    best_checkpoint: Path | None = None
    best_source: str | None = None
    best_selection_reason: dict[str, Any] | None = None
    final_loss = float("nan")
    final_metric: dict[str, Any] = {}
    final_metric_ema: dict[str, Any] = {}
    raw_metric = float("nan")
    ema_metric = float("nan")
    optimizer_mode_events: list[dict[str, Any]] = []
    evaluated_iterations: list[int] = []

    profiler = _PhaseTimer(device=target_device, enabled=bool(getattr(cfg.train, "profile", False)))

    iteration = 0
    batch_iterator = _cycle_batches(dataloader)
    for _ in range(max_iterations):
        with profiler.measure("data_wait"):
            batch = next(batch_iterator)
        if skeleton_head_enabled:
            rgb, depth, mask, skeleton_gt, skeleton_depth_gt = batch
        else:
            rgb, depth, mask = batch
        current_iteration = iteration + 1

        _apply_optimizer_mode(
            optimizer, "train", optimizer_mode_events, iteration=current_iteration
        )

        with profiler.measure("h2d_prep"):
            data, target = prepare_rgbd_batch(
                rgb=rgb,
                depth=depth,
                mask=mask,
                target_height=int(cfg.data.image_height),
                target_width=int(cfg.data.image_width),
                mean=cfg.model.normalization.mean,
                std=cfg.model.normalization.std,
                device=target_device,
            )

        autocast_ctx = _autocast_context(resolved_precision, device=target_device)

        depth_target_meters = None
        if depth_head_enabled:
            depth_target_meters = data[:, 3] * depth_channel_std + depth_channel_mean

        skeleton_target = None
        skeleton_depth_target = None
        if skeleton_head_enabled:
            with profiler.measure("h2d_prep"):
                target_hw = (int(cfg.data.image_height), int(cfg.data.image_width))
                skeleton_target = torch.as_tensor(
                    skeleton_gt, dtype=torch.float32, device=target_device
                )
                skeleton_depth_target = torch.as_tensor(
                    skeleton_depth_gt, dtype=torch.float32, device=target_device
                )
                if skeleton_target.ndim == 2:
                    skeleton_target = skeleton_target.unsqueeze(0)
                if skeleton_depth_target.ndim == 2:
                    skeleton_depth_target = skeleton_depth_target.unsqueeze(0)
                if skeleton_target.shape[-2:] != target_hw:
                    skeleton_target = (
                        F.interpolate(skeleton_target.unsqueeze(1), size=target_hw, mode="nearest")
                        .squeeze(1)
                        .clamp(0.0, 1.0)
                    )
                    skeleton_depth_target = F.interpolate(
                        skeleton_depth_target.unsqueeze(1), size=target_hw, mode="nearest"
                    ).squeeze(1)

        def _loss_fn() -> torch.Tensor:
            with autocast_ctx:
                outputs = model(data)
                refine_outputs: list[tuple[torch.Tensor, torch.Tensor]] = []
                if depth_refine_enabled:
                    for _ in range(refine_stages_count):
                        stage_depth = outputs[-1]
                        stage_logits = outputs[-2]
                        refine_outputs.insert(0, (stage_logits, stage_depth))
                        outputs = outputs[:-2]
                depth_pred = None
                skeleton_pred = None
                if depth_head_enabled:
                    depth_pred = outputs[-1]
                    outputs = outputs[:-1]
                if skeleton_head_enabled:
                    skeleton_pred = outputs[-1]
                    outputs = outputs[:-1]
                final_depth = refine_outputs[-1][1] if refine_outputs else depth_pred

                loss = compute_rgbd_loss(
                    outputs=outputs,
                    mask=target,
                    main_criterion=main_criterion,
                    aux_criterion=aux_criterion,
                    boundary_criterion=boundary_criterion,
                )
                if depth_head_enabled:
                    loss = loss + depth_loss_weight * depth_criterion(
                        depth_pred, depth_target_meters, target
                    )
                    if refine_outputs:
                        # keep the refined output faithful to raw depth as well
                        loss = loss + depth_loss_weight * depth_criterion(
                            final_depth, depth_target_meters, target
                        )
                if skeleton_head_enabled:
                    loss = loss + skeleton_loss_weight * skeleton_criterion(
                        skeleton_pred, skeleton_target
                    )
                    if skeleton_depth_loss_weight > 0:
                        loss = loss + skeleton_depth_loss_weight * skeleton_depth_criterion(
                            depth_pred, skeleton_depth_target
                        )
                        # deep supervision over refinement stages
                        for stage_weight, (_, stage_depth) in zip(
                            refine_stage_weights, refine_outputs
                        ):
                            loss = loss + (
                                skeleton_depth_loss_weight
                                * stage_weight
                                * skeleton_depth_criterion(stage_depth, skeleton_depth_target)
                            )
                    if refine_outputs and refine_fgl_weight > 0:
                        low_size = refine_outputs[0][0].shape[2:]
                        d0_low = F.interpolate(
                            depth_pred.detach(),
                            size=low_size,
                            mode="bilinear",
                            align_corners=True,
                        ).squeeze(1)
                        sdep_low = F.interpolate(
                            skeleton_depth_target.unsqueeze(1), size=low_size, mode="nearest"
                        ).squeeze(1)
                        support_low = sdep_low > 0
                        residual_low = (sdep_low - depth_norm_mean) / depth_norm_std - d0_low
                        for stage_logits, _ in refine_outputs:
                            loss = loss + refine_fgl_weight * refine_fgl_criterion(
                                stage_logits, residual_low, support_low
                            )
                    if curvature_criterion is not None:
                        loss = loss + curvature_weight * curvature_criterion(
                            final_depth, skeleton_target
                        )
                return loss

        with profiler.measure("compute"):
            if isinstance(optimizer, LeSamOptimizer):
                first_loss, second_loss = run_lesam_step(
                    _loss_fn,
                    optimizer=optimizer,
                    scaler=scaler,
                    model=model,
                    batch_size=batch_size,
                )
                current_loss = first_loss + second_loss
            else:
                optimizer.zero_grad(set_to_none=True)
                current_loss = _loss_fn()
                scaler.scale(current_loss).backward()
                scaler.step(optimizer)
                scaler.update()

        if not torch.isfinite(current_loss).all():
            raise ValueError("loss is not finite")
        final_loss = float(current_loss.item())
        with profiler.measure("ema_update"):
            ema.update()

        # Validation and checkpointing are expensive (full valid pass + large
        # checkpoint writes). Run them on val_interval boundaries and always on
        # the final iteration so best selection sees a fresh metric.
        should_eval = (current_iteration % val_interval == 0) or (
            current_iteration == max_iterations
        )
        if should_eval:
            evaluated_iterations.append(current_iteration)
            _apply_optimizer_mode(
                optimizer, "eval", optimizer_mode_events, iteration=current_iteration
            )
            with profiler.measure("validation"):
                final_metric, final_metric_ema = _evaluate_split(
                    model,
                    ema,
                    valid_dataloader,
                    device=target_device,
                    num_classes=int(cfg.model.n_classes),
                    ignore_index=int(cfg.data.ignore_value),
                    target_height=int(cfg.data.image_height),
                    target_width=int(cfg.data.image_width),
                    mean=cfg.model.normalization.mean,
                    std=cfg.model.normalization.std,
                )

            raw_metric = float(final_metric["mean_dice"])
            ema_metric = float(final_metric_ema["mean_dice"])
            if bool(cfg.checkpoint.save_raw):
                if should_update_best(raw_best_metric, raw_metric):
                    best_raw_path = best_filename(checkpoints_dir, "raw", metric_name=metric_name)
                    with profiler.measure("checkpoint_io"):
                        save_best_raw_checkpoint(
                            best_raw_path,
                            model=model,
                            metric_name=metric_name,
                            metric_value=raw_metric,
                            iteration=iteration + 1,
                            in_channels=int(cfg.model.in_channels),
                            n_classes=int(cfg.model.n_classes),
                            overwrite=True,
                        )
                    best_raw_checkpoint = best_raw_path
                    raw_best_metric = raw_metric
                    if not best_raw_checkpoint.is_file():
                        raise RuntimeError(
                            f"best raw checkpoint missing after save: {best_raw_checkpoint}"
                        )

            if bool(cfg.checkpoint.save_ema):
                if should_update_best(ema_best_metric, ema_metric):
                    best_ema_path = best_filename(checkpoints_dir, "ema", metric_name=metric_name)
                    with profiler.measure("checkpoint_io"):
                        save_best_ema_checkpoint(
                            best_ema_path,
                            model=model,
                            ema=ema,
                            metric_name=metric_name,
                            metric_value=ema_metric,
                            iteration=iteration + 1,
                            in_channels=int(cfg.model.in_channels),
                            n_classes=int(cfg.model.n_classes),
                            overwrite=True,
                        )
                    best_ema_checkpoint = best_ema_path
                    ema_best_metric = ema_metric
                    if not best_ema_checkpoint.is_file():
                        raise RuntimeError(
                            f"best EMA checkpoint missing after save: {best_ema_checkpoint}"
                        )

            last_checkpoint_path = checkpoints_dir / "last.pth"
            with profiler.measure("checkpoint_io"):
                save_last_checkpoint(
                    last_checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    ema=ema,
                    in_channels=int(cfg.model.in_channels),
                    n_classes=int(cfg.model.n_classes),
                    iteration=iteration + 1,
                )
            if not last_checkpoint_path.is_file():
                raise RuntimeError(f"last checkpoint missing after save: {last_checkpoint_path}")
        iteration += 1

    if iteration == 0:
        raise RuntimeError("no training iteration was executed")

    if bool(cfg.checkpoint.save_best):
        best_source = choose_best_source(
            raw_metric if not math.isnan(raw_metric) else None,
            ema_metric if not math.isnan(ema_metric) else None,
            prefer=str(cfg.checkpoint.best_source),
        )
        if best_source == "best_raw":
            best_checkpoint = best_raw_checkpoint
        elif best_source == "best_ema":
            best_checkpoint = best_ema_checkpoint
    best_selection_reason = _build_best_selection_reason(
        raw_metric if not math.isnan(raw_metric) else None,
        ema_metric if not math.isnan(ema_metric) else None,
        prefer=str(cfg.checkpoint.best_source),
        selected=best_source,
    )

    artifacts = {
        "resolved_config": str(resolved_config_path),
        "dataset_manifest": str(manifest_copy),
        "log": str(logs_dir / "train.log"),
        "last_checkpoint": str(checkpoints_dir / "last.pth"),
        "best_raw_checkpoint": str(best_raw_checkpoint) if best_raw_checkpoint else None,
        "best_ema_checkpoint": str(best_ema_checkpoint) if best_ema_checkpoint else None,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint else None,
    }

    artifact_hashes = {
        "resolved_config": _to_sha256(resolved_config_path),
        "dataset_manifest": _to_sha256(manifest_copy),
        "last_checkpoint": _to_sha256(checkpoints_dir / "last.pth"),
    }
    if best_raw_checkpoint is not None:
        artifact_hashes["best_raw_checkpoint"] = _to_sha256(best_raw_checkpoint)
    if best_ema_checkpoint is not None:
        artifact_hashes["best_ema_checkpoint"] = _to_sha256(best_ema_checkpoint)
    if best_checkpoint is not None:
        artifact_hashes["best_checkpoint"] = _to_sha256(best_checkpoint)

    run_manifest = {
        "run_dir": str(output_run_dir),
        "seed": seed,
        "device": str(target_device),
        "precision": resolved_precision,
        "requested_precision": precision,
        "target_git_sha": _absolute_git_sha(),
        "data_root": str(resolved_data_root),
        "dataset_manifest_path": str(manifest_copy),
        "dataset_manifest_hash": manifest_hash,
        "iterations": iteration,
        "artifacts": artifacts,
        "final_loss": final_loss,
        "metrics": {
            "raw": final_metric,
            "ema": final_metric_ema,
            "best_source": best_source,
            "best_selection_reason": best_selection_reason,
        },
        "metric_artifacts": {
            "raw": final_metric,
            "ema": final_metric_ema,
            "best_source": best_source,
            "best_selection_reason": best_selection_reason,
        },
        "artifact_hashes": artifact_hashes,
        "config_overrides": compose_overrides,
        "status": "ok",
        "exit_code": 0,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "train_sampling": {
            "shuffle": train_shuffle,
            "drop_last": train_drop_last,
            "batches_per_epoch": batches_per_epoch,
            "train_samples": len(dataset),
            "epochs_covered": max_iterations / batches_per_epoch,
            "val_interval": val_interval,
            "evaluated_iterations": evaluated_iterations,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers,
            "cudnn_benchmark": cudnn_benchmark,
        },
        "profile": profiler.summary(),
        "optimizer_mode_events": optimizer_mode_events,
        "pretrain_backbone": str(pretrain_backbone) if pretrain_backbone else None,
        "pretrain_report": pretrain_report,
        "load_from": str(load_from) if load_from else None,
        "freeze_backbone": freeze_backbone,
        "depth_head": (
            {
                "enabled": True,
                "loss_weight": depth_loss_weight,
                "norm_mean": float(depth_head_cfg.norm_mean),
                "norm_std": float(depth_head_cfg.norm_std),
                "foreground_only": bool(depth_head_cfg.foreground_only),
            }
            if depth_head_enabled
            else {"enabled": False}
        ),
        "skeleton_head": (
            {
                "enabled": True,
                "loss_weight": skeleton_loss_weight,
                "depth_loss_weight": skeleton_depth_loss_weight,
                "pos_weight": (
                    float(skeleton_head_cfg.pos_weight)
                    if skeleton_head_cfg.pos_weight is not None
                    else None
                ),
                "curvature_weight": curvature_weight,
                "curvature_delta": (float(getattr(skeleton_head_cfg, "curvature_delta", 0.01))),
                "geometry_root": str(skeleton_head_cfg.geometry_root),
            }
            if skeleton_head_enabled
            else {"enabled": False}
        ),
        "depth_refine": (
            {
                "enabled": True,
                "stages": refine_stages_count,
                "bins": int(depth_refine_cfg.bins),
                "value_range": float(depth_refine_cfg.value_range),
                "growth": float(depth_refine_cfg.growth),
                "fgl_weight": refine_fgl_weight,
                "stage_weights": refine_stage_weights,
            }
            if depth_refine_enabled
            else {"enabled": False}
        ),
    }

    run_manifest_path = manifest_dir / "run_manifest.json"
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    log_path = logs_dir / "train.log"
    log_payload = {
        "status": "ok",
        "run_manifest": str(run_manifest_path),
        "optimizer_mode_events": optimizer_mode_events,
        "metrics": {
            "raw": final_metric,
            "ema": final_metric_ema,
            "best_source": best_source,
            "best_selection_reason": best_selection_reason,
        },
    }
    log_path.write_text(
        json.dumps(log_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    artifact_hashes["log"] = _to_sha256(log_path)
    run_manifest["artifact_hashes"] = artifact_hashes
    run_manifest_path.write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "run_dir": str(output_run_dir),
        "run_manifest_path": str(run_manifest_path),
        "manifest_hash": manifest_hash,
        "loss": final_loss,
        "iterations": iteration,
        "artifacts": artifacts,
        "artifact_hashes": artifact_hashes,
    }


def _parse_overrides(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _strip_assignment(value: str | None, key: str) -> str | None:
    if value is None:
        return None
    token = str(value).strip()
    prefix = f"{key}="
    if token.startswith(prefix):
        token = token[len(prefix) :]
    return token or None


def main() -> int:
    parser = argparse.ArgumentParser(description="RGB-D smoke trainer")
    parser.add_argument("--cfg", default="", help="Comma separated Hydra overrides")
    parser.add_argument("--data-root", default=None, help="Override data.root")
    parser.add_argument("--device", default="cpu", help="Target device (cpu or cuda)")
    parser.add_argument(
        "--precision",
        default="fp32",
        help="Precision for autocast/AMP (fp32, fp16, bf16)",
    )
    parser.add_argument("--manifest", default=None, help="Manifest path")
    parser.add_argument(
        "--pretrain",
        default=None,
        help="Path to ImageNet STDCNet backbone checkpoint (non-strict, depth channel zero-init)",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Override run directory (defaults to hydra.run.dir resolved form config)",
    )
    args = parser.parse_args()

    overrides = _parse_overrides(args.cfg)
    if args.data_root is not None:
        overrides.append(f"data.root={args.data_root}")

    device_arg = _strip_assignment(args.device, "device") or "cpu"
    precision_arg = _strip_assignment(args.precision, "precision") or "fp32"
    run_dir_arg = _strip_assignment(args.run_dir, "run_dir")

    try:
        cfg = compose_rgbd_config(overrides=overrides)
        output_run_dir = _resolve_run_directory(
            cfg, Path(run_dir_arg) if run_dir_arg is not None else None
        )
        logs_dir = output_run_dir / "logs"
        manifest_dir = output_run_dir / "manifest"
        logs_dir.mkdir(parents=True, exist_ok=True)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        resolved_data_root = _resolve_data_root(
            args.data_root if args.data_root is not None else cfg.data.root
        )
        resolved_device = _resolve_device(device_arg)
        resolved_precision, _ = _resolve_precision(precision_arg, device=resolved_device)

        result = run_rgbd_cpu_smoke(
            overrides=overrides,
            data_root=args.data_root,
            manifest_path=args.manifest,
            run_dir=output_run_dir,
            device=resolved_device,
            precision=resolved_precision,
            pretrain_backbone=_strip_assignment(args.pretrain, "pretrain"),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    except Exception as exc:
        error_trace = traceback.format_exc()
        if "output_run_dir" in locals():
            fallback_run_dir = output_run_dir
        elif args.run_dir is not None:
            fallback_run_dir = Path(args.run_dir)
        else:
            fallback_run_dir = Path("runs") / "rgbd" / "failed_smoke_runs"
        fallback_run_dir.mkdir(parents=True, exist_ok=True)
        logs_dir = fallback_run_dir / "logs"
        manifest_dir = fallback_run_dir / "manifest"
        logs_dir.mkdir(parents=True, exist_ok=True)
        manifest_dir.mkdir(parents=True, exist_ok=True)
        error_trace_path = logs_dir / "error_trace.txt"
        if error_trace_path is not None:
            error_trace_path.write_text(error_trace, encoding="utf-8")

        run_manifest_path = manifest_dir / "run_manifest.json"

        failure_manifest = {
            "run_dir": str(fallback_run_dir),
            "seed": int(cfg.seed) if "cfg" in locals() else None,
            "target_git_sha": _absolute_git_sha() if "cfg" in locals() else None,
            "data_root": str(resolved_data_root) if "resolved_data_root" in locals() else None,
            "dataset_manifest_path": str(args.manifest) if args.manifest is not None else None,
            "dataset_manifest_hash": None,
            "iterations": 0,
            "artifacts": {},
            "final_loss": None,
            "metrics": {"raw": None, "ema": None, "best_source": None},
            "metric_artifacts": {"raw": None, "ema": None, "best_source": None},
            "artifact_hashes": {},
            "config_overrides": overrides,
            "status": "error",
            "error": {
                "type": type(exc).__name__,
                "message": str(exc),
                "trace_file": str(error_trace_path) if error_trace_path is not None else None,
            },
            "exit_code": 1,
            "device": str(resolved_device) if "resolved_device" in locals() else args.device,
            "precision": str(resolved_precision)
            if "resolved_precision" in locals()
            else str(args.precision),
        }
        run_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        run_manifest_path.write_text(
            json.dumps(failure_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(
            json.dumps(
                {
                    "status": "error",
                    "run_dir": str(failure_manifest["run_dir"]),
                    "run_manifest_path": str(run_manifest_path),
                    "error": failure_manifest["error"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
