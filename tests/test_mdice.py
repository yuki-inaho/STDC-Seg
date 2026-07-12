import json

import torch
import pytest

from rgbd_seg.metrics import build_confusion_matrix, compute_mdice


def test_mdice_full_match_returns_perfect_scores() -> None:
    target = torch.tensor(
        [
            [
                [0, 1, 2],
                [2, 1, 0],
            ]
        ],
        dtype=torch.long,
    )
    pred = target.clone()

    conf = build_confusion_matrix(pred, target, num_classes=3, ignore_index=255)
    assert conf.tolist() == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]

    report = compute_mdice(pred, target, num_classes=3, ignore_index=255)
    assert report["confusion_matrix"] == conf.tolist()
    assert report["per_class_dice"] == [1.0, 1.0, 1.0]
    assert report["mean_dice"] == 1.0
    assert report["sample_count"] == 6


def test_mdice_all_wrong_has_expected_partial_dice() -> None:
    target = torch.tensor(
        [
            [
                [0, 1, 2],
                [1, 2, 0],
            ]
        ],
        dtype=torch.long,
    )
    pred = torch.tensor(
        [
            [
                [2, 1, 0],
                [2, 0, 1],
            ]
        ],
        dtype=torch.long,
    )

    report = compute_mdice(pred, target, num_classes=3, ignore_index=255)
    assert report["per_class_dice"] == [0.0, 0.5, 0.0]
    assert abs(report["mean_dice"] - (1.0 / 6.0)) < 1e-6


def test_mdice_ignores_all_ignored_pixels() -> None:
    target = torch.full((1, 3, 3), 255, dtype=torch.long)
    pred = torch.zeros((1, 3, 3), dtype=torch.long)

    report = compute_mdice(pred, target, num_classes=3, ignore_index=255, empty_class_policy="zero")
    assert report["confusion_matrix"] == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    assert report["per_class_dice"] == [0.0, 0.0, 0.0]
    assert report["mean_dice"] == 0.0
    assert report["sample_count"] == 0


def test_mdice_empty_class_policy_is_configurable_and_jsonable() -> None:
    pred = torch.zeros((1, 2, 2), dtype=torch.long)
    target = torch.zeros((1, 2, 2), dtype=torch.long)

    report = compute_mdice(pred, target, num_classes=3, ignore_index=255, empty_class_policy="one")
    assert report["per_class_dice"] == [1.0, 1.0, 1.0]
    assert report["mean_dice"] == 1.0

    dumped = json.dumps(report)
    loaded = json.loads(dumped)
    assert loaded["empty_class_policy"] == "one"
    assert loaded["sample_count"] == 4


def test_mdice_empty_class_policy_controls_mean_inclusion() -> None:
    pred = torch.zeros((1, 2, 2), dtype=torch.long)
    target = torch.zeros((1, 2, 2), dtype=torch.long)

    skipped = compute_mdice(pred, target, num_classes=3, empty_class_policy="skip")
    zeroed = compute_mdice(pred, target, num_classes=3, empty_class_policy="zero")

    assert skipped["per_class_dice"] == [1.0, None, None]
    assert skipped["mean_dice"] == 1.0
    assert zeroed["per_class_dice"] == [1.0, 0.0, 0.0]
    assert zeroed["mean_dice"] == 1.0 / 3.0


def test_mdice_accepts_cross_device_inputs() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the cross-device contract")

    target = torch.tensor([[[0, 1], [2, 0]]], dtype=torch.long)
    pred = target.cuda()
    report = compute_mdice(pred, target, num_classes=3)

    assert report["per_class_dice"] == [1.0, 1.0, 1.0]
    assert report["mean_dice"] == 1.0
