import torch

from rgbd_seg.losses import AuxiliaryLoss, DetailAggregateLoss, OhemCELoss, WeightedOhemCELoss


def _autocast_context(device: str):
    if device == "cuda":
        return torch.cuda.amp.autocast()
    return torch.amp.autocast("cpu", dtype=torch.bfloat16)


def test_ohem_cross_entropy_cpu_is_finite_and_gradable() -> None:
    criterion = OhemCELoss(thresh=0.7, n_min=2, ignore_lb=255)

    logits = torch.randn(2, 3, 8, 8, requires_grad=True)
    labels = torch.randint(0, 3, (2, 8, 8))
    labels[0, :2, :2] = 255

    loss = criterion(logits, labels)
    assert torch.isfinite(loss)

    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_weighted_ohem_cross_entropy_handles_all_ignore_pixels() -> None:
    criterion = WeightedOhemCELoss(thresh=0.7, n_min=4, num_classes=3, ignore_lb=255)

    logits = torch.randn(1, 3, 4, 4, requires_grad=True)
    labels = torch.full((1, 4, 4), 255, dtype=torch.long)

    loss = criterion(logits, labels)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0


def test_auxiliary_loss_aggregates_multi_scale_outputs() -> None:
    criterion = OhemCELoss(thresh=0.7, n_min=1, ignore_lb=255)
    aux_loss = AuxiliaryLoss(criterion, weights=(1.0, 1.0, 1.0))

    logits = torch.randn(1, 3, 4, 4, requires_grad=True)
    logits_aux16 = torch.randn(1, 3, 4, 4, requires_grad=True)
    logits_aux32 = torch.randn(1, 3, 4, 4, requires_grad=True)

    labels = torch.randint(0, 3, (1, 4, 4))
    labels[0, 0, 0] = 255

    total_loss = aux_loss([logits, logits_aux16, logits_aux32], labels)
    assert torch.isfinite(total_loss)

    total_loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.isfinite(logits_aux16.grad).all()
    assert torch.isfinite(logits_aux32.grad).all()


def test_detail_aggregate_boundary_loss_supports_device_mismatch_and_autocast() -> None:
    criterion = DetailAggregateLoss()
    if torch.cuda.is_available():
        criterion = criterion.cuda()

    boundary_logits = torch.randn(1, 1, 16, 16, requires_grad=True)
    gt_masks = torch.randint(0, 3, (1, 16, 16), dtype=torch.long)
    gt_masks[0, 0, 0] = 255

    with _autocast_context("cuda" if torch.cuda.is_available() else "cpu"):
        bce_loss, dice_loss = criterion(boundary_logits, gt_masks)

    assert torch.isfinite(bce_loss)
    assert torch.isfinite(dice_loss)

    loss = bce_loss + dice_loss
    assert torch.isfinite(loss)

    loss.backward()
    assert torch.isfinite(boundary_logits.grad).all()
