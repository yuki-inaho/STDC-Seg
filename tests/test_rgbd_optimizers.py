from __future__ import annotations

from torch import nn
import torch
import pytest

from rgbd_seg.optim import (
    build_mixed_optimizer,
    build_muon_schedulefree_optimizer,
    build_schedulefree_optimizer,
    partition_optimizer_parameters,
)


class _PartitionFixtureModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.head = nn.Linear(4, 2)
        self.bn = nn.BatchNorm2d(4)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        conv_out = self.conv(image)
        normed = self.bn(conv_out)
        pooled = normed.mean(dim=(2, 3))
        linear = self.head(pooled[:, :4])
        return normed, linear


def test_partition_parameters_assigns_2d_and_4d_params_to_muon_only_once() -> None:
    model = _PartitionFixtureModel()
    buckets = partition_optimizer_parameters(model.parameters())
    muon_params = buckets.muon
    adamw_params = buckets.adamw

    muon_shapes = {tuple(parameter.shape) for parameter in muon_params}
    adamw_shapes = {tuple(parameter.shape) for parameter in adamw_params}

    assert any(len(shape) in (2, 4) for shape in muon_shapes)
    assert not any(len(shape) in (2, 4) for shape in adamw_shapes)
    all_params = list(model.parameters())
    assert len(muon_params) + len(adamw_params) == len(all_params)
    assert {id(param) for param in muon_params}.isdisjoint(id(param) for param in adamw_params)


def test_one_step_makes_state_for_muon_and_adamw_parameters() -> None:
    model = _PartitionFixtureModel()
    optimizer = build_mixed_optimizer(model.parameters(), lr=0.01)

    inputs = torch.randn(2, 3, 8, 8)
    _, logits = model(inputs)
    target = torch.zeros_like(logits)
    loss = torch.nn.functional.mse_loss(logits, target)
    loss.backward()

    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.step()

    assert any(
        not torch.equal(before[i], parameter) for i, parameter in enumerate(model.parameters())
    )
    updated = sum(
        1
        for parameter in model.parameters()
        if parameter.grad is not None and parameter in optimizer.state
    )
    assert updated >= 1


def test_sparse_gradient_raises_explicit_error() -> None:
    embedding = nn.Embedding(16, 4, sparse=True)
    optimizer = build_mixed_optimizer(embedding.parameters(), lr=0.01)

    sample = torch.tensor([1, 3, 5], dtype=torch.long)
    loss = embedding(sample).sum()
    loss.backward()

    with pytest.raises(ValueError, match="sparse gradients are not supported"):
        optimizer.step()


def test_muon_schedulefree_builds_single_base_with_muon_and_adam_groups() -> None:
    model = _PartitionFixtureModel()
    optimizer = build_muon_schedulefree_optimizer(
        model.parameters(),
        lr=0.005,
        momentum=0.95,
        weight_decay=0.01,
        adam_lr=0.00025,
        adam_weight_decay=0.01,
        schedule_momentum=0.9,
    )

    from schedulefree import ScheduleFreeWrapper

    from rgbd_seg.optim import AutoMuonWithAuxAdam

    assert isinstance(optimizer, ScheduleFreeWrapper)
    assert isinstance(optimizer.base, AutoMuonWithAuxAdam)

    muon_groups = [group for group in optimizer.base.param_groups if group["use_muon"]]
    adam_groups = [group for group in optimizer.base.param_groups if not group["use_muon"]]
    assert len(muon_groups) == 1 and len(adam_groups) == 1
    assert muon_groups[0]["lr"] == 0.005
    assert muon_groups[0]["momentum"] == 0.95
    assert adam_groups[0]["lr"] == 0.00025
    assert all(param.ndim in (2, 4) for param in muon_groups[0]["params"])
    assert all(param.ndim not in (2, 4) for param in adam_groups[0]["params"])


def test_muon_schedulefree_step_updates_parameters_in_train_mode() -> None:
    model = _PartitionFixtureModel()
    optimizer = build_muon_schedulefree_optimizer(model.parameters(), lr=0.005)

    with pytest.raises(
        Exception,
        match="Optimizer was not in train mode when step is called.",
    ):
        optimizer.step()

    inputs = torch.randn(2, 3, 8, 8)
    _, logits = model(inputs)
    loss = torch.nn.functional.mse_loss(logits, torch.zeros_like(logits))
    loss.backward()

    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.train()
    optimizer.step()
    optimizer.eval()

    assert any(
        not torch.equal(before[i], parameter) for i, parameter in enumerate(model.parameters())
    )


def test_schedulefree_wrapper_forwards_train_eval() -> None:
    parameter = nn.Parameter(torch.randn(4, requires_grad=True))
    base_optimizer = torch.optim.AdamW([parameter], lr=0.01)
    sf_optimizer = build_schedulefree_optimizer(base_optimizer)

    with pytest.raises(
        Exception,
        match="Optimizer was not in train mode when step is called.",
    ):
        sf_optimizer.step()

    parameter.sum().backward()
    sf_optimizer.train()
    sf_optimizer.step()
    sf_optimizer.eval()
