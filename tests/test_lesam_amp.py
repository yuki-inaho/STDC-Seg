from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
import pytest

from rgbd_seg.optim import LeSamOptimizer
from rgbd_seg.trainer import run_lesam_step


class _FakeScaler:
    def __init__(self, scale: float) -> None:
        self.scale_value = float(scale)

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self.scale_value

    def unscale_(self, optimizer: object) -> None:
        for group in getattr(optimizer, "param_groups"):
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.grad.div_(self.scale_value)


def _run_lesam_reference(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: callable,
    *,
    sigma: float,
    grad_clip: float = 1.0,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    optimizer.zero_grad(set_to_none=True)
    first_loss = loss_fn()
    first_loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    parameters = tuple(model.parameters())
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not grads:
        first_perturbation: list[torch.Tensor] = []
    else:
        grad_sq = torch.tensor(0.0, device=grads[0].device, dtype=torch.float32)
        for parameter in parameters:
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().to(dtype=torch.float32)
            grad_sq = grad_sq + torch.sum(grad * grad)
        grad_norm = torch.sqrt(grad_sq + eps)
        scale = sigma / (grad_norm + eps)
        first_perturbation = []
        originals: dict[int, torch.Tensor] = {}
        for parameter in parameters:
            if parameter.grad is None:
                continue
            perturbation = parameter.grad.detach() * scale
            originals[id(parameter)] = parameter.data.detach().clone()
            first_perturbation.append(perturbation.detach().clone())
            parameter.data.add_(perturbation)
            parameter.grad = None

        second_loss = loss_fn()
        second_loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        for parameter in parameters:
            if parameter.grad is None:
                continue
            parameter.data.copy_(originals[id(parameter)])

        optimizer.step()
        return first_loss.detach(), second_loss.detach(), first_perturbation

    second_loss = loss_fn()
    second_loss.backward()
    optimizer.step()
    return first_loss.detach(), second_loss.detach(), first_perturbation


def _flatten_tensors(tensors: list[torch.Tensor]) -> torch.Tensor:
    if not tensors:
        return torch.empty(0)
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def test_lesam_reference_matches_trainer_two_step_update() -> None:
    seed = 11
    batch_size = 2
    x = torch.randn(batch_size, 4)
    target = torch.randn(batch_size, 3)
    criterion = nn.MSELoss()

    torch.manual_seed(seed)
    reference_model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3))
    test_model = deepcopy(reference_model)

    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.08)
    lesam_base_optimizer = torch.optim.SGD(test_model.parameters(), lr=0.08)
    lesam_optimizer = LeSamOptimizer(lesam_base_optimizer, sigma=0.06)

    def reference_loss() -> torch.Tensor:
        return criterion(reference_model(x), target)

    def trainer_loss() -> torch.Tensor:
        return criterion(test_model(x), target)

    reference_first, reference_second, reference_perturb = _run_lesam_reference(
        reference_model, reference_optimizer, reference_loss, sigma=0.06, grad_clip=1.0
    )
    trainer_first, trainer_second = run_lesam_step(
        trainer_loss,
        lesam_optimizer,
        grad_clip=1.0,
    )

    for reference_param, test_param in zip(reference_model.parameters(), test_model.parameters()):
        assert torch.allclose(reference_param, test_param, rtol=1e-6, atol=1e-6)
    assert torch.allclose(reference_first, trainer_first.detach(), rtol=1e-6, atol=1e-6)
    assert torch.allclose(reference_second, trainer_second.detach(), rtol=1e-6, atol=1e-6)

    assert len(reference_perturb) >= 1


def test_lesam_order_calls_first_restore_base_step_in_trainer() -> None:
    called: list[str] = []

    model = nn.Linear(4, 3)
    x = torch.randn(2, 4)
    target = torch.randn(2, 3)
    model(x).sum()

    class _OrderOptimizer:
        def __init__(self, model_ref: nn.Module) -> None:
            self.param_groups = [{"params": list(model_ref.parameters())}]

        def zero_grad(self, set_to_none: bool = True) -> None:
            for group in self.param_groups:
                for parameter in group["params"]:
                    parameter.grad = None

        def first_step(self) -> None:
            called.append("first_step")

        def restore(self) -> None:
            called.append("restore")

        def base_step(self, closure=None) -> None:
            called.append("base_step")

    class _NoOpScaler:
        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

    def loss_fn() -> torch.Tensor:
        return nn.functional.mse_loss(model(x), target)

    optimizer = _OrderOptimizer(model)
    run_lesam_step(
        loss_fn,
        optimizer,  # type: ignore[arg-type]
        batch_size=2,
        model=model,
        grad_clip=None,
    )
    assert called == ["first_step", "restore", "base_step"]


def test_lesam_order_enforces_second_unscale_then_clip_before_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    model = nn.Linear(4, 3)
    x = torch.randn(2, 4)
    y = torch.randn(2, 3)

    def loss_fn() -> torch.Tensor:
        return nn.functional.mse_loss(model(x), y)

    optimizer = LeSamOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), sigma=0.05)

    original_clip = torch.nn.utils.clip_grad_norm_
    original_first_step = optimizer.first_step
    original_restore = optimizer.restore
    original_base_step = optimizer.base_step

    def tracking_unscale(optimizer_ref: object) -> None:
        unscale_count = sum(event.startswith("unscale") for event in events)
        events.append(f"unscale_{unscale_count + 1}")
        for group in getattr(optimizer_ref, "param_groups"):
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.grad.div_(1.0)

    def track_first_step() -> None:
        events.append("first_step")
        original_first_step()

    def track_restore() -> None:
        events.append("restore")
        original_restore()

    def track_base_step() -> None:
        events.append("base_step")
        original_base_step()

    def tracking_clip(
        params: list[torch.nn.Parameter], max_norm: float | int | torch.Tensor, *args, **kwargs
    ) -> torch.Tensor:
        events.append("clip")
        return original_clip(params, max_norm, *args, **kwargs)

    monkeypatch.setattr(optimizer, "first_step", track_first_step)
    monkeypatch.setattr(optimizer, "restore", track_restore)
    monkeypatch.setattr(optimizer, "base_step", track_base_step)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", tracking_clip)

    class _SecondUnscaleScaler:
        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, optimizer_ref: object) -> None:
            tracking_unscale(optimizer_ref)

    run_lesam_step(loss_fn, optimizer, scaler=_SecondUnscaleScaler(), grad_clip=0.5)

    assert events == [
        "unscale_1",
        "clip",
        "first_step",
        "unscale_2",
        "clip",
        "restore",
        "base_step",
    ]


def test_lesam_optimizer_guard_state_transitions() -> None:
    model = nn.Linear(4, 3, bias=False)
    model.weight.data.fill_(0.3)
    x = torch.ones(2, 4)
    target = torch.ones(2, 3)

    def loss_fn() -> torch.Tensor:
        return nn.functional.mse_loss(model(x), target)

    optimizer = LeSamOptimizer(torch.optim.SGD(model.parameters(), lr=0.1), sigma=0.05)

    with pytest.raises(RuntimeError, match="restore called before first_step"):
        optimizer.restore()

    with pytest.raises(RuntimeError, match="first_step must be called before second_step"):
        optimizer.second_step()

    first_loss = loss_fn()
    first_loss.backward()
    optimizer.first_step()

    with pytest.raises(RuntimeError, match="cannot call first_step twice"):
        optimizer.first_step()

    with pytest.raises(RuntimeError, match="restore required before base_step"):
        optimizer.base_step()

    optimizer.restore()
    optimizer.base_step()

    second_loss = loss_fn()
    second_loss.backward()
    optimizer.first_step()
    optimizer.second_step()


def test_lesam_batch_size_one_bn_raises_clear_error() -> None:
    model = nn.Sequential(nn.BatchNorm2d(3), nn.Identity())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    lesam_optimizer = LeSamOptimizer(optimizer, sigma=0.05)
    x = torch.randn(1, 3, 8, 8)
    y = torch.randn(1, 3, 8, 8)

    def loss_fn() -> torch.Tensor:
        return nn.functional.mse_loss(model(x), y)

    with pytest.raises(ValueError, match="LE-SAM requires batch_size >= 2"):
        run_lesam_step(loss_fn, lesam_optimizer, batch_size=1, model=model, grad_clip=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_lesam_amp_loss_scale_invariant_perturbation_on_cuda() -> None:
    torch.manual_seed(123)
    input_tensor = torch.randn(4, 4, device="cuda")
    target = torch.randn(4, 2, device="cuda")
    criterion = nn.MSELoss()

    def run_with_scale(scale: float) -> torch.Tensor:
        torch.manual_seed(1234)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1234)
        model = nn.Linear(4, 2).to("cuda")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        lesam_optimizer = LeSamOptimizer(optimizer, sigma=0.1)

        def loss_fn() -> torch.Tensor:
            return criterion(model(input_tensor), target)

        run_lesam_step(
            loss_fn,
            lesam_optimizer,
            scaler=_FakeScaler(scale),
            batch_size=4,
            model=nn.Identity(),
            grad_clip=1.0,
        )
        assert len(lesam_optimizer.last_perturbation) >= 1
        return _flatten_tensors(lesam_optimizer.last_perturbation).detach().to("cpu")

    perturb_small = run_with_scale(8.0)
    perturb_large = run_with_scale(64.0)
    assert torch.allclose(perturb_small, perturb_large, rtol=1e-6, atol=1e-6)
