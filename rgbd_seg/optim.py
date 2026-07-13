from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW, Optimizer

from schedulefree.wrap_schedulefree import ScheduleFreeWrapper

_MUON_DIMS = (2, 4)


@dataclass(frozen=True)
class _ParameterBuckets:
    muon: list[nn.Parameter]
    adamw: list[nn.Parameter]


class _CombinedState(MutableMapping[torch.Tensor, dict[str, object]]):
    def __init__(
        self,
        muon_state: Mapping[torch.Tensor, dict[str, object]],
        adamw_state: Mapping[torch.Tensor, dict[str, object]],
        muon_parameters: Iterable[torch.Tensor],
        adamw_parameters: Iterable[torch.Tensor],
    ) -> None:
        self._muon_state = muon_state
        self._adamw_state = adamw_state
        self._overlay_state = defaultdict(dict)
        self._muon_parameter_ids = {id(parameter) for parameter in muon_parameters}
        self._adamw_parameter_ids = {id(parameter) for parameter in adamw_parameters}

    def _state_view(self, key: torch.Tensor) -> dict[str, object]:
        key_id = id(key)
        if key_id in self._muon_parameter_ids:
            if key not in self._muon_state:
                return self._overlay_state[key]
            return self._muon_state[key]
        if key_id in self._adamw_parameter_ids:
            if key not in self._adamw_state:
                return self._overlay_state[key]
            return self._adamw_state[key]
        raise KeyError(f"unknown parameter key: {id(key)}")

    def __getitem__(self, key: torch.Tensor) -> dict[str, object]:
        return self._state_view(key)

    def __setitem__(self, key: torch.Tensor, value: dict[str, object]) -> None:
        key_id = id(key)
        if key_id in self._muon_parameter_ids and key in self._muon_state:
            self._muon_state[key] = value
            return
        if key_id in self._adamw_parameter_ids and key in self._adamw_state:
            self._adamw_state[key] = value
            return
        if key_id in self._muon_parameter_ids or key_id in self._adamw_parameter_ids:
            self._overlay_state[key] = value
            return
        raise KeyError(f"unknown parameter key: {id(key)}")

    def __delitem__(self, key: torch.Tensor) -> None:
        if key in self._muon_state:
            del self._muon_state[key]
            return
        if key in self._adamw_state:
            del self._adamw_state[key]
            return
        if key in self._overlay_state:
            del self._overlay_state[key]
            return
        raise KeyError(f"unknown parameter key: {id(key)}")

    def __iter__(self):
        yield from self._muon_state
        for key in self._adamw_state:
            if key not in self._muon_state:
                yield key
        for key in self._overlay_state:
            if key not in self._muon_state and key not in self._adamw_state:
                yield key

    def __len__(self) -> int:
        return len(self._muon_state) + len(self._adamw_state) + len(self._overlay_state)


def partition_optimizer_parameters(
    parameters: Iterable[torch.nn.Parameter],
) -> _ParameterBuckets:
    muon_parameters: list[nn.Parameter] = []
    adamw_parameters: list[nn.Parameter] = []
    seen: set[int] = set()

    for parameter in parameters:
        if not isinstance(parameter, nn.Parameter):
            raise TypeError(f"optimizer parameters must be nn.Parameter, got {type(parameter)!r}")

        if id(parameter) in seen:
            raise ValueError(f"duplicate parameter detected: {parameter.shape}")
        seen.add(id(parameter))

        if parameter.ndim in _MUON_DIMS:
            muon_parameters.append(parameter)
        else:
            adamw_parameters.append(parameter)

    return _ParameterBuckets(muon=muon_parameters, adamw=adamw_parameters)


def _raise_if_sparse_gradients(parameters: Iterable[nn.Parameter]) -> None:
    for parameter in parameters:
        if parameter.grad is not None and parameter.grad.is_sparse:
            raise ValueError(
                "sparse gradients are not supported by the configured optimizer factories"
            )


class _MuonAdamWMixedOptimizer:
    """Optimizer wrapper that delegates to Muon and AdamW optimizers without overlap."""

    def __init__(
        self,
        muon_optimizer: Optimizer | None,
        adamw_optimizer: Optimizer | None,
    ) -> None:
        if muon_optimizer is None and adamw_optimizer is None:
            raise ValueError("No parameters were supplied to build optimizer")
        self._muon_optimizer = muon_optimizer
        self._adamw_optimizer = adamw_optimizer

        muon_state: Mapping[torch.Tensor, dict[str, object]] = (
            self._muon_optimizer.state if self._muon_optimizer is not None else {}
        )
        adamw_state: Mapping[torch.Tensor, dict[str, object]] = (
            self._adamw_optimizer.state if self._adamw_optimizer is not None else {}
        )

        muon_parameters: Iterable[torch.Tensor] = (
            (
                parameter
                for group in self._muon_optimizer.param_groups
                for parameter in group["params"]
            )
            if self._muon_optimizer is not None
            else tuple()
        )
        adamw_parameters: Iterable[torch.Tensor] = (
            (
                parameter
                for group in self._adamw_optimizer.param_groups
                for parameter in group["params"]
            )
            if self._adamw_optimizer is not None
            else tuple()
        )

        self._state = _CombinedState(
            muon_state=muon_state,
            adamw_state=adamw_state,
            muon_parameters=muon_parameters,
            adamw_parameters=adamw_parameters,
        )

    @property
    def param_groups(self) -> list[dict[str, object]]:
        groups: list[dict[str, object]] = []
        if self._muon_optimizer is not None:
            groups.extend(self._muon_optimizer.param_groups)
        if self._adamw_optimizer is not None:
            groups.extend(self._adamw_optimizer.param_groups)
        return groups

    @property
    def state(self) -> MutableMapping[torch.Tensor, dict[str, object]]:
        return self._state

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._muon_optimizer is not None:
            self._muon_optimizer.zero_grad(set_to_none=set_to_none)
        if self._adamw_optimizer is not None:
            self._adamw_optimizer.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None) -> None | torch.Tensor:
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        else:
            loss = None

        _raise_if_sparse_gradients(
            parameter for group in self.param_groups for parameter in group["params"]
        )
        if self._muon_optimizer is not None:
            self._muon_optimizer.step()
        if self._adamw_optimizer is not None:
            self._adamw_optimizer.step()
        return loss

    def add_param_group(self, param_group: Mapping[str, object]) -> None:
        raise NotImplementedError("Dynamic param groups are not supported in mixed optimizer")

    def state_dict(self) -> dict[str, Any]:
        return {
            "muon": self._muon_optimizer.state_dict() if self._muon_optimizer is not None else {},
            "adamw": self._adamw_optimizer.state_dict()
            if self._adamw_optimizer is not None
            else {},
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        muon_state = state_dict.get("muon")
        adamw_state = state_dict.get("adamw")
        if muon_state is None and self._muon_optimizer is not None:
            raise ValueError("Missing `muon` state in optimizer checkpoint")
        if adamw_state is None and self._adamw_optimizer is not None:
            raise ValueError("Missing `adamw` state in optimizer checkpoint")
        if self._muon_optimizer is not None:
            self._muon_optimizer.load_state_dict(muon_state)  # type: ignore[arg-type]
        if self._adamw_optimizer is not None:
            self._adamw_optimizer.load_state_dict(adamw_state)  # type: ignore[arg-type]


def build_mixed_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    *,
    lr: float = 0.001,
    momentum: float = 0.95,
    weight_decay: float = 0.0001,
) -> _MuonAdamWMixedOptimizer:
    buckets = partition_optimizer_parameters(parameters)
    if not buckets.muon and not buckets.adamw:
        raise ValueError("No parameters provided to optimizer factory")

    muon_optimizer = None
    if buckets.muon:
        try:
            from muon import SingleDeviceMuon
        except Exception as exc:
            raise RuntimeError(
                "Muon optimizer is unavailable; Muon cannot be silently replaced by AdamW."
                " Install muon-optimizer or set optimizer config to exclude Muon path."
            ) from exc
        muon_optimizer = SingleDeviceMuon(
            buckets.muon,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    adamw_optimizer = (
        AdamW(buckets.adamw, lr=lr, weight_decay=weight_decay) if buckets.adamw else None
    )

    return _MuonAdamWMixedOptimizer(muon_optimizer=muon_optimizer, adamw_optimizer=adamw_optimizer)


def build_schedulefree_optimizer(
    optimizer: Optimizer,
    *,
    momentum: float = 0.9,
    weight_decay_at_y: float = 0.0,
    weight_lr_power: float = 2.0,
    r: float = 0.0,
) -> ScheduleFreeWrapper:
    if isinstance(optimizer, _MuonAdamWMixedOptimizer):
        if optimizer._muon_optimizer is not None and optimizer._adamw_optimizer is not None:
            raise RuntimeError(
                "schedulefree wrapper is unsupported for mixed Muon+AdamW optimizer in current stack"
            )
        if optimizer._muon_optimizer is not None:
            raise RuntimeError(
                "Muon-only mixed optimizer is not supported by schedule-free wrapper."
            )
        from schedulefree import AdamWScheduleFree

        return AdamWScheduleFree(optimizer.param_groups)

    if isinstance(optimizer, AdamW):
        from schedulefree import AdamWScheduleFree

        return AdamWScheduleFree(optimizer.param_groups)

    return ScheduleFreeWrapper(
        optimizer,
        momentum=momentum,
        weight_decay_at_y=weight_decay_at_y,
        weight_lr_power=weight_lr_power,
        r=r,
    )


class AutoMuonWithAuxAdam(Optimizer):
    """Schedule-free-safe Muon optimizer with AdamW-style auxiliary updates.

    Port of the source AutoMuonWithAuxAdam adapter: it reuses the official
    muon update functions but initialises per-parameter state by key
    membership instead of ``len(state) == 0``, because ScheduleFreeWrapper
    stores its own ``z`` entry in the base optimizer state before the first
    step runs.
    """

    def __init__(self, param_groups: list[dict[str, Any]]) -> None:
        for group in param_groups:
            if "use_muon" not in group:
                raise ValueError("each param group must set use_muon")
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon_group(group)
            else:
                self._step_adam_group(group)
        return loss

    def _step_muon_group(self, group: dict[str, Any]) -> None:
        from muon import muon_update

        lr = group["lr"]
        weight_decay = group["weight_decay"]
        for param in group["params"]:
            if param.grad is None:
                continue
            if param.grad.is_sparse:
                raise ValueError(
                    "sparse gradients are not supported by the configured optimizer factories"
                )
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            update = muon_update(
                param.grad,
                state["momentum_buffer"],
                beta=group["momentum"],
                ns_steps=group["ns_steps"],
                nesterov=group["nesterov"],
            )
            if weight_decay:
                param.mul_(1 - lr * weight_decay)
            param.add_(update.reshape_as(param), alpha=-lr)

    def _step_adam_group(self, group: dict[str, Any]) -> None:
        from muon import adam_update

        lr = group["lr"]
        weight_decay = group["weight_decay"]
        for param in group["params"]:
            if param.grad is None:
                continue
            if param.grad.is_sparse:
                raise ValueError(
                    "sparse gradients are not supported by the configured optimizer factories"
                )
            state = self.state[param]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)
            state["step"] += 1
            update = adam_update(
                param.grad,
                state["exp_avg"],
                state["exp_avg_sq"],
                state["step"],
                group["betas"],
                group["eps"],
            )
            if weight_decay:
                param.mul_(1 - lr * weight_decay)
            param.add_(update, alpha=-lr)


def build_muon_schedulefree_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    *,
    lr: float = 0.005,
    momentum: float = 0.95,
    weight_decay: float = 0.01,
    nesterov: bool = True,
    ns_steps: int = 5,
    adam_lr: float = 0.00025,
    adam_betas: tuple[float, float] = (0.9, 0.95),
    adam_eps: float = 1e-10,
    adam_weight_decay: float | None = None,
    schedule_momentum: float = 0.9,
    weight_decay_at_y: float = 0.0,
    weight_lr_power: float = 2.0,
    r: float = 0.0,
) -> ScheduleFreeWrapper:
    """Schedule-free wrapper around a single Muon+AuxAdam base optimizer.

    Mirrors the source AutoMuonScheduleFreeOptimizer recipe: 2-D/4-D tensors
    get Muon updates, the remaining tensors get AdamW-style auxiliary updates,
    and the whole base optimizer is wrapped by ScheduleFreeWrapper. Unlike
    ``build_mixed_optimizer`` this uses a single base optimizer instance,
    which is what the schedule-free wrapper requires.
    """
    buckets = partition_optimizer_parameters(parameters)
    if not buckets.muon and not buckets.adamw:
        raise ValueError("No parameters provided to optimizer factory")

    try:
        from muon import adam_update, muon_update  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Muon optimizer is unavailable; Muon cannot be silently replaced by AdamW."
            " Install muon-optimizer or set optimizer config to exclude Muon path."
        ) from exc

    if adam_weight_decay is None:
        adam_weight_decay = weight_decay

    param_groups: list[dict[str, Any]] = []
    if buckets.muon:
        param_groups.append(
            dict(
                params=buckets.muon,
                use_muon=True,
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                nesterov=nesterov,
                ns_steps=ns_steps,
            )
        )
    if buckets.adamw:
        param_groups.append(
            dict(
                params=buckets.adamw,
                use_muon=False,
                lr=adam_lr,
                betas=adam_betas,
                eps=adam_eps,
                weight_decay=adam_weight_decay,
            )
        )

    base = AutoMuonWithAuxAdam(param_groups)
    return ScheduleFreeWrapper(
        base,
        momentum=schedule_momentum,
        weight_decay_at_y=weight_decay_at_y,
        weight_lr_power=weight_lr_power,
        r=r,
    )


class LeSamOptimizer:
    """Lightweight two-step optimizer wrapper for LE-SAM style updates."""

    def __init__(
        self,
        base_optimizer: Optimizer,
        *,
        sigma: float = 0.05,
        adaptive: bool = False,
        eps: float = 1e-12,
    ) -> None:
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.base_optimizer = base_optimizer
        self.sigma = float(sigma)
        self.adaptive = bool(adaptive)
        self.eps = float(eps)
        self.last_perturbation: list[torch.Tensor] = []
        self._is_perturbed = False

        # Keep an alias to the wrapped optimizer state for resume/inspection parity.
        self._state = self.base_optimizer.state

    @property
    def param_groups(self) -> list[dict[str, object]]:
        return self.base_optimizer.param_groups

    @property
    def state(self) -> MutableMapping[torch.Tensor, dict[str, object]]:
        return self._state

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @property
    def defaults(self) -> dict[str, object]:
        return self.base_optimizer.defaults

    def _parameter_iterator(self) -> Iterable[torch.Tensor]:
        for group in self.param_groups:
            yield from group.get("params", [])

    def _grad_norm(self, parameters: Iterable[torch.Tensor]) -> torch.Tensor:
        first_grad = None
        norm_sq = torch.tensor(0.0, dtype=torch.float32)
        for parameter in parameters:
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().to(dtype=torch.float32)
            if self.adaptive:
                grad = grad * parameter.detach().abs().to(dtype=grad.dtype)
            if first_grad is None:
                first_grad = grad
            norm_sq = norm_sq + torch.sum(grad * grad)
        if first_grad is None:
            return torch.tensor(0.0, device=norm_sq.device)
        norm_sq = norm_sq.to(device=first_grad.device)
        return torch.sqrt(
            norm_sq + torch.tensor(self.eps, device=first_grad.device, dtype=norm_sq.dtype)
        )

    def first_step(self, *, zero_grad: bool = True) -> None:
        self.last_perturbation = []
        if self._is_perturbed:
            raise RuntimeError("cannot call first_step twice without restore")

        parameters = tuple(self._parameter_iterator())
        grad_norm = self._grad_norm(parameters)

        if float(grad_norm.item()) <= 0.0:
            return

        scale = self.sigma / (grad_norm + self.eps)
        for parameter in parameters:
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach()
            if self.adaptive:
                grad = grad * parameter.detach().abs()
            perturbation = grad * scale
            state = self.state[parameter]
            state["lesam_original_param"] = parameter.data.detach().clone()
            state["lesam_perturbation"] = perturbation.detach().clone()
            self.last_perturbation.append(perturbation.detach().clone())
            parameter.data.add_(perturbation)

            if zero_grad:
                parameter.grad = None

        self._is_perturbed = True

    def restore(self, *, zero_grad: bool = False) -> None:
        if not self._is_perturbed:
            raise RuntimeError("restore called before first_step")

        for parameter in self._parameter_iterator():
            state = self.state.get(parameter, {})
            original = state.get("lesam_original_param")
            if original is not None:
                parameter.data.copy_(original)
                state.pop("lesam_original_param", None)
                state.pop("lesam_perturbation", None)
            if zero_grad:
                parameter.grad = None
        self._is_perturbed = False

    def base_step(self, closure=None) -> None | torch.Tensor:
        if self._is_perturbed:
            raise RuntimeError("restore required before base_step")
        return self.base_optimizer.step(closure=closure)

    def second_step(self, closure=None) -> None | torch.Tensor:
        if not self._is_perturbed:
            raise RuntimeError("first_step must be called before second_step")
        self.restore()
        return self.base_step(closure=closure)

    def step(self, closure=None) -> None | torch.Tensor:
        return self.base_optimizer.step(closure=closure)

    def state_dict(self) -> dict[str, Any]:
        state = self.base_optimizer.state_dict()
        state["lesam_meta"] = {
            "sigma": self.sigma,
            "adaptive": self.adaptive,
            "eps": self.eps,
        }
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        meta = state.get("lesam_meta", {})
        if not isinstance(meta, Mapping):
            raise TypeError("lesam_meta must be a mapping when loading LE-SAM state")
        restored_sigma = meta.get("sigma")
        restored_adaptive = meta.get("adaptive")
        restored_eps = meta.get("eps")
        if restored_sigma is not None:
            self.sigma = float(restored_sigma)
        if restored_adaptive is not None:
            self.adaptive = bool(restored_adaptive)
        if restored_eps is not None:
            self.eps = float(restored_eps)

        payload = dict(state)
        payload.pop("lesam_meta", None)
        self.base_optimizer.load_state_dict(payload)


def build_lesam_optimizer(
    base_optimizer: Optimizer,
    *,
    sigma: float = 0.05,
    adaptive: bool = False,
    eps: float = 1e-12,
) -> LeSamOptimizer:
    return LeSamOptimizer(
        base_optimizer=base_optimizer,
        sigma=sigma,
        adaptive=adaptive,
        eps=eps,
    )
