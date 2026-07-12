from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator, Mapping
from typing import Any

import torch
from torch import nn


class ExponentialMovingAverage:
    """EMA wrapper that tracks model parameters and buffers.

    The wrapper keeps a detached EMA copy of all model tensors and can
    temporarily swap EMA tensors into the model for evaluation.
    """

    _STATE_VERSION = 1

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float = 0.999,
        warmup: int = 0,
    ) -> None:
        self.decay, self.warmup, self.num_updates = self._normalize_state_metadata(
            decay=decay,
            warmup=warmup,
            num_updates=0,
        )

        self.model = model

        self._parameters = dict(model.named_parameters())
        self._buffers = dict(model.named_buffers())

        self._ema_parameters = {
            name: tensor.detach().clone() for name, tensor in self._parameters.items()
        }
        self._ema_buffers = {
            name: tensor.detach().clone() for name, tensor in self._buffers.items()
        }

    @property
    def state_id(self) -> str:
        return "ema"

    @property
    def version(self) -> int:
        return self._STATE_VERSION

    def _effective_decay(self) -> float:
        if self.warmup <= 0:
            return self.decay
        # warmup schedule: progressively increase decay until the configured
        # target decay is reached.
        warmup_decay = self.num_updates / (self.num_updates + self.warmup)
        return min(self.decay, warmup_decay)

    @staticmethod
    def _blend(shadow: torch.Tensor, value: torch.Tensor, decay: float) -> None:
        if not torch.is_floating_point(shadow):
            if shadow.dtype != value.dtype:
                raise ValueError("EMA tensor dtype mismatch for non-floating tensor")
            shadow.copy_(value)
            return

        shadow.mul_(decay).add_(value, alpha=1.0 - decay)

    @staticmethod
    def _load_tensor(
        target: torch.Tensor,
        state: torch.Tensor,
        *,
        name: str,
    ) -> None:
        if not isinstance(state, torch.Tensor):
            raise ValueError(f"EMA state for {name!r} is not a tensor")
        if tuple(state.shape) != tuple(target.shape):
            raise ValueError(f"EMA state shape mismatch for {name!r}: {state.shape}")
        target.copy_(state.to(device=target.device, dtype=target.dtype))

    @staticmethod
    def _normalize_state_metadata(
        *,
        decay: object,
        warmup: object,
        num_updates: object,
    ) -> tuple[float, int, int]:
        if not isinstance(decay, (int, float)):
            raise ValueError("EMA state is missing or invalid `decay`")
        if not 0.0 <= float(decay) <= 1.0:
            raise ValueError(f"decay must be in [0, 1], got {decay!r}")
        if not isinstance(warmup, int):
            raise ValueError("EMA state is missing or invalid `warmup`")
        if warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {warmup!r}")
        if not isinstance(num_updates, int):
            raise ValueError("EMA state is missing or invalid `num_updates`")
        if num_updates < 0:
            raise ValueError(f"num_updates must be >= 0, got {num_updates!r}")

        return float(decay), int(warmup), int(num_updates)

    @staticmethod
    def _align_shadow(shadow: torch.Tensor, live: torch.Tensor) -> torch.Tensor:
        if shadow.device == live.device and shadow.dtype == live.dtype:
            return shadow
        return shadow.to(device=live.device, dtype=live.dtype)

    def update(self) -> None:
        self.num_updates += 1
        decay = self._effective_decay()
        self._parameters = dict(self.model.named_parameters())
        self._buffers = dict(self.model.named_buffers())

        with torch.no_grad():
            for name, shadow in self._ema_parameters.items():
                live = self._parameters[name]
                shadow = self._align_shadow(shadow, live.data)
                self._ema_parameters[name] = shadow
                self._blend(shadow, live.data, decay)

            for name, shadow in self._ema_buffers.items():
                live = self._buffers[name]
                shadow = self._align_shadow(shadow, live)
                self._ema_buffers[name] = shadow
                self._blend(shadow, live, decay)

    @contextmanager
    def swap_in(self) -> Iterator[nn.Module]:
        backup_parameters: dict[str, torch.Tensor] = {}
        backup_buffers: dict[str, torch.Tensor] = {}
        was_training = self.model.training
        self._parameters = dict(self.model.named_parameters())
        self._buffers = dict(self.model.named_buffers())

        try:
            self.model.eval()
            for name, live in self._parameters.items():
                backup_parameters[name] = live.data.detach().clone()
                live.data.copy_(self._ema_parameters[name].to(device=live.device))

            for name, live in self._buffers.items():
                backup_buffers[name] = live.detach().clone()
                buffer_ema = self._ema_buffers[name].to(device=live.device)
                if torch.is_floating_point(live) and torch.is_floating_point(buffer_ema):
                    live.copy_(buffer_ema)
                else:
                    live.copy_(buffer_ema.to(dtype=live.dtype))

            yield self.model
        finally:
            for name, live in self._parameters.items():
                live.data.copy_(backup_parameters[name].to(device=live.device))
            for name, live in self._buffers.items():
                live.copy_(backup_buffers[name].to(device=live.device))
            if was_training:
                self.model.train()

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "state_id": self.state_id,
            "state": {
                "parameters": {
                    name: tensor.detach().to(device="cpu")
                    for name, tensor in self._ema_parameters.items()
                },
                "buffers": {
                    name: tensor.detach().to(device="cpu")
                    for name, tensor in self._ema_buffers.items()
                },
            },
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if not isinstance(state_dict.get("version"), int):
            raise ValueError("EMA state is missing required `version`")
        if state_dict["version"] != self.version:
            raise ValueError(
                f"EMA state version mismatch: expected {self.version}, got {state_dict['version']}"
            )
        if state_dict.get("state_id") != self.state_id:
            raise ValueError("EMA state_id mismatch")

        state = state_dict.get("state")
        if not isinstance(state, Mapping):
            raise ValueError("EMA state is missing or invalid `state` section")
        parameters = state.get("parameters")
        buffers = state.get("buffers")
        if not isinstance(parameters, Mapping):
            raise ValueError("EMA state is missing or invalid `state.parameters`")
        if not isinstance(buffers, Mapping):
            raise ValueError("EMA state is missing or invalid `state.buffers`")

        missing_parameter_names = set(self._ema_parameters) - set(parameters)
        missing_buffer_names = set(self._ema_buffers) - set(buffers)
        extra_parameter_names = set(parameters) - set(self._ema_parameters)
        extra_buffer_names = set(buffers) - set(self._ema_buffers)
        if missing_parameter_names or extra_parameter_names:
            raise ValueError(
                "EMA parameter keys mismatch. "
                f"missing={sorted(missing_parameter_names)}, extra={sorted(extra_parameter_names)}"
            )
        if missing_buffer_names or extra_buffer_names:
            raise ValueError(
                "EMA buffer keys mismatch. "
                f"missing={sorted(missing_buffer_names)}, extra={sorted(extra_buffer_names)}"
            )

        decay, warmup, num_updates = self._normalize_state_metadata(
            decay=state_dict.get("decay"),
            warmup=state_dict.get("warmup"),
            num_updates=state_dict.get("num_updates"),
        )

        for name, shadow in self._ema_parameters.items():
            self._load_tensor(shadow, parameters[name], name=name)
        for name, shadow in self._ema_buffers.items():
            self._load_tensor(shadow, buffers[name], name=name)

        self.decay = float(decay)
        self.warmup = int(warmup)
        self.num_updates = int(num_updates)
