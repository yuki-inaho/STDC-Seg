from __future__ import annotations

import pytest
import torch
from torch import nn

from rgbd_seg.ema import ExponentialMovingAverage


class _EMAContractModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))
        self.register_buffer("buffer", torch.tensor([2.0]))


def test_ema_update_applies_decay_to_parameters_and_buffers() -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model, decay=0.5, warmup=0)

    with torch.no_grad():
        model.weight.fill_(3.0)
        model.buffer.fill_(10.0)

    ema.update()

    state = ema.state_dict()
    assert state["decay"] == 0.5
    assert state["warmup"] == 0
    assert state["num_updates"] == 1
    assert torch.allclose(state["state"]["parameters"]["weight"], torch.tensor([2.0]))
    assert torch.allclose(state["state"]["buffers"]["buffer"], torch.tensor([6.0]))


def test_ema_swap_in_context_restores_model_after_exception() -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model, decay=0.5, warmup=0)

    with torch.no_grad():
        model.weight.fill_(3.0)
        model.buffer.fill_(10.0)
    ema.update()

    with pytest.raises(RuntimeError):
        with ema.swap_in():
            assert torch.allclose(model.weight, torch.tensor([2.0]))
            assert torch.allclose(model.buffer, torch.tensor([6.0]))
            raise RuntimeError("intentional failure")

    with torch.no_grad():
        model.weight.fill_(5.0)
        model.buffer.fill_(11.0)

    with ema.swap_in():
        with torch.no_grad():
            model.weight.fill_(7.0)
            model.buffer.fill_(13.0)

    assert torch.allclose(model.weight, torch.tensor([5.0]))
    assert torch.allclose(model.buffer, torch.tensor([11.0]))


def test_ema_state_dict_roundtrip() -> None:
    source = _EMAContractModel()
    ema_source = ExponentialMovingAverage(source, decay=0.5, warmup=0)

    with torch.no_grad():
        source.weight.fill_(4.0)
        source.buffer.fill_(12.0)
    ema_source.update()

    target = _EMAContractModel()
    with torch.no_grad():
        target.weight.fill_(9.0)
        target.buffer.fill_(19.0)
    ema_target = ExponentialMovingAverage(target, decay=0.2, warmup=2)

    ema_target.load_state_dict(ema_source.state_dict())
    assert ema_target.state_dict()["decay"] == 0.5
    assert ema_target.state_dict()["warmup"] == 0
    assert ema_target.state_dict()["num_updates"] == 1

    with ema_target.swap_in():
        assert torch.allclose(target.weight, torch.tensor([2.5]))
        assert torch.allclose(target.buffer, torch.tensor([7.0]))


def test_ema_warmup_has_effect_on_decay() -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model, decay=0.9, warmup=2)

    with torch.no_grad():
        model.weight.fill_(3.0)
        model.buffer.fill_(10.0)
    ema.update()

    first = ema.state_dict()["state"]["parameters"]["weight"].item()
    first_decay = 1 / 3
    assert first == pytest.approx(first_decay * 1.0 + (1.0 - first_decay) * 3.0)

    with torch.no_grad():
        model.weight.fill_(7.0)
        model.buffer.fill_(20.0)
    ema.update()

    second = ema.state_dict()["state"]["parameters"]["weight"].item()
    second_decay = 2 / 4
    assert second == pytest.approx(second_decay * first + (1.0 - second_decay) * 7.0)


def _ema_state_dict(
    model: nn.Module,
    *,
    decay: float = 0.5,
    warmup: int = 0,
) -> dict:
    ema = ExponentialMovingAverage(model, decay=decay, warmup=warmup)
    ema.update()
    return ema.state_dict()


@pytest.mark.parametrize(
    ("state", "match"),
    [
        ({"decay": -0.1}, "decay must be in"),
        ({"decay": 1.1}, "decay must be in"),
        ({"warmup": -1}, "warmup must be"),
        ({"num_updates": -1}, "num_updates must be"),
    ],
)
def test_ema_load_state_dict_rejects_invalid_metadata_values(
    state: dict[str, object],
    match: str,
) -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model)
    payload = _ema_state_dict(model)
    payload.update(state)

    with pytest.raises(ValueError, match=match):
        ema.load_state_dict(payload)


def test_ema_load_state_dict_rejects_version_or_state_id_mismatch() -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model)
    payload = _ema_state_dict(model)
    payload["version"] = 0

    with pytest.raises(ValueError, match="version"):
        ema.load_state_dict(payload)

    payload["version"] = ema.version
    payload["state_id"] = "other"
    with pytest.raises(ValueError, match="state_id"):
        ema.load_state_dict(payload)


@pytest.mark.parametrize(
    ("modify", "match"),
    [
        (lambda payload: payload["state"]["parameters"].pop("weight"), "parameter keys mismatch"),
        (
            lambda payload: payload["state"]["parameters"].__setitem__("bias", torch.tensor([1.0])),
            "parameter keys mismatch",
        ),
        (lambda payload: payload["state"]["buffers"].pop("buffer"), "buffer keys mismatch"),
        (
            lambda payload: payload["state"]["buffers"].__setitem__("extra", torch.tensor([1.0])),
            "buffer keys mismatch",
        ),
    ],
)
def test_ema_load_state_dict_rejects_key_mismatches(
    modify: object,
    match: str,
) -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model)
    payload = _ema_state_dict(model)
    modify(payload)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=match):
        ema.load_state_dict(payload)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("state.parameters.weight", torch.tensor([1.0, 2.0])),
        ("state.buffers.buffer", torch.tensor([1.0, 2.0])),
    ],
)
def test_ema_load_state_dict_rejects_tensor_shape_mismatch(
    path: str,
    value: torch.Tensor,
) -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model)
    payload = _ema_state_dict(model)
    section, key = path.rsplit(".", 1)
    container = payload
    for segment in section.split("."):
        container = container[segment]  # type: ignore[assignment]
    container[key] = value

    with pytest.raises(ValueError):
        ema.load_state_dict(payload)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_ema_update_tracks_shadow_device_after_post_init_model_move() -> None:
    model = _EMAContractModel()
    ema = ExponentialMovingAverage(model, decay=0.5, warmup=0)

    model.to("cuda")
    with torch.no_grad():
        model.weight.fill_(4.0)
        model.buffer.fill_(8.0)

    ema.update()

    state = ema.state_dict()
    assert state["state"]["parameters"]["weight"].device.type == "cpu"
    assert state["state"]["buffers"]["buffer"].device.type == "cpu"

    with ema.swap_in():
        assert torch.allclose(
            model.weight,
            torch.tensor([2.5], device=model.weight.device),
        )
        assert torch.allclose(
            model.buffer,
            torch.tensor([5.0], device=model.buffer.device),
        )
