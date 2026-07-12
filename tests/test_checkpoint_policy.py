from __future__ import annotations

import torch
import pytest
from torch import nn

from rgbd_seg.checkpoints import (
    CheckpointSchemaError,
    best_filename,
    choose_best_source,
    load_best_ema_checkpoint,
    load_best_raw_checkpoint,
    load_last_checkpoint,
    load_load_from_checkpoint,
    save_best_ema_checkpoint,
    save_best_raw_checkpoint,
    save_last_checkpoint,
    save_load_from_checkpoint,
    should_update_best,
)
from rgbd_seg.ema import ExponentialMovingAverage


class _TinyModel(nn.Module):
    def __init__(self, in_channels: int = 4, n_classes: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.linear = nn.Linear(in_channels, n_classes, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:  # pragma: no cover - simple forward
        return self.linear(value)


class _DummyScheduler:
    def __init__(self) -> None:
        self.state_value = 0

    def state_dict(self) -> dict[str, int]:
        return {"state_value": self.state_value}

    def load_state_dict(self, state: dict[str, object]) -> None:
        value = state.get("state_value")
        if not isinstance(value, int):
            raise TypeError("state_value must be int")
        self.state_value = value


class _DummyScaler:
    def __init__(self, scale: int) -> None:
        self.scale = scale

    def state_dict(self) -> dict[str, int]:
        return {"scale": self.scale}

    def load_state_dict(self, state: dict[str, object]) -> None:
        value = state.get("scale")
        if not isinstance(value, int):
            raise TypeError("scale must be int")
        self.scale = value


def _assert_nested_mapping(
    left: dict[str, object],
    right: dict[str, object],
    *,
    context: str = "",
) -> None:
    assert left.keys() == right.keys(), f"{context}: keys mismatch"
    for key in left:
        left_value = left[key]
        right_value = right[key]
        if isinstance(left_value, dict):
            assert isinstance(right_value, dict), f"{context}.{key}: type mismatch"
            _assert_nested_mapping(
                left_value, right_value, context=f"{context}.{key}" if context else key
            )
        elif isinstance(left_value, torch.Tensor):
            assert isinstance(right_value, torch.Tensor), f"{context}.{key}: type mismatch"
            assert torch.equal(left_value, right_value), f"{context}.{key}: tensor mismatch"
        else:
            assert left_value == right_value, f"{context}.{key}: value mismatch"


def test_best_checkpoint_policy_selection_update_and_filenames_are_distinct(tmp_path):
    assert choose_best_source(0.73, 0.73) == "best_ema"
    assert choose_best_source(0.81, 0.73) == "best_raw"
    assert choose_best_source(0.72, 0.91) == "best_ema"
    assert should_update_best(None, 0.5) is True
    assert should_update_best(0.6, 0.6) is False
    assert should_update_best(0.6, 0.7) is True

    raw_path = best_filename(tmp_path, "raw", metric_name="mDice")
    ema_path = best_filename(tmp_path, "ema", metric_name="mDice")
    assert raw_path != ema_path

    assert raw_path.name.startswith("best_raw")
    assert ema_path.name.startswith("best_ema")


def test_best_raw_and_best_ema_checkpoints_separate_schema_and_state(tmp_path):
    model = _TinyModel(4, 3)
    ema = ExponentialMovingAverage(model, decay=0.9)

    raw_path = best_filename(tmp_path / "one", "raw", metric_name="mDice")
    ema_path = best_filename(tmp_path / "two", "ema", metric_name="mDice")

    save_best_raw_checkpoint(
        raw_path,
        model=model,
        metric_name="mDice",
        metric_value=0.75,
        iteration=10,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )
    ema.update()
    expected_ema_state = ema.state_dict()
    save_best_ema_checkpoint(
        ema_path,
        model=model,
        ema=ema,
        metric_name="mDice",
        metric_value=0.80,
        iteration=12,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )

    loaded_raw = torch.load(raw_path, map_location="cpu")
    loaded_ema = torch.load(ema_path, map_location="cpu")

    assert loaded_raw["checkpoint_type"] == "best_raw"
    assert loaded_ema["checkpoint_type"] == "best_ema"
    assert loaded_raw["state"]["ema"] is None
    assert isinstance(loaded_ema["state"]["ema"], dict)

    returned_raw = load_best_raw_checkpoint(
        raw_path,
        model=model,
        in_channels=4,
        n_classes=3,
    )
    returned_ema = load_best_ema_checkpoint(
        ema_path,
        model=model,
        ema=ema,
        in_channels=4,
        n_classes=3,
    )

    assert returned_raw == {
        "metric_name": "mDice",
        "metric_value": 0.75,
        "iteration": 10,
        "schema_version": 1,
    }
    assert returned_ema == {
        "metric_name": "mDice",
        "metric_value": 0.80,
        "iteration": 12,
        "schema_version": 1,
    }
    _assert_nested_mapping(expected_ema_state, ema.state_dict())


def test_best_raw_and_best_ema_save_rejects_existing_path_without_explicit_overwrite(tmp_path):
    model = _TinyModel(4, 3)
    path = best_filename(tmp_path / "best", "raw", metric_name="mDice")
    save_best_raw_checkpoint(
        path,
        model=model,
        metric_name="mDice",
        metric_value=0.5,
        iteration=1,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        save_best_raw_checkpoint(
            path,
            model=model,
            metric_name="mDice",
            metric_value=0.6,
            iteration=2,
            in_channels=4,
            n_classes=3,
        )

    # Explicit overwrite allows replacing the same path.
    save_best_raw_checkpoint(
        path,
        model=model,
        metric_name="mDice",
        metric_value=0.6,
        iteration=2,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )
    overwritten = torch.load(path, map_location="cpu")
    assert overwritten["metadata"]["metric_value"] == 0.6
    assert overwritten["metadata"]["iteration"] == 2


def test_best_ema_checkpoint_save_rejects_existing_path_without_explicit_overwrite(tmp_path):
    model = _TinyModel(4, 3)
    ema = ExponentialMovingAverage(model, decay=0.9)
    path = best_filename(tmp_path / "best", "ema", metric_name="mDice")

    save_best_ema_checkpoint(
        path,
        model=model,
        ema=ema,
        metric_name="mDice",
        metric_value=0.80,
        iteration=1,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        save_best_ema_checkpoint(
            path,
            model=model,
            ema=ema,
            metric_name="mDice",
            metric_value=0.90,
            iteration=2,
            in_channels=4,
            n_classes=3,
        )

    save_best_ema_checkpoint(
        path,
        model=model,
        ema=ema,
        metric_name="mDice",
        metric_value=0.90,
        iteration=2,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )
    overwritten = torch.load(path, map_location="cpu")
    assert overwritten["metadata"]["metric_value"] == 0.90
    assert overwritten["metadata"]["iteration"] == 2


def test_last_checkpoint_load_restores_resume_state_and_iteration(tmp_path):
    torch.manual_seed(123)
    model = _TinyModel(4, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.07, momentum=0.9)
    scheduler = _DummyScheduler()
    scheduler.state_value = 11
    scaler = _DummyScaler(512)
    ema = ExponentialMovingAverage(model, decay=0.9)

    x = torch.ones(2, 4)
    loss = model(x).sum()
    loss.backward()
    optimizer.step()
    ema.update()

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.full_like(parameter, 5.0))
    saved_state = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    saved_ema_state = ema.state_dict()

    # Build an RNG expectation that should hold after restore.
    torch.manual_seed(7)
    torch.rand(1)
    rng_state_for_checkpoint = torch.random.get_rng_state()
    torch.random.set_rng_state(rng_state_for_checkpoint)
    expected_rand = torch.rand(1)
    torch.random.set_rng_state(rng_state_for_checkpoint)

    checkpoint_path = tmp_path / "last.pt"
    save_last_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        ema=ema,
        in_channels=4,
        n_classes=3,
        iteration=77,
    )

    # Mutate states after save and verify all resume channels are restored.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.0)
    optimizer.param_groups[0]["lr"] = 1.0
    scheduler.state_value = 999
    scaler.scale = 1
    ema.num_updates = 0
    torch.manual_seed(999)

    loaded = load_last_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        ema=ema,
        in_channels=4,
        n_classes=3,
    )

    assert loaded["iteration"] == 77
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.detach(), saved_state[name])
    assert optimizer.param_groups[0]["lr"] == 0.07
    assert scheduler.state_value == 11
    assert scaler.scale == 512
    _assert_nested_mapping(saved_ema_state["state"], ema.state_dict()["state"])
    assert ema.num_updates == saved_ema_state["num_updates"]
    assert torch.equal(torch.rand(1), expected_rand)


def test_load_from_only_restores_model_weights_not_optimizer_state(tmp_path):
    model = _TinyModel(4, 3)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.5)

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    x = torch.ones(1, 4)
    model(x).sum().backward()
    optimizer.step()
    saved_lr = optimizer.param_groups[0]["lr"]

    load_from_path = tmp_path / "load_from.pt"
    save_load_from_checkpoint(
        load_from_path,
        model=model,
        in_channels=4,
        n_classes=3,
    )
    saved_state = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(8.0)
    optimizer.param_groups[0]["lr"] = 0.99

    returned = load_load_from_checkpoint(
        load_from_path,
        model=model,
        in_channels=4,
        n_classes=3,
    )

    assert returned["checkpoint_type"] == "load_from"
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.detach(), saved_state[name])
    assert optimizer.param_groups[0]["lr"] == 0.99
    assert saved_lr != optimizer.param_groups[0]["lr"]


def test_checkpoint_strict_mismatch_blocks_schema_version_and_model_metadata(tmp_path):
    model = _TinyModel(4, 3)
    path = tmp_path / "bad.pt"
    save_load_from_checkpoint(path, model=model, in_channels=4, n_classes=3)

    payload = torch.load(path, map_location="cpu")
    payload["schema_version"] = 0
    payload["metadata"]["model"]["in_channels"] = 2
    torch.save(payload, path)

    with pytest.raises(CheckpointSchemaError, match="strict checkpoint mismatch") as exception:
        load_load_from_checkpoint(path, model=model, in_channels=4, n_classes=3)
    message = str(exception.value)
    assert "schema_version" in message
    assert "metadata.model.in_channels" in message


def test_checkpoint_strict_mismatch_blocks_n_classes(tmp_path):
    model = _TinyModel(4, 3)
    path = tmp_path / "bad_n_classes.pt"
    save_load_from_checkpoint(path, model=model, in_channels=4, n_classes=3)

    payload = torch.load(path, map_location="cpu")
    payload["metadata"]["model"]["n_classes"] = 9
    torch.save(payload, path)

    with pytest.raises(CheckpointSchemaError, match="strict checkpoint mismatch") as exception:
        load_load_from_checkpoint(path, model=model, in_channels=4, n_classes=3)
    assert "metadata.model.n_classes" in str(exception.value)


def test_checkpoint_strict_mismatch_enumerates_last_state_internal_field_types(tmp_path):
    model = _TinyModel(4, 3)
    path = tmp_path / "bad_last_state.pt"
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = _DummyScheduler()
    scaler = _DummyScaler(1)
    ema = ExponentialMovingAverage(model, decay=0.9)

    save_last_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        ema=ema,
        in_channels=4,
        n_classes=3,
        iteration=10,
    )

    payload = torch.load(path, map_location="cpu")
    payload["state"]["optimizer"] = []
    payload["state"]["scheduler"] = None
    payload["state"]["scaler"] = object()
    payload["state"]["ema"] = "not-a-mapping"
    payload["state"]["rng"] = {"torch_cpu": [1, 2, 3]}
    payload["state"]["model"] = ["not", "a", "mapping"]
    torch.save(payload, path)

    with pytest.raises(CheckpointSchemaError, match="strict checkpoint mismatch") as exception:
        load_last_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            ema=ema,
            in_channels=4,
            n_classes=3,
        )
    message = str(exception.value)
    assert "state.optimizer: must be a mapping" in message
    assert "state.scheduler: must be a mapping" in message
    assert "state.scaler: must be a mapping" in message
    assert "state.ema: must be a mapping" in message
    assert "state.rng.torch_cpu: must be a tensor" in message
    assert "state.model: must be a mapping" in message


def test_best_ema_checkpoint_strict_mismatch_rejects_non_mapping_state(tmp_path):
    model = _TinyModel(4, 3)
    ema = ExponentialMovingAverage(model, decay=0.9)
    path = tmp_path / "best_ema_invalid.pt"

    save_best_ema_checkpoint(
        path,
        model=model,
        ema=ema,
        metric_name="mDice",
        metric_value=0.8,
        iteration=1,
        in_channels=4,
        n_classes=3,
        overwrite=True,
    )
    payload = torch.load(path, map_location="cpu")
    payload["state"]["ema"] = ["invalid"]
    torch.save(payload, path)

    with pytest.raises(CheckpointSchemaError, match="strict checkpoint mismatch") as exception:
        load_best_ema_checkpoint(
            path,
            model=model,
            ema=ema,
            in_channels=4,
            n_classes=3,
        )
    assert "state.ema: must be a mapping" in str(exception.value)
