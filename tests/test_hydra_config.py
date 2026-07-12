import pytest

from tools.train_rgbd import compose_rgbd_config


def _set_root(monkeypatch: pytest.MonkeyPatch, value: str = "/tmp/staged_rgbd_data_root") -> None:
    monkeypatch.setenv("STDC_RGBD_DATA_ROOT", value)


def test_default_compose_outputs_resolved_values(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_root(monkeypatch)
    cfg = compose_rgbd_config()
    assert cfg.data.image_width == 736
    assert cfg.data.image_height == 512
    assert cfg.model.in_channels == 4
    assert cfg.model.n_classes == 3
    assert cfg.optimizer.name == "sgd"
    assert cfg.export.profile == "logits"
    assert cfg.data.root == "/tmp/staged_rgbd_data_root"


def test_optimizer_sgd_and_lesam_compose(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_root(monkeypatch)
    cfg_sgd = compose_rgbd_config(["optimizer=sgd"])
    cfg_lesam = compose_rgbd_config(["optimizer=lesam"])
    assert cfg_sgd.optimizer.name == "sgd"
    assert cfg_lesam.optimizer.name == "lesam"
    assert cfg_lesam.optimizer.base_optimizer == "AdamW"


def test_export_mask_override_compose(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_root(monkeypatch)
    cfg_mask = compose_rgbd_config(["export=mask"])
    assert cfg_mask.export.profile == "release_mask"


def test_hydra_cfg_job_display_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_root(monkeypatch)
    cfg = compose_rgbd_config(["job"])
    assert cfg.model.in_channels == 4


def test_missing_required_values_fail_with_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STDC_RGBD_DATA_ROOT", raising=False)
    with pytest.raises(ValueError, match="data.root is required"):
        compose_rgbd_config()
