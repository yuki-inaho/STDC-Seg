from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_rgbd_contract_artifacts_exist():
    assert (ROOT / "pyproject.toml").is_file()
    assert (ROOT / "uv.lock").is_file()
    assert (ROOT / "conf" / "config.yaml").is_file()
    assert (ROOT / "tools" / "train_rgbd.py").is_file()
