import torch
import pytest

from nets.stdcnet import STDCNet1446, STDCNet813
from models.model_stages import BiSeNet


def _set_small_cpu_context() -> None:
    torch.set_num_threads(1)


def _assert_backbone_features(model, x, n_classes):
    feat2, feat4, feat8, feat16, feat32 = model(x)

    assert isinstance(feat2, torch.Tensor)
    assert isinstance(feat4, torch.Tensor)
    assert isinstance(feat8, torch.Tensor)
    assert isinstance(feat16, torch.Tensor)
    assert isinstance(feat32, torch.Tensor)
    assert len((feat2, feat4, feat8, feat16, feat32)) == 5

    _, _, h, w = x.shape
    expected_shapes = [
        (2, 32, h // 2, w // 2),
        (2, 64, h // 4, w // 4),
        (2, 256, h // 8, w // 8),
        (2, 512, h // 16, w // 16),
        (2, 1024, h // 32, w // 32),
    ]
    actual = [
        tuple(feat2.shape),
        tuple(feat4.shape),
        tuple(feat8.shape),
        tuple(feat16.shape),
        tuple(feat32.shape),
    ]
    assert actual == expected_shapes
    assert feat8.size(1) == 256
    assert feat16.size(1) == 512
    assert feat32.size(1) == 1024
    assert feat2.shape[-2:] == (h // 2, w // 2)
    assert feat4.shape[-2:] == (h // 4, w // 4)
    assert feat8.shape[-2:] == (h // 8, w // 8)
    assert feat16.shape[-2:] == (h // 16, w // 16)
    assert feat32.shape[-2:] == (h // 32, w // 32)

    assert model.features[0].conv.weight.shape == (32, n_classes, 3, 3)


@pytest.mark.parametrize("backbone_cls", [STDCNet1446, STDCNet813])
def test_backbone_in_channels_contract(backbone_cls):
    _set_small_cpu_context()
    x3 = torch.randn(2, 3, 128, 160)
    x4 = torch.randn(2, 4, 128, 160)

    model_3ch = backbone_cls()
    _assert_backbone_features(model_3ch, x3, n_classes=3)
    first_weight_3ch = model_3ch.features[0].conv.weight
    assert tuple(first_weight_3ch.shape) == (32, 3, 3, 3)

    model_4ch = backbone_cls(in_channels=4)
    _assert_backbone_features(model_4ch, x4, n_classes=4)
    first_weight_4ch = model_4ch.features[0].conv.weight
    assert tuple(first_weight_4ch.shape) == (32, 4, 3, 3)

    state_3ch = model_3ch.state_dict()
    state_4ch = model_4ch.state_dict()
    assert state_3ch.keys() == state_4ch.keys()
    for key in state_3ch:
        if key in {"features.0.conv.weight", "x2.0.0.conv.weight"}:
            continue
        assert state_3ch[key].shape == state_4ch[key].shape


@pytest.mark.parametrize("backbone", ["STDCNet1446", "STDCNet813"])
def test_bisenet_forward_rgbd_contract(backbone):
    _set_small_cpu_context()
    model_3ch = BiSeNet(backbone=backbone, n_classes=3)
    model_3ch.eval()
    out3 = model_3ch(torch.randn(1, 3, 128, 160))
    out3_main, out3_aux16, out3_aux32 = out3
    assert out3_main.shape == (1, 3, 128, 160)
    assert out3_aux16.shape == (1, 3, 128, 160)
    assert out3_aux32.shape == (1, 3, 128, 160)
    model_3ch_bn = BiSeNet(backbone=backbone, n_classes=3, norm_layer=torch.nn.BatchNorm2d)
    model_3ch_bn.eval()
    legacy_out = model_3ch_bn(torch.randn(1, 3, 128, 160))
    legacy_main, legacy_aux16, legacy_aux32 = legacy_out
    assert legacy_main.shape == (1, 3, 128, 160)
    assert legacy_aux16.shape == (1, 3, 128, 160)
    assert legacy_aux32.shape == (1, 3, 128, 160)

    model_4ch = BiSeNet(
        backbone=backbone,
        n_classes=3,
        in_channels=4,
        use_boundary_8=True,
        norm_layer=torch.nn.BatchNorm2d,
    )
    model_4ch.eval()
    out4 = model_4ch(torch.randn(1, 4, 128, 160))
    out4_main, out4_aux16, out4_aux32, out4_boundary = out4
    assert out4_main.shape == (1, 3, 128, 160)
    assert out4_aux16.shape == (1, 3, 128, 160)
    assert out4_aux32.shape == (1, 3, 128, 160)
    assert out4_boundary.shape == (1, 1, 128, 160)
    assert model_4ch.cp.backbone.features[0].conv.weight.shape[1] == 4
