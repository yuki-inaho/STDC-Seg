#!/usr/bin/python
# -*- encoding: utf-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from modules.bn import InPlaceABNSync as BatchNorm2d
except (ImportError, ModuleNotFoundError):
    # The optional legacy extension is not required by the new path. Keep
    # legacy defaults when available, but permit explicit standard BN injection
    # in a minimal uv environment where that extension cannot be imported.
    BatchNorm2d = nn.BatchNorm2d

from nets.stdcnet import STDCNet1446, STDCNet813


def _make_norm(norm_layer, out_chan):
    if norm_layer is BatchNorm2d:
        try:
            return norm_layer(out_chan, activation="none")
        except TypeError:
            return norm_layer(out_chan)
    return norm_layer(out_chan)


class ConvBNReLU(nn.Module):
    def __init__(
        self, in_chan, out_chan, ks=3, stride=1, padding=1, norm_layer=BatchNorm2d, *args, **kwargs
    ):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(
            in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=False
        )
        self.bn = _make_norm(norm_layer, out_chan)
        self.relu = nn.ReLU()
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan, mid_chan, n_classes, norm_layer=BatchNorm2d, *args, **kwargs):
        super(BiSeNetOutput, self).__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3, stride=1, padding=1, norm_layer=norm_layer)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.conv_out(x)
        return x

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if module.bias is not None:
                    nowd_params.append(module.bias)
            elif isinstance(module, BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan, out_chan, norm_layer=BatchNorm2d, *args, **kwargs):
        super(AttentionRefinementModule, self).__init__()
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3, stride=1, padding=1, norm_layer=norm_layer)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = _make_norm(norm_layer, out_chan)

        self.sigmoid_atten = nn.Sigmoid()
        self.init_weight()

    def forward(self, x):
        feat = self.conv(x)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.conv_atten(atten)
        atten = self.bn_atten(atten)
        atten = self.sigmoid_atten(atten)
        out = torch.mul(feat, atten)
        return out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class ContextPath(nn.Module):
    def __init__(
        self,
        backbone="CatNetSmall",
        pretrain_model="",
        use_conv_last=False,
        in_channels=3,
        norm_layer=BatchNorm2d,
        *args,
        **kwargs,
    ):
        super(ContextPath, self).__init__()

        self.backbone_name = backbone
        if backbone == "STDCNet1446":
            self.backbone = STDCNet1446(
                pretrain_model=pretrain_model,
                use_conv_last=use_conv_last,
                in_channels=in_channels,
            )
            self.arm16 = AttentionRefinementModule(512, 128, norm_layer=norm_layer)
            inplanes = 1024
            if use_conv_last:
                inplanes = 1024
            self.arm32 = AttentionRefinementModule(inplanes, 128, norm_layer=norm_layer)
            self.conv_head32 = ConvBNReLU(
                128, 128, ks=3, stride=1, padding=1, norm_layer=norm_layer
            )
            self.conv_head16 = ConvBNReLU(
                128, 128, ks=3, stride=1, padding=1, norm_layer=norm_layer
            )
            self.conv_avg = ConvBNReLU(
                inplanes, 128, ks=1, stride=1, padding=0, norm_layer=norm_layer
            )

        elif backbone == "STDCNet813":
            self.backbone = STDCNet813(
                pretrain_model=pretrain_model,
                use_conv_last=use_conv_last,
                in_channels=in_channels,
            )
            self.arm16 = AttentionRefinementModule(512, 128, norm_layer=norm_layer)
            inplanes = 1024
            if use_conv_last:
                inplanes = 1024
            self.arm32 = AttentionRefinementModule(inplanes, 128, norm_layer=norm_layer)
            self.conv_head32 = ConvBNReLU(
                128, 128, ks=3, stride=1, padding=1, norm_layer=norm_layer
            )
            self.conv_head16 = ConvBNReLU(
                128, 128, ks=3, stride=1, padding=1, norm_layer=norm_layer
            )
            self.conv_avg = ConvBNReLU(
                inplanes, 128, ks=1, stride=1, padding=0, norm_layer=norm_layer
            )
        else:
            print("backbone is not in backbone lists")
            exit(0)

        self.init_weight()

    def forward(self, x):
        H0, W0 = x.size()[2:]

        feat2, feat4, feat8, feat16, feat32 = self.backbone(x)
        H8, W8 = feat8.size()[2:]
        H16, W16 = feat16.size()[2:]
        H32, W32 = feat32.size()[2:]

        avg = F.avg_pool2d(feat32, feat32.size()[2:])

        avg = self.conv_avg(avg)
        avg_up = F.interpolate(avg, (H32, W32), mode="nearest")

        feat32_arm = self.arm32(feat32)
        feat32_sum = feat32_arm + avg_up
        feat32_up = F.interpolate(feat32_sum, (H16, W16), mode="nearest")
        feat32_up = self.conv_head32(feat32_up)

        feat16_arm = self.arm16(feat16)
        feat16_sum = feat16_arm + feat32_up
        feat16_up = F.interpolate(feat16_sum, (H8, W8), mode="nearest")
        feat16_up = self.conv_head16(feat16_up)

        return feat2, feat4, feat8, feat16, feat16_up, feat32_up  # x8, x16

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if module.bias is not None:
                    nowd_params.append(module.bias)
            elif isinstance(module, BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan, out_chan, norm_layer=BatchNorm2d, *args, **kwargs):
        super(FeatureFusionModule, self).__init__()
        self.convblk = ConvBNReLU(
            in_chan, out_chan, ks=1, stride=1, padding=0, norm_layer=norm_layer
        )
        self.conv1 = nn.Conv2d(
            out_chan, out_chan // 4, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.conv2 = nn.Conv2d(
            out_chan // 4, out_chan, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.init_weight()

    def forward(self, fsp, fcp):
        fcat = torch.cat([fsp, fcp], dim=1)
        feat = self.convblk(fcat)
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.conv1(atten)
        atten = self.relu(atten)
        atten = self.conv2(atten)
        atten = self.sigmoid(atten)
        feat_atten = torch.mul(feat, atten)
        feat_out = feat_atten + feat
        return feat_out

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params = [], []
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                wd_params.append(module.weight)
                if module.bias is not None:
                    nowd_params.append(module.bias)
            elif isinstance(module, BatchNorm2d):
                nowd_params += list(module.parameters())
        return wd_params, nowd_params


def build_refine_bin_values(
    *, bins: int = 17, value_range: float = 0.5, growth: float = 1.6
) -> torch.Tensor:
    """Symmetric, non-uniform residual bin values (fine near zero, coarse far).

    Mirrors the FDR weighting-function idea from distribution-refinement
    detectors: for half-index i in 1..M the magnitude grows geometrically,
    v_i = range * (growth^i - 1) / (growth^M - 1), so small corrections have a
    millimetre-scale resolution while the tails still cover large residuals.
    """
    if bins < 3 or bins % 2 == 0:
        raise ValueError("bins must be an odd integer >= 3")
    if value_range <= 0 or growth <= 1:
        raise ValueError("value_range must be > 0 and growth > 1")
    half = (bins - 1) // 2
    magnitudes = [
        value_range * (growth**i - 1.0) / (growth**half - 1.0) for i in range(1, half + 1)
    ]
    values = [-v for v in reversed(magnitudes)] + [0.0] + magnitudes
    return torch.tensor(values, dtype=torch.float32)


class DepthRefinement(nn.Module):
    """FDR-style iterative residual refinement for a dense depth prediction.

    Each stage predicts residual LOGITS over a fixed set of non-uniform bin
    values at the feature resolution; logits accumulate across stages, are
    softmaxed into a distribution, and the expected bin value is added to the
    coarse depth. Early stages make coarse corrections, later stages fine ones.
    """

    def __init__(
        self,
        in_chan=256,
        stages=2,
        bins=17,
        value_range=0.5,
        growth=1.6,
        mid_chan=64,
        norm_layer=BatchNorm2d,
    ):
        super(DepthRefinement, self).__init__()
        if stages < 1:
            raise ValueError("stages must be >= 1")
        self.register_buffer(
            "bin_values",
            build_refine_bin_values(bins=bins, value_range=value_range, growth=growth),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    ConvBNReLU(
                        in_chan + 2, mid_chan, ks=3, stride=1, padding=1, norm_layer=norm_layer
                    ),
                    ConvBNReLU(
                        mid_chan, mid_chan, ks=3, stride=1, padding=1, norm_layer=norm_layer
                    ),
                    nn.Conv2d(mid_chan, bins, kernel_size=1, bias=True),
                )
                for _ in range(stages)
            ]
        )

    def forward(self, feat, depth_full, skeleton_logit_full):
        low_size = feat.shape[2:]
        full_size = depth_full.shape[2:]
        depth_low = F.interpolate(depth_full, size=low_size, mode="bilinear", align_corners=True)
        skeleton_low = F.interpolate(
            skeleton_logit_full, size=low_size, mode="bilinear", align_corners=True
        )

        logits = feat.new_zeros(feat.shape[0], self.bin_values.numel(), *low_size)
        previous_low = depth_low
        stage_outputs = []
        for block in self.blocks:
            logits = logits + block(torch.cat([feat, previous_low, skeleton_low], dim=1))
            probabilities = torch.softmax(logits, dim=1)
            delta_low = (probabilities * self.bin_values.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
            delta_full = F.interpolate(
                delta_low, size=full_size, mode="bilinear", align_corners=True
            )
            stage_outputs.append((depth_full + delta_full, logits))
            previous_low = depth_low + delta_low
        return stage_outputs


class BiSeNet(nn.Module):
    def __init__(
        self,
        backbone,
        n_classes,
        pretrain_model="",
        use_boundary_2=False,
        use_boundary_4=False,
        use_boundary_8=False,
        use_boundary_16=False,
        use_conv_last=False,
        heat_map=False,
        in_channels=3,
        norm_layer=BatchNorm2d,
        use_depth_head=False,
        use_skeleton_head=False,
        use_depth_refine=False,
        refine_stages=2,
        refine_bins=17,
        refine_value_range=0.5,
        refine_growth=1.6,
        *args,
        **kwargs,
    ):
        super(BiSeNet, self).__init__()

        self.use_boundary_2 = use_boundary_2
        self.use_boundary_4 = use_boundary_4
        self.use_boundary_8 = use_boundary_8
        self.use_boundary_16 = use_boundary_16
        self.use_depth_head = use_depth_head
        self.use_skeleton_head = use_skeleton_head
        if use_depth_refine and not (use_depth_head and use_skeleton_head):
            raise ValueError("use_depth_refine requires use_depth_head and use_skeleton_head")
        self.use_depth_refine = use_depth_refine
        # self.heat_map = heat_map
        self.cp = ContextPath(
            backbone,
            pretrain_model,
            use_conv_last=use_conv_last,
            in_channels=in_channels,
            norm_layer=norm_layer,
        )

        if backbone == "STDCNet1446":
            conv_out_inplanes = 128
            sp2_inplanes = 32
            sp4_inplanes = 64
            sp8_inplanes = 256
            sp16_inplanes = 512
            inplane = sp8_inplanes + conv_out_inplanes

        elif backbone == "STDCNet813":
            conv_out_inplanes = 128
            sp2_inplanes = 32
            sp4_inplanes = 64
            sp8_inplanes = 256
            sp16_inplanes = 512
            inplane = sp8_inplanes + conv_out_inplanes

        else:
            print("backbone is not in backbone lists")
            exit(0)

        self.ffm = FeatureFusionModule(inplane, 256, norm_layer=norm_layer)
        self.conv_out = BiSeNetOutput(256, 256, n_classes, norm_layer=norm_layer)
        self.conv_out16 = BiSeNetOutput(conv_out_inplanes, 64, n_classes, norm_layer=norm_layer)
        self.conv_out32 = BiSeNetOutput(conv_out_inplanes, 64, n_classes, norm_layer=norm_layer)

        self.conv_out_sp16 = BiSeNetOutput(sp16_inplanes, 64, 1, norm_layer=norm_layer)

        self.conv_out_sp8 = BiSeNetOutput(sp8_inplanes, 64, 1, norm_layer=norm_layer)
        self.conv_out_sp4 = BiSeNetOutput(sp4_inplanes, 64, 1, norm_layer=norm_layer)
        self.conv_out_sp2 = BiSeNetOutput(sp2_inplanes, 64, 1, norm_layer=norm_layer)
        if self.use_depth_head:
            self.conv_out_depth = BiSeNetOutput(256, 64, 1, norm_layer=norm_layer)
        if self.use_skeleton_head:
            self.conv_out_skeleton = BiSeNetOutput(256, 64, 1, norm_layer=norm_layer)
        if self.use_depth_refine:
            self.depth_refine = DepthRefinement(
                in_chan=256,
                stages=refine_stages,
                bins=refine_bins,
                value_range=refine_value_range,
                growth=refine_growth,
                norm_layer=norm_layer,
            )
        self.init_weight()

    def forward(self, x):
        H, W = x.size()[2:]

        feat_res2, feat_res4, feat_res8, feat_res16, feat_cp8, feat_cp16 = self.cp(x)

        feat_out_sp2 = self.conv_out_sp2(feat_res2)

        feat_out_sp4 = self.conv_out_sp4(feat_res4)

        feat_out_sp8 = self.conv_out_sp8(feat_res8)

        self.conv_out_sp16(feat_res16)

        feat_fuse = self.ffm(feat_res8, feat_cp8)

        feat_out = self.conv_out(feat_fuse)
        feat_out16 = self.conv_out16(feat_cp8)
        feat_out32 = self.conv_out32(feat_cp16)

        feat_out = F.interpolate(feat_out, (H, W), mode="bilinear", align_corners=True)
        feat_out16 = F.interpolate(feat_out16, (H, W), mode="bilinear", align_corners=True)
        feat_out32 = F.interpolate(feat_out32, (H, W), mode="bilinear", align_corners=True)

        # Optional geometry outputs. Order contract: the skeleton logit (when
        # enabled) precedes the depth outputs, and the FINAL depth is always
        # LAST. With refinement the layout is
        #   (..., skeleton, d0, logits_1, d_1, ..., logits_K, d_K)
        # where d_K is the refined depth.
        depth_outputs = ()
        feat_out_skeleton = None
        if self.use_skeleton_head:
            feat_out_skeleton = self.conv_out_skeleton(feat_fuse)
            feat_out_skeleton = F.interpolate(
                feat_out_skeleton, (H, W), mode="bilinear", align_corners=True
            )
            depth_outputs = depth_outputs + (feat_out_skeleton,)
        if self.use_depth_head:
            feat_out_depth = self.conv_out_depth(feat_fuse)
            feat_out_depth = F.interpolate(
                feat_out_depth, (H, W), mode="bilinear", align_corners=True
            )
            depth_outputs = depth_outputs + (feat_out_depth,)
            if self.use_depth_refine:
                for refined_depth, stage_logits in self.depth_refine(
                    feat_fuse, feat_out_depth, feat_out_skeleton
                ):
                    depth_outputs = depth_outputs + (stage_logits, refined_depth)

        if self.use_boundary_2 and self.use_boundary_4 and self.use_boundary_8:
            feat_out_sp2 = F.interpolate(feat_out_sp2, (H, W), mode="bilinear", align_corners=True)
            feat_out_sp4 = F.interpolate(feat_out_sp4, (H, W), mode="bilinear", align_corners=True)
            feat_out_sp8 = F.interpolate(feat_out_sp8, (H, W), mode="bilinear", align_corners=True)
            return (
                feat_out,
                feat_out16,
                feat_out32,
                feat_out_sp2,
                feat_out_sp4,
                feat_out_sp8,
            ) + depth_outputs

        if (not self.use_boundary_2) and self.use_boundary_4 and self.use_boundary_8:
            feat_out_sp4 = F.interpolate(feat_out_sp4, (H, W), mode="bilinear", align_corners=True)
            feat_out_sp8 = F.interpolate(feat_out_sp8, (H, W), mode="bilinear", align_corners=True)
            return (feat_out, feat_out16, feat_out32, feat_out_sp4, feat_out_sp8) + depth_outputs

        if (not self.use_boundary_2) and (not self.use_boundary_4) and self.use_boundary_8:
            feat_out_sp8 = F.interpolate(feat_out_sp8, (H, W), mode="bilinear", align_corners=True)
            return (feat_out, feat_out16, feat_out32, feat_out_sp8) + depth_outputs

        if (not self.use_boundary_2) and (not self.use_boundary_4) and (not self.use_boundary_8):
            return (feat_out, feat_out16, feat_out32) + depth_outputs

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)

    def get_params(self):
        wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params = [], [], [], []
        for name, child in self.named_children():
            child_wd_params, child_nowd_params = child.get_params()
            if isinstance(child, (FeatureFusionModule, BiSeNetOutput)):
                lr_mul_wd_params += child_wd_params
                lr_mul_nowd_params += child_nowd_params
            else:
                wd_params += child_wd_params
                nowd_params += child_nowd_params
        return wd_params, nowd_params, lr_mul_wd_params, lr_mul_nowd_params


if __name__ == "__main__":
    net = BiSeNet("STDCNet813", 19)
    net.cuda()
    net.eval()
    in_ten = torch.randn(1, 3, 768, 1536).cuda()
    out, out16, out32 = net(in_ten)
    print(out.shape)
    torch.save(net.state_dict(), "STDCNet813.pth")
