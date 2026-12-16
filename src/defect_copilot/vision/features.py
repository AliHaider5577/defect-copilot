"""Patch feature extractor used by PatchCore.

We take two middle layers of a CNN pretrained on ImageNet:
- layer2 sees small details (scratches, spots),
- layer3 sees a bit more context (shapes, texture patterns).
Very early layers are too generic and the last layers are too specific to ImageNet classes,
so the middle is the sweet spot.

Each feature is averaged with its 3x3 neighbours ("local aggregation"), so a patch also
knows a little about its surroundings. Then layer3 is resized to layer2's grid and both are
concatenated into one vector per patch.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

_BACKBONES = {
    "resnet18": (tvm.resnet18, "ResNet18_Weights"),
    "wide_resnet50_2": (tvm.wide_resnet50_2, "Wide_ResNet50_2_Weights"),
}


class FeatureExtractor(nn.Module):
    def __init__(self, backbone: str = "wide_resnet50_2", layers=("layer2", "layer3"), pretrained: bool = True,
                 reduce_dim: int | None = None):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"Unknown backbone {backbone}. Choose from {list(_BACKBONES)}")
        builder, weights_name = _BACKBONES[backbone]
        weights = getattr(tvm, weights_name).DEFAULT if pretrained else None
        net = builder(weights=weights)
        net.eval()
        self.layers = tuple(layers)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.blocks = nn.ModuleDict({name: getattr(net, name) for name in ("layer1", "layer2", "layer3", "layer4")})
        for p in self.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            dummy = self._raw(torch.zeros(1, 3, 64, 64))
        channels = sum(f.shape[1] for f in dummy)
        self.reduce_dim = reduce_dim
        self.out_channels = reduce_dim or channels

    def _raw(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.stem(x)
        feats = []
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = self.blocks[name](x)
            if name in self.layers:
                feats.append(x)
            if name == self.layers[-1]:
                break
        return feats

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self._raw(x)
        feats = [F.avg_pool2d(f, kernel_size=3, stride=1, padding=1) for f in feats]  # local aggregation
        size = feats[0].shape[-2:]
        feats = [f if f.shape[-2:] == size else F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                 for f in feats]
        out = torch.cat(feats, dim=1)
        if self.reduce_dim:
            # adaptive average over channels: a cheap, deterministic way to shrink feature size
            b, c, h, w = out.shape
            out = F.adaptive_avg_pool1d(out.permute(0, 2, 3, 1).reshape(-1, 1, c), self.reduce_dim)
            out = out.reshape(b, h, w, self.reduce_dim).permute(0, 3, 1, 2)
        return out
