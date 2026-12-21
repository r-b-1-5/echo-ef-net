"""A compact UNet++ with dense nested skip pathways and one output head."""
import torch
from torch import nn
from torch.nn import functional as F
from .unet import DoubleConv


class UNetPlusPlus(nn.Module):
    def __init__(self):
        super().__init__()
        features = (32, 64, 128, 256)
        self.nodes = nn.ModuleDict()
        for i, channels in enumerate(features):
            self.nodes[f'{i}_0'] = DoubleConv(2 if i == 0 else features[i-1], channels)
        for depth in range(1, len(features)):
            for i in range(len(features) - depth):
                self.nodes[f'{i}_{depth}'] = DoubleConv(depth * features[i] + features[i+1], features[i])
        self.head = nn.Conv2d(features[0], 4, 1)

    def forward(self, x):
        nodes = {}
        for i in range(4):
            nodes[i, 0] = self.nodes[f'{i}_0'](x if i == 0 else F.max_pool2d(nodes[i-1, 0], 2))
        for depth in range(1, 4):
            for i in range(4-depth):
                up = F.interpolate(nodes[i+1, depth-1], size=nodes[i, 0].shape[-2:], mode='bilinear', align_corners=False)
                nodes[i, depth] = self.nodes[f'{i}_{depth}'](torch.cat([nodes[i, j] for j in range(depth)] + [up], dim=1))
        return self.head(nodes[0, 3])
