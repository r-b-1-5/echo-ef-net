"""Compact DeepLabV3+ with an output-stride-16 convolutional encoder.

The model uses ASPP and a low-level decoder skip, with no pretrained weights.
Group normalization also permits training with a single image per batch.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dilation=1):
        padding = dilation * (kernel_size // 2)
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )


class ASPP(nn.Module):
    def __init__(self, in_channels, channels=128):
        super().__init__()
        self.branches = nn.ModuleList([
            ConvNormAct(in_channels, channels, kernel_size=1),
            *(ConvNormAct(in_channels, channels, dilation=rate) for rate in (6, 12, 18)),
        ])
        self.image_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                        ConvNormAct(in_channels, channels, kernel_size=1))
        self.project = nn.Sequential(ConvNormAct(5 * channels, channels, kernel_size=1),
                                     nn.Dropout(0.1))

    def forward(self, x):
        size = x.shape[-2:]
        pooled = F.interpolate(self.image_pool(x), size=size, mode="bilinear", align_corners=False)
        return self.project(torch.cat([branch(x) for branch in self.branches] + [pooled], dim=1))


class DeepLabV3Plus(nn.Module):
    """Paired ED/ES input and four full-resolution output logits."""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(ConvNormAct(2, 32, stride=2), ConvNormAct(32, 32))
        self.low_level = nn.Sequential(ConvNormAct(32, 64, stride=2), ConvNormAct(64, 64))
        self.encoder = nn.Sequential(ConvNormAct(64, 128, stride=2), ConvNormAct(128, 128),
                                     ConvNormAct(128, 256, stride=2), ConvNormAct(256, 256))
        self.aspp = ASPP(256)
        self.low_projection = ConvNormAct(64, 48, kernel_size=1)
        self.decoder = nn.Sequential(ConvNormAct(128 + 48, 128), ConvNormAct(128, 128),
                                     nn.Conv2d(128, 4, kernel_size=1))

    def forward(self, x):
        input_size = x.shape[-2:]
        low = self.low_level(self.stem(x))
        high = self.aspp(self.encoder(low))
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.decoder(torch.cat([high, self.low_projection(low)], dim=1))
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
