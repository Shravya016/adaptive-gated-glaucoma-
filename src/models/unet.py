"""Padded U-Net baseline for optic disc and cup segmentation.

The encoder, decoder, and skip connections follow Ronneberger, Fischer,
and Brox, U-Net, MICCAI 2015. This is not that network unchanged.
Convolutions are padded so a 512 × 512 input stays 512 × 512. Each block
uses batch normalisation. Those two choices are not in the 2015 paper.

The output is two logits, disc then cup. Sigmoid is not applied here.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_WIDTHS = (32, 64, 128, 256)


class DoubleConv(nn.Module):
    """Two 3 × 3 convolutions, each followed by batch norm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """Lightweight disc/cup U-Net. RETFound segmentation is a separate model."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 2,
        widths: tuple[int, ...] = DEFAULT_WIDTHS,
    ) -> None:
        super().__init__()
        if in_channels != 3 or out_channels != 2:
            raise ValueError("this baseline expects 3 input channels and 2 logit channels")
        if len(widths) < 2:
            raise ValueError("widths need an encoder stage and a bottleneck")
        self.widths = tuple(int(width) for width in widths)
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        previous = in_channels
        for width in self.widths[:-1]:
            self.encoders.append(DoubleConv(previous, width))
            self.pools.append(nn.MaxPool2d(2))
            previous = width
        self.bottleneck = DoubleConv(previous, self.widths[-1])
        self.decoders = nn.ModuleList()
        previous = self.widths[-1]
        for width in reversed(self.widths[:-1]):
            self.decoders.append(DoubleConv(previous + width, width))
            previous = width
        self.head = nn.Conv2d(self.widths[0], out_channels, kernel_size=1)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        hidden = x
        for encoder, pool in zip(self.encoders, self.pools):
            hidden = encoder(hidden)
            skips.append(hidden)
            hidden = pool(hidden)
        hidden = self.bottleneck(hidden)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            hidden = self.upsample(hidden)
            if hidden.shape[-2:] != skip.shape[-2:]:
                hidden = _match_spatial(hidden, skip)
            hidden = decoder(torch.cat([hidden, skip], dim=1))
        return self.head(hidden)


def probabilities(logits: torch.Tensor) -> torch.Tensor:
    """Map the two logits to probabilities. Training loss does not call this."""
    return torch.sigmoid(logits)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _match_spatial(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Crop or pad by at most one pixel when an odd size meets a pool."""
    _, _, height, width = target.shape
    return torch.nn.functional.interpolate(source, size=(height, width), mode="bilinear", align_corners=False)
