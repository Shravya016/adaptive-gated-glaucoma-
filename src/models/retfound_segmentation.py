"""Small disc/cup decoder for frozen native-224 RETFound spatial features.

Output coordinates follow the encoder's full-frame square, NOT the U-Net
loader's retinal-field crop. Matching tensor sizes does not register masks.
No pretrained loading, preprocessing, prediction repair or training loop.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .retfound import RetFoundError
from .retfound_spatial import FrozenRETFoundSpatialAdapter

CHANNEL_NAMES = ('disc', 'cup')


@dataclass(frozen=True)
class DecoderConfig:
    """Output canvas only; encoder inputs always remain 224 by 224."""

    output_size: int = 224

    def __post_init__(self) -> None:
        if type(self.output_size) is not int or self.output_size not in (224, 512):
            raise RetFoundError('Decoder output_size must be integer 224 or 512')


def _conv_norm_relu(in_channels: int, out_channels: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=False),
    )


class RETFoundSegmentationDecoder(nn.Module):
    """Trainable [B,1024,14,14] -> [B,2,S,S] disc/cup logits.

    S is explicitly configured as 224 (default) or 512 (logit resizing only).
    Apply sigmoid independently for probabilities; never apply channel softmax.
    This decoder does not detach inputs; the spatial adapter owns that boundary.
    """

    channel_names = CHANNEL_NAMES

    def __init__(self, config: DecoderConfig | None = None) -> None:
        super().__init__()
        if config is not None and not isinstance(config, DecoderConfig):
            raise RetFoundError('config must be DecoderConfig')
        self.config = config if config is not None else DecoderConfig()
        self.projection = _conv_norm_relu(1024, 64, 1)
        self.stages = nn.ModuleList([
            _conv_norm_relu(64, 64, 3), _conv_norm_relu(64, 32, 3),
            _conv_norm_relu(32, 16, 3), _conv_norm_relu(16, 8, 3),
        ])
        self.head = nn.Conv2d(8, 2, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if (not isinstance(features, torch.Tensor) or features.layout != torch.strided
                or features.ndim != 4 or features.shape[0] < 1
                or tuple(features.shape[1:]) != (1024, 14, 14)):
            raise RetFoundError('Expected nonempty spatial features [B,1024,14,14]')
        if features.dtype != torch.float32 or features.device.type not in {'cpu', 'cuda'}:
            raise RetFoundError('Features must be float32 on CPU or CUDA')
        if any(p.dtype != torch.float32 or p.device != features.device for p in self.parameters()):
            raise RetFoundError('Decoder and float32 features must be on the same device')
        if not torch.isfinite(features).all().item():
            raise RetFoundError('Features contain nonfinite values')
        # Mixed precision is a later separately verified execution contract.
        with torch.autocast(device_type=features.device.type, enabled=False):
            hidden = self.projection(features)
            for stage in self.stages:
                hidden = F.interpolate(hidden, scale_factor=2, mode='bilinear', align_corners=False)
                hidden = stage(hidden)
            logits = self.head(hidden)
            if self.config.output_size != 224:
                logits = F.interpolate(logits, size=(self.config.output_size,) * 2,
                                       mode='bilinear', align_corners=False)
        if not torch.isfinite(logits).all().item():
            raise RetFoundError('Decoder produced nonfinite logits')
        return logits


class FrozenRETFoundSegmenter(nn.Module):
    """Compose an existing shared frozen adapter and a trainable decoder.

    Parent train() affects the decoder while the adapter remains in eval mode.
    No second encoder or checkpoint is constructed. No data-loader integration.
    """

    def __init__(self, adapter: FrozenRETFoundSpatialAdapter,
                 decoder: RETFoundSegmentationDecoder) -> None:
        super().__init__()
        if not isinstance(adapter, FrozenRETFoundSpatialAdapter):
            raise RetFoundError('Pass an existing FrozenRETFoundSpatialAdapter')
        if not isinstance(decoder, RETFoundSegmentationDecoder):
            raise RetFoundError('Pass a RETFoundSegmentationDecoder')
        self.adapter = adapter
        self.decoder = decoder

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.adapter(images))
