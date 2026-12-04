"""Frozen, native-224 RETFound patch features; no loading, resizing or decoder.

Wrap an already loaded FrozenRETFoundEncoder by reference. timm.forward_features
returns the sequence after the last transformer block and pretrained token norm;
the approved backbone has exactly one leading CLS token and 196 raster patches.
"""
from __future__ import annotations

import torch
from torch import nn

from .retfound import FrozenRETFoundEncoder, RetFoundError

FEATURE_DIM = 1024
GRID_SIZE = 14
PATCH_COUNT = GRID_SIZE * GRID_SIZE


def _validate_features(tokens: torch.Tensor) -> None:
    if (not isinstance(tokens, torch.Tensor) or tokens.layout != torch.strided
            or tokens.ndim != 3 or tokens.shape[0] < 1
            or tuple(tokens.shape[1:]) != (PATCH_COUNT, FEATURE_DIM)):
        raise RetFoundError('Expected nonempty spatial tokens [B,196,1024]')
    if tokens.dtype != torch.float32 or tokens.device.type not in {'cpu', 'cuda'}:
        raise RetFoundError('Spatial tokens must be float32 on CPU or CUDA')
    if not torch.isfinite(tokens).all().item():
        raise RetFoundError('Spatial tokens contain nonfinite values')


@torch.no_grad()
def patch_tokens_to_grid(tokens: torch.Tensor) -> torch.Tensor:
    """F[b,c,r,s] = tokens[b,14*r+s,c]; detached contiguous [B,1024,14,14]."""
    _validate_features(tokens)
    return (tokens.detach().reshape(tokens.shape[0], GRID_SIZE, GRID_SIZE, FEATURE_DIM)
            .permute(0, 3, 1, 2).contiguous())


class FrozenRETFoundSpatialAdapter(nn.Module):
    """Share an approved encoder; forward returns its final normalized patch grid.

    ``patch_tokens`` exposes [B,196,1024]; ``forward`` exposes [B,1024,14,14].
    Inputs must already be approved finite float32 RGB [B,3,224,224] tensors.
    No positional interpolation, new pretrained parameters or second model copy.
    Moving this adapter also moves its shared encoder; coordinate device ownership.
    """

    def __init__(self, encoder: FrozenRETFoundEncoder) -> None:
        super().__init__()
        if not isinstance(encoder, FrozenRETFoundEncoder):
            raise RetFoundError('Pass an existing FrozenRETFoundEncoder')
        self.encoder = encoder
        self._validate_contract()
        self.requires_grad_(False)
        self.train(False)

    def _validate_contract(self) -> None:
        backbone = self.encoder.backbone
        patch = getattr(backbone, 'patch_embed', None)
        norm = getattr(backbone, 'norm', None)
        cls = getattr(backbone, 'cls_token', None)
        position = getattr(backbone, 'pos_embed', None)
        if (self.encoder.embedding_dim != FEATURE_DIM
                or getattr(backbone, 'num_features', None) != FEATURE_DIM
                or getattr(backbone, 'num_prefix_tokens', None) != 1
                or getattr(backbone, 'num_reg_tokens', None) != 0
                or getattr(backbone, 'reg_token', None) is not None
                or getattr(backbone, 'dist_token', None) is not None
                or not isinstance(cls, torch.Tensor) or tuple(cls.shape) != (1, 1, FEATURE_DIM)
                or not isinstance(position, torch.Tensor)
                or tuple(position.shape) != (1, 1 + PATCH_COUNT, FEATURE_DIM)):
            raise RetFoundError('Expected 1024 features, one CLS token and no other special tokens')
        if (getattr(patch, 'img_size', None) != (224, 224)
                or getattr(patch, 'patch_size', None) != (16, 16)
                or getattr(patch, 'grid_size', None) != (GRID_SIZE, GRID_SIZE)
                or getattr(patch, 'num_patches', None) != PATCH_COUNT
                or getattr(patch, 'flatten', None) is not True
                or getattr(patch, 'strict_img_size', None) is not True
                or getattr(patch, 'dynamic_img_pad', None) is not False
                or getattr(backbone, 'dynamic_img_size', None) is not False
                or getattr(backbone, 'no_embed_class', None) is not False):
            raise RetFoundError('Only fixed 224 input and the 14x14 raster patch grid are supported')
        if (not isinstance(norm, nn.LayerNorm) or norm.normalized_shape != (FEATURE_DIM,)
                or norm.eps != 1e-6 or not norm.elementwise_affine):
            raise RetFoundError('Expected pretrained final token LayerNorm, width 1024, eps 1e-6')

    def train(self, mode: bool = True) -> FrozenRETFoundSpatialAdapter:
        if not isinstance(mode, bool):
            raise ValueError('training mode must be boolean')
        super().train(False)
        self.requires_grad_(False)
        return self

    def requires_grad_(self, requires_grad: bool = True) -> FrozenRETFoundSpatialAdapter:
        if not isinstance(requires_grad, bool):
            raise ValueError('requires_grad must be boolean')
        # This adapter is deliberately not a fine-tuning interface.
        super().requires_grad_(False)
        return self

    @torch.no_grad()
    def patch_tokens(self, images: torch.Tensor) -> torch.Tensor:
        if (not isinstance(images, torch.Tensor) or images.layout != torch.strided
                or images.ndim != 4 or images.shape[0] < 1
                or tuple(images.shape[1:]) != (3, 224, 224)):
            raise RetFoundError('Expected nonempty [B,3,224,224] input')
        if images.dtype != torch.float32 or images.device.type not in {'cpu', 'cuda'}:
            raise RetFoundError('Input must be float32 on CPU or CUDA')
        if any(p.dtype != torch.float32 or p.device != images.device for p in self.encoder.parameters()):
            raise RetFoundError('Input and float32 encoder must be on the same device')
        if not torch.isfinite(images).all().item():
            raise RetFoundError('Input contains nonfinite values')
        self._validate_contract()
        self.train(False)  # recover direct child train()/requires_grad_() toggles
        with torch.autocast(device_type=images.device.type, enabled=False):
            sequence = self.encoder.backbone.forward_features(images)
        if (not isinstance(sequence, torch.Tensor) or sequence.layout != torch.strided
                or tuple(sequence.shape) != (images.shape[0], 1 + PATCH_COUNT, FEATURE_DIM)
                or sequence.dtype != torch.float32 or sequence.device != images.device):
            raise RetFoundError('Expected normalized float32 token sequence [B,197,1024] on input device')
        if not torch.isfinite(sequence).all().item():
            raise RetFoundError('Backbone token sequence contains nonfinite values')
        return sequence[:, 1:, :].detach().contiguous()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return patch_tokens_to_grid(self.patch_tokens(images))
