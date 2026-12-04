"""Frozen Nature CFP RETFound MAE ViT-L/16, with verified backbone loading.

No network access, classifier, decoder or preprocessing is performed here.
The official pretrained token norm is applied before selecting the CLS token.
See docs/RETFOUND_ENCODER.md for provenance and the pooling decision.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer

DEFAULT_CHECKPOINT = Path("checkpoints/retfound/RETFound_mae_natureCFP.pth")


class RetFoundError(ValueError):
    """Invalid checkpoint or frozen encoder input/output."""


@dataclass(frozen=True)
class LoadingReport:
    required_tensors: int
    loaded_tensors: int
    required_parameters: int
    loaded_parameters: int
    unused_keys: tuple[str, ...]
    missing_keys: tuple[str, ...] = ()
    unexpected_keys: tuple[str, ...] = ()


def _build_backbone() -> VisionTransformer:
    # Meta construction avoids allocating/initializing a second full backbone.
    # Every parameter must be assigned from the checkpoint before inference.
    return VisionTransformer(
        img_size=224, patch_size=16, in_chans=3, num_classes=0,
        embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6),
        global_pool="token", fc_norm=False, class_token=True,
        reg_tokens=0, pre_norm=False, qk_norm=False, init_values=None,
        drop_rate=0, pos_drop_rate=0, patch_drop_rate=0,
        proj_drop_rate=0, attn_drop_rate=0, drop_path_rate=0,
        weight_init="skip", device="meta",
    )


# Exact names in the official MAE decoder; arbitrary decoder_* names are not
# accepted. No classifier keys are allowlisted: this checkpoint has no head.
_BLOCK_FIELDS = (
    "norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias",
    "attn.proj.weight", "attn.proj.bias", "norm2.weight", "norm2.bias",
    "mlp.fc1.weight", "mlp.fc1.bias", "mlp.fc2.weight", "mlp.fc2.bias",
)
ALLOWED_UNUSED_KEYS = frozenset({
    "mask_token", "decoder_pos_embed", "decoder_embed.weight", "decoder_embed.bias",
    "decoder_norm.weight", "decoder_norm.bias", "decoder_pred.weight", "decoder_pred.bias",
} | {f"decoder_blocks.{i}.{field}" for i in range(8) for field in _BLOCK_FIELDS})


def _read_checkpoint(path: Path) -> Mapping:
    if not path.is_file():
        raise FileNotFoundError(f"RETFound checkpoint not found: {path}")
    try:
        # The official training archive saves args as argparse.Namespace.
        # This inert stdlib container is the only additional allowed global.
        # Never retry with weights_only=False or allowlist checkpoint-chosen code.
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as exc:
        raise RetFoundError(f"Safe checkpoint loading failed: {exc}") from exc
    if not isinstance(checkpoint, Mapping):
        raise RetFoundError("Checkpoint must be a mapping")
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, Mapping) or not state:
        raise RetFoundError("Checkpoint model must be a nonempty state dictionary")
    return state


def _validate_state(state: Mapping, expected: Mapping) -> LoadingReport:
    if not all(isinstance(k, str) for k in state):
        raise RetFoundError("Checkpoint state keys must be strings")
    missing = sorted(set(expected) - set(state))
    unused = sorted(set(state) - set(expected))
    unexpected = sorted(set(unused) - ALLOWED_UNUSED_KEYS)
    if missing or unexpected:
        raise RetFoundError(f"Missing backbone keys: {missing}; unexpected keys: {unexpected}")
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise RetFoundError(f"Checkpoint entry is not a tensor: {name}")
        if name not in expected:
            continue
        if value.shape != expected[name].shape:
            raise RetFoundError(f"Shape mismatch for {name}: {tuple(value.shape)} != {tuple(expected[name].shape)}")
        if value.dtype != torch.float32 or value.layout != torch.strided:
            raise RetFoundError(f"Expected dense float32 backbone tensor: {name}")
        if not torch.isfinite(value).all().item():
            raise RetFoundError(f"Nonfinite backbone tensor: {name}")
    count = sum(t.numel() for t in expected.values())
    return LoadingReport(len(expected), len(expected), count, count, tuple(unused))


class FrozenRETFoundEncoder(nn.Module):
    """Load a local checkpoint and return detached float32 [B,1024] embeddings.

    Inputs must already follow the approved RETFound preprocessing. Move inputs
    explicitly to the encoder's device; this wrapper never moves them silently.
    CPU is the default. CUDA requires a separately compatible CUDA environment.
    Paths are relative to the caller's working directory unless absolute.
    """

    def __init__(self, checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
                 *, device: str | torch.device = "cpu") -> None:
        super().__init__()
        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise RetFoundError("Supported devices are CPU and CUDA")
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RetFoundError("CUDA requested but unavailable in this environment")
        state = _read_checkpoint(Path(checkpoint_path))
        self.backbone = _build_backbone()
        expected = self.backbone.state_dict()
        self.loading_report = _validate_state(state, expected)
        # All required entries validated, with no missing-key allowance. Explicit
        # unused decoder entries are removed before a strict backbone load.
        self.backbone.load_state_dict({k: state[k] for k in expected}, strict=True, assign=True)
        self.embedding_dim = self.backbone.num_features
        if self.embedding_dim != 1024:
            raise RetFoundError("Expected a 1024-dimensional pretrained encoder")
        self.requires_grad_(False)
        self.to(target)
        self.train(False)

    def train(self, mode: bool = True) -> FrozenRETFoundEncoder:
        if not isinstance(mode, bool):
            raise ValueError("training mode must be boolean")
        # Parent.train() recursively calls this override.
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if not isinstance(images, torch.Tensor):
            raise RetFoundError("Input must be a torch.Tensor")
        if images.ndim != 4 or images.shape[0] < 1 or tuple(images.shape[1:]) != (3, 224, 224):
            raise RetFoundError("Expected nonempty [B,3,224,224] input")
        if images.dtype != torch.float32:
            raise RetFoundError("Input must be float32 after approved preprocessing")
        parameter = next(self.backbone.parameters())
        if images.device != parameter.device or parameter.dtype != torch.float32:
            raise RetFoundError("Input and float32 encoder must be on the same device")
        if not torch.isfinite(images).all().item():
            raise RetFoundError("Input contains nonfinite values")
        self.train(False)  # also recover if someone directly toggled a child
        # Disable an enclosing autocast context for reproducible FP32 extraction.
        with torch.autocast(device_type=images.device.type, enabled=False):
            tokens = self.backbone.forward_features(images)
            if tuple(tokens.shape) != (images.shape[0], 197, self.embedding_dim):
                raise RetFoundError("Unexpected normalized token sequence shape")
            embedding = tokens[:, 0, :].contiguous()
        if not torch.isfinite(embedding).all().item():
            raise RetFoundError("Encoder produced nonfinite embeddings")
        return embedding
