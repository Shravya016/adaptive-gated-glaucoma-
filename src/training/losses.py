"""Disc and cup loss for the U-Net baseline.

For logits ``z`` and target ``g`` in {0, 1}, with ``p = sigmoid(z)`` and
``N`` pixels,

    L_BCE = -mean(g log p + (1 - g) log(1 - p))

computed by ``binary_cross_entropy_with_logits``. Soft Dice, with
``epsilon = 1``, is

    L_Dice = 1 - (2 sum(p g) + 1) / (sum(p) + sum(g) + 1)

Each channel has ``L_BCE + L_Dice``. The two channels are averaged.
A PAPILA eye is loaded once. Its loss is the mean of the expert-1 loss
and the expert-2 loss, using weights 1/2 and 1/2. A Chákṣu image uses
the STAPLE target with weight 1. The batch loss is

    sum(w_i L_i) / sum(w_i)

so one PAPILA eye and one Chákṣu image have the same total weight.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

DICE_EPSILON = 1.0


def segmentation_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    epsilon: float = DICE_EPSILON,
) -> torch.Tensor:
    """Return the weighted mean expert loss.

    ``logits`` is ``[B, 2, H, W]``. ``targets`` is ``[B, E, 2, H, W]``.
    ``weights`` is ``[B, E]``. A weight of zero drops that expert, including
    the unused second slot of a Chákṣu sample.
    """
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError(f"logits must be [B, 2, H, W], got {tuple(logits.shape)}")
    if targets.ndim != 5 or targets.shape[2] != 2:
        raise ValueError(f"targets must be [B, E, 2, H, W], got {tuple(targets.shape)}")
    if weights.shape != targets.shape[:2]:
        raise ValueError("weights must match the batch and expert dimensions")
    expanded = logits[:, None].expand_as(targets)
    bce = F.binary_cross_entropy_with_logits(expanded, targets, reduction="none").mean(dim=(3, 4))
    probabilities = torch.sigmoid(expanded)
    intersection = (probabilities * targets).sum(dim=(3, 4))
    denominator = probabilities.sum(dim=(3, 4)) + targets.sum(dim=(3, 4))
    dice = 1.0 - (2.0 * intersection + epsilon) / (denominator + epsilon)
    per_expert = (bce + dice).mean(dim=2)
    weight_sum = weights.sum()
    if float(weight_sum) == 0.0:
        raise ValueError("every expert weight is zero")
    return (per_expert * weights).sum() / weight_sum
