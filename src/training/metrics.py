"""Whole-set disc and cup scores, plus separate failure counts.

Dice and IoU are computed from sums over every weighted expert in the
validation set. They are not the mean of per-batch scores. A PAPILA expert
is added with weight 1/2. A Chákṣu STAPLE target is added with weight 1.

For channel counts ``I``, ``P``, and ``G``,

    Dice = 2 I / (P + G)
    IoU = I / (P + G - I)

when the denominator is positive. If ``P`` and ``G`` are both zero, both
scores are 1. Empty targets, clipped mask pixels, masks that disappeared
during preprocessing, and predicted cup pixels outside the predicted disc
are counted separately and do not change the masks or the logits.
"""

from __future__ import annotations

import torch


class SegmentationMeter:
    """Accumulate one validation pass, then compute scores once."""

    def __init__(self) -> None:
        self.intersection = torch.zeros(2, dtype=torch.float64)
        self.prediction = torch.zeros(2, dtype=torch.float64)
        self.target = torch.zeros(2, dtype=torch.float64)
        self.empty_targets = {"disc": 0, "cup": 0}
        self.clip_pixels = 0
        self.disappeared_masks = 0
        self.containment_violations = 0
        self.images = 0

    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
        clip_pixels: torch.Tensor,
        disappeared_masks: torch.Tensor,
        empty_targets: torch.Tensor,
    ) -> None:
        hard = torch.sigmoid(logits.detach()) > 0.5
        batch, experts, _, _, _ = targets.shape
        for index in range(batch):
            self.images += 1
            self.clip_pixels += int(clip_pixels[index])
            self.disappeared_masks += int(disappeared_masks[index])
            self.empty_targets["disc"] += int(empty_targets[index, 0])
            self.empty_targets["cup"] += int(empty_targets[index, 1])
            disc = hard[index, 0]
            cup = hard[index, 1]
            self.containment_violations += int(torch.count_nonzero(cup & ~disc))
            for expert in range(experts):
                weight = float(weights[index, expert])
                if weight == 0.0:
                    continue
                for channel in range(2):
                    predicted = hard[index, channel]
                    truth = targets[index, expert, channel] > 0.5
                    overlap = torch.count_nonzero(predicted & truth)
                    self.intersection[channel] += weight * float(overlap)
                    self.prediction[channel] += weight * float(torch.count_nonzero(predicted))
                    self.target[channel] += weight * float(torch.count_nonzero(truth))

    def compute(self) -> dict[str, float]:
        scores: dict[str, float] = {}
        for channel, name in enumerate(("disc", "cup")):
            overlap = float(self.intersection[channel])
            predicted = float(self.prediction[channel])
            truth = float(self.target[channel])
            if predicted == 0.0 and truth == 0.0:
                dice, iou = 1.0, 1.0
            else:
                dice = (2.0 * overlap) / (predicted + truth)
                union = predicted + truth - overlap
                iou = overlap / union if union else 0.0
            scores[f"{name}_dice"] = dice
            scores[f"{name}_iou"] = iou
        scores["empty_disc_targets"] = float(self.empty_targets["disc"])
        scores["empty_cup_targets"] = float(self.empty_targets["cup"])
        scores["clip_pixels"] = float(self.clip_pixels)
        scores["disappeared_masks"] = float(self.disappeared_masks)
        scores["containment_violations"] = float(self.containment_violations)
        scores["images"] = float(self.images)
        return scores
