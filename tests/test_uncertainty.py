"""Hand checks for normalized entropy and Monte Carlo dropout state."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from models.unet import UNet  # noqa: E402
from uncertainty.aggregation import boundary_band, per_image_uncertainty  # noqa: E402
from uncertainty.estimation import (  # noqa: E402
    UncertaintyError,
    binary_entropy,
    monte_carlo_probabilities,
    stochastic_decomposition,
)


def _hand_entropy(probability: float) -> float:
    if probability in (0.0, 1.0):
        return 0.0
    return -(
        probability * math.log(probability) + (1.0 - probability) * math.log(1.0 - probability)
    ) / math.log(2.0)


class EntropyTests(unittest.TestCase):
    def test_endpoints_and_one_half_match_the_formula(self) -> None:
        entropy = binary_entropy(np.array([0.0, 1.0, 0.5, 0.9]))
        self.assertEqual(float(entropy[0]), 0.0)
        self.assertEqual(float(entropy[1]), 0.0)
        self.assertAlmostEqual(float(entropy[2]), 1.0, places=12)
        self.assertAlmostEqual(float(entropy[3]), _hand_entropy(0.9), places=12)
        self.assertTrue(np.all((entropy >= 0.0) & (entropy <= 1.0)))

    def test_invalid_probabilities_are_rejected(self) -> None:
        for value in (1.1, -0.01, np.nan, np.inf):
            with self.assertRaises(UncertaintyError):
                binary_entropy(np.array([value]))

    def test_confident_and_ambiguous_regions_differ(self) -> None:
        probability = np.zeros((5, 5))
        probability[1:4, 1:4] = 0.99
        probability[1, 1:4] = 0.5
        probability[3, 1:4] = 0.5
        probability[1:4, 1] = 0.5
        probability[1:4, 3] = 0.5
        result = per_image_uncertainty(probability, probability)
        self.assertLess(result.disc.whole_image, result.disc.foreground)
        self.assertTrue(result.score_available)
        self.assertGreaterEqual(result.score, 0.0)
        self.assertLessEqual(result.score, 1.0)

    def test_uniform_uncertainty_and_empty_foreground(self) -> None:
        uniform = per_image_uncertainty(np.full((4, 4), 0.5), np.full((4, 4), 0.5))
        self.assertAlmostEqual(uniform.disc.whole_image, 1.0, places=12)
        self.assertAlmostEqual(uniform.score, 1.0, places=12)
        empty = per_image_uncertainty(np.zeros((4, 4)), np.ones((4, 4)))
        self.assertTrue(empty.disc.empty_foreground)
        self.assertFalse(empty.disc.foreground_available)
        self.assertTrue(np.isnan(empty.disc.foreground))
        self.assertTrue(np.isnan(empty.disc.boundary))
        self.assertFalse(empty.score_available)
        self.assertTrue(np.isnan(empty.score))
        self.assertAlmostEqual(empty.disc.whole_image, 0.0, places=12)

    def test_padding_is_excluded_and_radius_changes_the_band(self) -> None:
        probability = np.zeros((4, 4))
        probability[:, 0] = 0.5
        field = np.ones((4, 4), dtype=bool)
        field[:, 0] = False
        result = per_image_uncertainty(probability, np.full((4, 4), 0.99), field_mask=field)
        self.assertAlmostEqual(result.disc.whole_image, 0.0, places=12)
        narrow = boundary_band(np.ones((7, 7), dtype=bool), radius=1)
        wide = boundary_band(np.ones((7, 7), dtype=bool), radius=2)
        self.assertGreater(int(wide.sum()), int(narrow.sum()))
        self.assertEqual(int(boundary_band(np.ones((5, 5), dtype=bool), radius=0).sum()), 0)

    def test_missing_prediction_and_anatomical_flags_stay_separate(self) -> None:
        missing = per_image_uncertainty(None, np.ones((2, 2)))
        self.assertEqual(missing.disc.reason, "missing_prediction")
        self.assertFalse(missing.score_available)
        probability = np.full((3, 3), 0.9)
        plain = per_image_uncertainty(probability, probability)
        flagged = per_image_uncertainty(
            probability,
            probability,
            anatomical_flags={"containment_violation": True},
        )
        self.assertEqual(plain.score, flagged.score)
        self.assertTrue(flagged.anatomical_flags["containment_violation"])

    def test_stochastic_variance_entropy_and_mutual_information(self) -> None:
        same = np.stack([np.full((2, 2), 0.2), np.full((2, 2), 0.2)])
        identical = stochastic_decomposition(same)
        self.assertTrue(identical["identical_predictions"])
        self.assertFalse(identical["epistemic_estimable"])
        self.assertAlmostEqual(float(identical["variance"][0, 0]), 0.0, places=12)
        self.assertAlmostEqual(float(identical["mutual_information"][0, 0]), 0.0, places=12)
        conflict = np.stack([np.zeros((1, 1)), np.ones((1, 1))])
        decomposed = stochastic_decomposition(conflict)
        self.assertAlmostEqual(float(decomposed["mean"][0, 0]), 0.5, places=12)
        self.assertAlmostEqual(float(decomposed["variance"][0, 0]), 0.25, places=12)
        self.assertAlmostEqual(float(decomposed["normalized_variance"][0, 0]), 1.0, places=12)
        self.assertAlmostEqual(float(decomposed["predictive_entropy"][0, 0]), 1.0, places=12)
        self.assertAlmostEqual(float(decomposed["expected_entropy"][0, 0]), 0.0, places=12)
        self.assertAlmostEqual(float(decomposed["mutual_information"][0, 0]), 1.0, places=12)
        scored = per_image_uncertainty(
            None,
            None,
            disc_samples=np.stack([np.full((2, 2), 0.9), np.full((2, 2), 0.7)]),
            cup_samples=np.stack([np.full((2, 2), 0.9), np.full((2, 2), 0.7)]),
        )
        self.assertTrue(scored.disc.epistemic_estimable)
        self.assertTrue(scored.disc.mutual_information_available)
        self.assertGreater(scored.disc.mutual_information_boundary, 0.0)
        confident = np.stack([np.full((2, 2), 0.8), np.full((2, 2), 0.8)])
        quiet = per_image_uncertainty(None, None, disc_samples=confident, cup_samples=confident)
        self.assertFalse(quiet.disc.mutual_information_available)
        self.assertAlmostEqual(quiet.disc.mutual_information_boundary, 0.0, places=12)


class MonteCarloTests(unittest.TestCase):
    def test_dropout_is_active_batch_norm_stays_in_eval_and_state_returns(self) -> None:
        model = _TinyNet()
        model.train()
        seen = {}

        def predict(module, batch):
            seen["bn"] = module.norm.training
            seen["drop"] = module.drop.training
            seen["grad"] = torch.is_grad_enabled()
            return torch.sigmoid(module(batch))

        result = monte_carlo_probabilities(model, torch.ones(1, 1, 2, 2), passes=3, probability_fn=predict)
        self.assertTrue(result.supported)
        self.assertEqual(tuple(result.probabilities.shape), (3, 1, 1, 2, 2))
        self.assertFalse(seen["bn"])
        self.assertTrue(seen["drop"])
        self.assertFalse(seen["grad"])
        self.assertTrue(model.training)
        self.assertTrue(model.norm.training)
        self.assertTrue(model.drop.training)

    def test_exception_restores_state_and_absent_dropout_is_reported(self) -> None:
        model = _TinyNet()
        model.train()

        def explode(module, batch):
            raise RuntimeError("stop")

        with self.assertRaises(RuntimeError):
            monte_carlo_probabilities(model, torch.ones(1, 1, 2, 2), probability_fn=explode)
        self.assertTrue(model.training)
        self.assertTrue(model.norm.training)
        plain = nn.Conv2d(1, 1, 1)
        plain.train()
        result = monte_carlo_probabilities(plain, torch.ones(1, 1, 2, 2), passes=4)
        self.assertFalse(result.supported)
        self.assertEqual(result.reason, "no_active_dropout")
        self.assertIsNone(result.probabilities)
        self.assertTrue(plain.training)
        baseline = UNet(widths=(4, 8))
        unsupported = monte_carlo_probabilities(baseline, torch.zeros(1, 3, 8, 8), passes=2)
        self.assertFalse(unsupported.supported)


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(1)
        self.drop = nn.Dropout(p=0.5)

    def forward(self, batch):
        return self.drop(self.norm(batch))


if __name__ == "__main__":
    unittest.main()
