"""Synthetic checks for the adaptive gate. No clinical data are used."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from biomarkers.schema import FEATURE_NAMES  # noqa: E402
from models.gating import (  # noqa: E402
    N_FEATURES,
    VALIDITY_FIELDS,
    ContextGate,
    FixedUncertaintyGate,
    GateError,
    UncertaintyAwareGate,
    UngatedFeatures,
    prepare_gate_batch,
)


def _features(rows: int = 1, value: float = 0.4) -> torch.Tensor:
    return torch.full((rows, N_FEATURES), value)


def _batch(uncertainty: float = 0.2, available: float = 1.0, rows: int = 1, feature_value: float = 0.4):
    return prepare_gate_batch(
        _features(rows, feature_value),
        torch.ones(rows, N_FEATURES),
        torch.full((rows,), uncertainty),
        torch.full((rows,), available),
        disc_uncertainty=torch.full((rows,), 0.3),
        cup_uncertainty=torch.full((rows,), 0.4),
        disc_uncertainty_available=torch.ones(rows),
        cup_uncertainty_available=torch.ones(rows),
        validity=torch.zeros(rows, len(VALIDITY_FIELDS)),
        validity_observed=torch.ones(rows, len(VALIDITY_FIELDS)),
    )


class GateTests(unittest.TestCase):
    def test_feature_order_and_parameter_count(self) -> None:
        self.assertEqual(FEATURE_NAMES[0], "vcdr")
        self.assertEqual(len(FEATURE_NAMES), 10)
        model = UncertaintyAwareGate(hidden=8)
        counted = sum(parameter.numel() for parameter in model.parameters())
        context_in = 10 + 10 + len(VALIDITY_FIELDS) + len(VALIDITY_FIELDS)
        expected = context_in * 8 + 8 + 8 * 10 + 10 + 10
        self.assertEqual(counted, expected)
        self.assertEqual(counted, 332)

    def test_bounds_monotonicity_and_missing_uncertainty(self) -> None:
        model = UncertaintyAwareGate()
        model.eval()
        low = model(_batch(0.1))
        high = model(_batch(0.9))
        self.assertTrue(torch.all((low.raw_gate >= 0) & (low.raw_gate <= 1)))
        self.assertTrue(torch.all(high.raw_gate <= low.raw_gate + 1e-6))
        closed = model(_batch(uncertainty=float("nan"), available=0.0))
        self.assertTrue(torch.all(closed.effective_gate == 0))
        self.assertTrue(torch.all(torch.isfinite(closed.weighted_features)))
        self.assertTrue(bool(closed.conservative_fallback[0]))
        self.assertTrue(torch.all(torch.isfinite(closed.raw_gate)))

    def test_unavailable_and_missing_biomarkers_contribute_nothing(self) -> None:
        features = _features()
        features[0, 3] = float("nan")
        features[0, 4] = float("inf")
        mask = torch.ones(1, N_FEATURES)
        mask[0, 3] = 0
        mask[0, 4] = 0
        batch = prepare_gate_batch(features, mask, torch.tensor([0.2]), torch.tensor([1.0]))
        result = UncertaintyAwareGate().eval()(batch)
        self.assertEqual(float(result.effective_gate[0, 3].detach()), 0.0)
        self.assertEqual(float(result.weighted_features[0, 3].detach()), 0.0)
        self.assertTrue(torch.all(torch.isfinite(result.weighted_features)))
        empty_mask = torch.zeros(1, N_FEATURES)
        empty = prepare_gate_batch(
            torch.full((1, N_FEATURES), float("nan")),
            empty_mask,
            torch.tensor([0.2]),
            torch.tensor([1.0]),
        )
        scored = UncertaintyAwareGate().eval()(empty)
        self.assertTrue(torch.all(scored.weighted_features == 0))
        self.assertTrue(torch.all(torch.isfinite(scored.weighted_features)))

    def test_batch_is_deterministic_and_variants_share_the_interface(self) -> None:
        batch = _batch(0.4, rows=3)
        aware = UncertaintyAwareGate().eval()
        first = aware(batch)
        second = aware(batch)
        self.assertTrue(torch.equal(first.effective_gate, second.effective_gate))
        self.assertEqual(tuple(first.weighted_features.shape), (3, 10))
        for gate in (UngatedFeatures(), FixedUncertaintyGate(), ContextGate().eval(), aware):
            result = gate(batch)
            self.assertEqual(tuple(result.effective_gate.shape), (3, 10))
            self.assertTrue(torch.all(torch.isfinite(result.weighted_features)))
            self.assertTrue(torch.all((result.effective_gate >= 0) & (result.effective_gate <= 1)))

    def test_backward_updates_parameters_and_checkpoint_reloads(self) -> None:
        torch.manual_seed(20261129)
        model = UncertaintyAwareGate()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        result = model(_batch(0.3, rows=2, feature_value=0.5))
        loss = result.weighted_features.sum()
        loss.backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, parameter) for old, parameter in zip(before, model.parameters())))
        path = REPO_ROOT / "results" / "local" / "gate_unit" / "gate.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
        copy = UncertaintyAwareGate()
        copy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        copy.eval()
        model.eval()
        with torch.no_grad():
            original = model(_batch(0.3))
            restored = copy(_batch(0.3))
        self.assertTrue(torch.allclose(original.raw_gate, restored.raw_gate))

    def test_bad_availability_is_rejected(self) -> None:
        with self.assertRaises(GateError):
            prepare_gate_batch(_features(), torch.full((1, N_FEATURES), 0.5), torch.tensor([0.2]), torch.tensor([1.0]))


if __name__ == "__main__":
    unittest.main()
