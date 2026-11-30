"""Adaptive gates for the ten anatomical biomarker features.

Feature order is ``biomarkers.schema.FEATURE_NAMES``. The uncertainty-aware
gate is

    g = sigmoid(a(context) - softplus(w) * U)

``U`` is the combined per-image boundary uncertainty. ``a(context)`` is a
small network of the finite biomarkers, their availability mask, and
anatomical validity flags. It does not see ``U``, the disc uncertainty, or
the cup uncertainty, so those values cannot bypass the minus sign.
``softplus(w)`` is positive, and sigmoid is increasing, so raising ``U``
cannot raise ``g`` when the other inputs stay fixed.

Unavailable biomarkers are replaced by the finite placeholder 0 and then
removed again:

    weighted = availability * gate * finite_features

If the combined uncertainty is unavailable, a placeholder of 1 is stored
only so the arithmetic stays finite. The effective gate is multiplied by
zero. Missing uncertainty is not treated as ``U = 0``.

Disc and cup boundary uncertainties are accepted and returned for later
interpretation. They are not inputs to ``a`` or to ``U``.

The gate weights are not probabilities that a biomarker is anatomically
correct. The module is untrained. No screening benefit has been shown.

Ablations use the same ordering and the same availability rule:

- ungated: effective weight is the availability mask
- fixed: effective weight is availability times ``(1 - U)``, or zero when
  ``U`` is unavailable
- context: trainable ``sigmoid(a(context))`` with no uncertainty term
- uncertainty-aware: the formula above
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from biomarkers.schema import FEATURE_NAMES

N_FEATURES = len(FEATURE_NAMES)
VALIDITY_FIELDS = (
    "containment_violation",
    "empty_foreground",
    "disconnected_disc",
    "eccentric_cup",
)
MISSING_FEATURE_PLACEHOLDER = 0.0
MISSING_UNCERTAINTY_PLACEHOLDER = 1.0


class GateError(ValueError):
    """A gate input has the wrong shape or a non-finite required mask."""


@dataclass
class GateBatch:
    """Finite tensors ready for a gate. Masks stay explicit."""

    features: torch.Tensor
    availability: torch.Tensor
    combined_uncertainty: torch.Tensor
    uncertainty_available: torch.Tensor
    disc_uncertainty: torch.Tensor
    cup_uncertainty: torch.Tensor
    disc_uncertainty_available: torch.Tensor
    cup_uncertainty_available: torch.Tensor
    validity: torch.Tensor
    validity_observed: torch.Tensor


@dataclass
class GateResult:
    """Weights kept for later inspection. They are not calibrated correctness."""

    raw_gate: torch.Tensor
    effective_gate: torch.Tensor
    weighted_features: torch.Tensor
    availability: torch.Tensor
    uncertainty_available: torch.Tensor
    conservative_fallback: torch.Tensor
    name: str


def prepare_gate_batch(
    features: torch.Tensor,
    availability: torch.Tensor,
    combined_uncertainty: torch.Tensor,
    uncertainty_available: torch.Tensor,
    disc_uncertainty: torch.Tensor | None = None,
    cup_uncertainty: torch.Tensor | None = None,
    disc_uncertainty_available: torch.Tensor | None = None,
    cup_uncertainty_available: torch.Tensor | None = None,
    validity: torch.Tensor | None = None,
    validity_observed: torch.Tensor | None = None,
) -> GateBatch:
    """Replace non-finite biomarker numbers without dropping their masks."""
    values = _as_batch(features, N_FEATURES, "features")
    mask = _as_batch(availability, N_FEATURES, "availability").to(dtype=values.dtype)
    if torch.any((mask != 0) & (mask != 1)):
        raise GateError("availability mask must contain only 0 and 1")
    finite = torch.where(torch.isfinite(values), values, torch.full_like(values, MISSING_FEATURE_PLACEHOLDER))
    combined, combined_ok = _uncertainty(combined_uncertainty, uncertainty_available, values)
    disc, disc_ok = _optional_uncertainty(disc_uncertainty, disc_uncertainty_available, values)
    cup, cup_ok = _optional_uncertainty(cup_uncertainty, cup_uncertainty_available, values)
    flags, observed = _validity(validity, validity_observed, values)
    return GateBatch(
        features=finite,
        availability=mask,
        combined_uncertainty=combined,
        uncertainty_available=combined_ok,
        disc_uncertainty=disc,
        cup_uncertainty=cup,
        disc_uncertainty_available=disc_ok,
        cup_uncertainty_available=cup_ok,
        validity=flags,
        validity_observed=observed,
    )


class UngatedFeatures(nn.Module):
    """Ablation with no gate. Unavailable features still contribute nothing."""

    def forward(self, batch: GateBatch) -> GateResult:
        raw = torch.ones_like(batch.features)
        effective = batch.availability * raw
        return _result(raw, effective, batch, "ungated", fallback=False)


class FixedUncertaintyGate(nn.Module):
    """Ablation ``g = 1 - U``. Unavailable ``U`` closes the gate."""

    def forward(self, batch: GateBatch) -> GateResult:
        opened = (1.0 - batch.combined_uncertainty).clamp(0.0, 1.0)
        raw = opened.unsqueeze(-1).expand_as(batch.features)
        effective = batch.availability * batch.uncertainty_available.unsqueeze(-1) * raw
        return _result(raw, effective, batch, "fixed_uncertainty", fallback=True)


class ContextGate(nn.Module):
    """Trainable gate with no uncertainty term."""

    def __init__(self, hidden: int = 8, n_validity: int = len(VALIDITY_FIELDS)) -> None:
        super().__init__()
        self.context = _ContextTower(_context_width(n_validity), hidden, N_FEATURES)

    def forward(self, batch: GateBatch) -> GateResult:
        raw = torch.sigmoid(self.context(_context_vector(batch)))
        effective = batch.availability * raw
        return _result(raw, effective, batch, "context", fallback=False)


class UncertaintyAwareGate(nn.Module):
    """Trainable gate. Higher combined uncertainty cannot open it."""

    def __init__(self, hidden: int = 8, n_validity: int = len(VALIDITY_FIELDS)) -> None:
        super().__init__()
        self.context = _ContextTower(_context_width(n_validity), hidden, N_FEATURES)
        self.raw_w = nn.Parameter(torch.zeros(N_FEATURES))

    def forward(self, batch: GateBatch) -> GateResult:
        context = self.context(_context_vector(batch))
        penalty = torch.nn.functional.softplus(self.raw_w) * batch.combined_uncertainty.unsqueeze(-1)
        raw = torch.sigmoid(context - penalty)
        scale = batch.uncertainty_available.unsqueeze(-1)
        effective = batch.availability * scale * raw
        return _result(raw, effective, batch, "uncertainty_aware", fallback=True)


class _ContextTower(nn.Module):
    def __init__(self, in_features: int, hidden: int, out_features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features),
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        return self.net(batch)


def _context_width(n_validity: int) -> int:
    return N_FEATURES + N_FEATURES + n_validity + n_validity


def _context_vector(batch: GateBatch) -> torch.Tensor:
    return torch.cat(
        [batch.features, batch.availability, batch.validity, batch.validity_observed],
        dim=-1,
    )


def _result(
    raw: torch.Tensor,
    effective: torch.Tensor,
    batch: GateBatch,
    name: str,
    fallback: bool,
) -> GateResult:
    if fallback:
        closed = ~batch.uncertainty_available.bool()
    else:
        closed = torch.zeros(batch.features.shape[0], dtype=torch.bool)
    return GateResult(
        raw_gate=raw,
        effective_gate=effective,
        weighted_features=effective * batch.features,
        availability=batch.availability,
        uncertainty_available=batch.uncertainty_available,
        conservative_fallback=closed,
        name=name,
    )


def _as_column(values: torch.Tensor, label: str) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    if tensor.ndim != 1:
        raise GateError(f"{label} must be a vector with one value per example")
    return tensor


def _as_batch(values: torch.Tensor, width: int, label: str) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 2 or tensor.shape[-1] != width:
        raise GateError(f"{label} must have shape (batch, {width})")
    return tensor


def _uncertainty(values: torch.Tensor, available: torch.Tensor, like: torch.Tensor):
    uncertainty = _as_column(values, "combined uncertainty")
    mask = _as_column(available, "uncertainty availability").to(dtype=like.dtype)
    filled = torch.where(
        torch.isfinite(uncertainty),
        uncertainty,
        torch.full_like(uncertainty, MISSING_UNCERTAINTY_PLACEHOLDER),
    )
    return filled, mask


def _optional_uncertainty(values, available, like: torch.Tensor):
    if values is None:
        values = torch.full((like.shape[0],), MISSING_UNCERTAINTY_PLACEHOLDER)
        available = torch.zeros(like.shape[0])
    return _uncertainty(values, available, like)


def _validity(validity, observed, like: torch.Tensor):
    width = len(VALIDITY_FIELDS)
    if validity is None:
        flags = torch.zeros(like.shape[0], width, dtype=like.dtype)
        seen = torch.zeros_like(flags)
        return flags, seen
    flags = _as_batch(validity, width, "validity")
    if observed is None:
        seen = torch.ones_like(flags)
    else:
        seen = _as_batch(observed, width, "validity observed")
    finite = torch.where(torch.isfinite(flags), flags, torch.zeros_like(flags))
    return finite, seen.to(dtype=like.dtype)
