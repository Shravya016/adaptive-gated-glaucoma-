"""Spatial aggregation of segmentation uncertainty.

Let ``Omega`` be the retinal field. Pixels outside that mask, including
padding, are excluded. If no field mask is supplied, ``Omega`` is the
whole array.

Whole-image uncertainty is the mean normalized entropy on ``Omega``.
Background pixels dominate that mean, so it is only a reference.

Foreground is ``{i in Omega : p_i >= 0.5}``. Its uncertainty is the mean
entropy there. An empty foreground returns NaN and ``empty_foreground``.
A missing structure is not treated as a confident segmentation.

The boundary band is the square dilation of the foreground minus its
square erosion. The radius is the half-width of that structuring element:
radius 1 uses a 3 by 3 square. The band is then restricted to ``Omega``.
A radius counted in pixels changes its anatomical width when the image
resolution changes.

The provisional per-image score is

    0.5 * U_disc_boundary + 0.5 * U_cup_boundary

when both boundary scores are available. The weights are engineering
choices, not a validated gate. A missing disc or cup boundary leaves the
combined score unavailable. It is not replaced by zero or by the other
structure. Anatomical flags are stored beside the score and do not change it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .estimation import UncertaintyError, stochastic_decomposition

OK = "ok"
MISSING_PREDICTION = "missing_prediction"
EMPTY_FIELD = "empty_field"
EMPTY_FOREGROUND = "empty_foreground"
EMPTY_BOUNDARY = "empty_boundary"
FOREGROUND_THRESHOLD = 0.5
PROVISIONAL_WEIGHTS = (0.5, 0.5)


@dataclass
class StructureUncertainty:
    """Uncertainty for one structure. Anatomical failure is not copied into these numbers."""

    whole_image: float
    foreground: float
    boundary: float
    empty_foreground: bool
    foreground_available: bool
    boundary_available: bool
    reason: str
    mutual_information_boundary: float
    mutual_information_available: bool
    expected_entropy_boundary: float
    identical_predictions: bool
    epistemic_estimable: bool
    foreground_normalized_variance: float


@dataclass
class ImageUncertainty:
    """Disc, cup, and the provisional combined score."""

    disc: StructureUncertainty
    cup: StructureUncertainty
    score: float
    score_available: bool
    score_reason: str
    weights: tuple[float, float]
    anatomical_flags: dict = field(default_factory=dict)


def per_image_uncertainty(
    disc: np.ndarray | None,
    cup: np.ndarray | None,
    field_mask: np.ndarray | None = None,
    boundary_radius: int = 1,
    disc_samples: np.ndarray | None = None,
    cup_samples: np.ndarray | None = None,
    anatomical_flags: dict | None = None,
    weights: tuple[float, float] = PROVISIONAL_WEIGHTS,
) -> ImageUncertainty:
    """Score one image. ``disc_samples`` has shape ``(passes, height, width)``."""
    disc_summary = _structure(disc, disc_samples, field_mask, boundary_radius)
    cup_summary = _structure(cup, cup_samples, field_mask, boundary_radius)
    score, available, reason = _combine(disc_summary, cup_summary, weights)
    return ImageUncertainty(
        disc=disc_summary,
        cup=cup_summary,
        score=score,
        score_available=available,
        score_reason=reason,
        weights=tuple(weights),
        anatomical_flags=dict(anatomical_flags or {}),
    )


def boundary_band(foreground: np.ndarray, radius: int) -> np.ndarray:
    """Square morphological band. Radius 0 is an empty band."""
    if radius < 0:
        raise UncertaintyError("boundary radius must be non-negative")
    mask = np.asarray(foreground, dtype=bool)
    if radius == 0 or not np.any(mask):
        return np.zeros(mask.shape, dtype=bool)
    size = 2 * radius + 1
    footprint = np.ones((size, size), dtype=bool)
    dilated = ndimage.binary_dilation(mask, structure=footprint)
    eroded = ndimage.binary_erosion(mask, structure=footprint)
    return dilated & ~eroded


def _structure(probability, samples, field_mask, radius) -> StructureUncertainty:
    if probability is None and samples is None:
        return _missing(MISSING_PREDICTION)
    decomposition = None
    if samples is not None:
        decomposition = stochastic_decomposition(samples)
        probability = decomposition["mean"]
    if probability is None:
        return _missing(MISSING_PREDICTION)
    from .estimation import binary_entropy

    entropy = binary_entropy(probability)
    region = _field(entropy.shape, field_mask)
    if not np.any(region):
        summary = _missing(EMPTY_FIELD)
        summary.epistemic_estimable = False
        return summary
    foreground = (np.asarray(probability) >= FOREGROUND_THRESHOLD) & region
    whole = float(np.mean(entropy[region]))
    if not np.any(foreground):
        summary = _missing(EMPTY_FOREGROUND)
        summary.whole_image = whole
        summary.identical_predictions = bool(decomposition["identical_predictions"]) if decomposition else True
        summary.epistemic_estimable = bool(decomposition["epistemic_estimable"]) if decomposition else False
        return summary
    band = boundary_band(np.asarray(probability) >= FOREGROUND_THRESHOLD, radius) & region
    boundary = float(np.mean(entropy[band])) if np.any(band) else float("nan")
    mutual = float("nan")
    expected = float("nan")
    normalized_variance = float("nan")
    identical = True
    estimable = False
    if decomposition is not None:
        identical = bool(decomposition["identical_predictions"])
        estimable = bool(decomposition["epistemic_estimable"])
        if np.any(band) and estimable:
            mutual = float(np.mean(decomposition["mutual_information"][band]))
            expected = float(np.mean(decomposition["expected_entropy"][band]))
        elif np.any(band):
            expected = float(np.mean(decomposition["expected_entropy"][band]))
            mutual = float(np.mean(decomposition["mutual_information"][band]))
        normalized_variance = float(np.mean(decomposition["normalized_variance"][foreground]))
    return StructureUncertainty(
        whole_image=whole,
        foreground=float(np.mean(entropy[foreground])),
        boundary=boundary,
        empty_foreground=False,
        foreground_available=True,
        boundary_available=bool(np.isfinite(boundary)),
        reason=OK if np.isfinite(boundary) else EMPTY_BOUNDARY,
        mutual_information_boundary=mutual,
        mutual_information_available=bool(estimable and np.isfinite(mutual)),
        expected_entropy_boundary=expected,
        identical_predictions=identical,
        epistemic_estimable=estimable,
        foreground_normalized_variance=normalized_variance,
    )


def _combine(disc: StructureUncertainty, cup: StructureUncertainty, weights: tuple[float, float]):
    if abs(weights[0] + weights[1] - 1.0) > 1e-8 or min(weights) < 0:
        raise UncertaintyError("provisional weights must be non-negative and sum to 1")
    if not disc.boundary_available or not cup.boundary_available:
        reason = disc.reason if not disc.boundary_available else cup.reason
        return float("nan"), False, reason
    score = weights[0] * disc.boundary + weights[1] * cup.boundary
    if score < 0.0 and score >= -1e-8:
        score = 0.0
    if score > 1.0 and score <= 1.0 + 1e-8:
        score = 1.0
    if not 0.0 <= score <= 1.0:
        raise UncertaintyError("combined uncertainty left [0, 1]")
    return float(score), True, OK


def _field(shape, field_mask) -> np.ndarray:
    if field_mask is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(field_mask, dtype=bool)
    if mask.shape != shape:
        raise UncertaintyError(f"field mask shape {mask.shape} does not match {shape}")
    return mask


def _missing(reason: str) -> StructureUncertainty:
    return StructureUncertainty(
        whole_image=float("nan"),
        foreground=float("nan"),
        boundary=float("nan"),
        empty_foreground=reason == EMPTY_FOREGROUND,
        foreground_available=False,
        boundary_available=False,
        reason=reason,
        mutual_information_boundary=float("nan"),
        mutual_information_available=False,
        expected_entropy_boundary=float("nan"),
        identical_predictions=False,
        epistemic_estimable=False,
        foreground_normalized_variance=float("nan"),
    )
