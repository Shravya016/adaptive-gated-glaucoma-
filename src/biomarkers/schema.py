"""Names and result records for the ten candidate biomarker features.

Undefined measurements stay NaN. A later network must replace those NaNs
with finite values and must read the availability mask. This module does
not invent those replacements.

The measurements adapt the usual clinical ideas of vertical cup-to-disc
ratio, quadrant rim thickness, and the ISNT rule. They are not an
implementation of a clinic's caliper protocol.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURE_NAMES = (
    "vcdr",
    "rim_superior",
    "rim_inferior",
    "rim_nasal",
    "rim_temporal",
    "isnt_compliant",
    "ist_compliant",
    "isnt_violation_count",
    "inferior_superior_ratio",
    "inferior_temporal_ratio",
)

OK = "ok"
EMPTY_DISC = "empty_disc"
EMPTY_CUP = "empty_cup"
ZERO_DENOMINATOR = "zero_denominator"
MISSING_LATERALITY = "missing_laterality"
INSUFFICIENT_SAMPLES = "insufficient_samples"

LATERALITY_FEATURES = (
    "rim_nasal",
    "rim_temporal",
    "isnt_compliant",
    "ist_compliant",
    "isnt_violation_count",
    "inferior_temporal_ratio",
)


@dataclass(frozen=True)
class BiomarkerConfig:
    """Provisional engineering settings. Not clinically validated thresholds."""

    containment_tolerance: float = 0.05
    min_sector_samples: int = 45
    ray_corridor: float = 0.75
    eccentricity_radius_fraction: float = 0.5


@dataclass
class BiomarkerResult:
    """Raw values, availability, reasons, and anatomical flags."""

    values: dict[str, float]
    available: dict[str, bool]
    reasons: dict[str, str]
    flags: dict[str, float | int | bool | str] = field(default_factory=dict)

    def vector(self) -> np.ndarray:
        return np.array([self.values[name] for name in FEATURE_NAMES], dtype=np.float64)

    def availability_mask(self) -> np.ndarray:
        return np.array([self.available[name] for name in FEATURE_NAMES], dtype=bool)
