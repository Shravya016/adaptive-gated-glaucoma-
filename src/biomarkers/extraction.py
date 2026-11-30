"""Extract the ten candidate biomarkers from one disc mask and one cup mask.

Masks are not edited. A missing or undefined feature stays NaN and carries
a reason code. Laterality ``OD`` and ``OS`` select nasal and temporal.
Any other laterality leaves those features unavailable.
"""

from __future__ import annotations

import numpy as np

from data.preprocess import SpatialMapping
from .geometry import centroid, inclusive_height, mask_points, radial_samples
from .schema import (
    EMPTY_CUP,
    EMPTY_DISC,
    FEATURE_NAMES,
    INSUFFICIENT_SAMPLES,
    LATERALITY_FEATURES,
    MISSING_LATERALITY,
    OK,
    ZERO_DENOMINATOR,
    BiomarkerConfig,
    BiomarkerResult,
)
from .validation import validity_flags


def extract_biomarkers(
    disc: np.ndarray,
    cup: np.ndarray,
    laterality: str | None = None,
    mapping: SpatialMapping | None = None,
    config: BiomarkerConfig | None = None,
) -> BiomarkerResult:
    """Measure one expert or one fusion. The inputs are not written to."""
    settings = config or BiomarkerConfig()
    disc_mask = np.asarray(disc)
    cup_mask = np.asarray(cup)
    if disc_mask.shape != cup_mask.shape:
        raise ValueError(f"disc shape {disc_mask.shape} does not match cup shape {cup_mask.shape}")
    side = _laterality(laterality)
    disc_points = mask_points(disc_mask, mapping)
    cup_points = mask_points(cup_mask, mapping)
    values = {name: float("nan") for name in FEATURE_NAMES}
    reasons = {name: EMPTY_DISC for name in FEATURE_NAMES}
    if disc_points.size == 0:
        flags = validity_flags(disc_mask, cup_mask, settings, None)
        flags.update(_empty_ray_flags())
        return _result(values, reasons, flags)
    origin = centroid(disc_points)
    disc_radius, disc_multiple = radial_samples(disc_points, origin, settings.ray_corridor)
    cup_radius, cup_multiple = radial_samples(cup_points, origin, settings.ray_corridor)
    finite_disc = np.isfinite(disc_radius)
    # Mean of the sampled radial diameters, 2 * r_disc(theta). Not the mean
    # of the vertical and horizontal bounding-box sides.
    mean_diameter = float(np.mean(2.0 * disc_radius[finite_disc])) if np.any(finite_disc) else float("nan")
    mean_radius = mean_diameter / 2.0 if np.isfinite(mean_diameter) else None
    flags = validity_flags(disc_mask, cup_mask, settings, mean_radius)
    rim = np.full(disc_radius.shape, np.nan, dtype=np.float64)
    missed_cup = 0
    negative_rim = 0
    for degree, disc_r in enumerate(disc_radius):
        if not np.isfinite(disc_r):
            continue
        cup_r = cup_radius[degree]
        if not np.isfinite(cup_r):
            missed_cup += 1
            continue
        if cup_r > disc_r:
            negative_rim += 1
            continue
        rim[degree] = disc_r - cup_r
    flags.update(
        {
            "rays_missing_disc": int(np.count_nonzero(~finite_disc)),
            "rays_missing_cup": missed_cup,
            "rays_negative_rim": negative_rim,
            "rays_multiple_intersections": int(np.count_nonzero(disc_multiple | cup_multiple)),
            "mean_disc_diameter": mean_diameter,
            "laterality": side or "unknown",
        }
    )
    _assign_vcdr(values, reasons, disc_points, cup_points)
    sector_values = _sector_thickness(rim, mean_diameter, side, settings.min_sector_samples, values, reasons)
    flags["valid_samples"] = sector_values
    _assign_rules(values, reasons, side)
    return _result(values, reasons, flags)


def _laterality(value: str | None) -> str | None:
    if value in {"OD", "OS"}:
        return value
    return None


def _assign_vcdr(values, reasons, disc_points, cup_points) -> None:
    disc_height = inclusive_height(disc_points)
    cup_height = inclusive_height(cup_points)
    if disc_height is None or disc_height == 0:
        reasons["vcdr"] = EMPTY_DISC
        return
    if cup_height is None:
        reasons["vcdr"] = EMPTY_CUP
        return
    values["vcdr"] = cup_height / disc_height
    reasons["vcdr"] = OK


def _sector_thickness(rim, mean_diameter, side, minimum, values, reasons) -> dict[str, int]:
    groups = {"superior": [], "inferior": [], "nasal": [], "temporal": []}
    for degree, thickness in enumerate(rim):
        if not np.isfinite(thickness):
            continue
        cardinal = _cardinal(degree)
        if cardinal in {"superior", "inferior"}:
            groups[cardinal].append(thickness)
        elif side == "OD":
            groups["nasal" if cardinal == "right" else "temporal"].append(thickness)
        elif side == "OS":
            groups["temporal" if cardinal == "right" else "nasal"].append(thickness)
    counts = {name: len(samples) for name, samples in groups.items()}
    if not np.isfinite(mean_diameter) or mean_diameter == 0:
        for name in ("rim_superior", "rim_inferior", "rim_nasal", "rim_temporal"):
            reasons[name] = ZERO_DENOMINATOR
        return counts
    for anatomical, feature in (
        ("superior", "rim_superior"),
        ("inferior", "rim_inferior"),
        ("nasal", "rim_nasal"),
        ("temporal", "rim_temporal"),
    ):
        if anatomical in {"nasal", "temporal"} and side is None:
            reasons[feature] = MISSING_LATERALITY
            continue
        samples = groups[anatomical]
        if len(samples) < minimum:
            reasons[feature] = INSUFFICIENT_SAMPLES
            continue
        values[feature] = float(np.median(samples) / mean_diameter)
        reasons[feature] = OK
    return counts


def _cardinal(degree: int) -> str:
    if 45 <= degree < 135:
        return "inferior"
    if 225 <= degree < 315:
        return "superior"
    if degree < 45 or degree >= 315:
        return "right"
    return "left"


def _assign_rules(values, reasons, side) -> None:
    superior = values["rim_superior"]
    inferior = values["rim_inferior"]
    nasal = values["rim_nasal"]
    temporal = values["rim_temporal"]
    if side is None:
        for name in LATERALITY_FEATURES:
            if name.startswith("rim_"):
                continue
            reasons[name] = MISSING_LATERALITY
    else:
        if all(np.isfinite(item) for item in (inferior, superior, nasal, temporal)):
            comparisons = (
                inferior >= superior,
                superior >= nasal,
                nasal >= temporal,
            )
            values["isnt_violation_count"] = float(sum(not item for item in comparisons))
            values["isnt_compliant"] = float(all(comparisons))
            values["ist_compliant"] = float(inferior >= superior >= temporal)
            reasons["isnt_violation_count"] = OK
            reasons["isnt_compliant"] = OK
            reasons["ist_compliant"] = OK
        else:
            reason = _first_missing_reason(reasons, ("rim_inferior", "rim_superior", "rim_nasal", "rim_temporal"))
            for name in ("isnt_compliant", "ist_compliant", "isnt_violation_count"):
                reasons[name] = reason
    if np.isfinite(inferior) and np.isfinite(superior):
        if superior == 0:
            reasons["inferior_superior_ratio"] = ZERO_DENOMINATOR
        else:
            values["inferior_superior_ratio"] = inferior / superior
            reasons["inferior_superior_ratio"] = OK
    else:
        reasons["inferior_superior_ratio"] = _first_missing_reason(reasons, ("rim_inferior", "rim_superior"))
    if side is None:
        reasons["inferior_temporal_ratio"] = MISSING_LATERALITY
    elif np.isfinite(inferior) and np.isfinite(temporal):
        if temporal == 0:
            reasons["inferior_temporal_ratio"] = ZERO_DENOMINATOR
        else:
            values["inferior_temporal_ratio"] = inferior / temporal
            reasons["inferior_temporal_ratio"] = OK
    else:
        reasons["inferior_temporal_ratio"] = _first_missing_reason(reasons, ("rim_inferior", "rim_temporal"))


def _first_missing_reason(reasons, names) -> str:
    for name in names:
        if reasons[name] != OK:
            return reasons[name]
    return INSUFFICIENT_SAMPLES


def _result(values, reasons, flags) -> BiomarkerResult:
    available = {name: reasons[name] == OK for name in FEATURE_NAMES}
    return BiomarkerResult(values=values, available=available, reasons=reasons, flags=flags)


def _empty_ray_flags() -> dict:
    return {
        "rays_missing_disc": 360,
        "rays_missing_cup": 0,
        "rays_negative_rim": 0,
        "rays_multiple_intersections": 0,
        "mean_disc_diameter": float("nan"),
        "laterality": "unknown",
        "valid_samples": {},
    }
