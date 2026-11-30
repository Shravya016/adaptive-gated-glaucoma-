"""Anatomical checks that are reported and not repaired."""

from __future__ import annotations

import numpy as np

from .geometry import centroid, component_count
from .schema import BiomarkerConfig


def cup_outside_fraction(disc: np.ndarray, cup: np.ndarray) -> tuple[int, float]:
    """Count cup pixels outside the disc. Neither mask is changed."""
    cup_on = cup > 0
    total = int(np.count_nonzero(cup_on))
    if total == 0:
        return 0, float("nan")
    outside = int(np.count_nonzero(cup_on & ~(disc > 0)))
    return outside, outside / total


def point_inside_mask(mask: np.ndarray, point: np.ndarray) -> bool:
    row = int(round(float(point[1])))
    column = int(round(float(point[0])))
    if row < 0 or column < 0 or row >= mask.shape[0] or column >= mask.shape[1]:
        return False
    return bool(mask[row, column] > 0)


def validity_flags(
    disc: np.ndarray,
    cup: np.ndarray,
    config: BiomarkerConfig,
    mean_radius: float | None,
) -> dict:
    """Flags for the supplied rasters. Measurements are computed separately."""
    disc_components = component_count(disc)
    cup_components = component_count(cup)
    outside_count, outside_fraction = cup_outside_fraction(disc, cup)
    disc_center = centroid(_centers(disc))
    cup_center = centroid(_centers(cup))
    offset = float("nan")
    eccentric = False
    if disc_center is not None and cup_center is not None:
        offset = float(np.linalg.norm(cup_center - disc_center))
        outside_center = not point_inside_mask(disc, cup_center)
        too_far = (
            mean_radius is not None
            and mean_radius > 0
            and offset > config.eccentricity_radius_fraction * mean_radius
        )
        eccentric = bool(outside_center or too_far)
    fraction_value = outside_fraction
    violation = bool(np.isfinite(fraction_value) and fraction_value > config.containment_tolerance)
    return {
        "empty_disc": disc_components == 0,
        "empty_cup": cup_components == 0,
        "disc_components": disc_components,
        "cup_components": cup_components,
        "disconnected_disc": disc_components > 1,
        "disconnected_cup": cup_components > 1,
        "cup_pixels_outside_disc": outside_count,
        "cup_outside_fraction": fraction_value,
        "containment_violation": violation,
        "centroid_offset": offset,
        "eccentric_cup": eccentric,
        "containment_tolerance": config.containment_tolerance,
    }


def _centers(mask: np.ndarray) -> np.ndarray:
    rows, columns = np.nonzero(mask > 0)
    if rows.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.column_stack([columns.astype(np.float64), rows.astype(np.float64)])
