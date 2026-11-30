"""Pixel geometry for vertical cup-to-disc ratio and radial rims.

Image x increases to the right and y increases downward. Angle 0 points
right. Angle 90 points down. Superior is up and inferior is down.

On the PAPILA development photographs that were checked, the macula lies
to the left of the disc in an OD image and to the right of the disc in an
OS image. Nasal is therefore image-right for OD and image-left for OS.
Temporal is the opposite direction. This is a property of these displayed
photographs, not a guess from burned-in text.

Vertical cup-to-disc ratio uses inclusive bounding-box heights:
``max_row - min_row + 1``. Rim thickness is the median, inside a 90-degree
sector, of outer-disc radius minus outer-cup radius along 1-degree rays
from the disc centroid. It is divided by the mean sampled disc diameter.
A ray uses the farthest foreground pixel in a corridor. Gaps along that
ray are reported and are not filled in.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from data.preprocess import SpatialMapping

N_ANGLES = 360


def mask_points(mask: np.ndarray, mapping: SpatialMapping | None = None) -> np.ndarray:
    """Return foreground ``(x, y)`` coordinates. A mapping converts network pixels."""
    rows, columns = np.nonzero(mask > 0)
    if rows.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if mapping is None:
        return np.column_stack([columns.astype(np.float64), rows.astype(np.float64)])
    mapped = [mapping.network_to_original(float(column), float(row)) for row, column in zip(rows, columns)]
    return np.asarray(mapped, dtype=np.float64)


def inclusive_height(points: np.ndarray) -> float | None:
    """Pixel-inclusive vertical span. ``None`` when there are no points."""
    if points.size == 0:
        return None
    lowest = float(np.min(points[:, 1]))
    highest = float(np.max(points[:, 1]))
    start = math.floor(lowest + 1e-8)
    stop = math.ceil(highest - 1e-8)
    return float(stop - start + 1)


def component_count(mask: np.ndarray) -> int:
    """Count 4-connected foreground components. The mask is not edited."""
    if not np.any(mask > 0):
        return 0
    labels, count = ndimage.label(mask > 0)
    return int(count)


def centroid(points: np.ndarray) -> np.ndarray | None:
    if points.size == 0:
        return None
    return points.mean(axis=0)


def radial_samples(
    points: np.ndarray,
    origin: np.ndarray,
    corridor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Outer radius and a multiple-intersection flag for each integer degree.

    The radius is the largest positive projection onto the ray. A gap wider
    than 1.5 pixels between successive on-ray samples sets the flag. The
    radius is still the outer sample. No pixel is added to close the gap.
    """
    radii = np.full(N_ANGLES, np.nan, dtype=np.float64)
    multiple = np.zeros(N_ANGLES, dtype=bool)
    if points.size == 0:
        return radii, multiple
    relative = points - origin
    for start in range(0, N_ANGLES, 20):
        degrees = np.arange(start, min(start + 20, N_ANGLES))
        radians = np.deg2rad(degrees)
        direction_x = np.cos(radians)
        direction_y = np.sin(radians)
        projection = relative[:, 0][None, :] * direction_x[:, None] + relative[:, 1][None, :] * direction_y[:, None]
        perpendicular = np.abs(
            relative[:, 0][None, :] * direction_y[:, None] - relative[:, 1][None, :] * direction_x[:, None]
        )
        on_ray = (perpendicular <= corridor) & (projection > 0)
        for index, degree in enumerate(degrees):
            distances = np.sort(projection[index, on_ray[index]])
            if distances.size == 0:
                continue
            radii[degree] = float(distances[-1])
            if distances.size > 1 and bool(np.any(np.diff(distances) > 1.5)):
                multiple[degree] = True
    return radii, multiple


def sector_name(degree: int, laterality: str | None) -> str | None:
    """Map one degree to superior, inferior, nasal, or temporal.

    ``None`` means the degree is a horizontal sector and laterality is unknown.
    """
    if 45 <= degree < 135:
        return "inferior"
    if 225 <= degree < 315:
        return "superior"
    horizontal = "right" if degree < 45 or degree >= 315 else "left"
    if laterality == "OD":
        return "nasal" if horizontal == "right" else "temporal"
    if laterality == "OS":
        return "temporal" if horizontal == "right" else "nasal"
    return None


def sector_index(degree: int) -> str:
    """Cardinal sector before laterality is applied."""
    if 45 <= degree < 135:
        return "inferior"
    if 225 <= degree < 315:
        return "superior"
    if degree < 45 or degree >= 315:
        return "right"
    return "left"
