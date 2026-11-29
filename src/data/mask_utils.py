"""Binary optic-disc and optic-cup masks from PAPILA contours.

Rasterizer
----------
This follows ``HelpCode/utils.py`` in the PAPILA release and the call
approved for this project::

    rr, cc = skimage.draw.polygon(contour[:, 1], contour[:, 0], shape=(height, width))
    mask[rr, cc] = 1

Column 0 is x and column 1 is y, in the original image. ``mask[row, column]``
is therefore ``mask[y, x]``. scikit-image 0.26 does not round the vertices.
A pixel ``(column c, row r)`` is filled when the integer point ``(c, r)``
lies inside the polygon, on an edge, or on a vertex, using the even-odd
point-in-polygon test from O'Rourke, *Computational Geometry in C*,
Chapter 7 (the test implemented by ``skimage.draw.polygon``). The edge from
the last vertex back to the first is part of that test, so the stored open
contour is passed through unchanged.

The image is not resized. Expert 1 and expert 2 are not averaged. A cup
pixel that falls outside that same expert's disc is counted and left in
the cup mask.

Agreement between experts uses the Dice coefficient from Kovalyk et al.,
Scientific Data 9, 291 (2022), equation (1)::

    D(A, B) = 2 |A ∩ B| / (|A| + |B|)

If both masks are empty, Dice is undefined and is reported as ``None``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from skimage.draw import polygon

from .papila import EyeRecord, PapilaContourError, PapilaDataset, validate_contour_points

STRUCTURES = ("disc", "cup")
EXPERTS = ("exp1", "exp2")


@dataclass(frozen=True)
class MaskIssue:
    """One reported problem. The mask itself is not edited to remove it."""

    image_id: str
    structure: str
    expert: str
    kind: str
    count: int


@dataclass(frozen=True)
class EyeMasks:
    """Four binary masks for one eye, plus issues that were not corrected."""

    patient_id: int
    laterality: str
    height: int
    width: int
    disc_exp1: np.ndarray
    cup_exp1: np.ndarray
    disc_exp2: np.ndarray
    cup_exp2: np.ndarray
    issues: tuple[MaskIssue, ...]

    @property
    def image_id(self) -> str:
        return f"RET{self.patient_id:03d}{self.laterality}"

    def mask(self, structure: str, expert: str) -> np.ndarray:
        key = (structure, expert)
        found = {
            ("disc", "exp1"): self.disc_exp1,
            ("cup", "exp1"): self.cup_exp1,
            ("disc", "exp2"): self.disc_exp2,
            ("cup", "exp2"): self.cup_exp2,
        }
        try:
            return found[key]
        except KeyError as exc:
            raise PapilaContourError(
                f"{self.image_id}: mask key must be disc/cup and exp1/exp2, got {key}"
            ) from exc


@dataclass(frozen=True)
class MaskValidationReport:
    """Aggregate checks over a whole PAPILA dataset. Masks are not stored."""

    n_eyes: int
    n_masks: int
    empty: tuple[MaskIssue, ...]
    self_intersections: tuple[MaskIssue, ...]
    cup_outside_disc: tuple[MaskIssue, ...]
    area_min: dict[tuple[str, str], int]
    area_median: dict[tuple[str, str], float]
    area_max: dict[tuple[str, str], int]
    area_mean: dict[tuple[str, str], float]
    dice_disc: tuple[float, ...]
    dice_cup: tuple[float, ...]
    undefined_dice_disc: int
    undefined_dice_cup: int
    seconds: float


def contour_to_mask(points: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return a uint8 mask of shape ``(height, width)`` containing only 0 and 1.

    ``points`` has shape ``(N, 2)`` in ``(x, y)`` order. The array is not
    modified. Coordinates outside ``[0, width) × [0, height)``, fewer than
    three points, or a non-finite value raise ``PapilaContourError`` before
    any pixel is written.
    """
    checked = validate_contour_points(points, width, height, source="contour")
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    rows, columns = polygon(checked[:, 1], checked[:, 0], shape=(int(height), int(width)))
    mask[rows, columns] = 1
    return mask


def contour_self_intersects(points: np.ndarray) -> bool:
    """True when two non-adjacent edges cross or overlap.

    Adjacent edges are allowed to share their common vertex. A touch that
    does not cross and is not a collinear overlap is not flagged. The mask
    is still filled with the even-odd rule; this function only reports the
    geometry.
    """
    vertices = np.asarray(points, dtype=np.float64)
    count = vertices.shape[0]
    if count < 4:
        return False
    for first in range(count):
        for second in range(first + 1, count):
            if _edges_are_adjacent(first, second, count):
                continue
            if _segments_intersect(
                vertices[first],
                vertices[(first + 1) % count],
                vertices[second],
                vertices[(second + 1) % count],
            ):
                return True
    return False


def dice_coefficient(left: np.ndarray, right: np.ndarray) -> float | None:
    """Dice overlap. ``None`` means both masks are empty, so the ratio is undefined."""
    left_on = left.astype(bool, copy=False)
    right_on = right.astype(bool, copy=False)
    intersection = int(np.count_nonzero(left_on & right_on))
    denominator = int(np.count_nonzero(left_on)) + int(np.count_nonzero(right_on))
    if denominator == 0:
        return None
    return (2.0 * intersection) / denominator


def cup_pixels_outside_disc(disc: np.ndarray, cup: np.ndarray) -> int:
    """Count cup pixels that are not disc pixels. Neither mask is changed."""
    return int(np.count_nonzero((cup == 1) & (disc == 0)))


def masks_for_eye(record: EyeRecord) -> EyeMasks:
    """Build the four expert masks for one loaded eye.

    Malformed contour coordinates raise. An empty fill, a self-intersection,
    or a cup pixel outside the matching expert's disc is recorded in
    ``issues`` and the mask values are left as rasterized.
    """
    built: dict[tuple[str, str], np.ndarray] = {}
    issues: list[MaskIssue] = []
    image_id = record.image_id
    for structure in STRUCTURES:
        for expert in EXPERTS:
            points = record.contour(structure, expert)
            if contour_self_intersects(points):
                issues.append(MaskIssue(image_id, structure, expert, "self_intersection", 1))
            mask = contour_to_mask(points, record.height, record.width)
            if int(mask.sum()) == 0:
                issues.append(MaskIssue(image_id, structure, expert, "empty_mask", 0))
            built[(structure, expert)] = mask
    for expert in EXPERTS:
        outside = cup_pixels_outside_disc(built[("disc", expert)], built[("cup", expert)])
        if outside:
            issues.append(
                MaskIssue(image_id, "cup", expert, "cup_outside_disc", outside)
            )
    return EyeMasks(
        patient_id=record.patient_id,
        laterality=record.laterality,
        height=record.height,
        width=record.width,
        disc_exp1=built[("disc", "exp1")],
        cup_exp1=built[("cup", "exp1")],
        disc_exp2=built[("disc", "exp2")],
        cup_exp2=built[("cup", "exp2")],
        issues=tuple(issues),
    )


def validate_dataset_masks(dataset: PapilaDataset) -> MaskValidationReport:
    """Rasterize every eye, keep only the summary statistics, and release each mask."""
    started = time.perf_counter()
    areas: dict[tuple[str, str], list[int]] = {
        (structure, expert): [] for structure in STRUCTURES for expert in EXPERTS
    }
    dice_disc: list[float] = []
    dice_cup: list[float] = []
    undefined_disc = 0
    undefined_cup = 0
    empty: list[MaskIssue] = []
    crossings: list[MaskIssue] = []
    outside: list[MaskIssue] = []
    n_masks = 0
    for record in dataset.records:
        eye = masks_for_eye(record)
        n_masks += 4
        for structure in STRUCTURES:
            for expert in EXPERTS:
                areas[(structure, expert)].append(int(eye.mask(structure, expert).sum()))
        for issue in eye.issues:
            if issue.kind == "empty_mask":
                empty.append(issue)
            elif issue.kind == "self_intersection":
                crossings.append(issue)
            elif issue.kind == "cup_outside_disc":
                outside.append(issue)
        disc_agreement = dice_coefficient(eye.disc_exp1, eye.disc_exp2)
        cup_agreement = dice_coefficient(eye.cup_exp1, eye.cup_exp2)
        if disc_agreement is None:
            undefined_disc += 1
        else:
            dice_disc.append(disc_agreement)
        if cup_agreement is None:
            undefined_cup += 1
        else:
            dice_cup.append(cup_agreement)
    elapsed = time.perf_counter() - started
    return MaskValidationReport(
        n_eyes=len(dataset.records),
        n_masks=n_masks,
        empty=tuple(empty),
        self_intersections=tuple(crossings),
        cup_outside_disc=tuple(outside),
        area_min={key: int(min(values)) for key, values in areas.items()},
        area_median={key: float(np.median(values)) for key, values in areas.items()},
        area_max={key: int(max(values)) for key, values in areas.items()},
        area_mean={key: float(np.mean(values)) for key, values in areas.items()},
        dice_disc=tuple(dice_disc),
        dice_cup=tuple(dice_cup),
        undefined_dice_disc=undefined_disc,
        undefined_dice_cup=undefined_cup,
        seconds=elapsed,
    )


def _edges_are_adjacent(first: int, second: int, count: int) -> bool:
    if second == first + 1:
        return True
    return first == 0 and second == count - 1


def _segments_intersect(
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
) -> bool:
    left_a = _cross(start_a, end_a, start_b)
    left_b = _cross(start_a, end_a, end_b)
    left_c = _cross(start_b, end_b, start_a)
    left_d = _cross(start_b, end_b, end_a)
    scale = max(
        abs(float(left_a)),
        abs(float(left_b)),
        abs(float(left_c)),
        abs(float(left_d)),
        1.0,
    )
    tolerance = 1e-8 * scale
    sign_a = _sign(left_a, tolerance)
    sign_b = _sign(left_b, tolerance)
    sign_c = _sign(left_c, tolerance)
    sign_d = _sign(left_d, tolerance)
    if sign_a == 0 and sign_b == 0 and sign_c == 0 and sign_d == 0:
        return _collinear_overlap(start_a, end_a, start_b, end_b)
    return sign_a * sign_b < 0 and sign_c * sign_d < 0


def _cross(origin: np.ndarray, end: np.ndarray, point: np.ndarray) -> float:
    return float(
        (end[0] - origin[0]) * (point[1] - origin[1])
        - (end[1] - origin[1]) * (point[0] - origin[0])
    )


def _sign(value: float, tolerance: float) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _collinear_overlap(
    start_a: np.ndarray,
    end_a: np.ndarray,
    start_b: np.ndarray,
    end_b: np.ndarray,
) -> bool:
    for axis in (0, 1):
        a0, a1 = sorted((float(start_a[axis]), float(end_a[axis])))
        b0, b1 = sorted((float(start_b[axis]), float(end_b[axis])))
        overlap = min(a1, b1) - max(a0, b0)
        if overlap > 1e-8:
            return True
    return False
