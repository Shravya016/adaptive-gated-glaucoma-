"""On-demand preprocessing for the segmentation branch.

This is not a RETFound input. RETFound has its own resolution and
normalization, and those are not applied here.

The photograph is never replaced on disk. The crop is chosen from the
photograph alone. Ground-truth masks do not choose it, and they are not
edited when the resized mask loses pixels. Each mask is transformed on
its own: PAPILA expert 1 stays separate from expert 2, and each Chákṣu
fusion stays separate.

Default experimental canvas is 512 × 512. The longer side of the retinal
field is scaled to that length and the short side is padded. The two axes
are not stretched to force a square before padding.

Coordinate convention
---------------------
Pixel centers use the geometric mapping implemented by OpenCV resize.
For a destination column ``u`` inside the resized crop,

    x_local = (u + 0.5) * (crop_width / resized_width) - 0.5

and likewise for ``y``. Padding is removed first. A horizontal flip is
undone before that, with column ``u`` taken back to
``(output_size - 1) - u``.

Area interpolation averages source pixels. Those intensities cannot be
recovered from the resized image. The mapping inverts the recorded
geometry only.

Normalization
-------------
``uint8_div_255`` divides by 255. It uses no dataset statistics.
``mean_std`` applies a caller-supplied mean and standard deviation in
that same 0–1 space. This module does not estimate either one.

Laterality
----------
``clinical_laterality`` is the eye recorded by the dataset. A training
horizontal flip changes ``augmented_laterality`` only. ``OD`` and ``OS``
swap. ``unknown`` stays ``unknown``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage

PREVIEW_PARTITIONS = frozenset(
    {"classifier_development", "segmentation_only", "chaksu_auxiliary"}
)
DEFAULT_CHAKSU_SEGMENTATION_TARGET = "staple"
PAPILA_EXPERT_MASKS = ("disc_exp1", "cup_exp1", "disc_exp2", "cup_exp2")


class PreprocessError(ValueError):
    """The image, mask, or configuration cannot be preprocessed as requested."""


@dataclass(frozen=True)
class SegmentationPreprocessConfig:
    """Geometry and normalization for one segmentation input.

    ``training`` must be true before a horizontal flip or a brightness
    change is applied. Inference leaves both off.
    """

    size: int = 512
    field_luminance_threshold: float = 8.0
    min_field_fraction: float = 0.25
    max_competing_component_ratio: float = 0.10
    normalization: str = "uint8_div_255"
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None
    training: bool = False
    horizontal_flip: bool = False
    brightness_delta: float = 0.0

    def __post_init__(self) -> None:
        if self.size < 2:
            raise PreprocessError(f"size must be at least 2, got {self.size}")
        if self.field_luminance_threshold < 0:
            raise PreprocessError("field luminance threshold must be non-negative")
        if not 0 < self.min_field_fraction <= 1:
            raise PreprocessError("min_field_fraction must be in (0, 1]")
        if not 0 <= self.max_competing_component_ratio <= 1:
            raise PreprocessError("max_competing_component_ratio must be in [0, 1]")
        if self.normalization not in {"uint8_div_255", "mean_std"}:
            raise PreprocessError(
                "normalization must be 'uint8_div_255' or 'mean_std', "
                f"got {self.normalization!r}"
            )
        if self.normalization == "mean_std":
            if self.mean is None or self.std is None:
                raise PreprocessError("mean_std normalization needs both mean and std")
            if len(self.mean) != 3 or len(self.std) != 3:
                raise PreprocessError("mean and std must have three channels")
            if any(value == 0 for value in self.std):
                raise PreprocessError("std channels must be non-zero")
        if not self.training and (self.horizontal_flip or self.brightness_delta != 0):
            raise PreprocessError(
                "horizontal flip and brightness change are training-only"
            )


@dataclass(frozen=True)
class SpatialMapping:
    """Geometry needed to map a network coordinate back to the original photo.

    ``resized_width / crop_width`` and ``resized_height / crop_height`` are
    stored separately because rounding the short side can make them differ.
    """

    source_height: int
    source_width: int
    output_size: int
    crop_x0: int
    crop_y0: int
    crop_width: int
    crop_height: int
    resized_width: int
    resized_height: int
    pad_left: int
    pad_top: int
    flipped_horizontal: bool
    field_detection: str
    fallback_reason: str

    def network_to_original(self, x: float, y: float) -> tuple[float, float]:
        """Invert padding, an optional horizontal flip, and the resize ratios."""
        column = float(x)
        row = float(y)
        if self.flipped_horizontal:
            column = (self.output_size - 1) - column
        column_in_resize = column - self.pad_left
        row_in_resize = row - self.pad_top
        original_x = (
            (column_in_resize + 0.5) * (self.crop_width / self.resized_width)
            - 0.5
            + self.crop_x0
        )
        original_y = (
            (row_in_resize + 0.5) * (self.crop_height / self.resized_height)
            - 0.5
            + self.crop_y0
        )
        return original_x, original_y

    def original_to_network(self, x: float, y: float) -> tuple[float, float]:
        """Map an original pixel-center coordinate onto the network canvas."""
        local_x = float(x) - self.crop_x0
        local_y = float(y) - self.crop_y0
        column_in_resize = (local_x + 0.5) * (self.resized_width / self.crop_width) - 0.5
        row_in_resize = (local_y + 0.5) * (self.resized_height / self.crop_height) - 0.5
        column = column_in_resize + self.pad_left
        row = row_in_resize + self.pad_top
        if self.flipped_horizontal:
            column = (self.output_size - 1) - column
        return column, row


@dataclass(frozen=True)
class MaskGeometryReport:
    """What the shared crop and nearest-neighbour resize did to one mask.

    The mask is not dilated and the crop is not expanded to undo either count.
    """

    name: str
    original_positive: int
    pixels_outside_field: int
    output_positive: int
    disappeared: bool


@dataclass(frozen=True)
class PreprocessResult:
    """One segmentation example. Masks remain separate integer arrays."""

    image: np.ndarray
    masks: dict[str, np.ndarray]
    clinical_laterality: str
    augmented_laterality: str
    mapping: SpatialMapping
    mask_reports: tuple[MaskGeometryReport, ...]


def require_development_record(partition: str) -> None:
    """Allow a preview or training sample only from a development partition.

    Calibration, threshold selection, the locked final test, and excluded
    Chákṣu duplicates are rejected.
    """
    if partition not in PREVIEW_PARTITIONS:
        raise PreprocessError(
            f"partition {partition!r} is not a development partition. "
            "Refusing calibration, threshold-selection, final-test, and "
            "excluded-duplicate records."
        )


def preprocess_segmentation(
    image: np.ndarray,
    masks: dict[str, np.ndarray] | None = None,
    clinical_laterality: str = "unknown",
    config: SegmentationPreprocessConfig | None = None,
) -> PreprocessResult:
    """Resize one image, and any masks, onto the segmentation canvas.

    Masks may be empty at inference. Passing masks does not change the crop.
    """
    settings = config or SegmentationPreprocessConfig()
    _validate_laterality(clinical_laterality)
    rgb = _require_rgb(image)
    mask_arrays = _require_masks(masks or {}, rgb.shape[0], rgb.shape[1])
    field, detection, reason = _retinal_field(rgb, settings)
    crop = _crop_bounds(field)
    image_canvas, mapping = _place_image(rgb, field, crop, settings, detection, reason)
    output_masks = {}
    reports = []
    for name, mask in mask_arrays.items():
        placed, report = _place_mask(name, mask, field, crop, mapping)
        output_masks[name] = placed
        reports.append(report)
    augmented = _augmented_laterality(clinical_laterality, mapping.flipped_horizontal)
    return PreprocessResult(
        image=image_canvas,
        masks=output_masks,
        clinical_laterality=clinical_laterality,
        augmented_laterality=augmented,
        mapping=mapping,
        mask_reports=tuple(reports),
    )


def _validate_laterality(laterality: str) -> None:
    if laterality not in {"OD", "OS", "unknown"}:
        raise PreprocessError(
            f"clinical laterality must be OD, OS, or unknown, got {laterality!r}"
        )


def _augmented_laterality(clinical: str, flipped: bool) -> str:
    if not flipped:
        return clinical
    return {"OD": "OS", "OS": "OD", "unknown": "unknown"}[clinical]


def _require_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
        raise PreprocessError(f"expected an RGB image, got shape {array.shape}")
    if array.shape[0] < 2 or array.shape[1] < 2:
        raise PreprocessError("image must be at least 2 by 2")
    if not np.issubdtype(array.dtype, np.integer):
        raise PreprocessError("image must be an integer RGB array on the 0–255 scale")
    return array


def _require_masks(masks: dict[str, np.ndarray], height: int, width: int) -> dict[str, np.ndarray]:
    checked = {}
    for name, mask in masks.items():
        array = np.asarray(mask)
        if array.shape != (height, width):
            raise PreprocessError(
                f"mask {name!r} has shape {array.shape}, expected {(height, width)}"
            )
        if not np.issubdtype(array.dtype, np.integer):
            raise PreprocessError(f"mask {name!r} must be an integer label array")
        checked[name] = array
    return checked


def _luminance(image: np.ndarray) -> np.ndarray:
    channels = image.astype(np.float32)
    return 0.299 * channels[:, :, 0] + 0.587 * channels[:, :, 1] + 0.114 * channels[:, :, 2]


def _retinal_field(
    image: np.ndarray, config: SegmentationPreprocessConfig
) -> tuple[np.ndarray, str, str]:
    """Return the field mask, how it was chosen, and any fallback reason.

    Internal holes are filled before components are measured. A field that
    is too small, or that is not clearly larger than the next component, is
    rejected and the full frame is kept.
    """
    height, width = image.shape[:2]
    foreground = _luminance(image) > config.field_luminance_threshold
    filled = ndimage.binary_fill_holes(foreground)
    labels, count = ndimage.label(filled)
    full = np.ones((height, width), dtype=bool)
    if count == 0:
        return full, "fallback_full_image", "no_foreground"
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    largest_id = int(np.argmax(areas))
    largest_area = int(areas[largest_id])
    image_area = height * width
    if largest_area / image_area < config.min_field_fraction:
        return full, "fallback_full_image", "field_too_small"
    second_area = int(np.partition(areas, -2)[-2]) if count > 1 else 0
    if largest_area == 0 or second_area / largest_area > config.max_competing_component_ratio:
        return full, "fallback_full_image", "competing_component"
    return labels == largest_id, "largest_component", ""


def _crop_bounds(field: np.ndarray) -> tuple[int, int, int, int]:
    rows, columns = np.nonzero(field)
    y0 = int(rows.min())
    x0 = int(columns.min())
    y1 = int(rows.max())
    x1 = int(columns.max())
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _resized_shape(crop_height: int, crop_width: int, size: int) -> tuple[int, int]:
    scale = size / max(crop_height, crop_width)
    resized_height = max(1, min(size, int(round(crop_height * scale))))
    resized_width = max(1, min(size, int(round(crop_width * scale))))
    if crop_height > crop_width:
        resized_height = size
    elif crop_width > crop_height:
        resized_width = size
    else:
        resized_height = size
        resized_width = size
    return resized_height, resized_width


def _interpolation(crop_height: int, crop_width: int, resized_height: int, resized_width: int) -> int:
    if resized_height * resized_width < crop_height * crop_width:
        return cv2.INTER_AREA
    return cv2.INTER_LINEAR


def _place_image(image, field, crop, config, detection, reason):
    x0, y0, crop_width, crop_height = crop
    cropped = image[y0 : y0 + crop_height, x0 : x0 + crop_width]
    field_crop = field[y0 : y0 + crop_height, x0 : x0 + crop_width]
    cropped = cropped.copy()
    cropped[~field_crop] = 0
    resized_height, resized_width = _resized_shape(crop_height, crop_width, config.size)
    resized = cv2.resize(
        cropped.astype(np.float32),
        (resized_width, resized_height),
        interpolation=_interpolation(crop_height, crop_width, resized_height, resized_width),
    )
    canvas = np.zeros((config.size, config.size, 3), dtype=np.float32)
    pad_top = (config.size - resized_height) // 2
    pad_left = (config.size - resized_width) // 2
    canvas[pad_top : pad_top + resized_height, pad_left : pad_left + resized_width] = resized
    flipped = bool(config.horizontal_flip)
    if flipped:
        canvas = np.flip(canvas, axis=1).copy()
    normalized = _normalize(canvas, config)
    mapping = SpatialMapping(
        source_height=int(image.shape[0]),
        source_width=int(image.shape[1]),
        output_size=int(config.size),
        crop_x0=x0,
        crop_y0=y0,
        crop_width=crop_width,
        crop_height=crop_height,
        resized_width=resized_width,
        resized_height=resized_height,
        pad_left=pad_left,
        pad_top=pad_top,
        flipped_horizontal=flipped,
        field_detection=detection,
        fallback_reason=reason,
    )
    return normalized, mapping


def _normalize(canvas: np.ndarray, config: SegmentationPreprocessConfig) -> np.ndarray:
    scaled = canvas / 255.0
    if config.normalization == "mean_std":
        mean = np.asarray(config.mean, dtype=np.float32)
        std = np.asarray(config.std, dtype=np.float32)
        scaled = (scaled - mean) / std
    if config.brightness_delta != 0:
        scaled = scaled + np.float32(config.brightness_delta)
    return scaled.astype(np.float32, copy=False)


def _place_mask(name, mask, field, crop, mapping: SpatialMapping):
    positive = mask > 0
    outside = int(np.count_nonzero(positive & ~field))
    x0, y0, crop_width, crop_height = crop
    cropped = mask[y0 : y0 + crop_height, x0 : x0 + crop_width].copy()
    field_crop = field[y0 : y0 + crop_height, x0 : x0 + crop_width]
    cropped[~field_crop] = 0
    resized = cv2.resize(
        cropped,
        (mapping.resized_width, mapping.resized_height),
        interpolation=cv2.INTER_NEAREST,
    )
    canvas = np.zeros((mapping.output_size, mapping.output_size), dtype=mask.dtype)
    canvas[
        mapping.pad_top : mapping.pad_top + mapping.resized_height,
        mapping.pad_left : mapping.pad_left + mapping.resized_width,
    ] = resized
    if mapping.flipped_horizontal:
        canvas = np.flip(canvas, axis=1).copy()
    output_positive = int(np.count_nonzero(canvas > 0))
    original_positive = int(np.count_nonzero(positive))
    report = MaskGeometryReport(
        name=name,
        original_positive=original_positive,
        pixels_outside_field=outside,
        output_positive=output_positive,
        disappeared=original_positive > 0 and output_positive == 0,
    )
    return canvas, report
