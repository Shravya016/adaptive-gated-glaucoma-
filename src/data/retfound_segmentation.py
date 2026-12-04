"""Register four separate PAPILA expert masks to approved RETFound geometry.

No file access, crop selection, augmentation, containment repair or model work.
RGB geometry comes from the unchanged approved preprocessor. Nearest-neighbor
resampling is lossy; inverse mapping recovers coordinates, not discarded detail.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch

from .mask_utils import MaskIssue, cup_pixels_outside_disc
from .retfound_preprocess import RetFoundSpatialMapping, preprocess_retfound

MASK_NAMES = ('disc_exp1', 'cup_exp1', 'disc_exp2', 'cup_exp2')
GEOMETRY_VERSION = 'retfound-full-frame-expert-masks-v1'


class RegistrationError(ValueError):
    """Invalid image, mask or registration geometry."""


def _binary(mask, shape) -> np.ndarray:
    if (not isinstance(mask, np.ndarray) or mask.shape != shape
            or mask.dtype not in (np.dtype('uint8'), np.dtype('bool'))
            or not np.isin(mask, (0, 1)).all()):
        raise RegistrationError('Expected a binary uint8/bool mask matching image geometry')
    return np.array(mask, dtype=np.uint8, copy=True, order='C')


def _mapping(mapping: RetFoundSpatialMapping) -> None:
    if not isinstance(mapping, RetFoundSpatialMapping):
        raise RegistrationError('Expected approved RETFound spatial mapping')
    w, h = mapping.source_width, mapping.source_height
    if any(type(x) is not int or x < 1 for x in (w, h)) or mapping.output_size != 224:
        raise RegistrationError('Invalid source dimensions or encoder resolution')
    side = max(w, h)
    expected = ((side-w)//2, (side-h)//2, (side-w+1)//2, (side-h+1)//2)
    actual = (mapping.pad_left, mapping.pad_top, mapping.pad_right, mapping.pad_bottom)
    if any(type(x) is not int for x in actual) or actual != expected:
        raise RegistrationError('Mapping does not follow approved full-frame square padding')


def inverse_binary_mask(mask: np.ndarray, mapping: RetFoundSpatialMapping) -> np.ndarray:
    """Nearest-neighbor map to original coordinates; NOT lossless inversion."""
    _mapping(mapping)
    checked = _binary(mask, (224, 224))
    square = np.asarray(Image.fromarray(checked).resize(
        (mapping.square_size,) * 2, Image.Resampling.NEAREST))
    return square[mapping.pad_top:mapping.pad_top+mapping.source_height,
                  mapping.pad_left:mapping.pad_left+mapping.source_width].copy()


def inverse_probability_maps(probabilities: np.ndarray,
                             mapping: RetFoundSpatialMapping) -> np.ndarray:
    """Disc/cup probabilities at 224 or logit-resized 512 -> original canvas.

    Bilinear sampling of probabilities; no thresholding, clipping or repair.
    Caller must preserve this mapping with the corresponding image's predictions.
    """
    _mapping(mapping)
    if (not isinstance(probabilities, np.ndarray) or probabilities.dtype != np.float32
            or probabilities.shape not in ((2, 224, 224), (2, 512, 512))
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise RegistrationError('Expected finite float32 probabilities [2,S,S], S=224 or 512')
    restored = []
    for channel in probabilities:
        square = np.asarray(Image.fromarray(channel).resize(
            (mapping.square_size,) * 2, Image.Resampling.BILINEAR))
        restored.append(square[mapping.pad_top:mapping.pad_top+mapping.source_height,
                               mapping.pad_left:mapping.pad_left+mapping.source_width].copy())
    return np.stack(restored)


@dataclass(frozen=True)
class MaskRegistrationReport:
    name: str
    original_foreground_pixels: int
    target_foreground_pixels: int
    empty_original: bool
    vanished: bool
    roundtrip_lost_foreground_pixels: int
    roundtrip_added_foreground_pixels: int
    roundtrip_dice: float | None


@dataclass(frozen=True)
class RegisteredSegmentation:
    image: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor
    masks: dict[str, np.ndarray]
    mapping: RetFoundSpatialMapping
    clinical_laterality: str
    augmented_laterality: str
    annotation_issues: tuple[MaskIssue, ...]
    mask_reports: tuple[MaskRegistrationReport, ...]
    cup_outside_disc_original: tuple[int, int]
    cup_outside_disc_target: tuple[int, int]
    expert_disagreement_original: tuple[int, int]
    expert_disagreement_target: tuple[int, int]
    geometry_version: str = GEOMETRY_VERSION


def register_expert_masks(image: np.ndarray, masks: dict[str, np.ndarray], *,
                          clinical_laterality: str = 'unknown',
                          annotation_issues: tuple[MaskIssue, ...] = ()) -> RegisteredSegmentation:
    """RGB uint8 HWC and four original binary masks -> CHW image/ECHW targets.

    Targets [expert, disc/cup, 224,224], weights [.5,.5]. Original anatomical
    issues remain intact, with separate pre/post containment and disagreement
    counts. No pixel is edited to remove a disagreement or anatomical failure.
    """
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1):
        raise RegistrationError('Expected nonempty uint8 RGB [H,W,3]')
    if not isinstance(masks, dict) or set(masks) != set(MASK_NAMES):
        raise RegistrationError('Exactly four separate expert disc/cup masks are required')
    if (not isinstance(annotation_issues, tuple)
            or any(not isinstance(issue, MaskIssue) for issue in annotation_issues)):
        raise RegistrationError('annotation_issues must be a tuple of original MaskIssue records')
    original = {name: _binary(masks[name], image.shape[:2]) for name in MASK_NAMES}
    processed = preprocess_retfound(image, color_order='RGB',
                                   clinical_laterality=clinical_laterality, return_metadata=True)
    mapping = processed.mapping
    transformed, reports = {}, []
    for name, mask in original.items():
        padded = np.pad(mask, ((mapping.pad_top, mapping.pad_bottom),
                               (mapping.pad_left, mapping.pad_right)), constant_values=0)
        target = np.asarray(Image.fromarray(padded).resize((224,224), Image.Resampling.NEAREST)).copy()
        restored = inverse_binary_mask(target, mapping)
        area, target_area, restored_area = int(mask.sum()), int(target.sum()), int(restored.sum())
        intersection = int(np.count_nonzero((mask == 1) & (restored == 1)))
        reports.append(MaskRegistrationReport(name, area, target_area, area == 0,
            area > 0 and target_area == 0, int(np.count_nonzero((mask == 1) & (restored == 0))),
            int(np.count_nonzero((mask == 0) & (restored == 1))),
            2*intersection/(area+restored_area) if area+restored_area else None))
        transformed[name] = target
    def outside(group):
        return tuple(cup_pixels_outside_disc(group[f'disc_exp{e}'], group[f'cup_exp{e}']) for e in (1,2))
    def disagreement(group):
        return tuple(int(np.count_nonzero(group[f'{s}_exp1'] != group[f'{s}_exp2'])) for s in ('disc','cup'))
    targets = torch.from_numpy(np.stack([transformed[n] for n in MASK_NAMES])
                               .reshape(2,2,224,224).astype(np.float32))
    return RegisteredSegmentation(processed.image, targets, torch.tensor([.5,.5]), transformed,
        mapping, processed.clinical_laterality, processed.augmented_laterality, annotation_issues,
        tuple(reports), outside(original), outside(transformed), disagreement(original), disagreement(transformed))
