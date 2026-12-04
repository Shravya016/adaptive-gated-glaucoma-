"""Full-frame RETFound input. See docs/RETFOUND_PREPROCESSING.md.

Square black padding precedes bicubic resize; no cropping or augmentation.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RETFOUND_SIZE = 224


class RetFoundPreprocessError(ValueError):
    """Unsupported or unreadable encoder input."""


@dataclass(frozen=True)
class RetFoundPreprocessConfig:
    """Fixed approved contract; no augmentation settings."""
    size: int = RETFOUND_SIZE
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD

    def __post_init__(self) -> None:
        if (self.size != RETFOUND_SIZE or self.mean != IMAGENET_MEAN
                or self.std != IMAGENET_STD):
            raise RetFoundPreprocessError('RETFound requires size 224 and fixed ImageNet mean/std')


@dataclass(frozen=True)
class RetFoundSpatialMapping:
    """Pixel-center geometry only; interpolation has no intensity inverse."""
    source_width: int
    source_height: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int
    output_size: int = RETFOUND_SIZE

    @property
    def square_size(self) -> int:
        return max(self.source_width, self.source_height)

    def original_to_network(self, x: float, y: float) -> tuple[float, float]:
        scale = self.output_size / self.square_size
        return ((x + self.pad_left + 0.5) * scale - 0.5,
                (y + self.pad_top + 0.5) * scale - 0.5)

    def network_to_original(self, x: float, y: float) -> tuple[float, float]:
        scale = self.square_size / self.output_size
        return ((x + 0.5) * scale - 0.5 - self.pad_left,
                (y + 0.5) * scale - 0.5 - self.pad_top)


@dataclass(frozen=True)
class RetFoundPreprocessResult:
    """Optional tensor, geometry and unchanged laterality metadata."""
    image: torch.Tensor
    clinical_laterality: str
    augmented_laterality: str
    mapping: RetFoundSpatialMapping


def _read_rgb(image, color_order: str | None) -> Image.Image:
    if isinstance(image, np.ndarray):
        if color_order not in ('RGB', 'BGR'):
            raise RetFoundPreprocessError("NumPy input requires explicit color_order='RGB' or 'BGR'")
        if image.ndim != 3 or image.shape[2] != 3:
            raise RetFoundPreprocessError(f'NumPy input must have shape (H, W, 3), got {image.shape}')
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise RetFoundPreprocessError('image dimensions must be non-zero')
        if image.dtype != np.uint8:
            raise RetFoundPreprocessError('NumPy input must be uint8; float, NaN/Inf and normalized inputs are unsupported')
        rgb = image if color_order == 'RGB' else image[:, :, ::-1]
        return Image.fromarray(np.ascontiguousarray(rgb)).copy()
    if color_order is not None:
        raise RetFoundPreprocessError('color_order is only for NumPy inputs; paths/PIL must decode as RGB')
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise RetFoundPreprocessError(f'image file does not exist: {path}')
        try:
            with Image.open(path) as opened:
                return _read_rgb(opened, None)
        except OSError as exc:
            raise RetFoundPreprocessError(f'cannot decode image file: {path}') from exc
    if not isinstance(image, Image.Image):
        raise RetFoundPreprocessError('input must be a file path, PIL RGB image, or uint8 NumPy array')
    if image.mode != 'RGB':
        raise RetFoundPreprocessError(f'image must be RGB; got mode {image.mode}; grayscale/RGBA are not converted')
    if min(image.size) <= 0:
        raise RetFoundPreprocessError('image dimensions must be non-zero')
    try:
        image.load()
        return image.copy()
    except OSError as exc:
        raise RetFoundPreprocessError('cannot decode PIL RGB image') from exc


def to_nchw_tensor(image: np.ndarray) -> torch.Tensor:
    """Already-normalized HWC float32 to CHW (legacy helper name).

    Does not normalize again or add a batch dimension.
    """
    if not isinstance(image, np.ndarray) or image.shape != (224, 224, 3):
        raise RetFoundPreprocessError('normalized array must have shape (224, 224, 3)')
    if image.dtype != np.float32 or not np.isfinite(image).all():
        raise RetFoundPreprocessError('normalized array must be finite float32')
    return torch.from_numpy(np.array(image.transpose(2, 0, 1), copy=True, order='C'))


def preprocess_retfound(
    image: str | Path | Image.Image | np.ndarray,
    clinical_laterality: str = 'unknown',
    config: RetFoundPreprocessConfig | None = None,
    *, color_order: str | None = None,
    return_metadata: bool = False,
) -> torch.Tensor | RetFoundPreprocessResult:
    """Normalized CPU float32 [3,224,224], or optional metadata record.

    No EXIF auto-rotation; orientation is used as decoded. Extra odd padding
    goes on the right/bottom. Original pixels are never cropped.
    """
    settings = config or RetFoundPreprocessConfig()
    if not isinstance(settings, RetFoundPreprocessConfig):
        raise RetFoundPreprocessError('config must be RetFoundPreprocessConfig')
    if clinical_laterality not in ('OD', 'OS', 'unknown'):
        raise RetFoundPreprocessError('clinical_laterality must be OD, OS, or unknown')
    rgb = _read_rgb(image, color_order)
    width, height = rgb.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    mapping = RetFoundSpatialMapping(width, height, left, top,
                                    side - width - left, side - height - top)
    square = Image.new('RGB', (side, side), (0, 0, 0))
    square.paste(rgb, (left, top))
    resized = square.resize((settings.size, settings.size), Image.Resampling.BICUBIC)
    scaled = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    normalized = ((scaled - np.asarray(settings.mean, dtype=np.float32))
                  / np.asarray(settings.std, dtype=np.float32))
    tensor = to_nchw_tensor(normalized)
    if return_metadata:
        return RetFoundPreprocessResult(tensor, clinical_laterality, clinical_laterality, mapping)
    return tensor
