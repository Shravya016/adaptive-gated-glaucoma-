"""On-demand segmentation examples for the U-Net baseline.

A PAPILA eye is decoded once. Both expert masks are kept, and each later
receives half of that eye's loss. A Chákṣu example uses only the STAPLE
disc and cup. Calibration, threshold-selection, final-test, and excluded
duplicate rows are rejected before any image file is opened.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .chaksu import ChaksuPayloadError, decode_image_bytes, decode_mask_bytes
from .mask_utils import contour_to_mask
from .preprocess import SegmentationPreprocessConfig, preprocess_segmentation

FORBIDDEN_PARTITIONS = frozenset(
    {"final_test", "calibration", "threshold_selection", "chaksu_excluded_duplicate"}
)
TRAIN_PARTITIONS = frozenset(
    {"classifier_development", "segmentation_only", "chaksu_auxiliary"}
)


class SegmentationDataError(Exception):
    """A row is outside the split role requested for this loader."""


def require_role(row: dict, fold: int, role: str) -> None:
    """Reject held-out patients and rows used for the wrong side of a fold."""
    partition = row["partition"]
    if partition in FORBIDDEN_PARTITIONS:
        raise SegmentationDataError(
            f"{row.get('dataset')} {row.get('image_id')} is in {partition}. "
            "Training and validation cannot read it."
        )
    if role == "train":
        if partition not in TRAIN_PARTITIONS:
            raise SegmentationDataError(f"partition {partition} is not a training partition")
        if partition == "classifier_development" and int(row["cv_fold"]) == fold:
            raise SegmentationDataError(
                "this classifier-development fold is the validation fold, not a training row"
            )
        return
    if role == "val":
        if partition != "classifier_development" or int(row["cv_fold"]) != fold:
            raise SegmentationDataError(
                "validation rows are the classifier-development patients in the active fold"
            )
        return
    raise SegmentationDataError(f"unknown role {role!r}")


class SegmentationDataset(torch.utils.data.Dataset):
    """Decode and preprocess one allowed row at a time."""

    def __init__(
        self,
        rows: list[dict],
        role: str,
        fold: int,
        papila_root: str | Path,
        chaksu_root: str | Path,
        *,
        training: bool,
        size: int = 512,
        seed: int = 20261129,
    ) -> None:
        for row in rows:
            require_role(row, fold, role)
        self.rows = list(rows)
        self.role = role
        self.fold = fold
        self.papila_root = Path(papila_root)
        self.chaksu_root = Path(chaksu_root)
        self.training = training
        self.size = size
        self.random = random.Random(seed)
        self._cache_path: Path | None = None
        self._cache: dict[str, object] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        require_role(row, self.fold, self.role)
        flip = self.training and self.random.random() < 0.5
        config = SegmentationPreprocessConfig(
            size=self.size,
            training=self.training,
            horizontal_flip=flip,
        )
        if row["dataset"] == "papila":
            image, masks, laterality = _read_papila(self.papila_root, row["image_id"])
            used = ("disc_exp1", "cup_exp1", "disc_exp2", "cup_exp2")
            weights = (0.5, 0.5)
        elif row["dataset"] == "chaksu":
            image, masks = _read_chaksu_staple(self, row)
            laterality = "unknown"
            used = ("staple_disc", "staple_cup")
            weights = (1.0, 0.0)
        else:
            raise SegmentationDataError(f"unknown dataset {row['dataset']!r}")
        processed = preprocess_segmentation(
            image, masks, clinical_laterality=laterality, config=config
        )
        targets = torch.zeros((2, 2, self.size, self.size), dtype=torch.float32)
        if row["dataset"] == "papila":
            targets[0, 0] = torch.from_numpy(processed.masks["disc_exp1"].astype(np.float32))
            targets[0, 1] = torch.from_numpy(processed.masks["cup_exp1"].astype(np.float32))
            targets[1, 0] = torch.from_numpy(processed.masks["disc_exp2"].astype(np.float32))
            targets[1, 1] = torch.from_numpy(processed.masks["cup_exp2"].astype(np.float32))
        else:
            targets[0, 0] = torch.from_numpy((processed.masks["staple_disc"] > 0).astype(np.float32))
            targets[0, 1] = torch.from_numpy((processed.masks["staple_cup"] > 0).astype(np.float32))
        reports = {item.name: item for item in processed.mask_reports}
        clip_pixels = sum(reports[name].pixels_outside_field for name in used)
        disappeared = sum(int(reports[name].disappeared) for name in used)
        empty = torch.zeros(2, dtype=torch.int64)
        for expert, weight in enumerate(weights):
            if weight == 0.0:
                continue
            for channel in range(2):
                if int(targets[expert, channel].sum()) == 0:
                    empty[channel] += 1
        return {
            "image": torch.from_numpy(np.ascontiguousarray(processed.image.transpose(2, 0, 1))),
            "targets": targets,
            "weights": torch.tensor(weights, dtype=torch.float32),
            "clip_pixels": torch.tensor(clip_pixels, dtype=torch.int64),
            "disappeared_masks": torch.tensor(disappeared, dtype=torch.int64),
            "empty_targets": empty,
            "image_id": row["image_id"],
            "dataset": row["dataset"],
            "clinical_laterality": processed.clinical_laterality,
            "augmented_laterality": processed.augmented_laterality,
        }


def collate_examples(examples: list[dict]) -> dict:
    return {
        "image": torch.stack([item["image"] for item in examples]),
        "targets": torch.stack([item["targets"] for item in examples]),
        "weights": torch.stack([item["weights"] for item in examples]),
        "clip_pixels": torch.stack([item["clip_pixels"] for item in examples]),
        "disappeared_masks": torch.stack([item["disappeared_masks"] for item in examples]),
        "empty_targets": torch.stack([item["empty_targets"] for item in examples]),
        "image_id": [item["image_id"] for item in examples],
        "dataset": [item["dataset"] for item in examples],
        "clinical_laterality": [item["clinical_laterality"] for item in examples],
        "augmented_laterality": [item["augmented_laterality"] for item in examples],
    }


def _read_papila(root: Path, image_id: str):
    with Image.open(root / "FundusImages" / f"{image_id}.jpg") as handle:
        image = np.asarray(handle.convert("RGB"))
    height, width = image.shape[:2]
    masks = {}
    for structure in ("disc", "cup"):
        for expert in ("exp1", "exp2"):
            points = np.loadtxt(
                root / "ExpertsSegmentations" / "Contours" / f"{image_id}_{structure}_{expert}.txt",
                dtype=np.float64,
            )
            masks[f"{structure}_{expert}"] = contour_to_mask(points, height, width)
    return image, masks, image_id[-2:]


def _read_chaksu_staple(dataset: SegmentationDataset, row: dict):
    source_file, row_index = _locator(row["locator"])
    path = dataset.chaksu_root / source_file
    image = decode_image_bytes(_cached_bytes(dataset, path, row_index, "image", row["image_id"]), row["image_id"])
    disc = decode_mask_bytes(
        _cached_bytes(dataset, path, row_index, "disc_mask", row["image_id"]),
        row["image_id"],
        "staple_disc",
    )
    cup = decode_mask_bytes(
        _cached_bytes(dataset, path, row_index, "cup_mask", row["image_id"]),
        row["image_id"],
        "staple_cup",
    )
    return image, {"staple_disc": disc, "staple_cup": cup}


def _locator(value: str) -> tuple[str, int]:
    source, _, row = value.partition("#row=")
    if not source or not row.isdigit():
        raise SegmentationDataError(f"Chákṣu locator {value!r} is not file#row=N")
    return source, int(row)


def _cached_bytes(dataset: SegmentationDataset, path: Path, row_index: int, column: str, image_id: str) -> bytes:
    if dataset._cache_path != path:
        dataset._cache_path = path
        dataset._cache = {}
    if column not in dataset._cache:
        table = pq.read_table(path, columns=[column])
        dataset._cache[column] = table.column(column)
    cell = dataset._cache[column][row_index].as_py()
    if not isinstance(cell, dict) or not cell.get("bytes"):
        raise ChaksuPayloadError(f"{image_id} column {column} has no bytes")
    return cell["bytes"]
