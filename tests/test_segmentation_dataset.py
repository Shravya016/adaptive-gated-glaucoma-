"""Partition guards and two development-image shapes. No full-dataset scan."""

from __future__ import annotations

import csv
import os
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.segmentation_dataset import (  # noqa: E402
    SegmentationDataError,
    SegmentationDataset,
    require_role,
)


class PartitionTests(unittest.TestCase):
    def test_held_out_rows_are_rejected_before_use(self) -> None:
        for partition in ("final_test", "calibration", "threshold_selection", "chaksu_excluded_duplicate"):
            row = {"dataset": "papila", "image_id": "example", "partition": partition, "cv_fold": "0"}
            with self.assertRaises(SegmentationDataError):
                require_role(row, 0, "train")

    def test_validation_fold_is_not_a_training_row(self) -> None:
        row = {
            "dataset": "papila",
            "image_id": "example",
            "partition": "classifier_development",
            "cv_fold": "0",
        }
        with self.assertRaises(SegmentationDataError):
            require_role(row, 0, "train")
        require_role(row, 0, "val")


class RealSmokeShapeTests(unittest.TestCase):
    def test_two_development_images_keep_separate_targets(self) -> None:
        papila_root = os.environ.get("PAPILA_ROOT")
        chaksu_root = os.environ.get("CHAKSU_ROOT")
        if not papila_root or not chaksu_root:
            raise unittest.SkipTest("Set PAPILA_ROOT and CHAKSU_ROOT for the two-image check.")
        split_path = REPO_ROOT / "results" / "local" / "unified_splits.csv"
        manifest_path = REPO_ROOT / "results" / "local" / "unified_manifest.csv"
        with split_path.open(encoding="utf-8", newline="") as handle:
            splits = list(csv.DictReader(handle))
        with manifest_path.open(encoding="utf-8", newline="") as handle:
            manifest = {(row["dataset"], row["image_id"]): row for row in csv.DictReader(handle)}
        papila = next(
            row for row in splits if row["dataset"] == "papila" and row["partition"] == "segmentation_only"
        )
        chaksu = next(
            row for row in splits if row["dataset"] == "chaksu" and row["partition"] == "chaksu_auxiliary"
        )
        rows = []
        for row in (papila, chaksu):
            merged = dict(row)
            merged["locator"] = manifest[(row["dataset"], row["image_id"])]["locator"]
            require_role(merged, 0, "train")
            rows.append(merged)
        dataset = SegmentationDataset(
            rows, "train", 0, papila_root, chaksu_root, training=False, seed=20261129
        )
        first = dataset[0]
        second = dataset[1]
        self.assertEqual(tuple(first["image"].shape), (3, 512, 512))
        self.assertEqual(tuple(first["targets"].shape), (2, 2, 512, 512))
        self.assertEqual(tuple(second["image"].shape), (3, 512, 512))
        self.assertTrue(torch.equal(first["weights"], torch.tensor([0.5, 0.5])))
        self.assertTrue(torch.equal(second["weights"], torch.tensor([1.0, 0.0])))
        self.assertGreater(float(first["targets"][0].sum()), 0)
        self.assertGreater(float(first["targets"][1].sum()), 0)
        self.assertGreater(float(second["targets"][0, 0].sum()), 0)
        self.assertEqual(int(second["targets"][1].sum()), 0)
        self.assertEqual(first["clinical_laterality"], papila["laterality"])


if __name__ == "__main__":
    unittest.main()
