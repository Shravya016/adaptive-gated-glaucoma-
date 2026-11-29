"""Geometry of the segmentation preprocessor.

Expected crop sizes and inverse coordinates below were calculated by hand
from the OpenCV pixel-center formula. They are not copied from a previous
run of this function. Image intensities after area resizing are not expected
to match the source.
"""

from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.preprocess import (  # noqa: E402
    SegmentationPreprocessConfig,
    preprocess_segmentation,
    require_development_record,
)


def _bright_rect(height, width, y0, x0, y1, x1, value=255):
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[y0:y1, x0:x1] = value
    return image


class PreprocessTests(unittest.TestCase):
    def test_hand_calculated_crop_padding_and_inverse(self) -> None:
        # 30 × 40 canvas. Bright rectangle covers rows [5, 25) and columns [4, 34).
        # Crop is therefore x0=4, y0=5, width=30, height=20.
        # size 10: long side 30 becomes 10; short side round(20 * 10/30)=7.
        # pad_top = (10 - 7) // 2 = 1. pad_left = 0.
        image = _bright_rect(30, 40, 5, 4, 25, 34)
        result = preprocess_segmentation(
            image,
            config=SegmentationPreprocessConfig(size=10),
        )
        mapping = result.mapping
        self.assertEqual(mapping.field_detection, "largest_component")
        self.assertEqual((mapping.crop_x0, mapping.crop_y0), (4, 5))
        self.assertEqual((mapping.crop_width, mapping.crop_height), (30, 20))
        self.assertEqual((mapping.resized_width, mapping.resized_height), (10, 7))
        self.assertEqual((mapping.pad_left, mapping.pad_top), (0, 1))
        self.assertEqual(result.image.shape, (10, 10, 3))

        # Original pixel center (19, 15) is local (15, 10) inside the crop.
        # x_resized = (15.5) * (10/30) - 0.5 = 4.6666...
        # y_resized = (10.5) * (7/20) - 0.5 = 3.175
        # network = (4.6666..., 3.175 + 1) = (4.6666..., 4.175)
        network_x, network_y = mapping.original_to_network(19, 15)
        self.assertAlmostEqual(network_x, 4.6666666667, places=6)
        self.assertAlmostEqual(network_y, 4.175, places=6)
        back_x, back_y = mapping.network_to_original(network_x, network_y)
        self.assertAlmostEqual(back_x, 19.0, places=6)
        self.assertAlmostEqual(back_y, 15.0, places=6)

    def test_rounding_makes_axis_scales_differ(self) -> None:
        # Full-frame 3 × 5 image, size 4. Width is the long side.
        # resized width = 4, resized height = round(3 * 4/5) = round(2.4) = 2.
        # sx = 4/5, sy = 2/3. Inverse must use those separate ratios.
        image = np.full((3, 5, 3), 255, dtype=np.uint8)
        mapping = preprocess_segmentation(
            image, config=SegmentationPreprocessConfig(size=4)
        ).mapping
        self.assertEqual((mapping.resized_width, mapping.resized_height), (4, 2))
        self.assertEqual(mapping.pad_top, 1)
        self.assertNotEqual(
            mapping.resized_width / mapping.crop_width,
            mapping.resized_height / mapping.crop_height,
        )
        # Point (2, 1): x_resized = 2.5 * 4/5 - 0.5 = 1.5
        # y_resized = 1.5 * 2/3 - 0.5 = 0.5; plus pad_top 1 → 1.5.
        network_x, network_y = mapping.original_to_network(2, 1)
        self.assertAlmostEqual(network_x, 1.5, places=6)
        self.assertAlmostEqual(network_y, 1.5, places=6)
        back_x, back_y = mapping.network_to_original(1.5, 1.5)
        self.assertAlmostEqual(back_x, 2.0, places=6)
        self.assertAlmostEqual(back_y, 1.0, places=6)

    def test_horizontal_flip_inverts_and_keeps_clinical_laterality(self) -> None:
        image = np.full((8, 8, 3), 255, dtype=np.uint8)
        config = SegmentationPreprocessConfig(size=8, training=True, horizontal_flip=True)
        result = preprocess_segmentation(image, clinical_laterality="OD", config=config)
        self.assertEqual(result.clinical_laterality, "OD")
        self.assertEqual(result.augmented_laterality, "OS")
        self.assertTrue(result.mapping.flipped_horizontal)
        # Identity scale. Column 0 flips to column 7.
        self.assertEqual(result.mapping.original_to_network(0, 3), (7.0, 3.0))
        self.assertEqual(result.mapping.network_to_original(7, 3), (0.0, 3.0))
        unknown = preprocess_segmentation(
            image, clinical_laterality="unknown", config=config
        )
        self.assertEqual(unknown.clinical_laterality, "unknown")
        self.assertEqual(unknown.augmented_laterality, "unknown")

    def test_flip_is_refused_outside_training(self) -> None:
        with self.assertRaises(Exception):
            SegmentationPreprocessConfig(horizontal_flip=True)

    def test_area_resize_is_not_lossless(self) -> None:
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[::2, ::2] = 255
        image[1::2, 1::2] = 255
        result = preprocess_segmentation(
            image, config=SegmentationPreprocessConfig(size=4)
        )
        values = np.unique(np.round(result.image * 255.0, decimals=3))
        self.assertTrue(np.any((values > 0) & (values < 255)))

    def test_masks_do_not_choose_the_crop_and_stay_discrete(self) -> None:
        image = _bright_rect(20, 20, 0, 10, 20, 20)
        left = np.zeros((20, 20), dtype=np.uint8)
        right = np.zeros((20, 20), dtype=np.uint8)
        left[2, 2] = 1
        right[2, 12] = 1
        first = preprocess_segmentation(image, {"cup": left}, config=SegmentationPreprocessConfig(size=8))
        second = preprocess_segmentation(image, {"cup": right}, config=SegmentationPreprocessConfig(size=8))
        self.assertEqual(first.mapping.crop_x0, second.mapping.crop_x0)
        self.assertGreater(first.mapping.crop_x0, 0)
        self.assertGreater(first.mask_reports[0].pixels_outside_field, 0)
        self.assertTrue(first.mask_reports[0].disappeared)
        self.assertEqual(int(first.masks["cup"].sum()), 0)
        labels = preprocess_segmentation(
            np.full((8, 8, 3), 255, dtype=np.uint8),
            {"staple": np.array([[0, 1, 2, 0, 0, 0, 0, 0]] * 8, dtype=np.uint8)},
            config=SegmentationPreprocessConfig(size=8),
        )
        self.assertTrue(set(np.unique(labels.masks["staple"])).issubset({0, 1, 2}))

    def test_small_cup_is_reported_when_nearest_resize_drops_it(self) -> None:
        image = np.full((32, 32, 3), 255, dtype=np.uint8)
        cup = np.zeros((32, 32), dtype=np.uint8)
        cup[1, 1] = 1
        result = preprocess_segmentation(
            image, {"cup": cup}, config=SegmentationPreprocessConfig(size=4)
        )
        report = result.mask_reports[0]
        self.assertEqual(report.original_positive, 1)
        self.assertEqual(report.pixels_outside_field, 0)
        self.assertTrue(report.disappeared)
        self.assertEqual(report.output_positive, 0)
        self.assertEqual(int(result.masks["cup"].sum()), 0)

    def test_internal_hole_is_filled_and_not_treated_as_background(self) -> None:
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        image[5:35, 5:35] = 255
        image[15:25, 15:25] = 0
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[20, 20] = 1
        result = preprocess_segmentation(
            image, {"cup": mask}, config=SegmentationPreprocessConfig(size=16)
        )
        self.assertEqual(result.mask_reports[0].pixels_outside_field, 0)
        self.assertEqual(result.mapping.fallback_reason, "")

    def test_competing_components_fall_back_to_the_full_frame(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[0:60, 0:60] = 255
        image[70:90, 70:90] = 255
        result = preprocess_segmentation(
            image, config=SegmentationPreprocessConfig(size=20)
        )
        self.assertEqual(result.mapping.field_detection, "fallback_full_image")
        self.assertEqual(result.mapping.fallback_reason, "competing_component")
        self.assertEqual((result.mapping.crop_x0, result.mapping.crop_y0), (0, 0))
        self.assertEqual((result.mapping.crop_width, result.mapping.crop_height), (100, 100))

    def test_normalization_uses_only_the_supplied_image(self) -> None:
        white = preprocess_segmentation(np.full((4, 4, 3), 255, dtype=np.uint8))
        black = preprocess_segmentation(np.zeros((4, 4, 3), dtype=np.uint8))
        self.assertTrue(np.all(white.image == 1))
        self.assertTrue(np.all(black.image == 0))
        supplied = preprocess_segmentation(
            np.full((4, 4, 3), 255, dtype=np.uint8),
            config=SegmentationPreprocessConfig(
                size=4,
                normalization="mean_std",
                mean=(1.0, 1.0, 1.0),
                std=(1.0, 1.0, 1.0),
            ),
        )
        self.assertTrue(np.all(supplied.image == 0))

    def test_locked_partitions_are_refused(self) -> None:
        for partition in (
            "final_test",
            "calibration",
            "threshold_selection",
            "chaksu_excluded_duplicate",
        ):
            with self.assertRaises(Exception):
                require_development_record(partition)
        require_development_record("classifier_development")
        require_development_record("segmentation_only")
        require_development_record("chaksu_auxiliary")


class RealDevelopmentImageTests(unittest.TestCase):
    def test_one_papila_and_one_chaksu_development_image(self) -> None:
        papila_root = os.environ.get("PAPILA_ROOT")
        chaksu_root = os.environ.get("CHAKSU_ROOT")
        if not papila_root or not chaksu_root:
            raise unittest.SkipTest("Set PAPILA_ROOT and CHAKSU_ROOT for the real-image check.")
        split_path = REPO_ROOT / "results" / "local" / "unified_splits.csv"
        manifest_path = REPO_ROOT / "results" / "local" / "unified_manifest.csv"
        if not split_path.is_file() or not manifest_path.is_file():
            raise unittest.SkipTest("Local split and manifest files are required.")
        import csv

        from data.chaksu import load_chaksu, read_image, read_masks
        from data.mask_utils import contour_to_mask
        from PIL import Image

        with split_path.open(encoding="utf-8", newline="") as handle:
            splits = list(csv.DictReader(handle))
        with manifest_path.open(encoding="utf-8", newline="") as handle:
            manifest = {
                (row["dataset"], row["image_id"]): row for row in csv.DictReader(handle)
            }
        papila = next(
            row
            for row in splits
            if row["dataset"] == "papila"
            and row["partition"] == "classifier_development"
            and row["clinical_diagnosis"] == "healthy"
        )
        remidio = next(
            row
            for row in splits
            if row["dataset"] == "chaksu"
            and row["partition"] == "chaksu_auxiliary"
            and manifest[(row["dataset"], row["image_id"])]["camera"] == "Remidio"
        )
        require_development_record(papila["partition"])
        require_development_record(remidio["partition"])
        started = time.perf_counter()
        papila_image, papila_masks = _read_papila_eye(Path(papila_root), papila["image_id"], contour_to_mask, Image)
        papila_result = preprocess_segmentation(
            papila_image,
            papila_masks,
            clinical_laterality=papila["laterality"],
            config=SegmentationPreprocessConfig(size=512),
        )
        dataset = load_chaksu(chaksu_root)
        chaksu_image = read_image(dataset, remidio["image_id"])
        chaksu_masks = read_masks(dataset, remidio["image_id"])
        chaksu_result = preprocess_segmentation(
            chaksu_image,
            chaksu_masks,
            clinical_laterality="unknown",
            config=SegmentationPreprocessConfig(size=512),
        )
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 120)
        for result, laterality in (
            (papila_result, papila["laterality"]),
            (chaksu_result, "unknown"),
        ):
            self.assertEqual(result.image.shape, (512, 512, 3))
            self.assertEqual(result.clinical_laterality, laterality)
            self.assertEqual(result.augmented_laterality, laterality)
            self.assertFalse(result.mapping.flipped_horizontal)
            point = (
                result.mapping.crop_x0 + result.mapping.crop_width / 2,
                result.mapping.crop_y0 + result.mapping.crop_height / 2,
            )
            back = result.mapping.network_to_original(*result.mapping.original_to_network(*point))
            self.assertAlmostEqual(back[0], point[0], places=5)
            self.assertAlmostEqual(back[1], point[1], places=5)
        self.assertEqual(set(papila_result.masks), {"disc_exp1", "cup_exp1", "disc_exp2", "cup_exp2"})
        for mask in papila_result.masks.values():
            self.assertTrue(set(np.unique(mask)).issubset({0, 1}))
        self.assertIn("staple_label", chaksu_result.masks)
        self.assertTrue(set(np.unique(chaksu_result.masks["staple_label"])).issubset({0, 1, 2}))


def _read_papila_eye(root: Path, image_id: str, contour_to_mask, image_cls):
    with image_cls.open(root / "FundusImages" / f"{image_id}.jpg") as handle:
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
    return image, masks


if __name__ == "__main__":
    unittest.main()
