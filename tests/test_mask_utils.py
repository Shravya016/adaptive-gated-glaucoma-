"""Geometric checks for PAPILA contour rasterization.

Expected pixel sets below were counted from the even-odd rule used by
``skimage.draw.polygon``: an integer pixel coordinate is inside when it
lies in the polygon or on its boundary. They are not copied from the
function under test.

The extracted PAPILA checks run only when ``PAPILA_ROOT`` is set.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.mask_utils import (  # noqa: E402
    contour_self_intersects,
    contour_to_mask,
    cup_pixels_outside_disc,
    dice_coefficient,
    masks_for_eye,
    validate_dataset_masks,
)
from data.papila import (  # noqa: E402
    Contour,
    EyeRecord,
    PapilaContourError,
    load_papila,
)


class RectangleMaskTests(unittest.TestCase):
    def test_integer_rectangle_has_the_hand_counted_pixels(self) -> None:
        # Vertices (x, y): (2, 2), (5, 2), (5, 4), (2, 4).
        # Inclusive integer points are columns 2..5 and rows 2..4: 4 x 3 = 12.
        points = np.array([[2.0, 2.0], [5.0, 2.0], [5.0, 4.0], [2.0, 4.0]])
        mask = contour_to_mask(points, height=8, width=10)
        expected = np.zeros((8, 10), dtype=np.uint8)
        expected[2:5, 2:6] = 1
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(int(mask.sum()), 12)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, (8, 10))
        self.assertTrue(set(np.unique(mask)).issubset({0, 1}))

    def test_fractional_rectangle_does_not_round_vertices_to_nearest_pixel(self) -> None:
        # (1.2, 1.2) to (3.8, 3.2). Pixel 1 is outside 1.2. Pixel 4 is outside 3.8.
        # The included integer points are (2, 2), (3, 2), (2, 3), (3, 3): area 4.
        points = np.array([[1.2, 1.2], [3.8, 1.2], [3.8, 3.2], [1.2, 3.2]])
        mask = contour_to_mask(points, height=8, width=10)
        expected = np.zeros((8, 10), dtype=np.uint8)
        expected[2:4, 2:4] = 1
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(int(mask.sum()), 4)

    def test_wide_polygon_detects_swapped_axes(self) -> None:
        # Six columns and two rows. mask[row=1, col=6] is inside.
        # mask[row=6, col=1] is the swapped location and must stay 0.
        points = np.array([[1.0, 1.0], [6.0, 1.0], [6.0, 2.0], [1.0, 2.0]])
        mask = contour_to_mask(points, height=8, width=10)
        expected = np.zeros((8, 10), dtype=np.uint8)
        expected[1:3, 1:7] = 1
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(int(mask[1, 6]), 1)
        self.assertEqual(int(mask[6, 1]), 0)

    def test_open_and_explicitly_closed_rectangles_match(self) -> None:
        open_points = np.array([[2.0, 2.0], [5.0, 2.0], [5.0, 4.0], [2.0, 4.0]])
        closed_points = np.vstack([open_points, open_points[0]])
        original = open_points.copy()
        open_mask = contour_to_mask(open_points, height=8, width=10)
        closed_mask = contour_to_mask(closed_points, height=8, width=10)
        np.testing.assert_array_equal(open_mask, closed_mask)
        np.testing.assert_array_equal(open_points, original)

    def test_boundary_polygon_does_not_write_past_the_image(self) -> None:
        # x reaches 9.5 on a width-10 image. Valid columns are 0..9.
        # Integer points inside are columns 8 and 9, rows 1..3: area 6.
        points = np.array([[8.0, 1.0], [9.5, 1.0], [9.5, 3.0], [8.0, 3.0]])
        mask = contour_to_mask(points, height=5, width=10)
        self.assertEqual(mask.shape, (5, 10))
        self.assertEqual(int(mask.sum()), 6)
        self.assertEqual(int(mask[1:4, 8:10].sum()), 6)
        self.assertEqual(int(mask[:, :8].sum()), 0)


class InvalidPolygonTests(unittest.TestCase):
    def test_too_few_points_non_finite_and_out_of_bounds_raise(self) -> None:
        with self.assertRaises(PapilaContourError):
            contour_to_mask(np.array([[0.0, 0.0], [1.0, 0.0]]), height=8, width=10)
        with self.assertRaises(PapilaContourError):
            contour_to_mask(
                np.array([[0.0, 0.0], [1.0, np.nan], [1.0, 1.0], [0.0, 1.0]]),
                height=8,
                width=10,
            )
        with self.assertRaises(PapilaContourError):
            contour_to_mask(
                np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 2.0], [0.0, 2.0]]),
                height=8,
                width=10,
            )

    def test_bowtie_is_reported_and_still_rasterized(self) -> None:
        bowtie = np.array([[1.0, 1.0], [4.0, 4.0], [1.0, 4.0], [4.0, 1.0]])
        rectangle = np.array([[2.0, 2.0], [5.0, 2.0], [5.0, 4.0], [2.0, 4.0]])
        self.assertTrue(contour_self_intersects(bowtie))
        self.assertFalse(contour_self_intersects(rectangle))
        mask = contour_to_mask(bowtie, height=8, width=10)
        self.assertTrue(set(np.unique(mask)).issubset({0, 1}))
        self.assertGreater(int(mask.sum()), 0)


class ExpertMaskTests(unittest.TestCase):
    def test_nested_cup_and_shifted_cup_are_not_corrected(self) -> None:
        # Disc columns 1..6, rows 1..5: area 30.
        # Nested cup columns 2..4, rows 2..3: area 6, all inside the disc.
        # Shifted cup columns 5..8, rows 3..5: area 12, of which columns 7..8
        # are outside the disc: 2 x 3 = 6 pixels.
        record = _eye(
            disc_exp1=np.array([[1.0, 1.0], [6.0, 1.0], [6.0, 5.0], [1.0, 5.0]]),
            cup_exp1=np.array([[2.0, 2.0], [4.0, 2.0], [4.0, 3.0], [2.0, 3.0]]),
            disc_exp2=np.array([[1.0, 1.0], [6.0, 1.0], [6.0, 5.0], [1.0, 5.0]]),
            cup_exp2=np.array([[5.0, 3.0], [8.0, 3.0], [8.0, 5.0], [5.0, 5.0]]),
        )
        masks = masks_for_eye(record)
        self.assertEqual(int(masks.cup_exp1.sum()), 6)
        self.assertEqual(int(masks.cup_exp2.sum()), 12)
        self.assertEqual(cup_pixels_outside_disc(masks.disc_exp1, masks.cup_exp1), 0)
        self.assertEqual(cup_pixels_outside_disc(masks.disc_exp2, masks.cup_exp2), 6)
        outside = [issue for issue in masks.issues if issue.kind == "cup_outside_disc"]
        self.assertEqual(len(outside), 1)
        self.assertEqual(outside[0].expert, "exp2")
        self.assertEqual(outside[0].count, 6)
        self.assertFalse(np.array_equal(masks.disc_exp1, masks.cup_exp1))
        self.assertFalse(np.array_equal(masks.cup_exp1, masks.cup_exp2))

    def test_dice_of_two_rectangles_is_the_hand_calculated_overlap(self) -> None:
        # First: columns 2..5, rows 2..4, area 12.
        # Second: columns 3..6, rows 2..4, area 12.
        # Intersection: columns 3..5, rows 2..4, area 9.
        # Dice = 2 * 9 / (12 + 12) = 0.75.
        first = contour_to_mask(
            np.array([[2.0, 2.0], [5.0, 2.0], [5.0, 4.0], [2.0, 4.0]]), 8, 10
        )
        second = contour_to_mask(
            np.array([[3.0, 2.0], [6.0, 2.0], [6.0, 4.0], [3.0, 4.0]]), 8, 10
        )
        self.assertEqual(dice_coefficient(first, second), 0.75)
        self.assertEqual(dice_coefficient(first, first), 1.0)
        empty = np.zeros((8, 10), dtype=np.uint8)
        self.assertIsNone(dice_coefficient(empty, empty))


class RealPapilaMaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = os.environ.get("PAPILA_ROOT")
        if not root:
            raise unittest.SkipTest("Set PAPILA_ROOT to validate the extracted PAPILA masks.")
        cls.dataset = load_papila(root)
        cls.report = validate_dataset_masks(cls.dataset)

    def test_all_eyes_produce_four_full_resolution_masks(self) -> None:
        self.assertEqual(self.report.n_eyes, 488)
        self.assertEqual(self.report.n_masks, 1952)
        self.assertEqual(len(self.report.dice_disc) + self.report.undefined_dice_disc, 488)
        self.assertEqual(len(self.report.dice_cup) + self.report.undefined_dice_cup, 488)
        sample = masks_for_eye(self.dataset.record(2, "OD"))
        for structure in ("disc", "cup"):
            for expert in ("exp1", "exp2"):
                mask = sample.mask(structure, expert)
                self.assertEqual(mask.shape, (1934, 2576))
                self.assertEqual(mask.dtype, np.uint8)
                self.assertTrue(set(np.unique(mask)).issubset({0, 1}))
                self.assertGreater(int(mask.sum()), 0)
        self.assertIsNot(sample.disc_exp1, sample.disc_exp2)
        self.assertIsNot(sample.cup_exp1, sample.cup_exp2)

    def test_wrapper_matches_a_direct_polygon_call_for_one_contour(self) -> None:
        from skimage.draw import polygon

        points = self.dataset.record(2, "OD").contour("cup", "exp1")
        wrapped = contour_to_mask(points, height=1934, width=2576)
        direct = np.zeros((1934, 2576), dtype=np.uint8)
        rows, columns = polygon(points[:, 1], points[:, 0], shape=(1934, 2576))
        direct[rows, columns] = 1
        np.testing.assert_array_equal(wrapped, direct)


def _eye(disc_exp1, cup_exp1, disc_exp2, cup_exp2) -> EyeRecord:
    def contour(structure: str, expert: str, points: np.ndarray) -> Contour:
        array = np.array(points, dtype=np.float64)
        array.flags.writeable = False
        return Contour(structure=structure, expert=expert, points=array, source_name=f"{structure}_{expert}.txt")

    return EyeRecord(
        patient_id=1,
        laterality="OD",
        image_path=Path("synthetic.jpg"),
        width=10,
        height=8,
        diagnosis_code=0,
        contours=(
            contour("disc", "exp1", disc_exp1),
            contour("cup", "exp1", cup_exp1),
            contour("disc", "exp2", disc_exp2),
            contour("cup", "exp2", cup_exp2),
        ),
    )


if __name__ == "__main__":
    unittest.main()
