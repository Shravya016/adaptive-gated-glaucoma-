"""Hand checks for biomarker geometry. Masks in these tests are synthetic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from biomarkers.extraction import extract_biomarkers  # noqa: E402
from biomarkers.geometry import mask_points, sector_name  # noqa: E402
from biomarkers.schema import (  # noqa: E402
    EMPTY_CUP,
    EMPTY_DISC,
    MISSING_LATERALITY,
    ZERO_DENOMINATOR,
    BiomarkerConfig,
)
from data.preprocess import SpatialMapping  # noqa: E402


def _circle(size, center, radius):
    yy, xx = np.ogrid[:size, :size]
    return ((xx - center) ** 2 + (yy - center) ** 2) <= radius ** 2


def _ellipse(size, center, horizontal, vertical):
    yy, xx = np.ogrid[:size, :size]
    return ((xx - center) / horizontal) ** 2 + ((yy - center) / vertical) ** 2 <= 1


def _span(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    return int(rows[-1] - rows[0] + 1)


class BiomarkerTests(unittest.TestCase):
    def test_concentric_circles_match_an_independent_vcdr_and_rim(self) -> None:
        disc = _circle(120, 60, 40)
        cup = _circle(120, 60, 20)
        expected = _span(cup) / _span(disc)
        result = extract_biomarkers(disc, cup, "OD")
        self.assertAlmostEqual(result.values["vcdr"], expected, places=6)
        self.assertEqual(result.reasons["vcdr"], "ok")
        # The rightward ray at row 60 ends at the integer radius.
        disc_radius = np.flatnonzero(disc[60, 61:])[-1] + 1
        cup_radius = np.flatnonzero(cup[60, 61:])[-1] + 1
        rim = disc_radius - cup_radius
        for name in ("rim_superior", "rim_inferior", "rim_nasal", "rim_temporal"):
            self.assertTrue(result.available[name])
            self.assertAlmostEqual(result.values[name] * result.flags["mean_disc_diameter"], rim, delta=1.5)
        self.assertEqual(result.values["isnt_compliant"], 1.0)
        self.assertEqual(result.values["isnt_violation_count"], 0.0)
        self.assertFalse(result.flags["containment_violation"])
        self.assertTrue(np.array_equal(disc, _circle(120, 60, 40)))

    def test_vertical_ellipse_vcdr_uses_inclusive_height(self) -> None:
        disc = _ellipse(160, 80, 20, 50)
        cup = _ellipse(160, 80, 10, 25)
        result = extract_biomarkers(disc, cup, "OS")
        self.assertAlmostEqual(result.values["vcdr"], _span(cup) / _span(disc), places=6)
        self.assertGreater(result.values["vcdr"], 0.4)
        self.assertLess(result.values["vcdr"], 0.6)

    def test_od_and_os_swap_nasal_and_temporal(self) -> None:
        disc = _circle(100, 50, 30)
        cup = _circle(100, 56, 16)
        right = extract_biomarkers(disc, cup, "OD")
        left = extract_biomarkers(disc, cup, "OS")
        self.assertEqual(sector_name(90, "OD"), "inferior")
        self.assertEqual(sector_name(270, "OD"), "superior")
        self.assertEqual(sector_name(0, "OD"), "nasal")
        self.assertEqual(sector_name(0, "OS"), "temporal")
        self.assertIsNone(sector_name(0, None))
        self.assertAlmostEqual(right.values["rim_nasal"], left.values["rim_temporal"], places=6)
        self.assertAlmostEqual(right.values["rim_temporal"], left.values["rim_nasal"], places=6)
        self.assertNotAlmostEqual(right.values["rim_nasal"], right.values["rim_temporal"], places=3)
        extreme = extract_biomarkers(disc, _circle(100, 70, 10), "OD")
        self.assertGreater(extreme.flags["rays_missing_cup"], 0)
        self.assertTrue(extreme.flags["eccentric_cup"])

    def test_missing_laterality_blocks_nasal_temporal_and_isnt(self) -> None:
        disc = _circle(80, 40, 25)
        cup = _circle(80, 40, 12)
        result = extract_biomarkers(disc, cup, "unknown")
        self.assertTrue(result.available["vcdr"])
        self.assertTrue(result.available["rim_superior"])
        self.assertTrue(result.available["rim_inferior"])
        self.assertTrue(result.available["inferior_superior_ratio"])
        for name in (
            "rim_nasal",
            "rim_temporal",
            "isnt_compliant",
            "ist_compliant",
            "isnt_violation_count",
            "inferior_temporal_ratio",
        ):
            self.assertFalse(result.available[name])
            self.assertTrue(np.isnan(result.values[name]))
            self.assertEqual(result.reasons[name], MISSING_LATERALITY)

    def test_empty_and_fragmented_masks_are_reported(self) -> None:
        empty = np.zeros((40, 40), dtype=np.uint8)
        disc = _circle(40, 20, 12)
        empty_result = extract_biomarkers(empty, disc, "OD")
        self.assertTrue(all(np.isnan(empty_result.vector())))
        self.assertTrue(all(reason == EMPTY_DISC for reason in empty_result.reasons.values()))
        cup_empty = extract_biomarkers(disc, empty, "OD")
        self.assertEqual(cup_empty.reasons["vcdr"], EMPTY_CUP)
        self.assertFalse(cup_empty.available["rim_superior"])
        fragmented = disc.copy()
        fragmented[2:6, 2:6] = True
        before = fragmented.copy()
        result = extract_biomarkers(fragmented, _circle(40, 20, 6), "OD")
        self.assertTrue(result.flags["disconnected_disc"])
        self.assertGreater(result.flags["disc_components"], 1)
        self.assertTrue(np.array_equal(fragmented, before))

    def test_containment_and_zero_denominator(self) -> None:
        disc = _circle(90, 40, 20)
        cup = _circle(90, 70, 15)
        before = cup.copy()
        result = extract_biomarkers(disc, cup, "OD", config=BiomarkerConfig(containment_tolerance=0.05))
        self.assertTrue(result.flags["containment_violation"])
        self.assertGreater(result.flags["cup_outside_fraction"], 0.05)
        self.assertTrue(np.array_equal(cup, before))
        disc_round = _circle(80, 40, 24)
        cup_round = _circle(80, 40, 12)
        cup_round[disc_round & (np.arange(80)[:, None] < 40)] = True
        ratio = extract_biomarkers(disc_round, cup_round, "OD")
        self.assertEqual(ratio.values["rim_superior"], 0.0)
        self.assertGreater(ratio.values["rim_inferior"], 0.0)
        self.assertEqual(ratio.reasons["inferior_superior_ratio"], ZERO_DENOMINATOR)
        self.assertTrue(np.isnan(ratio.values["inferior_superior_ratio"]))

    def test_isnt_violation_count(self) -> None:
        disc = _circle(100, 50, 30)
        cup = np.zeros_like(disc)
        cup[35:65, 40:70] = True
        cup &= disc
        result = extract_biomarkers(disc, cup, "OD")
        if result.available["isnt_compliant"]:
            violations = result.values["isnt_violation_count"]
            self.assertIn(violations, {0.0, 1.0, 2.0, 3.0})
            self.assertEqual(result.values["isnt_compliant"], float(violations == 0.0))

    def test_inverse_mapping_is_used_and_resize_is_not_exact(self) -> None:
        disc = _circle(40, 20, 12)
        cup = _circle(40, 20, 6)
        direct = extract_biomarkers(disc, cup, "OD")
        identity = SpatialMapping(
            source_height=40,
            source_width=40,
            output_size=40,
            crop_x0=0,
            crop_y0=0,
            crop_width=40,
            crop_height=40,
            resized_width=40,
            resized_height=40,
            pad_left=0,
            pad_top=0,
            flipped_horizontal=False,
            field_detection="largest_component",
            fallback_reason="",
        )
        mapped = extract_biomarkers(disc, cup, "OD", mapping=identity)
        self.assertAlmostEqual(mapped.values["vcdr"], direct.values["vcdr"], places=6)
        small = np.zeros((8, 8), dtype=bool)
        small[2:6, 2:6] = True
        cup_small = np.zeros_like(small)
        cup_small[3:5, 3:5] = True
        shifted = SpatialMapping(
            source_height=20,
            source_width=20,
            output_size=8,
            crop_x0=4,
            crop_y0=6,
            crop_width=8,
            crop_height=8,
            resized_width=8,
            resized_height=8,
            pad_left=0,
            pad_top=0,
            flipped_horizontal=False,
            field_detection="largest_component",
            fallback_reason="",
        )
        moved = extract_biomarkers(small, cup_small, "OD", mapping=shifted)
        native_points = mask_points(small)
        mapped_points = mask_points(small, shifted)
        self.assertAlmostEqual(float(mapped_points[:, 0].min()), float(native_points[:, 0].min()) + 4, places=6)
        self.assertAlmostEqual(moved.values["vcdr"], extract_biomarkers(small, cup_small, "OD").values["vcdr"], places=6)
        original = np.ones((10, 10), dtype=bool)
        thin_cup = np.zeros((10, 10), dtype=bool)
        thin_cup[1, :] = True
        full = extract_biomarkers(original, thin_cup, "OD")
        sampled_disc = original[::3, ::3]
        sampled_cup = thin_cup[::3, ::3]
        self.assertEqual(int(sampled_cup.sum()), 0)
        scale = SpatialMapping(
            source_height=10,
            source_width=10,
            output_size=4,
            crop_x0=0,
            crop_y0=0,
            crop_width=10,
            crop_height=10,
            resized_width=4,
            resized_height=4,
            pad_left=0,
            pad_top=0,
            flipped_horizontal=False,
            field_detection="largest_component",
            fallback_reason="",
        )
        lossy = extract_biomarkers(sampled_disc, sampled_cup, "OD", mapping=scale)
        self.assertTrue(full.available["vcdr"])
        self.assertFalse(lossy.available["vcdr"])
        self.assertEqual(lossy.reasons["vcdr"], "empty_cup")


if __name__ == "__main__":
    unittest.main()
