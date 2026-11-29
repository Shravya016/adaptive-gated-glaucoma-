"""Eligibility rules for the unified manifest.

The full index is built only when both dataset roots are set. That path
reads metadata already exposed by the loaders. It does not decode Chákṣu
images or masks.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.manifest import (  # noqa: E402
    VERIFIED_CHAKSU_DUPLICATE_GROUPS,
    build_manifest,
    duplicate_flags,
    summarize_manifest,
)


class DuplicateFlagTests(unittest.TestCase):
    def test_seven_groups_are_flagged_and_none_are_removed(self) -> None:
        self.assertEqual(len(VERIFIED_CHAKSU_DUPLICATE_GROUPS), 7)
        flagged = []
        conflicts = []
        for pair in VERIFIED_CHAKSU_DUPLICATE_GROUPS:
            for image_id in pair:
                patient = image_id.split("_", 1)[0] if image_id.startswith("P") else None
                group, conflict = duplicate_flags("chaksu", image_id, patient)
                self.assertIsNotNone(group)
                flagged.append(image_id)
                if conflict:
                    conflicts.append(image_id)
        self.assertEqual(len(flagged), 14)
        self.assertEqual(len(set(flagged)), 14)
        self.assertEqual(sorted(conflicts), ["P16_Image1", "P29_Image2"])
        self.assertEqual(duplicate_flags("chaksu", "IMG_1", None), (None, False))
        self.assertEqual(duplicate_flags("papila", "RET002OD", "2"), (None, False))


class SummaryTests(unittest.TestCase):
    def test_summary_has_counts_only(self) -> None:
        from data.manifest import ManifestRow

        row = ManifestRow(
            dataset="chaksu",
            image_id="hidden",
            locator="file#row=0",
            width=10,
            height=8,
            camera="Bosch",
            camera_source="chaksu_column",
            patient_group=None,
            patient_identity="unknown",
            patient_independence="not_assumed",
            laterality="unknown",
            clinical_diagnosis="unavailable",
            clinical_diagnosis_code=None,
            screening_label="glaucoma_suspect",
            annotation_availability="fused",
            duplicate_group="chaksu-byte-1",
            conflicting_patient_identifiers=True,
            eligible_segmentation=True,
            eligible_clinical_classification=False,
            eligible_vertical_cdr=True,
            eligible_isnt=False,
            eligible_uncertainty_vs_expert_masks=False,
            published_split="train",
        )
        summary = summarize_manifest((row,))
        self.assertEqual(summary["n_rows"], 1)
        self.assertEqual(summary["duplicate_rows"], 1)
        self.assertEqual(summary["conflicting_patient_identifier_rows"], 1)
        self.assertEqual(summary["eligible_clinical_classification"], 0)
        self.assertEqual(summary["eligible_isnt"], 0)
        self.assertNotIn("hidden", json.dumps(summary))
        self.assertEqual(summary["rows_removed"], 0)
        self.assertEqual(summary["candidate_unique_image_contents"], 1)


class RealManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        papila = os.environ.get("PAPILA_ROOT")
        chaksu = os.environ.get("CHAKSU_ROOT")
        if not papila or not chaksu:
            raise unittest.SkipTest("Set PAPILA_ROOT and CHAKSU_ROOT to build the manifest index.")
        cls.rows = build_manifest(papila, chaksu)

    def test_no_records_are_dropped_and_labels_stay_separate(self) -> None:
        self.assertEqual(len(self.rows), 488 + 1345)
        summary = summarize_manifest(self.rows)
        self.assertEqual(summary["by_dataset"], {"papila": 488, "chaksu": 1345})
        self.assertEqual(summary["rows_removed"], 0)
        self.assertEqual(summary["duplicate_groups"], 7)
        self.assertEqual(summary["duplicate_rows"], 14)
        self.assertEqual(summary["conflicting_patient_identifier_rows"], 2)
        self.assertEqual(summary["clinical_diagnosis"]["healthy"], 333)
        self.assertEqual(summary["clinical_diagnosis"]["glaucoma"], 87)
        self.assertEqual(summary["clinical_diagnosis"]["suspect"], 68)
        self.assertEqual(summary["clinical_diagnosis"]["unavailable"], 1345)
        self.assertEqual(summary["screening_label"]["unavailable"], 488)
        self.assertEqual(summary["screening_label"]["normal"], 1157)
        self.assertEqual(summary["screening_label"]["glaucoma_suspect"], 188)
        self.assertEqual(summary["laterality"]["unknown"], 1345)
        self.assertEqual(summary["laterality"]["OD"] + summary["laterality"]["OS"], 488)
        self.assertEqual(summary["patient_identity"]["unknown"], 1345 - 60)
        self.assertEqual(summary["patient_independence"]["not_assumed"], 1345)
        self.assertEqual(summary["eligible_clinical_classification"], 333 + 87)
        self.assertEqual(summary["eligible_segmentation"], 1833)
        self.assertEqual(summary["eligible_isnt"], 488)
        self.assertEqual(summary["eligible_vertical_cdr"], 1833)
        self.assertEqual(summary["eligible_uncertainty_vs_expert_masks"], 488)
        chaksu = [row for row in self.rows if row.dataset == "chaksu"]
        self.assertTrue(all(row.clinical_diagnosis == "unavailable" for row in chaksu))
        self.assertTrue(all(row.patient_independence == "not_assumed" for row in chaksu))
        self.assertTrue(all(not str(row.locator).startswith("C:") for row in self.rows))
        self.assertEqual(len({(row.dataset, row.image_id) for row in self.rows}), len(self.rows))
        self.assertEqual(
            Counter(row.eligible_clinical_classification for row in self.rows if row.clinical_diagnosis == "suspect"),
            Counter({False: 68}),
        )


if __name__ == "__main__":
    unittest.main()
