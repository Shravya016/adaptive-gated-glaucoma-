"""Patient-level split invariants.

The real assignment is read from the local manifest. Images and masks are
not decoded.
"""

from __future__ import annotations

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(REPO_ROOT / "src"))

from data.splits import (  # noqa: E402
    SEED,
    assign_splits,
    final_segmentation_fit_ids,
    segmentation_training_ids,
)

MANIFEST = REPO_ROOT / "results" / "local" / "unified_manifest.csv"


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MANIFEST.is_file():
            raise unittest.SkipTest("Local unified manifest is required.")
        import csv

        with MANIFEST.open(encoding="utf-8", newline="") as handle:
            cls.manifest = list(csv.DictReader(handle))
        cls.rows = assign_splits(cls.manifest)
        again = assign_splits(cls.manifest)
        cls.repeat = {(row["dataset"], row["image_id"]): row["partition"] for row in again}

    def test_seed_and_no_rows_dropped(self) -> None:
        self.assertEqual(SEED, 20261129)
        self.assertEqual(len(self.rows), len(self.manifest))
        self.assertEqual(
            {(row["dataset"], row["image_id"]): row["partition"] for row in self.rows},
            self.repeat,
        )

    def test_papila_patients_stay_together_and_quotas_match(self) -> None:
        patients = defaultdict(list)
        for row in self.rows:
            if row["dataset"] == "papila":
                patients[row["patient_group"]].append(row)
        self.assertEqual(len(patients), 244)
        partitions = Counter()
        for eyes in patients.values():
            self.assertEqual(len(eyes), 2)
            self.assertEqual(len({eye["partition"] for eye in eyes}), 1)
            self.assertEqual(len({eye["cv_fold"] for eye in eyes}), 1)
            partitions[eyes[0]["partition"]] += 1
        self.assertEqual(
            dict(partitions),
            {
                "final_test": 50,
                "classifier_development": 115,
                "calibration": 26,
                "threshold_selection": 26,
                "segmentation_only": 27,
            },
        )

    def test_class_distributions_and_mixed_patients(self) -> None:
        labels = defaultdict(lambda: Counter())
        mixed = []
        for row in self.rows:
            if row["dataset"] != "papila":
                continue
            labels[row["partition"]][row["clinical_diagnosis"]] += 1
        patients = defaultdict(list)
        for row in self.rows:
            if row["dataset"] == "papila":
                patients[row["patient_group"]].append(row)
        for eyes in patients.values():
            diagnoses = {eye["clinical_diagnosis"] for eye in eyes}
            if diagnoses == {"healthy", "glaucoma"}:
                mixed.append(eyes[0]["partition"])
        self.assertEqual(len(mixed), 7)
        self.assertEqual(labels["final_test"]["healthy"], 68)
        self.assertEqual(labels["final_test"]["glaucoma"], 18)
        self.assertEqual(labels["final_test"]["suspect"], 14)
        self.assertEqual(labels["segmentation_only"]["suspect"], 54)
        self.assertEqual(set(labels["segmentation_only"]), {"suspect"})
        for partition in ("classifier_development", "calibration", "threshold_selection"):
            self.assertNotIn("suspect", labels[partition])

    def test_held_out_patients_are_isolated_from_every_fold(self) -> None:
        held = {
            (row["dataset"], row["image_id"])
            for row in self.rows
            if row["partition"] in {"final_test", "calibration", "threshold_selection"}
        }
        final_fit = final_segmentation_fit_ids(self.rows)
        self.assertTrue(held.isdisjoint(final_fit))
        for fold in range(5):
            training = segmentation_training_ids(self.rows, fold)
            self.assertTrue(held.isdisjoint(training))
            in_fold = {
                (row["dataset"], row["image_id"])
                for row in self.rows
                if row["partition"] == "classifier_development" and int(row["cv_fold"]) == fold
            }
            self.assertTrue(in_fold.isdisjoint(training))
            self.assertTrue(in_fold.isdisjoint(held))

    def test_chaksu_duplicates_are_excluded_and_labels_stay_separate(self) -> None:
        chaksu = [row for row in self.rows if row["dataset"] == "chaksu"]
        excluded = [row for row in chaksu if row["partition"] == "chaksu_excluded_duplicate"]
        auxiliary = [row for row in chaksu if row["partition"] == "chaksu_auxiliary"]
        self.assertEqual(len(chaksu), 1345)
        self.assertEqual(len(excluded), 14)
        self.assertEqual(len(auxiliary), 1331)
        self.assertTrue(all(row["clinical_diagnosis"] == "unavailable" for row in chaksu))
        self.assertTrue(all(row["included_in_final_segmentation_fit"] is False for row in excluded))
        for fold in range(5):
            training = segmentation_training_ids(self.rows, fold)
            self.assertTrue(all((row["dataset"], row["image_id"]) not in training for row in excluded))
        summary_text = json.dumps(
            {
                "excluded": len(excluded),
                "auxiliary": len(auxiliary),
            }
        )
        self.assertNotIn("P16_Image1", summary_text)


if __name__ == "__main__":
    unittest.main()
