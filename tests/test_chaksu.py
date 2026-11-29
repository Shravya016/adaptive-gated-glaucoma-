"""Checks for the Chákṣu Parquet loader.

Synthetic files cover label mapping and malformed rows. The extracted
mirror is used only when ``CHAKSU_ROOT`` is set. ``PAPILA_ROOT`` adds the
cross-dataset byte comparison.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.chaksu import (  # noqa: E402
    ChaksuLabelError,
    ChaksuPayloadError,
    load_chaksu,
    majority_screening_label,
    map_screening_label,
    patient_group_from_image_id,
    read_image,
    read_masks,
)

SUMMARY_PATH = REPO_ROOT / "results" / "metrics" / "chaksu_screening_summary.json"


class LabelTests(unittest.TestCase):
    def test_screening_names_are_not_papila_codes(self) -> None:
        self.assertEqual(map_screening_label("NORMAL"), "normal")
        self.assertEqual(map_screening_label("GLAUCOMA SUSPECT"), "glaucoma_suspect")
        self.assertNotIsInstance(map_screening_label("NORMAL"), int)
        for raw in ("GLAUCOMA", "1", "suspect", "healthy", ""):
            with self.assertRaises(ChaksuLabelError):
                map_screening_label(raw)

    def test_patient_group_is_only_the_bosch_prefix(self) -> None:
        self.assertEqual(patient_group_from_image_id("P10_Image2"), "P10")
        self.assertIsNone(patient_group_from_image_id("Image101"))
        self.assertIsNone(patient_group_from_image_id("IMG_4439"))
        self.assertIsNone(patient_group_from_image_id("100"))

    def test_majority_needs_three_votes(self) -> None:
        suspect = "glaucoma_suspect"
        normal = "normal"
        self.assertEqual(majority_screening_label((suspect, suspect, suspect, normal, normal)), suspect)
        self.assertEqual(majority_screening_label((normal, normal, normal, suspect, suspect)), normal)
        with self.assertRaises(ChaksuLabelError):
            majority_screening_label((normal, normal))


class SyntheticParquetTests(unittest.TestCase):
    def test_bad_label_is_rejected_and_laterality_stays_unknown(self) -> None:
        with _temporary_directory() as root:
            _write_rows(
                root / "tiny.parquet",
                [_row("P3_Image1", "NORMAL"), _row("Image7", "GLAUCOMA")],
            )
            with self.assertRaises(ChaksuLabelError):
                load_chaksu(root)

    def test_valid_rows_keep_patient_group_and_unknown_eye(self) -> None:
        with _temporary_directory() as root:
            _write_rows(
                root / "tiny.parquet",
                [_row("P3_Image1", "NORMAL", width=4, height=2), _row("100", "GLAUCOMA SUSPECT")],
            )
            dataset = load_chaksu(root)
        self.assertEqual([item.image_id for item in dataset.records], ["100", "P3_Image1"])
        grouped = dataset.record("P3_Image1")
        plain = dataset.record("100")
        self.assertEqual(grouped.patient_group, "P3")
        self.assertIsNone(plain.patient_group)
        self.assertIsNone(grouped.laterality)
        self.assertEqual(grouped.eye_side, "unknown")
        self.assertEqual(grouped.screening_label, "normal")
        self.assertEqual(plain.screening_label, "glaucoma_suspect")
        self.assertEqual(grouped.width, 4)
        self.assertEqual(grouped.height, 2)

    def test_missing_image_bytes_raise(self) -> None:
        with _temporary_directory() as root:
            _write_rows(root / "tiny.parquet", [_row("P3_Image1", "NORMAL", image_bytes=b"")])
            dataset = load_chaksu(root)
            with self.assertRaises(ChaksuPayloadError):
                read_image(dataset, "P3_Image1")


class RealChaksuSampleTests(unittest.TestCase):
    """Scalar index of every row, plus a few decoded images.

    The full JPEG and mask scan is ``scripts/validate_chaksu.py``. Its saved
    summary is compared with the index here and is not recomputed.
    """

    @classmethod
    def setUpClass(cls) -> None:
        root = os.environ.get("CHAKSU_ROOT")
        if not root:
            raise unittest.SkipTest("Set CHAKSU_ROOT to check the local Chákṣu mirror.")
        cls.dataset = load_chaksu(root)

    def test_index_matches_the_published_counts(self) -> None:
        records = self.dataset.records
        self.assertEqual(len(records), 1345)
        self.assertEqual(len({item.image_id for item in records}), 1345)
        self.assertEqual(
            dict(Counter(item.screening_label for item in records)),
            {"normal": 1157, "glaucoma_suspect": 188},
        )
        self.assertEqual(
            dict(Counter(item.camera for item in records)),
            {"Bosch": 145, "Forus": 126, "Remidio": 1074},
        )
        self.assertEqual(
            dict(Counter(item.source_split for item in records)),
            {"train": 1009, "test": 336},
        )
        self.assertTrue(all(item.laterality is None for item in records))
        self.assertEqual(
            sum(majority_screening_label(item.expert_votes) != item.screening_label for item in records),
            0,
        )
        odd = self.dataset.record("IMG_4439")
        self.assertEqual((odd.width, odd.height, odd.camera, odd.source_split), (1969, 2166, "Remidio", "test"))
        self.assertEqual(sum(item.patient_group is not None for item in records), 60)

    def test_sample_images_and_masks_decode(self) -> None:
        sample_ids = ["IMG_4439"]
        for camera in ("Bosch", "Forus", "Remidio"):
            sample_ids.append(next(item.image_id for item in self.dataset.records if item.camera == camera))
        for image_id in sample_ids:
            record = self.dataset.record(image_id)
            image = read_image(self.dataset, image_id)
            self.assertEqual(image.shape, (record.height, record.width, 3))
            masks = read_masks(self.dataset, image_id)
            self.assertEqual(set(masks), {
                "staple_label",
                "staple_disc",
                "staple_cup",
                "majority_disc",
                "majority_cup",
                "median_disc",
                "median_cup",
            })
            for name, mask in masks.items():
                self.assertEqual(mask.shape, (record.height, record.width), name)
                present = set(np.flatnonzero(np.bincount(mask.ravel(), minlength=256)).tolist())
                if name == "staple_label":
                    self.assertTrue(present <= {0, 1, 2}, present)
                else:
                    self.assertTrue(present <= {0, 255}, (name, present))

    def test_saved_full_validation_matches_the_index(self) -> None:
        if not SUMMARY_PATH.is_file():
            self.skipTest("Run scripts/validate_chaksu.py to create the full-dataset summary.")
        saved = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        records = self.dataset.records
        self.assertEqual(saved["n_records"], len(records))
        self.assertEqual(saved["unique_image_ids"], len(records))
        self.assertEqual(saved["decoded_images"], len(records))
        self.assertEqual(saved["payload_problems"], [])
        self.assertEqual(saved["screening_counts"], dict(Counter(item.screening_label for item in records)))
        self.assertEqual(saved["camera_counts"], dict(Counter(item.camera for item in records)))
        self.assertEqual(saved["duplicate_byte_groups"], 7)
        self.assertEqual(saved["duplicate_pixel_groups"], 7)
        self.assertEqual(saved["empty_masks"]["staple"], {"disc": 0, "cup": 0})
        self.assertEqual(saved["staple_versus_binary"]["disc_pixels"], 0)
        self.assertEqual(saved["staple_versus_binary"]["cup_pixels"], 0)
        self.assertEqual(saved["papila_byte_overlap"]["overlapping_files"], 0)
        self.assertNotIn("duplicate_byte_id_groups", saved)
        self.assertNotIn("duplicate_pixel_id_groups", saved)
        self.assertNotIn("img_4439", saved)
        self.assertEqual(saved["cup_outside_disc"]["majority"]["pixels"], 1)


def _row(image_id: str, decision: str, width: int = 8, height: int = 6, image_bytes: bytes | None = None) -> dict:
    votes = [decision] * 5
    return {
        "image_id": image_id,
        "camera": "Bosch",
        "split": "train",
        "height": height,
        "width": width,
        "glaucoma_decision": decision,
        "decision_expert_1": votes[0],
        "decision_expert_2": votes[1],
        "decision_expert_3": votes[2],
        "decision_expert_4": votes[3],
        "decision_expert_5": votes[4],
        "disc_area": 1,
        "cup_area": 1,
        "rim_area": 0,
        "acdr": 0.5,
        "vcdr": 0.5,
        "hcdr": 0.5,
        "image": {"bytes": b"\xff\xd8\xff" if image_bytes is None else image_bytes, "path": None},
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


class _temporary_directory:
    def __enter__(self) -> Path:
        import tempfile

        self._tmpdir = tempfile.TemporaryDirectory()
        return Path(self._tmpdir.name)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
