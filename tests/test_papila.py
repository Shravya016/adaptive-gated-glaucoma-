"""Checks for the PAPILA loader.

The synthetic tests build a tiny dataset in a temporary directory. They are
the evidence that filename parsing, eye-specific labels, duplicate exclusion,
and contour checks work. They do not use the real photographs.

The real-dataset test runs only when the environment variable ``PAPILA_ROOT``
points at an extracted PAPILA root. Expected class counts are the eye-wise
totals in Kovalyk et al., Scientific Data 9, 291 (2022), Table 4:

- healthy: 170 right + 163 left = 333
- glaucoma: 40 right + 47 left = 87
- suspect: 34 right + 34 left = 68

Run from the repository root::

    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v

With the real dataset::

    $env:PAPILA_ROOT = "<extracted PAPILA root>"
    .\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.papila import (  # noqa: E402
    PapilaClinicalError,
    PapilaContourError,
    PapilaDatasetError,
    PapilaFilenameError,
    closed_polyline,
    is_duplicate_contour_filename,
    load_papila,
    parse_contour_filename,
    parse_fundus_filename,
    validate_contour_points,
)

# Hand-calculated from Table 4, not copied from the loader.
EXPECTED_EYES = 488
EXPECTED_PATIENTS = 244
EXPECTED_OD = 244
EXPECTED_OS = 244
EXPECTED_HEALTHY = 170 + 163
EXPECTED_GLAUCOMA = 40 + 47
EXPECTED_SUSPECT = 34 + 34
EXPECTED_CANONICAL_CONTOURS = 2 * 2 * 2 * 244
EXPECTED_DUPLICATE_CONTOURS = {
    "RET062OD_cup_exp2 2.txt",
    "RET073OS_cup_exp2 2.txt",
    "RET127OS_cup_exp2 2.txt",
    "RET129OS_cup_exp2 2.txt",
    "RET143OS_cup_exp2 2.txt",
    "RET160OD_cup_exp2 2.txt",
    "RET168OD_cup_exp2 2.txt",
    "RET172OS_cup_exp2 2.txt",
    "RET191OD_cup_exp2 2.txt",
    "RET276OD_cup_exp2 2.txt",
    "RET292OS_cup_exp1 2.txt",
}


class FilenameTests(unittest.TestCase):
    def test_valid_fundus_names_keep_nonconsecutive_ids(self) -> None:
        self.assertEqual(parse_fundus_filename("RET002OD.jpg"), (2, "OD"))
        self.assertEqual(parse_fundus_filename("RET010OS.jpg"), (10, "OS"))
        self.assertEqual(parse_fundus_filename("RET293OD.jpg"), (293, "OD"))

    def test_invalid_fundus_names_are_rejected(self) -> None:
        for name in (
            "ret002od.jpg",
            "RET002OD.JPG",
            "RET002OD.png",
            "RET002_OD.jpg",
            "RET002XX.jpg",
            "Opht_cont_RET002OD.jpg",
            "",
        ):
            with self.assertRaises(PapilaFilenameError):
                parse_fundus_filename(name)

    def test_valid_contour_name_and_duplicate_copy(self) -> None:
        self.assertEqual(
            parse_contour_filename("RET010OD_disc_exp2.txt"),
            (10, "OD", "disc", "exp2"),
        )
        duplicate = "RET062OD_cup_exp2 2.txt"
        self.assertTrue(is_duplicate_contour_filename(duplicate))
        with self.assertRaises(PapilaFilenameError):
            parse_contour_filename(duplicate)


class ContourGeometryTests(unittest.TestCase):
    def test_bounds_accept_zero_and_reject_the_width(self) -> None:
        inside = np.array([[0.0, 0.0], [9.999, 0.0], [9.999, 7.0], [0.0, 7.0]])
        checked = validate_contour_points(inside, width=10, height=8, source="inside.txt")
        self.assertEqual(checked.shape, (4, 2))
        self.assertFalse(checked.flags.writeable)

        outside = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 7.0], [0.0, 7.0]])
        with self.assertRaises(PapilaContourError) as caught:
            validate_contour_points(outside, width=10, height=8, source="outside.txt")
        self.assertIn("outside.txt", str(caught.exception))
        self.assertIn("outside image bounds", str(caught.exception))

    def test_non_finite_and_short_contours_fail(self) -> None:
        missing = np.array([[0.0, 0.0], [1.0, np.nan], [1.0, 1.0], [0.0, 1.0]])
        with self.assertRaises(PapilaContourError):
            validate_contour_points(missing, width=10, height=8, source="nan.txt")
        short = np.array([[0.0, 0.0], [1.0, 0.0]])
        with self.assertRaises(PapilaContourError):
            validate_contour_points(short, width=10, height=8, source="short.txt")

    def test_display_closing_does_not_change_the_stored_points(self) -> None:
        stored = np.array([[1.0, 1.0], [4.0, 1.0], [4.0, 3.0], [1.0, 2.0]])
        original = stored.copy()
        closed = closed_polyline(stored)
        np.testing.assert_allclose(stored, original)
        self.assertEqual(closed.shape, (5, 2))
        np.testing.assert_allclose(closed[-1], closed[0])
        self.assertIsNot(closed, stored)


class SyntheticDatasetTests(unittest.TestCase):
    def test_nonconsecutive_ids_and_eye_specific_labels(self) -> None:
        # Patient 2: right eye healthy, left eye glaucoma.
        # Patient 10: right eye suspect, left eye healthy.
        # There is intentionally no patient 3, 4, ..., 9.
        with _temporary_dataset(
            (
                (2, "OD", 0),
                (2, "OS", 1),
                (10, "OD", 2),
                (10, "OS", 0),
            )
        ) as root:
            dataset = load_papila(root)

        self.assertEqual([record.patient_id for record in dataset.records], [2, 2, 10, 10])
        self.assertEqual(
            [record.laterality for record in dataset.records],
            ["OD", "OS", "OD", "OS"],
        )
        by_eye = {
            (record.patient_id, record.laterality): record.diagnosis_code
            for record in dataset.records
        }
        self.assertEqual(by_eye[(2, "OD")], 0)
        self.assertEqual(by_eye[(2, "OS")], 1)
        self.assertEqual(by_eye[(10, "OD")], 2)
        self.assertEqual(by_eye[(10, "OS")], 0)
        self.assertEqual(
            [record.diagnosis_name for record in dataset.records],
            ["healthy", "glaucoma", "suspect", "healthy"],
        )
        patient_ids = {record.patient_id for record in dataset.records}
        self.assertEqual(patient_ids, {2, 10})
        self.assertNotIn(3, patient_ids)

    def test_experts_stay_separate_and_point_order_is_preserved(self) -> None:
        with _temporary_dataset(((4, "OD", 0), (4, "OS", 0))) as root:
            dataset = load_papila(root)
        record = dataset.record(4, "OD")
        expert_1 = record.contour("disc", "exp1")
        expert_2 = record.contour("disc", "exp2")
        self.assertIsNot(expert_1, expert_2)
        self.assertFalse(np.allclose(expert_1, expert_2))
        self.assertEqual(len(record.contours), 4)
        self.assertEqual(
            {(item.structure, item.expert) for item in record.contours},
            {("disc", "exp1"), ("disc", "exp2"), ("cup", "exp1"), ("cup", "exp2")},
        )
        # The fixture writes expert 1 from (1, 1) toward the right, not sorted.
        np.testing.assert_allclose(expert_1[0], [1.0, 1.0])
        np.testing.assert_allclose(expert_1[1], [4.0, 1.0])
        self.assertTrue(record.image_path.parent.name == "FundusImages")

    def test_duplicate_contour_file_is_ignored_even_when_it_is_out_of_bounds(self) -> None:
        with _temporary_dataset(((2, "OD", 1), (2, "OS", 1))) as root:
            duplicate = root / "ExpertsSegmentations" / "Contours" / "RET002OD_cup_exp1 2.txt"
            np.savetxt(duplicate, [[100.0, 100.0], [120.0, 100.0], [120.0, 120.0]])
            before = _snapshot(root)
            dataset = load_papila(root)
            after = _snapshot(root)
        self.assertEqual(before, after)
        self.assertEqual(dataset.ignored_contour_files, ("RET002OD_cup_exp1 2.txt",))
        record = dataset.record(2, "OD")
        self.assertLess(float(record.contour("cup", "exp1")[:, 0].max()), 10.0)
        self.assertTrue(all(" 2" not in item.source_name for item in record.contours))

    def test_malformed_contour_names_the_file(self) -> None:
        with _temporary_dataset(((2, "OD", 0), (2, "OS", 0))) as root:
            bad = root / "ExpertsSegmentations" / "Contours" / "RET002OD_disc_exp1.txt"
            bad.write_text("1 1\nabc def\n3 3\n", encoding="utf-8")
            with self.assertRaises(PapilaContourError) as caught:
                load_papila(root)
        self.assertIn("RET002OD_disc_exp1.txt", str(caught.exception))

    def test_out_of_bounds_contour_names_the_file(self) -> None:
        with _temporary_dataset(((2, "OD", 0), (2, "OS", 0))) as root:
            bad = root / "ExpertsSegmentations" / "Contours" / "RET002OS_cup_exp2.txt"
            np.savetxt(bad, [[0.0, 0.0], [10.0, 0.0], [10.0, 1.0], [0.0, 1.0]])
            with self.assertRaises(PapilaContourError) as caught:
                load_papila(root)
        message = str(caught.exception)
        self.assertIn("RET002OS_cup_exp2.txt", message)
        self.assertIn("outside image bounds", message)

    def test_missing_canonical_contour_is_not_replaced_by_the_copy(self) -> None:
        with _temporary_dataset(((2, "OD", 0), (2, "OS", 0))) as root:
            canonical = root / "ExpertsSegmentations" / "Contours" / "RET002OD_disc_exp2.txt"
            canonical.unlink()
            duplicate = root / "ExpertsSegmentations" / "Contours" / "RET002OD_disc_exp2 2.txt"
            np.savetxt(duplicate, [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0]])
            with self.assertRaises(PapilaDatasetError) as caught:
                load_papila(root)
        message = str(caught.exception)
        self.assertIn("RET002OD_disc_exp2.txt", message)
        self.assertIn("not used as substitutes", message)

    def test_unexpected_code_and_unexpected_file_fail(self) -> None:
        with _temporary_dataset(((2, "OD", 7), (2, "OS", 0))) as root:
            with self.assertRaises(PapilaClinicalError) as caught:
                load_papila(root)
        self.assertIn("not 0 (healthy), 1 (glaucoma), or 2 (suspect)", str(caught.exception))

        with _temporary_dataset(((2, "OD", 0), (2, "OS", 0))) as root:
            (root / "FundusImages" / "notes.txt").write_text("not an image", encoding="utf-8")
            with self.assertRaises(PapilaDatasetError) as caught:
                load_papila(root)
        self.assertIn("notes.txt", str(caught.exception))

    def test_nested_image_is_not_a_record(self) -> None:
        with _temporary_dataset(((2, "OD", 0), (2, "OS", 0))) as root:
            nested = root / "FundusImages" / "nested"
            nested.mkdir()
            Image.new("RGB", (10, 8), color=(1, 2, 3)).save(nested / "RET099OD.jpg")
            dataset = load_papila(root)
        self.assertEqual({record.patient_id for record in dataset.records}, {2})


class RealPapilaTests(unittest.TestCase):
    """Counts and joins on the extracted dataset, when PAPILA_ROOT is set."""

    @classmethod
    def setUpClass(cls) -> None:
        root = os.environ.get("PAPILA_ROOT")
        if not root:
            raise unittest.SkipTest("Set PAPILA_ROOT to run the extracted-dataset checks.")
        cls.root = Path(root)
        cls.dataset = load_papila(cls.root)

    def test_published_counts(self) -> None:
        records = self.dataset.records
        self.assertEqual(len(records), EXPECTED_EYES)
        self.assertEqual(len({record.patient_id for record in records}), EXPECTED_PATIENTS)
        self.assertEqual(sum(record.laterality == "OD" for record in records), EXPECTED_OD)
        self.assertEqual(sum(record.laterality == "OS" for record in records), EXPECTED_OS)
        self.assertEqual(sum(record.diagnosis_code == 0 for record in records), EXPECTED_HEALTHY)
        self.assertEqual(sum(record.diagnosis_code == 1 for record in records), EXPECTED_GLAUCOMA)
        self.assertEqual(sum(record.diagnosis_code == 2 for record in records), EXPECTED_SUSPECT)
        self.assertEqual(len({(record.patient_id, record.laterality) for record in records}), EXPECTED_EYES)
        self.assertEqual(len({record.image_path for record in records}), EXPECTED_EYES)
        self.assertTrue(all(record.width == 2576 and record.height == 1934 for record in records))
        self.assertTrue(all(len(record.contours) == 4 for record in records))
        self.assertEqual(
            sum(len(record.contours) for record in records),
            EXPECTED_CANONICAL_CONTOURS,
        )
        self.assertEqual(set(self.dataset.ignored_contour_files), EXPECTED_DUPLICATE_CONTOURS)
        self.assertTrue(all(record.image_path.parent.name == "FundusImages" for record in records))
        self.assertNotEqual(
            {record.patient_id for record in records},
            set(range(1, EXPECTED_PATIENTS + 1)),
        )

    def test_labels_match_an_independent_read_of_both_workbooks(self) -> None:
        expected = {}
        for laterality, filename in (
            ("OD", "patient_data_od.xlsx"),
            ("OS", "patient_data_os.xlsx"),
        ):
            expected.update(_independent_diagnoses(self.root / "ClinicalData" / filename, laterality))
        observed = {
            (record.patient_id, record.laterality): record.diagnosis_code
            for record in self.dataset.records
        }
        self.assertEqual(observed, expected)

    def test_one_contour_matches_a_direct_loadtxt(self) -> None:
        direct = np.loadtxt(
            self.root / "ExpertsSegmentations" / "Contours" / "RET002OD_cup_exp1.txt"
        )
        loaded = self.dataset.record(2, "OD").contour("cup", "exp1")
        np.testing.assert_allclose(loaded, direct)
        self.assertFalse(np.allclose(loaded[0], loaded[-1]))

    def test_experts_are_not_the_same_array(self) -> None:
        differences = 0
        for record in self.dataset.records:
            expert_1 = record.contour("disc", "exp1")
            expert_2 = record.contour("disc", "exp2")
            self.assertIsNot(expert_1, expert_2)
            self.assertEqual(expert_1.shape[1], 2)
            self.assertGreaterEqual(expert_1.shape[0], 3)
            if expert_1.shape != expert_2.shape or not np.allclose(expert_1, expert_2):
                differences += 1
        self.assertGreater(differences, 0)

    def test_fundus_file_count_matches_without_using_the_loader_index(self) -> None:
        names = [
            path.name
            for path in (self.root / "FundusImages").iterdir()
            if path.is_file() and path.suffix == ".jpg"
        ]
        self.assertEqual(len(names), EXPECTED_EYES)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(
            {path.name for path in (self.dataset.record(record.patient_id, record.laterality).image_path for record in self.dataset.records)},
            set(names),
        )


def _independent_diagnoses(path: Path, laterality: str) -> dict[tuple[int, str], int]:
    """Read diagnosis with openpyxl, skipping the same three header rows.

    This is deliberately not a call into ``load_papila``. Column 3 is the
    diagnosis column identified in the dataset inspection.
    """
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.active.iter_rows(values_only=True)
        for _ in range(3):
            next(rows)
        found = {}
        for row in rows:
            if row[0] is None:
                continue
            text = str(row[0]).strip().replace("#", "")
            if text.endswith(".0"):
                text = text[:-2]
            found[(int(text), laterality)] = int(row[3])
        return found
    finally:
        workbook.close()


class _temporary_dataset:
    """Tiny on-disk PAPILA tree. Images are 10 x 8, not real fundus photographs."""

    def __init__(self, eyes: tuple[tuple[int, str, int], ...]) -> None:
        self.eyes = eyes
        self.root: Path | None = None
        self._tmpdir = None

    def __enter__(self) -> Path:
        import tempfile

        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name)
        fundus = self.root / "FundusImages"
        contours = self.root / "ExpertsSegmentations" / "Contours"
        clinical = self.root / "ClinicalData"
        fundus.mkdir(parents=True)
        contours.mkdir(parents=True)
        clinical.mkdir(parents=True)
        by_eye: dict[str, list[tuple[int, int]]] = {"OD": [], "OS": []}
        for patient_id, laterality, diagnosis in self.eyes:
            by_eye[laterality].append((patient_id, diagnosis))
            Image.new("RGB", (10, 8), color=(20, 20, 20)).save(
                fundus / f"RET{patient_id:03d}{laterality}.jpg"
            )
            _write_standard_contours(contours, patient_id, laterality)
        for laterality, filename in (
            ("OD", "patient_data_od.xlsx"),
            ("OS", "patient_data_os.xlsx"),
        ):
            _write_clinical(clinical / filename, by_eye[laterality])
        return self.root

    def __exit__(self, exc_type, exc, tb) -> None:
        self._tmpdir.cleanup()


def _write_standard_contours(directory: Path, patient_id: int, laterality: str) -> None:
    # Expert 2 is shifted by one pixel so a test can see that the arrays differ.
    # The point order is clockwise from the top-left and is not sorted.
    squares = {
        ("disc", "exp1"): np.array([[1.0, 1.0], [4.0, 1.0], [4.0, 3.0], [1.0, 3.0]]),
        ("cup", "exp1"): np.array([[2.0, 1.5], [3.0, 1.5], [3.0, 2.5], [2.0, 2.5]]),
        ("disc", "exp2"): np.array([[2.0, 2.0], [5.0, 2.0], [5.0, 4.0], [2.0, 4.0]]),
        ("cup", "exp2"): np.array([[3.0, 2.5], [4.0, 2.5], [4.0, 3.5], [3.0, 3.5]]),
    }
    for (structure, expert), points in squares.items():
        np.savetxt(
            directory / f"RET{patient_id:03d}{laterality}_{structure}_{expert}.txt",
            points,
        )


def _write_clinical(path: Path, rows: list[tuple[int, int]]) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(
        [
            None,
            "Age",
            "Gender",
            "Diagnosis",
            "Refractive_Defect",
            None,
            None,
            "Phakic/Pseudophakic",
            "IOP",
            None,
            "Pachymetry",
            "Axial_Length",
            "VF_MD",
        ]
    )
    sheet.append(
        [
            None,
            "Age",
            "Gender",
            "Diagnosis",
            "dioptre_1",
            "dioptre_2",
            "astigmatism",
            "Phakic/Pseudophakic",
            "Pneumatic",
            "Perkins",
            "Pachymetry",
            "Axial_Length",
            "VF_MD",
        ]
    )
    sheet.append(["ID", None, None, None, None, None, None, None, None, None, None, None, None])
    for patient_id, diagnosis in rows:
        # Age is 40 for every fixture row. A loader that read the wrong column
        # would return 40 instead of the diagnosis code.
        sheet.append(
            [f"#{patient_id:03d}", 40, 0, diagnosis, 0, 0, 0, 0, 15, None, 540, 24, None]
        )
    workbook.save(path)
    workbook.close()


def _snapshot(root: Path) -> list[tuple[str, int]]:
    files = []
    for path in root.rglob("*"):
        if path.is_file():
            files.append((str(path.relative_to(root)), path.stat().st_size))
    return sorted(files)


if __name__ == "__main__":
    unittest.main()
