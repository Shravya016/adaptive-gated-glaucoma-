"""Patient-level PAPILA partitions and Chákṣu auxiliary segmentation use.

The quotas were approved for Task 1.8. A patient is assigned once. Both
eyes follow that assignment. Suspect-only patients are not placed in the
classifier, calibration, or threshold partitions.

Chákṣu rows with a verified duplicate group are kept in the manifest and
marked excluded from training. Other Chákṣu rows are auxiliary segmentation
data. Their screening labels are not clinical diagnoses.

Seed ``20261129`` drives one ``random.Random`` stream. Patients in each
stratum are sorted, then shuffled, then taken in this order: final test,
calibration, threshold selection, and the remainder. Classifier-development
patients are then shuffled by stratum and dealt round-robin into folds 0–4.

Out-of-fold rule: segmentation features for a classifier-development
patient must be produced by a model that did not train on that patient.
Calibration, threshold-selection, and final-test patients are absent from
every segmentation training fold and from classifier fitting. After model
selection, the frozen segmentation model may train on all
classifier-development patients, all segmentation-only patients, and the
eligible Chákṣu images. It is then applied, without refitting, to
calibration, threshold selection, and the final test.

Only one fold should be benchmarked on Kaggle before the other four folds
are run.
"""

from __future__ import annotations

import random
from collections import defaultdict

from .manifest import VERIFIED_CHAKSU_DUPLICATE_GROUPS

SEED = 20261129
N_FOLDS = 5

QUOTAS = {
    "H": {"final_test": 33, "calibration": 20, "threshold_selection": 20},
    "G": {"final_test": 8, "calibration": 5, "threshold_selection": 5},
    "M": {"final_test": 2, "calibration": 1, "threshold_selection": 1},
    "S": {"final_test": 7, "calibration": 0, "threshold_selection": 0},
}

HELD_OUT = {"final_test", "calibration", "threshold_selection"}
CLASSIFIER_PARTITIONS = {"classifier_development"}


class SplitError(Exception):
    """The manifest cannot support the approved partition quotas."""


def assign_splits(rows: list[dict]) -> list[dict]:
    """Return one assignment per manifest row. No row is dropped."""
    papila = [row for row in rows if row["dataset"] == "papila"]
    chaksu = [row for row in rows if row["dataset"] == "chaksu"]
    patients = _papila_patients(papila)
    allocation, folds = _allocate(patients)
    assigned = [_assign_papila(row, allocation, folds) for row in papila]
    assigned.extend(_assign_chaksu(row) for row in chaksu)
    if len(assigned) != len(rows):
        raise SplitError("split assignment dropped or created rows")
    return assigned


def segmentation_training_ids(rows: list[dict], fold: int) -> set[tuple[str, str]]:
    """Images whose pixels may train the segmentation model for ``fold``.

    Classifier-development patients in ``fold`` are excluded. Held-out
    patients and duplicate Chákṣu rows are excluded.
    """
    if fold not in range(N_FOLDS):
        raise SplitError(f"fold must be 0..{N_FOLDS - 1}")
    allowed = set()
    for row in rows:
        partition = row["partition"]
        if partition in HELD_OUT or partition == "chaksu_excluded_duplicate":
            continue
        if partition == "classifier_development" and int(row["cv_fold"]) == fold:
            continue
        if partition in {"classifier_development", "segmentation_only", "chaksu_auxiliary"}:
            allowed.add((row["dataset"], row["image_id"]))
    return allowed


def final_segmentation_fit_ids(rows: list[dict]) -> set[tuple[str, str]]:
    """Images used only after model selection, still excluding held-out patients."""
    allowed = set()
    for row in rows:
        if row["partition"] in {"classifier_development", "segmentation_only", "chaksu_auxiliary"}:
            allowed.add((row["dataset"], row["image_id"]))
    return allowed


def _papila_patients(rows: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["patient_group"])].append(row)
    patients = {}
    for patient_id, eyes in grouped.items():
        if len(eyes) != 2:
            raise SplitError(f"PAPILA patient {patient_id} has {len(eyes)} eyes")
        labels = {eye["clinical_diagnosis"] for eye in eyes}
        if labels == {"healthy"}:
            stratum = "H"
        elif labels == {"glaucoma"}:
            stratum = "G"
        elif labels == {"suspect"}:
            stratum = "S"
        elif labels == {"healthy", "glaucoma"}:
            stratum = "M"
        else:
            raise SplitError(f"PAPILA patient {patient_id} has unsupported labels {labels}")
        patients[patient_id] = {"stratum": stratum, "eyes": eyes}
    counts = defaultdict(int)
    for patient in patients.values():
        counts[patient["stratum"]] += 1
    expected = {"H": 163, "G": 40, "M": 7, "S": 34}
    if dict(counts) != expected:
        raise SplitError(f"PAPILA strata {dict(counts)} != {expected}")
    return patients


def _allocate(patients: dict[str, dict]) -> tuple[dict[str, str], dict[str, int]]:
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for patient_id, patient in patients.items():
        by_stratum[patient["stratum"]].append(patient_id)
    rng = random.Random(SEED)
    allocation: dict[str, str] = {}
    development: dict[str, list[str]] = {name: [] for name in ("H", "G", "M")}
    for stratum, quota in QUOTAS.items():
        remaining = sorted(by_stratum[stratum])
        rng.shuffle(remaining)
        for partition in ("final_test", "calibration", "threshold_selection"):
            take = quota[partition]
            chosen, remaining = remaining[:take], remaining[take:]
            for patient_id in chosen:
                allocation[patient_id] = partition
        if stratum == "S":
            for patient_id in remaining:
                allocation[patient_id] = "segmentation_only"
        else:
            development[stratum] = remaining
            for patient_id in remaining:
                allocation[patient_id] = "classifier_development"
    if len(allocation) != len(patients):
        raise SplitError("not every PAPILA patient received one partition")
    folds: dict[str, int] = {}
    for stratum in ("H", "G", "M"):
        ordered = sorted(development[stratum])
        rng.shuffle(ordered)
        for index, patient_id in enumerate(ordered):
            folds[patient_id] = index % N_FOLDS
    return allocation, folds


def _assign_papila(row: dict, allocation: dict[str, str], folds: dict[str, int]) -> dict:
    patient_id = str(row["patient_group"])
    partition = allocation[patient_id]
    fold = folds.get(patient_id, "")
    if partition == "classifier_development":
        feature_source = "out_of_fold"
        in_classifier = True
        in_final_fit = True
    elif partition == "segmentation_only":
        feature_source = "in_all_development_folds_and_final_fit"
        in_classifier = False
        in_final_fit = True
    else:
        feature_source = "held_out_until_frozen_model"
        in_classifier = False
        in_final_fit = False
    return _split_row(row, partition, fold, feature_source, in_classifier, in_final_fit)


def _assign_chaksu(row: dict) -> dict:
    if row.get("duplicate_group"):
        return _split_row(
            row,
            "chaksu_excluded_duplicate",
            "",
            "excluded_duplicate",
            False,
            False,
        )
    return _split_row(
        row,
        "chaksu_auxiliary",
        "",
        "in_all_development_folds_and_final_fit",
        False,
        True,
    )


def _split_row(row, partition, fold, feature_source, in_classifier, in_final_fit) -> dict:
    return {
        "dataset": row["dataset"],
        "image_id": row["image_id"],
        "patient_group": row.get("patient_group") or "",
        "partition": partition,
        "cv_fold": fold,
        "segmentation_feature_source": feature_source,
        "included_in_classifier_development": in_classifier,
        "included_in_final_segmentation_fit": in_final_fit,
        "clinical_diagnosis": row.get("clinical_diagnosis") or "",
        "screening_label": row.get("screening_label") or "",
        "laterality": row.get("laterality") or "",
        "duplicate_group": row.get("duplicate_group") or "",
    }


def expected_duplicate_ids() -> set[str]:
    return {image_id for pair in VERIFIED_CHAKSU_DUPLICATE_GROUPS for image_id in pair}
