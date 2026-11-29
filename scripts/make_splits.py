"""Assign the approved PAPILA partitions and Chákṣu training roles.

Reads the local manifest. It does not decode images or masks. The
image-level file is written under ``results/local/``. The JSON file
contains counts only.

Example::

    .\\.venv\\Scripts\\python.exe scripts\\make_splits.py
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.splits import SEED, assign_splits, final_segmentation_fit_ids, segmentation_training_ids  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=REPO_ROOT / "results" / "local" / "unified_manifest.csv",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=REPO_ROOT / "results" / "local" / "unified_splits.csv",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=REPO_ROOT / "results" / "metrics" / "split_assignment_summary.json",
    )
    args = parser.parse_args()
    rows = _read_manifest(args.manifest_csv)
    print(f"manifest_rows={len(rows)}", flush=True)
    assigned = assign_splits(rows)
    summary = _summarize(assigned)
    args.split_csv.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.split_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(assigned[0].keys()))
        writer.writeheader()
        writer.writerows(assigned)
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"seed={summary['seed']}")
    print(f"rows={summary['n_rows']}")
    print(f"papila_patients={summary['papila_patients_by_partition']}")
    print(f"chaksu_auxiliary={summary['chaksu_auxiliary_images']}")
    print(f"chaksu_excluded={summary['chaksu_excluded_duplicate_images']}")
    print(f"wrote {args.split_csv}")
    print(f"wrote {args.summary_json}")


def _read_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _summarize(rows: list[dict]) -> dict:
    papila = [row for row in rows if row["dataset"] == "papila"]
    patients = defaultdict(set)
    eye_labels = defaultdict(lambda: Counter())
    for row in papila:
        patients[row["partition"]].add(row["patient_group"])
        eye_labels[row["partition"]][row["clinical_diagnosis"]] += 1
    fold_patients = defaultdict(set)
    for row in papila:
        if row["partition"] == "classifier_development":
            fold_patients[int(row["cv_fold"])].add(row["patient_group"])
    return {
        "seed": SEED,
        "n_rows": len(rows),
        "rows_removed": 0,
        "papila_patients_by_partition": {key: len(value) for key, value in sorted(patients.items())},
        "papila_eyes_by_partition": {key: dict(value) for key, value in sorted(eye_labels.items())},
        "classifier_development_patients_by_fold": {
            str(fold): len(fold_patients[fold]) for fold in range(5)
        },
        "chaksu_auxiliary_images": sum(row["partition"] == "chaksu_auxiliary" for row in rows),
        "chaksu_excluded_duplicate_images": sum(
            row["partition"] == "chaksu_excluded_duplicate" for row in rows
        ),
        "final_segmentation_fit_images": len(final_segmentation_fit_ids(rows)),
        "segmentation_training_images_fold_0": len(segmentation_training_ids(rows, 0)),
        "kaggle_plan": "Benchmark fold 0 on Kaggle before running folds 1-4.",
        "eligibility_note": (
            "Partition membership is not training inclusion until leakage "
            "and quality filters for that component are applied."
        ),
    }


if __name__ == "__main__":
    main()
