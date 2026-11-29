"""Write the local unified manifest and an aggregate eligibility summary.

The image-level CSV is placed under ``results/local/``, which is gitignored.
The JSON summary contains counts only.

Example::

    .\\.venv\\Scripts\\python.exe scripts\\build_manifest.py ^
        --papila-root <PAPILA root> ^
        --chaksu-root <Chaksu parquet directory>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.manifest import build_manifest, row_dict, summarize_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papila-root", type=Path, required=True)
    parser.add_argument("--chaksu-root", type=Path, required=True)
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=REPO_ROOT / "results" / "local" / "unified_manifest.csv",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=REPO_ROOT / "results" / "metrics" / "unified_manifest_eligibility.json",
    )
    args = parser.parse_args()
    if "results/local" not in str(args.manifest_csv).replace("\\", "/") and "results\\local" not in str(args.manifest_csv):
        raise SystemExit("Refusing to write the image-level manifest outside results/local.")
    print("indexing PAPILA and Chaksu metadata", flush=True)
    rows = build_manifest(args.papila_root, args.chaksu_root)
    summary = summarize_manifest(rows)
    args.manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row_dict(rows[0]).keys())
    with args.manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row_dict(row))
    args.summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"rows={summary['n_rows']}")
    print(f"by_dataset={summary['by_dataset']}")
    print(f"duplicate_rows={summary['duplicate_rows']} groups={summary['duplicate_groups']}")
    print(f"conflicting_patient_identifier_rows={summary['conflicting_patient_identifier_rows']}")
    print(f"eligible_clinical_classification={summary['eligible_clinical_classification']}")
    print(f"eligible_isnt={summary['eligible_isnt']}")
    print(f"wrote {args.manifest_csv}")
    print(f"wrote {args.summary_json}")


if __name__ == "__main__":
    main()
