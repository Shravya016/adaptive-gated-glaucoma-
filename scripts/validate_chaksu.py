"""Full Chákṣu check. Not part of the routine test suite.

Decodes every photograph and every STAPLE, majority, and median mask in
memory, then writes the aggregate JSON. Run this when the Parquet files
change. Routine tests read the saved summary instead of repeating it.

Example::

    .\\.venv\\Scripts\\python.exe scripts\\validate_chaksu.py ^
        --dataset-root <Chaksu parquet directory> ^
        --papila-root <optional PAPILA root>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.chaksu import load_chaksu, validate_chaksu  # noqa: E402


def _aggregate_only(report: dict) -> dict:
    """Drop image identifiers before the summary is written."""
    cleaned = dict(report)
    cleaned.pop("duplicate_byte_id_groups", None)
    cleaned.pop("duplicate_pixel_id_groups", None)
    odd = cleaned.pop("img_4439", None)
    if isinstance(odd, dict):
        cleaned["nonstandard_resolution"] = {
            "count": 1,
            "camera": odd.get("camera"),
            "source_split": odd.get("source_split"),
            "width": odd.get("width"),
            "height": odd.get("height"),
        }
    outside = cleaned.get("cup_outside_disc")
    if isinstance(outside, dict):
        cleaned["cup_outside_disc"] = {
            name: {key: value for key, value in stats.items() if key != "image_ids"}
            if isinstance(stats, dict)
            else stats
            for name, stats in outside.items()
        }
    overlap = cleaned.get("papila_byte_overlap")
    if isinstance(overlap, dict):
        ids = overlap.get("overlapping_ids")
        cleaned["papila_byte_overlap"] = {
            "papila_files": overlap.get("papila_files", 0),
            "overlapping_files": len(ids) if isinstance(ids, list) else int(overlap.get("overlapping_files", 0)),
        }
    mismatches = cleaned.get("majority_mismatches")
    if isinstance(mismatches, list):
        cleaned["majority_mismatches"] = len(mismatches)
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--papila-root", type=Path, default=None)
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=REPO_ROOT / "results" / "metrics" / "chaksu_screening_summary.json",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    print("indexing scalar columns", flush=True)
    dataset = load_chaksu(args.dataset_root)
    print(f"indexed {len(dataset.records)} records", flush=True)
    report = _aggregate_only(validate_chaksu(dataset, papila_root=args.papila_root, progress=True))
    report["seconds"] = round(time.perf_counter() - started, 2)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"records={report['n_records']}")
    print(f"decoded={report['decoded_images']}")
    print(f"payload_problems={len(report['payload_problems'])}")
    print(f"screening={report['screening_counts']}")
    print(f"duplicate_byte_groups={report['duplicate_byte_groups']}")
    print(f"duplicate_pixel_groups={report['duplicate_pixel_groups']}")
    print(f"empty={report['empty_masks']}")
    print(f"cup_outside={report['cup_outside_disc']}")
    print(f"staple_versus_binary={report['staple_versus_binary']}")
    print(f"seconds={report['seconds']}")
    print(f"wrote {args.summary_json}")


if __name__ == "__main__":
    main()
