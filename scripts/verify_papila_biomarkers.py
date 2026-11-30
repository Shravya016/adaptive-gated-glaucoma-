"""Measure six development PAPILA eyes. Held-out patients are refused.

The sample is both eyes of patient 002, then the first healthy OD, healthy
OS, glaucoma OD, and glaucoma OS in image-id order from four other
development patients. Figures go to ``results/local/``, which is gitignored.
The script does not train a model and does not scan every eye.

    .\\.venv\\Scripts\\python.exe scripts\\verify_papila_biomarkers.py ^
        --dataset-root <PAPILA root>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from biomarkers.extraction import extract_biomarkers  # noqa: E402
from biomarkers.schema import FEATURE_NAMES  # noqa: E402
from data.mask_utils import contour_to_mask  # noqa: E402

ALLOWED = {"classifier_development", "segmentation_only"}
HELD_OUT = {"final_test", "calibration", "threshold_selection"}


def _local_output(path: Path) -> Path:
    resolved = path.resolve()
    local = (REPO_ROOT / "results" / "local").resolve()
    try:
        resolved.relative_to(local)
    except ValueError as exc:
        raise SystemExit(f"{resolved} is not under the gitignored results/local directory.") from exc
    return resolved


def _select(rows: list[dict]) -> list[dict]:
    development = [
        row
        for row in rows
        if row["dataset"] == "papila" and row["partition"] in ALLOWED and row["partition"] not in HELD_OUT
    ]
    by_id = {row["image_id"]: row for row in development}
    chosen = [by_id["RET002OD"], by_id["RET002OS"]]
    used = {"2"}
    for diagnosis, laterality in (
        ("healthy", "OD"),
        ("healthy", "OS"),
        ("glaucoma", "OD"),
        ("glaucoma", "OS"),
    ):
        matches = sorted(
            (
                row
                for row in development
                if row["clinical_diagnosis"] == diagnosis
                and row["laterality"] == laterality
                and row["patient_group"] not in used
            ),
            key=lambda row: row["image_id"],
        )
        if not matches:
            raise SystemExit(f"no development {diagnosis} {laterality} from a new patient")
        chosen.append(matches[0])
        used.add(matches[0]["patient_group"])
    if len({row["patient_group"] for row in chosen}) != 5:
        raise SystemExit("the six eyes are not from five patients")
    return chosen


def _masks(root: Path, image_id: str, expert: str, height: int, width: int):
    loaded = {}
    for structure in ("disc", "cup"):
        points = np.loadtxt(
            root / "ExpertsSegmentations" / "Contours" / f"{image_id}_{structure}_{expert}.txt"
        )
        loaded[structure] = contour_to_mask(points, height, width)
    return loaded


def _draw(path: Path, image: np.ndarray, discs: dict[str, np.ndarray], results: dict, image_id: str) -> None:
    disc = discs["exp1"]
    rows, columns = np.nonzero(disc)
    center_x = float(columns.mean())
    center_y = float(rows.mean())
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.imshow(image)
    axis.contour(discs["exp1"] > 0, levels=[0.5], colors="#0072B2", linewidths=0.6)
    axis.contour(discs["exp2"] > 0, levels=[0.5], colors="#E69F00", linewidths=0.6)
    length = 0.22 * min(image.shape[0], image.shape[1])
    arrows = {
        "superior": (0, -1),
        "inferior": (0, 1),
        "nasal": (1, 0) if image_id.endswith("OD") else (-1, 0),
        "temporal": (-1, 0) if image_id.endswith("OD") else (1, 0),
    }
    for name, (dx, dy) in arrows.items():
        axis.annotate(
            "",
            xy=(center_x + dx * length, center_y + dy * length),
            xytext=(center_x, center_y),
            arrowprops={"arrowstyle": "->", "color": "yellow", "lw": 1},
        )
        axis.text(center_x + dx * (length + 12), center_y + dy * (length + 12), name, color="yellow", fontsize=8)
    axis.set_title(
        f"{image_id} exp1 vCDR {results['exp1'].values['vcdr']:.3f} "
        f"exp2 vCDR {results['exp2'].values['vcdr']:.3f}"
    )
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "local" / "biomarker_previews",
    )
    parser.add_argument("--split-csv", type=Path, default=REPO_ROOT / "results" / "local" / "unified_splits.csv")
    args = parser.parse_args()
    output_dir = _local_output(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with args.split_csv.open(encoding="utf-8", newline="") as handle:
        selected = _select(list(csv.DictReader(handle)))
    records = []
    for row in selected:
        if row["partition"] not in ALLOWED:
            raise SystemExit(f"refusing {row['partition']}")
        with Image.open(args.dataset_root / "FundusImages" / f"{row['image_id']}.jpg") as handle:
            image = np.asarray(handle.convert("RGB"))
        height, width = image.shape[:2]
        discs = {}
        results = {}
        for expert in ("exp1", "exp2"):
            masks = _masks(args.dataset_root, row["image_id"], expert, height, width)
            result = extract_biomarkers(masks["disc"], masks["cup"], row["laterality"])
            discs[expert] = masks["disc"]
            results[expert] = result
            records.append(
                {
                    "image_id": row["image_id"],
                    "patient_group": row["patient_group"],
                    "partition": row["partition"],
                    "clinical_diagnosis": row["clinical_diagnosis"],
                    "laterality": row["laterality"],
                    "expert": expert,
                    "values": {name: result.values[name] for name in FEATURE_NAMES},
                    "available": {name: result.available[name] for name in FEATURE_NAMES},
                    "reasons": {name: result.reasons[name] for name in FEATURE_NAMES},
                    "flags": {
                        key: result.flags[key]
                        for key in (
                            "empty_disc",
                            "empty_cup",
                            "disconnected_disc",
                            "disconnected_cup",
                            "cup_pixels_outside_disc",
                            "cup_outside_fraction",
                            "containment_violation",
                            "eccentric_cup",
                            "rays_missing_cup",
                            "rays_negative_rim",
                            "rays_multiple_intersections",
                            "mean_disc_diameter",
                        )
                    },
                }
            )
            print(
                row["image_id"],
                row["clinical_diagnosis"],
                expert,
                f"vcdr={result.values['vcdr']:.4f}",
                f"available={sum(result.available.values())}/10",
                f"outside={result.flags['cup_pixels_outside_disc']}",
                f"eccentric={result.flags['eccentric_cup']}",
            )
        _draw(output_dir / f"{row['image_id']}_sectors.png", image, discs, results, row["image_id"])
    differences = []
    for row in selected:
        pair = [item for item in records if item["image_id"] == row["image_id"]]
        exp1, exp2 = pair[0], pair[1]
        differences.append(
            {
                "image_id": row["image_id"],
                "exp2_minus_exp1": {
                    name: exp2["values"][name] - exp1["values"][name] for name in FEATURE_NAMES
                },
            }
        )
    summary = {
        "normalization": "mean sampled radial diameter, 2 * r_disc(theta), not the bounding-box mean",
        "n_eyes": len(selected),
        "n_patients": len({row["patient_group"] for row in selected}),
        "n_masks": len(records),
        "records": records,
        "inter_expert_differences": differences,
    }
    report = output_dir / "biomarker_sample.json"
    report.write_text(json.dumps(_plain(summary), indent=2), encoding="utf-8")
    print(f"n_eyes={len(selected)}")
    print(f"n_patients={len({row['patient_group'] for row in selected})}")
    print(f"n_masks={len(records)}")
    print(f"report={report}")


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if np.isnan(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


if __name__ == "__main__":
    main()
