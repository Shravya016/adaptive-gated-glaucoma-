"""Recompute PAPILA mask areas and inter-expert Dice and save them.

This does not change the rasterizer. It calls ``masks_for_eye`` once per
eye and writes aggregate JSON, a per-eye CSV, and figures. The per-eye
file uses public PAPILA image ids only. It does not contain age, sex,
refractive error, pressure, or a filesystem path.

Example::

    .\\.venv\\Scripts\\python.exe scripts\\export_papila_mask_metrics.py ^
        --dataset-root <extracted PAPILA root>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.mask_utils import (  # noqa: E402
    cup_pixels_outside_disc,
    dice_coefficient,
    masks_for_eye,
)
from data.papila import DIAGNOSIS_NAMES, load_papila  # noqa: E402

METRICS_DIR = REPO_ROOT / "results" / "metrics"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
CLASS_COLORS = {0: "#0072B2", 1: "#D55E00", 2: "#009E73"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_papila(args.dataset_root)
    rows, summary = _collect(dataset)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = METRICS_DIR / "papila_inter_expert_masks.csv"
    json_path = METRICS_DIR / "papila_inter_expert_masks_summary.json"
    _write_csv(csv_path, rows)
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _plot(rows)
    print(f"eyes={summary['n_eyes']}")
    print(f"masks={summary['n_masks']}")
    print(f"seconds={summary['seconds']:.2f}")
    print(f"wrote {csv_path.relative_to(REPO_ROOT)}")
    print(f"wrote {json_path.relative_to(REPO_ROOT)}")
    for name in (
        "papila_dice_disc_vs_cup",
        "papila_dice_distributions",
        "papila_mask_area_comparison",
    ):
        print(f"wrote results/figures/{name}.png")
        print(f"wrote results/figures/{name}.pdf")


def _collect(dataset):
    started = time.perf_counter()
    rows = []
    for record in dataset.records:
        eye = masks_for_eye(record)
        flagged = {
            (issue.structure, issue.expert)
            for issue in eye.issues
            if issue.kind == "self_intersection"
        }
        rows.append(
            {
                "image_id": eye.image_id,
                "laterality": eye.laterality,
                "diagnosis_code": record.diagnosis_code,
                "diagnosis_name": DIAGNOSIS_NAMES[record.diagnosis_code],
                "disc_area_exp1": int(eye.disc_exp1.sum()),
                "disc_area_exp2": int(eye.disc_exp2.sum()),
                "cup_area_exp1": int(eye.cup_exp1.sum()),
                "cup_area_exp2": int(eye.cup_exp2.sum()),
                "dice_disc": dice_coefficient(eye.disc_exp1, eye.disc_exp2),
                "dice_cup": dice_coefficient(eye.cup_exp1, eye.cup_exp2),
                "cup_outside_disc_exp1": cup_pixels_outside_disc(eye.disc_exp1, eye.cup_exp1),
                "cup_outside_disc_exp2": cup_pixels_outside_disc(eye.disc_exp2, eye.cup_exp2),
                "self_intersection_disc_exp1": int(("disc", "exp1") in flagged),
                "self_intersection_cup_exp1": int(("cup", "exp1") in flagged),
                "self_intersection_disc_exp2": int(("disc", "exp2") in flagged),
                "self_intersection_cup_exp2": int(("cup", "exp2") in flagged),
            }
        )
    seconds = time.perf_counter() - started
    summary = _summarize(rows, seconds)
    return rows, summary


def _summarize(rows: list[dict], seconds: float) -> dict:
    def column(name: str) -> np.ndarray:
        return np.asarray([row[name] for row in rows], dtype=np.float64)

    def area_stats(name: str) -> dict:
        values = column(name)
        return {
            "min": int(values.min()),
            "median": float(np.median(values)),
            "mean": float(values.mean()),
            "max": int(values.max()),
        }

    def dice_stats(name: str, threshold: float) -> dict:
        values = column(name)
        undefined = int(np.sum(~np.isfinite(values)))
        finite = values[np.isfinite(values)]
        return {
            "n": int(finite.size),
            "undefined": undefined,
            "min": float(finite.min()),
            "median": float(np.median(finite)),
            "mean": float(finite.mean()),
            "max": float(finite.max()),
            "n_below_threshold": int(np.sum(finite < threshold)),
            "threshold": threshold,
        }

    outside_rows = [
        {
            "image_id": row["image_id"],
            "expert": expert,
            "pixels": row[f"cup_outside_disc_{expert}"],
        }
        for row in rows
        for expert in ("exp1", "exp2")
        if row[f"cup_outside_disc_{expert}"] > 0
    ]
    crossings = []
    for row in rows:
        for structure in ("disc", "cup"):
            for expert in ("exp1", "exp2"):
                if row[f"self_intersection_{structure}_{expert}"]:
                    crossings.append(
                        {
                            "image_id": row["image_id"],
                            "structure": structure,
                            "expert": expert,
                        }
                    )
    return {
        "dataset": "PAPILA",
        "dataset_citation": "Kovalyk et al., Scientific Data 9, 291 (2022)",
        "dataset_doi": "10.1038/s41597-022-01388-1",
        "local_readme_version": "PAPILAv1.1",
        "rasterizer": "skimage.draw.polygon",
        "scikit_image_version": _skimage_version(),
        "mask_shape": [1934, 2576],
        "n_eyes": len(rows),
        "n_masks": len(rows) * 4,
        "empty_masks": int(sum(
            row[name] == 0
            for row in rows
            for name in (
                "disc_area_exp1",
                "disc_area_exp2",
                "cup_area_exp1",
                "cup_area_exp2",
            )
        )),
        "seconds": seconds,
        "uncompressed_uint8_bytes_if_saved": len(rows) * 4 * 2576 * 1934,
        "area_pixels": {
            "disc_exp1": area_stats("disc_area_exp1"),
            "disc_exp2": area_stats("disc_area_exp2"),
            "cup_exp1": area_stats("cup_area_exp1"),
            "cup_exp2": area_stats("cup_area_exp2"),
        },
        "dice": {
            "disc": dice_stats("dice_disc", 0.8),
            "cup": dice_stats("dice_cup", 0.7),
            "formula": "2|A intersect B| / (|A| + |B|)",
            "source": "Kovalyk et al., Scientific Data 9, 291 (2022), equation (1)",
        },
        "cup_outside_disc": outside_rows,
        "self_intersections": crossings,
        "visual_mask_review": "pending",
    }


def _skimage_version() -> str:
    import skimage

    return skimage.__version__


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict]) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    _plot_dice_scatter(rows)
    _plot_dice_histograms(rows)
    _plot_areas(rows)


def _plot_dice_scatter(rows: list[dict]) -> None:
    figure, axis = plt.subplots(figsize=(4.6, 4.2))
    for code, name in ((0, "Healthy"), (1, "Glaucoma"), (2, "Suspect")):
        subset = [row for row in rows if row["diagnosis_code"] == code]
        axis.scatter(
            [row["dice_disc"] for row in subset],
            [row["dice_cup"] for row in subset],
            s=16,
            alpha=0.75,
            c=CLASS_COLORS[code],
            label=f"{name} (n={len(subset)})",
            linewidths=0,
        )
    axis.plot([0, 1], [0, 1], color="#666666", linewidth=0.8, linestyle="--")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Optic disc Dice, expert 1 vs expert 2")
    axis.set_ylabel("Optic cup Dice, expert 1 vs expert 2")
    axis.set_title("PAPILA inter-expert agreement (n = 488 eyes)")
    axis.set_aspect("equal", adjustable="box")
    axis.legend(frameon=False, loc="lower right")
    figure.tight_layout()
    _save(figure, "papila_dice_disc_vs_cup")


def _plot_dice_histograms(rows: list[dict]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    bins = np.linspace(0, 1, 21)
    for axis, key, title in (
        (axes[0], "dice_disc", "Optic disc"),
        (axes[1], "dice_cup", "Optic cup"),
    ):
        values = [row[key] for row in rows]
        axis.hist(values, bins=bins, color="#0072B2", edgecolor="white", linewidth=0.4)
        axis.axvline(float(np.median(values)), color="#D55E00", linewidth=1.2, label="Median")
        axis.set_xlim(0, 1)
        axis.set_xlabel("Dice coefficient")
        axis.set_title(title)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Eyes")
    figure.suptitle("Distribution of inter-expert Dice on PAPILA (n = 488)", fontsize=11)
    figure.tight_layout()
    _save(figure, "papila_dice_distributions")


def _plot_areas(rows: list[dict]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    pairs = (
        (axes[0], "disc_area_exp1", "disc_area_exp2", "Optic disc area"),
        (axes[1], "cup_area_exp1", "cup_area_exp2", "Optic cup area"),
    )
    for axis, left_key, right_key, title in pairs:
        left = np.asarray([row[left_key] for row in rows], dtype=float)
        right = np.asarray([row[right_key] for row in rows], dtype=float)
        upper = max(float(left.max()), float(right.max())) * 1.05
        axis.scatter(left, right, s=12, c="#0072B2", alpha=0.7, linewidths=0)
        axis.plot([0, upper], [0, upper], color="#666666", linewidth=0.8, linestyle="--")
        axis.set_xlim(0, upper)
        axis.set_ylim(0, upper)
        axis.set_xlabel("Expert 1 area (pixels)")
        axis.set_ylabel("Expert 2 area (pixels)")
        axis.set_title(title)
        axis.set_aspect("equal", adjustable="box")
    figure.suptitle("PAPILA expert mask areas (n = 488 eyes)", fontsize=11)
    figure.tight_layout()
    _save(figure, "papila_mask_area_comparison")


def _save(figure, stem: str) -> None:
    figure.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    figure.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(figure)


if __name__ == "__main__":
    main()
