"""Draw PAPILA expert contours on three eyes, without filling masks.

Selection is deterministic: sort by patient id, then right eye (OD) before
left eye (OS), and take the first healthy eye, the first glaucoma eye, and
the first suspect eye. Re-running the script on the same dataset selects
the same three photographs.

Each figure keeps the original image coordinates. The origin is the top-left
corner, x increases to the right, and y increases downward. Open PAPILA
polylines are closed for drawing by repeating the first point. That copy is
not written back to the contour file and is not a segmentation mask.

The last panel is the publisher file
``ExpertsSegmentations/ImagesWithContours/Opht_cont_<fundus name>``.
It is a qualitative reference. A matching filename does not by itself prove
that our x and y columns are the right way around; look at where the lines
sit on the optic nerve head.

Outputs are written only to ``--output-dir``, which must be outside this
git repository. Example::

    .\\.venv\\Scripts\\python.exe scripts\\visualize_papila_contours.py ^
        --dataset-root <PAPILA root> ^
        --output-dir <directory outside this repository>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.papila import (  # noqa: E402
    DIAGNOSIS_NAMES,
    EyeRecord,
    PapilaDataset,
    PapilaDatasetError,
    closed_polyline,
    load_papila,
)

# Blue / orange / green / purple, distinguishable in the four-contour panel.
COLORS = {
    ("disc", "exp1"): "#0072B2",
    ("cup", "exp1"): "#E69F00",
    ("disc", "exp2"): "#009E73",
    ("cup", "exp2"): "#CC79A7",
}
LABELS = {
    ("disc", "exp1"): "Expert 1 disc",
    ("cup", "exp1"): "Expert 1 cup",
    ("disc", "exp2"): "Expert 2 disc",
    ("cup", "exp2"): "Expert 2 cup",
}


def select_one_per_diagnosis(dataset: PapilaDataset) -> list[EyeRecord]:
    """Return one healthy, one glaucoma, and one suspect record, in that order."""
    selected: dict[int, EyeRecord] = {}
    for record in dataset.records:
        selected.setdefault(record.diagnosis_code, record)
    missing = [code for code in (0, 1, 2) if code not in selected]
    if missing:
        names = ", ".join(DIAGNOSIS_NAMES[code] for code in missing)
        raise PapilaDatasetError(f"cannot select one eye of each class; missing {names}")
    return [selected[0], selected[1], selected[2]]


def draw_records(dataset: PapilaDataset, output_dir: Path) -> list[Path]:
    """Save one PNG per selected eye and return those paths."""
    _refuse_repository_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for record in select_one_per_diagnosis(dataset):
        destination = output_dir / (
            f"papila_contours_{record.image_id}_{record.diagnosis_name}.png"
        )
        _draw_record(dataset.root, record, destination)
        written.append(destination)
    return written


def _draw_record(dataset_root: Path, record: EyeRecord, destination: Path) -> None:
    fundus = np.asarray(Image.open(record.image_path).convert("RGB"))
    reference_path = (
        dataset_root
        / "ExpertsSegmentations"
        / "ImagesWithContours"
        / f"Opht_cont_{record.image_path.name}"
    )
    if not reference_path.is_file():
        raise PapilaDatasetError(
            f"publisher reference image is missing for {record.image_id}: "
            f"{reference_path.name}"
        )
    reference = np.asarray(Image.open(reference_path).convert("RGB"))
    if reference.shape[1] != record.width or reference.shape[0] != record.height:
        raise PapilaDatasetError(
            f"{reference_path.name} is {reference.shape[1]}x{reference.shape[0]}, "
            f"while {record.image_id} is {record.width}x{record.height}"
        )

    figure, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    panels = (
        (axes[0, 0], "Original fundus", ()),
        (axes[0, 1], "Expert 1 disc and cup", ("exp1",)),
        (axes[0, 2], "Expert 2 disc and cup", ("exp2",)),
        (axes[1, 0], "Both experts", ("exp1", "exp2")),
        (axes[1, 1], "Zoomed optic nerve head", ("exp1", "exp2")),
    )
    for axis, title, experts in panels:
        axis.imshow(fundus, interpolation="nearest")
        for expert in experts:
            _plot_expert(axis, record, expert)
        if experts:
            axis.legend(handles=_legend_handles(experts), loc="upper right", fontsize=8)
        axis.set_title(title)
        _format_axis(axis)
    _zoom_to_contours(axes[1, 1], record)

    axes[1, 2].imshow(reference, interpolation="nearest")
    axes[1, 2].set_title("Publisher reference (qualitative)")
    _format_axis(axes[1, 2])

    figure.suptitle(
        f"{record.image_id}  {record.eye_side} eye  "
        f"{record.diagnosis_name} (code {record.diagnosis_code})\n"
        "Original coordinates, top-left origin. Contours are closed for drawing only. "
        "Compare the lines with the nerve head before accepting the x,y convention.",
        fontsize=12,
    )
    figure.savefig(destination, dpi=140)
    plt.close(figure)


def _plot_expert(axis, record: EyeRecord, expert: str) -> None:
    for structure in ("disc", "cup"):
        points = closed_polyline(record.contour(structure, expert))
        axis.plot(
            points[:, 0],
            points[:, 1],
            color=COLORS[(structure, expert)],
            linewidth=1.6,
            solid_capstyle="round",
        )


def _legend_handles(experts: tuple[str, ...]) -> list[Line2D]:
    handles = []
    for expert in experts:
        for structure in ("disc", "cup"):
            key = (structure, expert)
            handles.append(
                Line2D([0], [0], color=COLORS[key], linewidth=2, label=LABELS[key])
            )
    return handles


def _zoom_to_contours(axis, record: EyeRecord) -> None:
    points = np.vstack([item.points for item in record.contours])
    pad_x = max(30.0, 0.20 * float(points[:, 0].max() - points[:, 0].min()))
    pad_y = max(30.0, 0.20 * float(points[:, 1].max() - points[:, 1].min()))
    x0 = max(0.0, float(points[:, 0].min()) - pad_x)
    x1 = min(record.width - 1.0, float(points[:, 0].max()) + pad_x)
    y0 = max(0.0, float(points[:, 1].min()) - pad_y)
    y1 = min(record.height - 1.0, float(points[:, 1].max()) + pad_y)
    # imshow uses an upper origin, so the larger y limit is the bottom edge.
    axis.set_xlim(x0, x1)
    axis.set_ylim(y1, y0)


def _format_axis(axis) -> None:
    axis.set_xlabel("x (pixels)")
    axis.set_ylabel("y (pixels)")
    axis.set_aspect("equal")


def _refuse_repository_output(output_dir: Path) -> None:
    destination = output_dir.resolve()
    repository = REPO_ROOT.resolve()
    if destination == repository or repository in destination.parents:
        raise PapilaDatasetError(
            f"refusing to write fundus visualizations inside the git repository: "
            f"{destination}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Extracted PAPILA directory containing FundusImages and ClinicalData",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory outside this git repository where PNG files are written",
    )
    args = parser.parse_args()
    dataset = load_papila(args.dataset_root)
    selected = select_one_per_diagnosis(dataset)
    written = draw_records(dataset, args.output_dir)
    print(f"records={len(dataset.records)}")
    print(f"ignored_duplicate_contours={len(dataset.ignored_contour_files)}")
    for record, path in zip(selected, written):
        print(
            f"selected {record.diagnosis_name} {record.image_id} "
            f"{record.eye_side} {record.width}x{record.height} -> {path}"
        )
    print("coordinate_convention=pending_visual_check")


if __name__ == "__main__":
    main()
