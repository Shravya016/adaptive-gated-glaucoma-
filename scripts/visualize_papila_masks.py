"""Draw PAPILA binary masks for both eyes and all three diagnosis classes.

Selection is deterministic and uses the loader's record order: patient id
ascending, right eye (OD) before left eye (OS). For each of healthy,
glaucoma, and suspect, the first right eye and the first left eye are drawn.

Masks are produced by ``skimage.draw.polygon`` at the photograph's original
size. Expert masks are not merged. Cup pixels outside that expert's disc
stay visible in a separate display colour; the binary masks are not edited.

Figures are written only outside this git repository::

    .\\.venv\\Scripts\\python.exe scripts\\visualize_papila_masks.py ^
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

from data.mask_utils import (  # noqa: E402
    cup_pixels_outside_disc,
    dice_coefficient,
    masks_for_eye,
    validate_dataset_masks,
)
from data.papila import (  # noqa: E402
    DIAGNOSIS_NAMES,
    EyeRecord,
    PapilaDataset,
    PapilaDatasetError,
    closed_polyline,
    load_papila,
)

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


def select_both_eyes_per_class(dataset: PapilaDataset) -> list[EyeRecord]:
    """Return six records: OD and OS for healthy, glaucoma, and suspect."""
    selected: dict[tuple[int, str], EyeRecord] = {}
    for record in dataset.records:
        selected.setdefault((record.diagnosis_code, record.laterality), record)
    chosen = []
    missing = []
    for code in (0, 1, 2):
        for laterality in ("OD", "OS"):
            record = selected.get((code, laterality))
            if record is None:
                missing.append(f"{DIAGNOSIS_NAMES[code]} {laterality}")
            else:
                chosen.append(record)
    if missing:
        raise PapilaDatasetError("missing an example eye for: " + ", ".join(missing))
    return chosen


def draw_mask_figures(dataset: PapilaDataset, output_dir: Path) -> list[Path]:
    _refuse_repository_output(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for record in select_both_eyes_per_class(dataset):
        destination = output_dir / (
            f"papila_masks_{record.image_id}_{record.diagnosis_name}.png"
        )
        _draw_record(record, destination)
        written.append(destination)
    return written


def _draw_record(record: EyeRecord, destination: Path) -> None:
    fundus = np.asarray(Image.open(record.image_path).convert("RGB"))
    eye = masks_for_eye(record)
    figure, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)

    axes[0, 0].imshow(fundus, interpolation="nearest")
    axes[0, 0].set_title("Original fundus")

    axes[0, 1].imshow(fundus, interpolation="nearest")
    _plot_contours(axes[0, 1], record, ("exp1", "exp2"))
    axes[0, 1].legend(handles=_legend(("exp1", "exp2")), loc="upper right", fontsize=7)
    axes[0, 1].set_title("Expert contours")

    _show_binary(axes[0, 2], eye.disc_exp1, eye.disc_exp2, "Disc masks")
    _show_binary(axes[1, 0], eye.cup_exp1, eye.cup_exp2, "Cup masks")
    _show_label(axes[1, 1], eye.disc_exp1, eye.cup_exp1, "Expert 1 anatomical view")
    _show_overlay(axes[1, 2], fundus, eye.disc_exp1, eye.cup_exp1, "Expert 1 overlay")
    _show_overlay(axes[2, 0], fundus, eye.disc_exp1, eye.cup_exp1, "Zoomed optic nerve head")
    _zoom(axes[2, 0], record)
    _show_overlay(axes[2, 1], fundus, eye.disc_exp2, eye.cup_exp2, "Expert 2 overlay")
    _show_comparison(axes[2, 2], eye)

    for axis in axes.ravel():
        axis.set_xlabel("x (pixels)")
        axis.set_ylabel("y (pixels)")
        axis.set_aspect("equal")

    outside_1 = cup_pixels_outside_disc(eye.disc_exp1, eye.cup_exp1)
    outside_2 = cup_pixels_outside_disc(eye.disc_exp2, eye.cup_exp2)
    disc_dice = dice_coefficient(eye.disc_exp1, eye.disc_exp2)
    cup_dice = dice_coefficient(eye.cup_exp1, eye.cup_exp2)
    figure.suptitle(
        f"{record.image_id}  {record.eye_side} eye  "
        f"{record.diagnosis_name} (code {record.diagnosis_code})\n"
        f"Original {record.width}x{record.height}. "
        f"Disc Dice {disc_dice:.3f}, cup Dice {cup_dice:.3f}. "
        f"Cup pixels outside disc: expert 1 = {outside_1}, expert 2 = {outside_2}. "
        "Masks were not clipped.",
        fontsize=11,
    )
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def _plot_contours(axis, record: EyeRecord, experts: tuple[str, ...]) -> None:
    for expert in experts:
        for structure in ("disc", "cup"):
            points = closed_polyline(record.contour(structure, expert))
            axis.plot(
                points[:, 0],
                points[:, 1],
                color=COLORS[(structure, expert)],
                linewidth=1.4,
            )


def _legend(experts: tuple[str, ...]) -> list[Line2D]:
    handles = []
    for expert in experts:
        for structure in ("disc", "cup"):
            key = (structure, expert)
            handles.append(Line2D([0], [0], color=COLORS[key], linewidth=2, label=LABELS[key]))
    return handles


def _show_binary(axis, expert_1: np.ndarray, expert_2: np.ndarray, title: str) -> None:
    """Show both binary masks without merging them: blue expert 1, green expert 2."""
    rgb = np.zeros((*expert_1.shape, 3), dtype=np.float32)
    rgb[expert_1 == 1, 2] = 1.0
    rgb[expert_2 == 1, 1] = 1.0
    axis.imshow(rgb, interpolation="nearest")
    axis.set_title(title + " (blue exp1, green exp2)")


def _show_label(axis, disc: np.ndarray, cup: np.ndarray, title: str) -> None:
    """Display label only. Cup pixels outside the disc stay visible and are not removed."""
    label = np.zeros((*disc.shape, 3), dtype=np.float32)
    label[disc == 1] = (0.2, 0.45, 0.85)
    label[cup == 1] = (0.95, 0.75, 0.15)
    label[(cup == 1) & (disc == 0)] = (0.9, 0.15, 0.15)
    axis.imshow(label, interpolation="nearest")
    axis.set_title(title + " (red = cup outside disc)")


def _show_overlay(axis, fundus: np.ndarray, disc: np.ndarray, cup: np.ndarray, title: str) -> None:
    image = fundus.astype(np.float32)
    painted = image.copy()
    painted[disc == 1] = 0.65 * image[disc == 1] + 0.35 * np.array([0, 140, 255], dtype=np.float32)
    painted[cup == 1] = 0.65 * image[cup == 1] + 0.35 * np.array([255, 180, 0], dtype=np.float32)
    painted[(cup == 1) & (disc == 0)] = (
        0.55 * image[(cup == 1) & (disc == 0)]
        + 0.45 * np.array([255, 40, 40], dtype=np.float32)
    )
    axis.imshow(np.clip(painted, 0, 255).astype(np.uint8), interpolation="nearest")
    axis.set_title(title)


def _show_comparison(axis, eye) -> None:
    both = np.zeros((eye.height, eye.width), dtype=np.float32)
    both[eye.disc_exp1 == 1] += 1
    both[eye.disc_exp2 == 1] += 2
    axis.imshow(both, interpolation="nearest", cmap="viridis", vmin=0, vmax=3)
    axis.set_title("Disc overlap (1 exp1, 2 exp2, 3 both)")


def _zoom(axis, record: EyeRecord) -> None:
    points = np.vstack([item.points for item in record.contours])
    pad_x = max(30.0, 0.20 * float(points[:, 0].max() - points[:, 0].min()))
    pad_y = max(30.0, 0.20 * float(points[:, 1].max() - points[:, 1].min()))
    x0 = max(0.0, float(points[:, 0].min()) - pad_x)
    x1 = min(record.width - 1.0, float(points[:, 0].max()) + pad_x)
    y0 = max(0.0, float(points[:, 1].min()) - pad_y)
    y1 = min(record.height - 1.0, float(points[:, 1].max()) + pad_y)
    axis.set_xlim(x0, x1)
    axis.set_ylim(y1, y0)


def _refuse_repository_output(output_dir: Path) -> None:
    destination = output_dir.resolve()
    repository = REPO_ROOT.resolve()
    if destination == repository or repository in destination.parents:
        raise PapilaDatasetError(
            f"refusing to write fundus visualizations inside the git repository: {destination}"
        )


def _print_report(report) -> None:
    print(f"eyes={report.n_eyes}")
    print(f"masks={report.n_masks}")
    print(f"empty_masks={len(report.empty)}")
    print(f"self_intersecting_contours={len(report.self_intersections)}")
    print(f"eyes_with_cup_outside_disc={len({issue.image_id for issue in report.cup_outside_disc})}")
    print(f"cup_outside_disc_expert_masks={len(report.cup_outside_disc)}")
    outside_pixels = sum(issue.count for issue in report.cup_outside_disc)
    print(f"cup_outside_disc_pixels={outside_pixels}")
    for key in (("disc", "exp1"), ("disc", "exp2"), ("cup", "exp1"), ("cup", "exp2")):
        structure, expert = key
        print(
            f"area_{structure}_{expert} "
            f"min={report.area_min[key]} median={report.area_median[key]:.1f} "
            f"mean={report.area_mean[key]:.1f} max={report.area_max[key]}"
        )
    for name, values in (("disc", report.dice_disc), ("cup", report.dice_cup)):
        array = np.asarray(values, dtype=np.float64)
        below_disc = int(np.sum(array < 0.8)) if name == "disc" else int(np.sum(array < 0.7))
        threshold = 0.8 if name == "disc" else 0.7
        print(
            f"dice_{name} n={array.size} min={array.min():.4f} median={np.median(array):.4f} "
            f"mean={array.mean():.4f} max={array.max():.4f} "
            f"below_{threshold}={below_disc}"
        )
    print(f"undefined_dice_disc={report.undefined_dice_disc}")
    print(f"undefined_dice_cup={report.undefined_dice_cup}")
    print(f"seconds={report.seconds:.2f}")
    bytes_if_saved = report.n_masks * 2576 * 1934
    print(f"uncompressed_uint8_bytes_if_all_masks_saved={bytes_if_saved}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_papila(args.dataset_root)
    report = validate_dataset_masks(dataset)
    _print_report(report)
    for issue in report.cup_outside_disc:
        print(f"cup_outside {issue.image_id} {issue.expert} pixels={issue.count}")
    for issue in report.self_intersections:
        print(f"self_intersection {issue.image_id} {issue.structure} {issue.expert}")
    for issue in report.empty:
        print(f"empty_mask {issue.image_id} {issue.structure} {issue.expert}")
    written = draw_mask_figures(dataset, args.output_dir)
    for path in written:
        print(f"wrote {path}")
    print("mask_figures=pending_visual_check")


if __name__ == "__main__":
    main()
