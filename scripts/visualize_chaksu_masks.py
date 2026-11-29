"""Draw six Chákṣu screening examples.

Selection is deterministic: for each camera and each screening label, the
first image id in alphabetical order. The masks are the stored STAPLE
disc and cup. They are not clipped. This script does not repeat the
full-dataset validation. That check is ``scripts/validate_chaksu.py``.

Figures are written only outside this repository::

    .\\.venv\\Scripts\\python.exe scripts\\visualize_chaksu_masks.py ^
        --dataset-root <Chaksu parquet directory> ^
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.chaksu import (  # noqa: E402
    ChaksuDataset,
    ChaksuError,
    load_chaksu,
    read_image,
    read_masks,
)

CAMERAS = ("Bosch", "Forus", "Remidio")
LABELS = ("normal", "glaucoma_suspect")


def select_six(dataset: ChaksuDataset):
    chosen = []
    missing = []
    ordered = sorted(dataset.records, key=lambda item: item.image_id)
    for camera in CAMERAS:
        for label in LABELS:
            match = next(
                (
                    item
                    for item in ordered
                    if item.camera == camera and item.screening_label == label
                ),
                None,
            )
            if match is None:
                missing.append(f"{camera} {label}")
            else:
                chosen.append(match)
    if missing:
        raise ChaksuError("missing an example for: " + ", ".join(missing))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    _refuse_repository_output(args.output_dir)
    print("indexing scalar columns", flush=True)
    dataset = load_chaksu(args.dataset_root)
    print(f"indexed {len(dataset.records)} records", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for record in select_six(dataset):
        destination = args.output_dir / (
            f"chaksu_{record.camera}_{record.screening_label}_{record.image_id}.png"
        )
        _draw(dataset, record, destination)
        print(f"wrote {destination}")
    print("chaksu_figures=pending_visual_check")


def _draw(dataset, record, destination: Path) -> None:
    image = read_image(dataset, record.image_id)
    masks = read_masks(dataset, record.image_id)
    disc = masks["staple_disc"]
    cup = masks["staple_cup"]
    label = masks["staple_label"]
    figure, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    axes[0, 0].imshow(image, interpolation="nearest")
    axes[0, 0].set_title("Original fundus")
    axes[0, 1].imshow(disc, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[0, 1].set_title("STAPLE disc mask")
    axes[0, 2].imshow(cup, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[0, 2].set_title("STAPLE cup mask")
    _show_label(axes[1, 0], label)
    axes[1, 0].set_title("STAPLE label map")
    _show_overlay(axes[1, 1], image, disc, cup)
    axes[1, 1].set_title("Overlay")
    _show_overlay(axes[1, 2], image, disc, cup)
    _zoom(axes[1, 2], disc)
    axes[1, 2].set_title("Zoomed optic nerve head")
    for axis in axes.ravel():
        axis.set_xlabel("x (pixels)")
        axis.set_ylabel("y (pixels)")
        axis.set_aspect("equal")
    outside = int(np.count_nonzero((cup > 127) & ~(disc > 127)))
    figure.suptitle(
        f"{record.image_id}  {record.camera}  {record.screening_label}  "
        f"{record.width}x{record.height}  eye unknown\n"
        f"Published source split: {record.source_split}. "
        f"Patient group: {record.patient_group or 'unavailable'}. "
        f"Cup pixels outside disc: {outside}. Masks were not edited.",
        fontsize=11,
    )
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def _show_label(axis, label: np.ndarray) -> None:
    rgb = np.zeros((*label.shape, 3), dtype=np.float32)
    rgb[label == 1] = (0.2, 0.45, 0.85)
    rgb[label == 2] = (0.95, 0.75, 0.15)
    axis.imshow(rgb, interpolation="nearest")


def _show_overlay(axis, image, disc, cup) -> None:
    painted = image.astype(np.float32)
    disc_fg = disc > 127
    cup_fg = cup > 127
    painted[disc_fg] = 0.65 * painted[disc_fg] + 0.35 * np.array([0, 140, 255], dtype=np.float32)
    painted[cup_fg] = 0.65 * painted[cup_fg] + 0.35 * np.array([255, 180, 0], dtype=np.float32)
    outside = cup_fg & ~disc_fg
    painted[outside] = 0.55 * painted[outside] + 0.45 * np.array([255, 40, 40], dtype=np.float32)
    axis.imshow(np.clip(painted, 0, 255).astype(np.uint8), interpolation="nearest")


def _zoom(axis, disc: np.ndarray) -> None:
    foreground = np.argwhere(disc > 127)
    if len(foreground) == 0:
        return
    y0, x0 = foreground.min(axis=0)
    y1, x1 = foreground.max(axis=0)
    pad_y = max(20, int(0.2 * (y1 - y0 + 1)))
    pad_x = max(20, int(0.2 * (x1 - x0 + 1)))
    axis.set_xlim(max(0, x0 - pad_x), min(disc.shape[1] - 1, x1 + pad_x))
    axis.set_ylim(min(disc.shape[0] - 1, y1 + pad_y), max(0, y0 - pad_y))


def _refuse_repository_output(output_dir: Path) -> None:
    destination = output_dir.resolve()
    repository = REPO_ROOT.resolve()
    if destination == repository or repository in destination.parents:
        raise ChaksuError(f"refusing to write previews inside the git repository: {destination}")


if __name__ == "__main__":
    main()
