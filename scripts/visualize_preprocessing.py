"""Draw six before-and-after segmentation previews.

Records are taken only from classifier development, segmentation-only, and
Chákṣu auxiliary rows. Calibration, threshold selection, the locked final
test, and excluded duplicate rows are refused. Figures are written only
outside this repository.

    .\\.venv\\Scripts\\python.exe scripts\\visualize_preprocessing.py ^
        --papila-root <PAPILA root> ^
        --chaksu-root <Chaksu parquet directory> ^
        --output-dir <directory outside this repository>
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
from matplotlib.patches import Rectangle
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.chaksu import load_chaksu, read_image, read_masks  # noqa: E402
from data.mask_utils import contour_to_mask  # noqa: E402
from data.preprocess import (  # noqa: E402
    DEFAULT_CHAKSU_SEGMENTATION_TARGET,
    SegmentationPreprocessConfig,
    preprocess_segmentation,
    require_development_record,
)


def _outside_repository(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(REPO_ROOT.resolve())
    except ValueError:
        return resolved
    raise SystemExit(f"{resolved} is inside the git repository. Choose a directory outside it.")


def _read_table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _select(splits: list[dict], manifest: dict[tuple[str, str], dict]) -> list[dict]:
    def first(predicate):
        matches = [row for row in splits if predicate(row)]
        if not matches:
            raise SystemExit("no development record matched a required preview category")
        matches.sort(key=lambda row: row["image_id"])
        chosen = matches[0]
        require_development_record(chosen["partition"])
        return chosen

    papila_healthy = first(
        lambda row: row["dataset"] == "papila"
        and row["partition"] == "classifier_development"
        and row["clinical_diagnosis"] == "healthy"
    )
    papila_glaucoma = first(
        lambda row: row["dataset"] == "papila"
        and row["partition"] == "classifier_development"
        and row["clinical_diagnosis"] == "glaucoma"
    )
    papila_suspect = first(
        lambda row: row["dataset"] == "papila"
        and row["partition"] == "segmentation_only"
        and row["clinical_diagnosis"] == "suspect"
    )
    def chaksu_camera(camera):
        return first(
            lambda row: row["dataset"] == "chaksu"
            and row["partition"] == "chaksu_auxiliary"
            and manifest[(row["dataset"], row["image_id"])]["camera"] == camera
        )
    return [
        papila_healthy,
        papila_glaucoma,
        papila_suspect,
        chaksu_camera("Bosch"),
        chaksu_camera("Forus"),
        chaksu_camera("Remidio"),
    ]


def _papila(root: Path, image_id: str):
    with Image.open(root / "FundusImages" / f"{image_id}.jpg") as handle:
        image = np.asarray(handle.convert("RGB"))
    height, width = image.shape[:2]
    masks = {}
    for structure in ("disc", "cup"):
        for expert in ("exp1", "exp2"):
            points = np.loadtxt(
                root / "ExpertsSegmentations" / "Contours" / f"{image_id}_{structure}_{expert}.txt",
                dtype=np.float64,
            )
            masks[f"{structure}_{expert}"] = contour_to_mask(points, height, width)
    return image, masks


def _overlay(image: np.ndarray, masks: dict[str, np.ndarray], names: list[tuple[str, tuple[int, int, int]]]) -> np.ndarray:
    canvas = image.astype(np.float32)
    if canvas.max() <= 1.5:
        canvas = canvas * 255.0
    out = canvas.copy()
    for name, color in names:
        if name not in masks:
            continue
        region = masks[name] > 0
        if not np.any(region):
            continue
        painted = out[region]
        colour = np.asarray(color, dtype=np.float32)
        out[region] = painted * 0.55 + colour * 0.45
    return np.clip(out, 0, 255).astype(np.uint8)


PAPILA_COLOURS = [
    ("disc_exp1", (0, 114, 178)),
    ("cup_exp1", (230, 159, 0)),
    ("disc_exp2", (0, 158, 115)),
    ("cup_exp2", (204, 121, 167)),
]
CHAKSU_COLOURS = [
    ("staple_disc", (0, 114, 178)),
    ("staple_cup", (230, 159, 0)),
]


def _draw(path: Path, original, original_masks, result, colours, title: str) -> None:
    mapping = result.mapping
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    axes[0].imshow(_overlay(original, original_masks, colours))
    axes[0].add_patch(
        Rectangle(
            (mapping.crop_x0, mapping.crop_y0),
            mapping.crop_width,
            mapping.crop_height,
            fill=False,
            edgecolor="#FFD700",
            linewidth=1.2,
        )
    )
    axes[0].set_title("Original, masks, and crop")
    axes[1].imshow(_overlay(result.image, result.masks, colours))
    axes[1].set_title(f"{mapping.output_size} canvas")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(title, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _title(row, manifest_row, result, seconds: float) -> str:
    reports = ", ".join(
        f"{item.name}: outside {item.pixels_outside_field}, out {item.output_positive}"
        + (" DISAPPEARED" if item.disappeared else "")
        for item in result.mask_reports
        if item.pixels_outside_field or item.disappeared
    )
    if not reports:
        reports = "no mask pixels outside the field and no mask disappeared"
    camera = manifest_row.get("camera", "")
    return (
        f"{row['dataset']} {row['image_id']} {row['partition']} {camera}\n"
        f"field {result.mapping.field_detection} {result.mapping.fallback_reason}; "
        f"clinical {result.clinical_laterality}; augmented {result.augmented_laterality}; "
        f"{seconds:.3f}s\n{reports}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--papila-root", type=Path, required=True)
    parser.add_argument("--chaksu-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, default=REPO_ROOT / "results" / "local" / "unified_splits.csv")
    parser.add_argument("--manifest-csv", type=Path, default=REPO_ROOT / "results" / "local" / "unified_manifest.csv")
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    output_dir = _outside_repository(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = _read_table(args.split_csv)
    manifest = {
        (row["dataset"], row["image_id"]): row
        for row in _read_table(args.manifest_csv)
    }
    selected = _select(splits, manifest)
    chaksu = load_chaksu(args.chaksu_root)
    config = SegmentationPreprocessConfig(size=args.size)
    written = []
    preprocess_seconds = 0.0
    for index, row in enumerate(selected, start=1):
        if row["dataset"] == "papila":
            image, masks = _papila(args.papila_root, row["image_id"])
            colours = PAPILA_COLOURS
            laterality = row["laterality"]
        else:
            image = read_image(chaksu, row["image_id"])
            masks = read_masks(chaksu, row["image_id"])
            colours = CHAKSU_COLOURS
            laterality = "unknown"
        started = time.perf_counter()
        result = preprocess_segmentation(
            image, masks, clinical_laterality=laterality, config=config
        )
        elapsed = time.perf_counter() - started
        preprocess_seconds += elapsed
        filename = (
            f"{index:02d}_{row['dataset']}_{row['image_id']}_{row['partition']}.png"
        )
        path = output_dir / filename
        manifest_row = manifest[(row["dataset"], row["image_id"])]
        _draw(path, image, masks, result, colours, _title(row, manifest_row, result, elapsed))
        written.append(
            {
                "path": str(path),
                "dataset": row["dataset"],
                "image_id": row["image_id"],
                "partition": row["partition"],
                "camera": manifest_row.get("camera", ""),
                "seconds": round(elapsed, 6),
                "field_detection": result.mapping.field_detection,
                "fallback_reason": result.mapping.fallback_reason,
                "crop": [
                    result.mapping.crop_x0,
                    result.mapping.crop_y0,
                    result.mapping.crop_width,
                    result.mapping.crop_height,
                ],
                "resized": [result.mapping.resized_width, result.mapping.resized_height],
                "pad": [result.mapping.pad_left, result.mapping.pad_top],
                "mask_reports": [item.__dict__ for item in result.mask_reports],
                "chaksu_default_target": DEFAULT_CHAKSU_SEGMENTATION_TARGET
                if row["dataset"] == "chaksu"
                else "",
            }
        )
    report = {
        "preprocess_seconds": round(preprocess_seconds, 6),
        "n_images": len(written),
        "size": args.size,
        "images": written,
    }
    report_path = output_dir / "preview_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"preprocess_seconds={preprocess_seconds:.3f}")
    print(f"report={report_path}")
    for item in written:
        print(item["path"])


if __name__ == "__main__":
    main()
