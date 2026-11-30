"""Smoke-test the U-Net baseline on two development rows.

This does not run a full epoch and does not upload data. Kaggle GPU
instructions are in ``docs/EXPERIMENTS.md``. Do not install
``requirements-cpu.txt`` on Kaggle.

    .\\.venv\\Scripts\\python.exe scripts\\train_unet.py ^
        --papila-root <PAPILA root> ^
        --chaksu-root <Chaksu parquet directory> ^
        --output-dir <directory outside git or results/local>
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.segmentation_dataset import (  # noqa: E402
    SegmentationDataset,
    collate_examples,
    require_role,
)
from models.unet import UNet, count_parameters  # noqa: E402
from training.loop import run_epoch, set_seed  # noqa: E402


def smoke_rows(rows: list[dict], fold: int) -> list[dict]:
    """One segmentation-only PAPILA eye and one auxiliary Chákṣu image."""
    papila = next(
        row for row in rows if row["dataset"] == "papila" and row["partition"] == "segmentation_only"
    )
    chaksu = next(
        row for row in rows if row["dataset"] == "chaksu" and row["partition"] == "chaksu_auxiliary"
    )
    chosen = [papila, chaksu]
    for row in chosen:
        require_role(row, fold, "train")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--papila-root", type=Path, required=True)
    parser.add_argument("--chaksu-root", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, default=REPO_ROOT / "results" / "local" / "unified_splits.csv")
    parser.add_argument("--manifest-csv", type=Path, default=REPO_ROOT / "results" / "local" / "unified_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "local" / "unet_smoke")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    with args.split_csv.open(encoding="utf-8", newline="") as handle:
        splits = list(csv.DictReader(handle))
    with args.manifest_csv.open(encoding="utf-8", newline="") as handle:
        manifest = {(row["dataset"], row["image_id"]): row for row in csv.DictReader(handle)}
    selected = []
    for row in smoke_rows(splits, args.fold):
        merged = dict(row)
        merged["locator"] = manifest[(row["dataset"], row["image_id"])]["locator"]
        selected.append(merged)
    set_seed(args.seed)
    dataset = SegmentationDataset(
        selected,
        "train",
        args.fold,
        args.papila_root,
        args.chaksu_root,
        training=True,
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_examples)
    model = UNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = run_epoch(model, loader, torch.device("cpu"), optimizer, max_steps=args.max_steps)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"parameters={count_parameters(model)}")
    print(f"steps={int(scores['steps'])}")
    print(f"loss={scores['loss']:.6f}")
    print(f"data_seconds={scores['data_seconds']:.3f}")
    print(f"compute_seconds={scores['compute_seconds']:.3f}")
    print(f"containment_violations={int(scores['containment_violations'])}")
    print(f"clip_pixels={int(scores['clip_pixels'])}")
    print(f"disappeared_masks={int(scores['disappeared_masks'])}")
    print(f"empty_disc_targets={int(scores['empty_disc_targets'])}")
    print(f"empty_cup_targets={int(scores['empty_cup_targets'])}")


if __name__ == "__main__":
    main()
