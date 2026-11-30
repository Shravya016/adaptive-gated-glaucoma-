"""CPU-testable training loop for the U-Net baseline.

One call can take a limited number of steps. A full PAPILA/Chákṣu epoch is
not run by the tests. Data-loading time stops when the batch is in hand.
Compute time covers the device copy, forward, loss, backward, and optimiser
step. Mixed precision is enabled only on CUDA.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .losses import segmentation_loss
from .metrics import SegmentationMeter


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def use_cuda_amp(device: torch.device) -> bool:
    return device.type == "cuda"


def run_epoch(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_steps: int | None = None,
) -> dict[str, float]:
    """Train or evaluate. ``optimizer`` set means training."""
    training = optimizer is not None
    model.train(training)
    meter = SegmentationMeter()
    loss_total = 0.0
    weight_total = 0.0
    data_seconds = 0.0
    compute_seconds = 0.0
    steps = 0
    scaler = torch.amp.GradScaler("cuda") if training and use_cuda_amp(device) else None
    iterator = iter(loader)
    started_fetch = time.perf_counter()
    while max_steps is None or steps < max_steps:
        try:
            batch = next(iterator)
        except StopIteration:
            break
        data_seconds += time.perf_counter() - started_fetch
        compute_started = time.perf_counter()
        images = batch["image"].to(device, non_blocking=False)
        targets = batch["targets"].to(device)
        weights = batch["weights"].to(device)
        with torch.autocast(device_type=device.type, enabled=use_cuda_amp(device)):
            logits = model(images)
            loss = segmentation_loss(logits, targets, weights)
        if training:
            optimizer.zero_grad(set_to_none=True)
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        batch_weight = float(weights.sum())
        loss_total += float(loss.detach()) * batch_weight
        weight_total += batch_weight
        meter.update(
            logits,
            targets,
            weights,
            batch["clip_pixels"],
            batch["disappeared_masks"],
            batch["empty_targets"],
        )
        compute_seconds += time.perf_counter() - compute_started
        steps += 1
        started_fetch = time.perf_counter()
    scores = meter.compute()
    scores["loss"] = loss_total / weight_total if weight_total else float("nan")
    scores["data_seconds"] = data_seconds
    scores["compute_seconds"] = compute_seconds
    scores["steps"] = float(steps)
    return scores


def update_early_stopping(state: dict, score: float, min_delta: float, patience: int) -> dict:
    """Higher validation Dice is better. The counters are returned for the checkpoint."""
    if score > float(state["best_score"]) + min_delta:
        state["best_score"] = float(score)
        state["epochs_without_improvement"] = 0
        state["improved"] = True
    else:
        state["epochs_without_improvement"] = int(state["epochs_without_improvement"]) + 1
        state["improved"] = False
    state["stop"] = int(state["epochs_without_improvement"]) >= patience
    return state


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    restore_rng_state(payload["rng"])
    return payload


def save_loss_curve(history: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(epochs, [row["train_loss"] for row in history], label="Train")
    axis.plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def fit(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epochs: int,
    patience: int,
    min_delta: float,
    checkpoint_path: Path,
    curve_path: Path | None = None,
    max_steps: int | None = None,
    resume: dict | None = None,
) -> dict:
    """Run epoch-sized passes over the given loaders.

    ``max_steps`` limits each pass. The synthetic tests use it so they do
    not walk a real dataset. Early stopping, history, and RNG state are
    stored in the checkpoint.
    """
    history = [] if resume is None else list(resume["history"])
    state = {
        "best_score": -float("inf") if resume is None else resume["best_score"],
        "epochs_without_improvement": 0 if resume is None else resume["epochs_without_improvement"],
        "best_epoch": None if resume is None else resume["best_epoch"],
    }
    start_epoch = 0 if resume is None else int(resume["epoch"]) + 1
    if resume is None or resume.get("best_model") is None:
        best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    else:
        best_weights = {name: tensor.detach().cpu().clone() for name, tensor in resume["best_model"].items()}
    stopped_early = False
    for epoch in range(start_epoch, epochs):
        train_scores = run_epoch(model, train_loader, device, optimizer, max_steps=max_steps)
        validation = run_epoch(model, val_loader, device, optimizer=None, max_steps=max_steps)
        selection = 0.5 * (validation["disc_dice"] + validation["cup_dice"])
        update_early_stopping(state, selection, min_delta, patience)
        if state["improved"]:
            state["best_epoch"] = epoch
            best_weights = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        row = {
            "epoch": epoch,
            "train_loss": train_scores["loss"],
            "val_loss": validation["loss"],
            "val_disc_dice": validation["disc_dice"],
            "val_cup_dice": validation["cup_dice"],
            "val_disc_iou": validation["disc_iou"],
            "val_cup_iou": validation["cup_iou"],
            "empty_disc_targets": validation["empty_disc_targets"],
            "empty_cup_targets": validation["empty_cup_targets"],
            "clip_pixels": validation["clip_pixels"],
            "disappeared_masks": validation["disappeared_masks"],
            "containment_violations": validation["containment_violations"],
            "data_seconds": train_scores["data_seconds"] + validation["data_seconds"],
            "compute_seconds": train_scores["compute_seconds"] + validation["compute_seconds"],
            "selection_score": selection,
        }
        history.append(row)
        payload = _payload(model, optimizer, epoch, state, history, stopped_early=state["stop"])
        payload["best_model"] = best_weights
        save_checkpoint(checkpoint_path, payload)
        if state["stop"]:
            stopped_early = True
            break
    if curve_path is not None and history:
        save_loss_curve(history, curve_path)
    model.load_state_dict(best_weights)
    return {"history": history, "stopped_early": stopped_early, "best_score": state["best_score"]}


def _payload(model, optimizer, epoch, state, history, stopped_early: bool) -> dict:
    return {
        "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_score": state["best_score"],
        "best_epoch": state["best_epoch"],
        "epochs_without_improvement": state["epochs_without_improvement"],
        "history": history,
        "rng": capture_rng_state(),
        "stopped_early": stopped_early,
    }
