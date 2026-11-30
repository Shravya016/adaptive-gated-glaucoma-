"""Synthetic checks for the U-Net baseline. No dataset image is decoded."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from models.unet import UNet, count_parameters, probabilities  # noqa: E402
from training.loop import (  # noqa: E402
    fit,
    load_checkpoint,
    restore_rng_state,
    run_epoch,
    save_checkpoint,
    set_seed,
    update_early_stopping,
    use_cuda_amp,
)
from training.losses import segmentation_loss  # noqa: E402
from training.metrics import SegmentationMeter  # noqa: E402


def _double_conv_parameters(in_channels: int, out_channels: int) -> int:
    return in_channels * out_channels * 9 + 2 * out_channels + out_channels * out_channels * 9 + 2 * out_channels


def _expected_parameters(widths=(32, 64, 128, 256)) -> int:
    total = _double_conv_parameters(3, widths[0])
    previous = widths[0]
    for width in widths[1:-1]:
        total += _double_conv_parameters(previous, width)
        previous = width
    total += _double_conv_parameters(previous, widths[-1])
    previous = widths[-1]
    for width in reversed(widths[:-1]):
        total += _double_conv_parameters(previous + width, width)
        previous = width
    return total + widths[0] * 2 + 2


class UNetTests(unittest.TestCase):
    def test_default_parameter_count_matches_the_hand_formula(self) -> None:
        model = UNet()
        self.assertEqual(count_parameters(model), _expected_parameters())
        self.assertEqual(count_parameters(model), 1948322)

    def test_forward_shape_and_probabilities(self) -> None:
        model = UNet(widths=(4, 8))
        logits = model(torch.zeros(2, 3, 16, 16))
        self.assertEqual(tuple(logits.shape), (2, 2, 16, 16))
        mapped = probabilities(logits)
        self.assertTrue(torch.all((mapped > 0) & (mapped < 1)))

    def test_hand_calculated_loss_and_equal_expert_weight(self) -> None:
        logits = torch.zeros(1, 2, 1, 1)
        target = torch.ones(1, 1, 2, 1, 1)
        single = segmentation_loss(logits, target, torch.tensor([[1.0]]))
        expected = math.log(2.0) + 0.2
        self.assertAlmostEqual(float(single), expected, places=6)
        paired_targets = target.expand(1, 2, 2, 1, 1).contiguous()
        paired = segmentation_loss(logits, paired_targets, torch.tensor([[0.5, 0.5]]))
        self.assertAlmostEqual(float(paired), float(single), places=6)

    def test_one_backward_step_changes_a_parameter(self) -> None:
        torch.manual_seed(20261129)
        model = UNet(widths=(4, 8))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        logits = model(torch.rand(2, 3, 16, 16))
        targets = torch.zeros(2, 2, 2, 16, 16)
        targets[:, 0] = 1
        loss = segmentation_loss(logits, targets, torch.tensor([[0.5, 0.5], [0.5, 0.5]]))
        self.assertTrue(math.isfinite(float(loss.detach())))
        loss.backward()
        optimizer.step()
        self.assertTrue(
            any(not torch.equal(old, parameter) for old, parameter in zip(before, model.parameters()))
        )

    def test_global_metric_is_not_the_mean_of_batch_scores(self) -> None:
        meter = SegmentationMeter()
        easy_logits = torch.full((1, 2, 1, 1), 10.0)
        easy_targets = torch.ones(1, 1, 2, 1, 1)
        meter.update(
            easy_logits,
            easy_targets,
            torch.tensor([[1.0]]),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1, 2),
        )
        hard_logits = torch.full((1, 2, 1, 3), -10.0)
        hard_targets = torch.ones(1, 1, 2, 1, 3)
        meter.update(
            hard_logits,
            hard_targets,
            torch.tensor([[1.0]]),
            torch.tensor([4]),
            torch.tensor([1]),
            torch.tensor([[2, 0]]),
        )
        scores = meter.compute()
        self.assertAlmostEqual(scores["disc_dice"], 0.4, places=6)
        self.assertNotAlmostEqual(scores["disc_dice"], 0.5, places=3)
        self.assertEqual(scores["clip_pixels"], 4)
        self.assertEqual(scores["disappeared_masks"], 1)
        self.assertEqual(scores["empty_disc_targets"], 2)
        self.assertEqual(scores["empty_cup_targets"], 0)

    def test_expert_half_weights_and_containment_are_separate(self) -> None:
        meter = SegmentationMeter()
        logits = torch.tensor([[[[10.0]], [[10.0]]]])
        targets = torch.zeros(1, 2, 2, 1, 1)
        targets[0, 0, 0] = 1
        targets[0, 0, 1] = 1
        meter.update(
            logits,
            targets,
            torch.tensor([[0.5, 0.5]]),
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor([[0, 1]]),
        )
        scores = meter.compute()
        # Expert 0 agrees and expert 1 does not. Each has weight 1/2.
        # I = 0.5, P = 1, G = 0.5, so Dice = 1 / 1.5.
        self.assertAlmostEqual(scores["disc_dice"], 2.0 / 3.0, places=6)
        self.assertEqual(scores["containment_violations"], 0)
        outside = SegmentationMeter()
        outside.update(
            torch.tensor([[[[-10.0]], [[10.0]]]]),
            torch.zeros(1, 1, 2, 1, 1),
            torch.tensor([[1.0]]),
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor([[1, 1]]),
        )
        self.assertEqual(outside.compute()["containment_violations"], 1)
        self.assertEqual(outside.compute()["empty_disc_targets"], 1)

    def test_checkpoint_restores_rng_history_and_early_stopping(self) -> None:
        set_seed(20261129)
        model = UNet(widths=(4, 8))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = _synthetic_batch()
        loader = [batch]
        directory = REPO_ROOT / "results" / "local" / "unet_unit"
        directory.mkdir(parents=True, exist_ok=True)
        checkpoint = directory / "tiny.pt"
        curve = directory / "loss.png"
        first = fit(
            model,
            loader,
            loader,
            optimizer,
            torch.device("cpu"),
            epochs=1,
            patience=2,
            min_delta=0.0,
            checkpoint_path=checkpoint,
            curve_path=curve,
        )
        self.assertEqual(len(first["history"]), 1)
        self.assertTrue(curve.is_file())
        state = update_early_stopping(
            {"best_score": 0.2, "epochs_without_improvement": 0},
            0.2,
            0.0,
            1,
        )
        self.assertTrue(state["stop"])
        payload = load_checkpoint(checkpoint, model, optimizer)
        self.assertEqual(payload["history"], first["history"])
        self.assertEqual(payload["epochs_without_improvement"], 0)
        restore_rng_state(payload["rng"])
        first_draw = torch.rand(2)
        restore_rng_state(payload["rng"])
        second_draw = torch.rand(2)
        self.assertTrue(torch.equal(first_draw, second_draw))
        self.assertFalse(use_cuda_amp(torch.device("cpu")))
        scores = run_epoch(model, loader, torch.device("cpu"), optimizer, max_steps=1)
        self.assertTrue(math.isfinite(scores["loss"]))
        self.assertGreaterEqual(scores["data_seconds"], 0)
        self.assertGreater(scores["compute_seconds"], 0)

    def test_resume_payload_keeps_the_best_weights(self) -> None:
        model = UNet(widths=(4, 8))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        path = REPO_ROOT / "results" / "local" / "unet_unit" / "resume.pt"
        fit(
            model,
            [_synthetic_batch()],
            [_synthetic_batch()],
            optimizer,
            torch.device("cpu"),
            epochs=1,
            patience=3,
            min_delta=0.0,
            checkpoint_path=path,
        )
        payload = load_checkpoint(path, model, optimizer)
        self.assertIn("best_model", payload)
        self.assertEqual(set(payload["best_model"]), set(model.state_dict()))


def _synthetic_batch():
    image = torch.rand(2, 3, 16, 16)
    targets = torch.zeros(2, 2, 2, 16, 16)
    targets[:, 0] = 1
    return {
        "image": image,
        "targets": targets,
        "weights": torch.tensor([[0.5, 0.5], [1.0, 0.0]]),
        "clip_pixels": torch.zeros(2, dtype=torch.int64),
        "disappeared_masks": torch.zeros(2, dtype=torch.int64),
        "empty_targets": torch.zeros(2, 2, dtype=torch.int64),
    }


class NumpyTorchTests(unittest.TestCase):
    def test_numpy_array_shares_memory_with_the_tensor(self) -> None:
        array = __import__("numpy").arange(6, dtype="float32")
        tensor = torch.from_numpy(array)
        tensor.add_(1)
        self.assertEqual(float(array[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
