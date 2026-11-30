"""Binary predictive entropy and Monte Carlo dropout inference.

Normalized entropy of a probability ``p`` is

    H(p) = -[p log(p) + (1 - p) log(1 - p)] / log(2)

with the natural logarithm. The limits at 0 and 1 are 0. Values outside
``[0, 1]``, and NaN or infinity, are rejected. They are not clipped.

For stochastic probabilities ``p_1, ..., p_T``, the mean map is the
predictive probability. Population variance is the mean squared deviation
from that map. Its maximum is 1/4, so a unit-interval score would divide
by 1/4. That normalized variance is reported and is not part of the
default per-image score.

Predictive entropy is ``H(mean p)``. Expected entropy is the mean of
``H(p_t)``. Mutual information is their difference. Expected entropy is
used as an aleatoric proxy and mutual information as an epistemic proxy,
following Kendall and Gal, NeurIPS 2017, and the dropout approximation of
Gal and Ghahramani, ICML 2016. Identical samples make mutual information
zero. That is not evidence that a model has low epistemic uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

FLOAT_TOLERANCE = 1e-8
VARIANCE_UPPER_BOUND = 0.25

_DROPOUT_TYPES = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.FeatureAlphaDropout,
)


class UncertaintyError(ValueError):
    """A probability or a stochastic sample cannot be scored as specified."""


def binary_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Return normalized entropy with the same shape as ``probabilities``."""
    values = _require_probabilities(probabilities)
    entropy = np.zeros(values.shape, dtype=np.float64)
    interior = (values > 0.0) & (values < 1.0)
    probability = values[interior]
    entropy[interior] = -(
        probability * np.log(probability) + (1.0 - probability) * np.log(1.0 - probability)
    ) / np.log(2.0)
    return _correct_unit_interval(entropy)


def stochastic_decomposition(samples: np.ndarray) -> dict[str, np.ndarray | bool | int]:
    """Decompose a stack whose first axis is the stochastic pass."""
    stack = _require_probabilities(samples)
    if stack.ndim < 1 or stack.shape[0] < 1:
        raise UncertaintyError("stochastic samples need a pass axis")
    mean = np.mean(stack, axis=0)
    variance = np.mean((stack - mean) ** 2, axis=0)
    predictive = binary_entropy(mean)
    expected = np.mean(np.stack([binary_entropy(stack[index]) for index in range(stack.shape[0])]), axis=0)
    mutual = _correct_unit_interval(predictive - expected)
    identical = bool(np.allclose(stack, stack[0]))
    return {
        "mean": mean,
        "variance": variance,
        "normalized_variance": variance / VARIANCE_UPPER_BOUND,
        "predictive_entropy": predictive,
        "expected_entropy": expected,
        "mutual_information": mutual,
        "identical_predictions": identical,
        "passes": int(stack.shape[0]),
        "epistemic_estimable": bool(stack.shape[0] >= 2 and not identical),
    }


def active_dropout_modules(model: nn.Module) -> list[nn.Module]:
    """Dropout modules whose drop probability is greater than zero."""
    return [module for module in model.modules() if isinstance(module, _DROPOUT_TYPES) and float(module.p) > 0.0]


@dataclass(frozen=True)
class MonteCarloResult:
    """Stochastic probabilities, or an explicit statement that dropout is absent."""

    supported: bool
    reason: str
    probabilities: torch.Tensor | None


def monte_carlo_probabilities(
    model: nn.Module,
    inputs: torch.Tensor,
    passes: int = 8,
    probability_fn=None,
) -> MonteCarloResult:
    """Run dropout in train mode and leave every other module in eval mode.

    Batch normalization stays in evaluation because ``model.eval()`` is
    applied before dropout is switched on. The original training flags are
    restored on success and on exception. A model with no active dropout
    is not sampled repeatedly.
    """
    if passes < 1:
        raise UncertaintyError("the number of stochastic passes must be at least 1")
    active = active_dropout_modules(model)
    states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        for module in active:
            module.train()
        if not active:
            return MonteCarloResult(False, "no_active_dropout", None)
        predict = probability_fn or (lambda module, batch: torch.sigmoid(module(batch)))
        outputs = []
        with torch.no_grad():
            for _ in range(passes):
                outputs.append(predict(model, inputs).detach())
        return MonteCarloResult(True, "ok", torch.stack(outputs, dim=0))
    finally:
        for module, training in states:
            module.train(training)


def _require_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.size == 0:
        raise UncertaintyError("probability input is empty")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise UncertaintyError("probabilities must be finite and inside [0, 1]; they are not clipped")
    return values


def _correct_unit_interval(values: np.ndarray) -> np.ndarray:
    corrected = np.array(values, dtype=np.float64, copy=True)
    corrected[(corrected < 0.0) & (corrected >= -FLOAT_TOLERANCE)] = 0.0
    corrected[(corrected > 1.0) & (corrected <= 1.0 + FLOAT_TOLERANCE)] = 1.0
    if np.any(corrected < 0.0) or np.any(corrected > 1.0):
        raise UncertaintyError("a normalized uncertainty left [0, 1] by more than floating-point tolerance")
    return corrected
