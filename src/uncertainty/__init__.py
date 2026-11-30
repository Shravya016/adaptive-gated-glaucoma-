"""Segmentation uncertainty for a future adaptive gate.

Predictive entropy, stochastic mutual information, and anatomical validity
are separate. This package does not implement the gate.
"""

from .aggregation import ImageUncertainty, per_image_uncertainty
from .estimation import UncertaintyError, binary_entropy, monte_carlo_probabilities

__all__ = [
    "ImageUncertainty",
    "UncertaintyError",
    "binary_entropy",
    "monte_carlo_probabilities",
    "per_image_uncertainty",
]
