"""Fixed ordinary neuron activities and centered Gaussian pilot teachers."""

import math

import torch
from torch import Tensor

from benchmarks.ml_gate.tasks import orthogonal, subrng
from leenef.activations import make_activation

GROUPS = ("square", "abs_neg", "abs_pos", "cos_low", "cos_high", "gauss_neg", "gauss_pos")
SIZES = (4, 5, 5, 5, 5, 5, 5)
FAMILIES = (
    "square",
    "abs",
    "wave",
    "bump",
    "mixed",
    "dense",
    "bend_between",
    "wave_between",
    "peak_between",
    "rotated",
)
DTYPE = torch.float64

_FEATURE_ACTIVATIONS = ("square", "abs", "abs", "cos_sin", "cos_sin", "gauss", "gauss")
_FEATURE_GAINS = (1.0, 1.0, 1.0, 1.25, 2.5, 2.0, 2.0)
_FEATURE_CENTERS = (0.0, -0.7, 0.7, 0.0, 0.0, -0.7, 0.7)
_ALIGNED_GROUPS = (
    ("square",),
    ("abs_neg", "abs_pos"),
    ("cos_low", "cos_high"),
    ("gauss_neg", "gauss_pos"),
    ("abs_neg", "cos_high", "gauss_pos"),
    GROUPS,
)
_BETWEEN_GROUPS = ("abs_neg", "cos_low", "gauss_neg")
_BETWEEN_ACTIVATIONS = ("abs", "cos_sin", "gauss")
_BETWEEN_GAINS = (1.0, 1.875, 2.0)


def _unit_encoders(seed: int, activation: str, size: int) -> Tensor:
    encoders = torch.randn(
        (size, 3), dtype=DTYPE, generator=subrng(seed, f"ordinary_encoders_{activation}")
    )
    return encoders / encoders.norm(dim=1, keepdim=True)


def _normal_mean(activation: str, gain: float, center: float) -> float:
    """Integrate the activation of gain * (Z - center) for standard normal Z."""
    if activation == "square":
        return gain**2 * (1 + center**2)
    if activation == "abs":
        return gain * (
            math.sqrt(2 / math.pi) * math.exp(-(center**2) / 2)
            + center * math.erf(center / math.sqrt(2))
        )
    if activation == "cos_sin":
        return math.exp(-(gain**2) / 2) * (math.cos(gain * center) - math.sin(gain * center))
    if activation == "gauss":
        scale = 1 + gain**2
        return math.exp(-((gain * center) ** 2) / (2 * scale)) / math.sqrt(scale)
    raise ValueError(f"Unsupported activation: {activation}")


class Population:
    """A seed-specific population and its ten deterministic clean targets."""

    def __init__(self, seed: int):
        encoders = {
            activation: _unit_encoders(seed, activation, size)
            for activation, size in zip(
                ("square", *_BETWEEN_ACTIVATIONS), (4, 5, 5, 5), strict=True
            )
        }
        self._feature_encoders = torch.cat(
            [encoders[activation] for activation in _FEATURE_ACTIVATIONS]
        )
        self._feature_gains = torch.tensor(_FEATURE_GAINS, dtype=DTYPE)
        self._feature_centers = torch.tensor(_FEATURE_CENTERS, dtype=DTYPE)
        self._feature_means = self._means(_FEATURE_ACTIVATIONS, _FEATURE_GAINS, _FEATURE_CENTERS)

        raw_decoder = torch.randn(
            sum(SIZES), dtype=DTYPE, generator=subrng(seed, "ordinary_decoder")
        )
        group_decoders = {
            group: weights / weights.norm()
            for group, weights in zip(GROUPS, raw_decoder.split(SIZES), strict=True)
        }
        self._aligned_decoders = torch.stack(
            [
                torch.cat(
                    [
                        weights / math.sqrt(len(active))
                        if group in active
                        else torch.zeros_like(weights)
                        for group, weights in group_decoders.items()
                    ]
                )
                for active in _ALIGNED_GROUPS
            ],
            dim=1,
        )
        self._between_decoders = torch.stack([group_decoders[group] for group in _BETWEEN_GROUPS])
        self._between_encoders = torch.stack(
            [encoders[activation] for activation in _BETWEEN_ACTIVATIONS]
        )
        self._between_gains = torch.tensor(_BETWEEN_GAINS, dtype=DTYPE)
        self._between_means = self._means(_BETWEEN_ACTIVATIONS, _BETWEEN_GAINS, (0.0, 0.0, 0.0))
        self._rotation = orthogonal(3, 3, subrng(seed, "ordinary_rotation"))
        self._activations = {activation: make_activation(activation) for activation in encoders}

    @staticmethod
    def _means(
        names: tuple[str, ...], gains: tuple[float, ...], centers: tuple[float, ...]
    ) -> Tensor:
        return torch.tensor(
            [
                _normal_mean(activation, gain, center)
                for activation, gain, center in zip(names, gains, centers, strict=True)
            ],
            dtype=DTYPE,
        )

    def features(self, x: Tensor) -> Tensor:
        projected = (x @ self._feature_encoders.T).split(SIZES, dim=1)
        return torch.cat(
            [
                self._activations[activation](gain * (group - center))
                for activation, gain, center, group in zip(
                    _FEATURE_ACTIVATIONS,
                    self._feature_gains,
                    self._feature_centers,
                    projected,
                    strict=True,
                )
            ],
            dim=1,
        )

    def _between(self, x: Tensor) -> Tensor:
        projected = x @ self._between_encoders.mT
        return torch.stack(
            [
                (self._activations[activation](gain * group) - mean) @ decoder
                for activation, gain, mean, decoder, group in zip(
                    _BETWEEN_ACTIVATIONS,
                    self._between_gains,
                    self._between_means,
                    self._between_decoders,
                    projected,
                    strict=True,
                )
            ],
            dim=1,
        )

    def targets(self, x: Tensor) -> Tensor:
        means = torch.repeat_interleave(self._feature_means, torch.tensor(SIZES))
        aligned = (self.features(x) - means) @ self._aligned_decoders
        between = self._between(x)
        rotated = self._between(x @ self._rotation).sum(dim=1, keepdim=True) / math.sqrt(3)
        return torch.cat((aligned, between, rotated), dim=1)

    def parameters(self) -> dict[str, Tensor]:
        """Return tensors defining the population and teachers for hashing."""
        return {
            "feature_encoders": self._feature_encoders,
            "feature_gains": self._feature_gains,
            "feature_centers": self._feature_centers,
            "feature_means": self._feature_means,
            "aligned_decoders": self._aligned_decoders,
            "between_encoders": self._between_encoders,
            "between_gains": self._between_gains,
            "between_means": self._between_means,
            "between_decoders": self._between_decoders,
            "rotation": self._rotation,
        }
