"""Check protected OBS against explicit single-deletion objective fits."""

import compose_prune
import growth_prune
import torch
from torch import Tensor

from leenef.solvers import AlphaPolicy, regularization_strength, solve_spd


def reference(
    design: Tensor, targets: Tensor, width: int, alpha: AlphaPolicy, protected: int
) -> Tensor:
    """Batch the restricted ridge fits for every eligible deletion in each round."""
    batch, _, n = design.shape
    keep = torch.arange(n).expand(batch, -1)
    while n > width:
        positions = torch.arange(n)
        deletions = positions[protected:]
        remaining = positions[: n - 1].expand(len(deletions), -1)
        remaining = remaining + (remaining >= deletions[:, None])
        restricted = design[:, :, remaining].transpose(1, 2)

        # OBS compares deletions at the current full model's effective alpha.
        strength = regularization_strength(design.mT @ design, alpha=alpha)
        matrix = restricted.mT @ restricted
        matrix.diagonal(dim1=-2, dim2=-1).add_(strength[:, None, None])
        coefficients = solve_spd(matrix, restricted.mT @ targets[:, None])
        residual = targets[:, None] - restricted @ coefficients
        objectives = residual.square().sum((-1, -2))
        objectives += strength[:, None] * coefficients.square().sum((-1, -2))

        n_drop = min(max(1, n // 10), n - width)
        drops = objectives.argsort(stable=True)[:, :n_drop] + protected
        deleted = torch.zeros((batch, n), dtype=torch.bool).scatter_(1, drops, True)
        n -= n_drop
        keep = keep[~deleted].reshape(batch, n)
        survivors = positions.expand(batch, -1)[~deleted].reshape(batch, n)
        design = design.gather(2, survivors[:, None].expand(-1, design.size(1), -1))
    return keep


def main() -> None:
    generator = torch.Generator(device="cpu").manual_seed(995)
    design = torch.randn(4, 85, 26, dtype=torch.float64, generator=generator)
    design[:, :, 5:] += 0.8 * design[:, :, :1]
    targets = torch.randn(4, 85, 1, dtype=torch.float64, generator=generator)
    targets += 3 * design[:, :, :1]
    gram = design.mT @ design
    cross = design.mT @ targets

    for alpha in ((1e-2, "trace"), (1e-2, "fixed")):
        for width in (26, 19, 9, 1):
            ordinary = compose_prune.prune(gram, cross, width, alpha, 0)
            torch.testing.assert_close(ordinary, growth_prune.prune(gram, cross, width, alpha))
        for width, protected in ((26, 26), (19, 5), (9, 5), (7, 7), (9, 8)):
            result = compose_prune.prune(gram, cross, width, alpha, protected)
            assert result.device.type == "cpu" and result.dtype == torch.long
            assert result.shape == (4, width)
            assert (result.diff() > 0).all()
            torch.testing.assert_close(
                result[:, :protected], torch.arange(protected).expand(4, -1)
            )
            torch.testing.assert_close(result, reference(design, targets, width, alpha, protected))

    tied_gram = torch.eye(26, dtype=torch.float32).expand(4, -1, -1)
    tied_cross = torch.zeros(4, 26, 1, dtype=torch.float32)
    tied = compose_prune.prune(tied_gram, tied_cross, 9, (1e-2, "trace"), 7)
    expected = torch.tensor([0, 1, 2, 3, 4, 5, 6, 24, 25]).expand(4, -1)
    torch.testing.assert_close(tied, expected)
    # A pool of 20 deletes two at once. If sizing by the 18 eligible
    # neurons instead, one duplicate survives after the first refit.
    duplicate = torch.eye(20, dtype=torch.float64)
    duplicate[:, -1] = duplicate[:, -2]
    target = torch.ones(20, 1, dtype=torch.float64)
    target[-2] = 5
    keep = compose_prune.prune(
        (duplicate.T @ duplicate)[None], (duplicate.T @ target)[None], 18, (1e-3, "fixed"), 2
    )
    torch.testing.assert_close(keep, torch.arange(18)[None])
    print(
        "Passed ordinary equivalence, protected full refits, ascending indices, stable ties, and deletion batch size."
    )


if __name__ == "__main__":
    main()
