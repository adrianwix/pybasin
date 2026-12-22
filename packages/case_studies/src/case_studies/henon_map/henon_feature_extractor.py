"""Hénon map mean-state featurizer, with a ``(200, 200)`` sentinel for divergence.

`henon_mean_state_features` ports the featurizer of Attractors.jl v1.38.4
`test/mapping/histogram_grouping.jl:12-21` to `torch`.
"""

import torch

from pybasin.feature_extractors.feature_extractor import FeatureExtractor
from pybasin.solution import Solution

DIVERGENCE_SENTINEL: tuple[float, float] = (200.0, 200.0)
"""Feature assigned to a divergent trajectory."""

DIVERGENCE_MEAN_LIMIT = 10.0
"""A trajectory whose mean state has a component above this value counts as divergent."""


def henon_mean_state_features(trajectory: torch.Tensor) -> torch.Tensor:
    """Mean state per batch row, replaced by the ``(200, 200)`` sentinel for divergence.

    The feature is the per-axis mean over every recorded state. When a component of
    that mean is infinite, NaN, or greater than 10, the row gets the sentinel instead.
    Grouping predictors have no notion of "diverged to infinity" on their own. A finite
    mean below -10 is kept as it is; with the case study's bin edges it falls outside the
    grid and `HistogramClusterer` labels it ``-1``, as Attractors.jl does.

    :param trajectory: Shape ``(batch, 2, n_steps)``.
    :return: Shape ``(batch, 2)``, in the trajectory's dtype.
    """
    mean_state = trajectory.mean(dim=-1)
    divergent = (~torch.isfinite(mean_state) | (mean_state > DIVERGENCE_MEAN_LIMIT)).any(dim=-1)
    sentinel = torch.tensor(DIVERGENCE_SENTINEL, dtype=mean_state.dtype, device=mean_state.device)
    return torch.where(divergent.unsqueeze(-1), sentinel, mean_state)


class HenonMeanStateFeatureExtractor(FeatureExtractor):
    """Per-axis mean of the Hénon trajectory with a divergence sentinel, see
    `henon_mean_state_features`. Attractors.jl's featurizer uses the whole recorded
    trajectory; the default ``time_steady=0.0`` does the same.
    """

    def __init__(self, time_steady: float = 0.0):
        super().__init__(time_steady=time_steady)

    def extract_features(self, solution: Solution) -> torch.Tensor:
        trajectory = self.filter_time(solution)  # (batch, 2, n_steps)
        return henon_mean_state_features(trajectory)
