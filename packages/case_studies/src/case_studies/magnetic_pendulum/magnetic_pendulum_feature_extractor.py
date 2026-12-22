"""Final-position featurizer for the magnetic pendulum."""

import torch

from pybasin.feature_extractors.feature_extractor import FeatureExtractor
from pybasin.solution import Solution


class MagneticPendulumFeatureExtractor(FeatureExtractor):
    """Final ``(x, y)`` position, the featurizer
    ``featurizer(A, t) = SVector(A[end][1], A[end][2])`` of Attractors.jl v1.38.4
    ``test/mapping/attractor_mapping.jl:238-240``.
    """

    def extract_features(self, solution: Solution) -> torch.Tensor:
        final_state = solution.y[..., -1]  # (batch, 4): x, y, vx, vy
        return final_state[:, :2]
