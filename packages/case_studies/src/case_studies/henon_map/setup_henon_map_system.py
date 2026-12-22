"""Shared Hénon map setup and the grouping settings of both Hénon experiments."""

import torch

from case_studies.henon_map.henon_feature_extractor import HenonMeanStateFeatureExtractor
from case_studies.henon_map.henon_map_system import HenonMap, HenonMapParams
from pybasin.regions import BoxRegion
from pybasin.samplers import UniformRandomSampler
from pybasin.solvers import DiscreteMapSolver
from pybasin.types import SetupProperties

N_STEPS = 200
"""Recorded states per trajectory: the initial state and 199 map updates."""

HISTOGRAM_BIN_EDGES: list[float] = [-10.0, 40.0, 90.0, 140.0, 190.0, 240.0]
"""Per-axis bin edges, Attractors.jl's ``range(-10, 240; step = 50)``. The bounded
attractor's mean state lies in the first bin of each axis and the ``(200, 200)``
divergence sentinel in the last one."""

PAIRWISE_THRESHOLD = 1.0
"""Pairwise distance threshold, Attractors.jl's ``GroupViaPairwiseComparison(threshold =
1.0, rescale_features = false)``. On the 1,000 reference initial conditions the bounded
attractor's mean states lie within 0.14 of each other and at least 282 units from the
divergence sentinel."""


def setup_henon_map_system(device: str | None = None) -> SetupProperties:
    """Shared Hénon map setup (no predictor): both `main_henon_histogram_experiment.py`
    and `main_henon_pairwise_experiment.py` build on this, each assigning its own
    unsupervised clusterer as `predictor`.

    :param device: Device for sampling and map iteration. Auto-detected when omitted.
    :return: Configuration shared by the Hénon map experiments.
    """
    n = 1000

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Setting up Henon map system on device: {device}")

    params: HenonMapParams = {"p1": 1.4, "p2": 0.3}
    ode_system = HenonMap(params)

    sampler = UniformRandomSampler(BoxRegion([-2.0, -2.0], [2.0, 2.0]), device=device)

    solver = DiscreteMapSolver(
        t_steps=N_STEPS,
        device=device,
        cache_dir=".pybasin_cache/henon_map",
    )

    feature_extractor = HenonMeanStateFeatureExtractor(time_steady=0.0)

    return {
        "n": n,
        "ode_system": ode_system,
        "sampler": sampler,
        "solver": solver,
        "feature_extractor": feature_extractor,
    }
