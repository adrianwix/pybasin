"""Main entry point for the Rössler network basin stability case study.

An example modelled on the synchronization analysis of coupled Rössler oscillators in
Menck et al. (2013), run at the baseline coupling strength.
"""

import numpy as np

from case_studies.rossler_network.setup_rossler_network_system import (
    BASELINE_K,
    MENCK_K_VALUES,
    MENCK_SB,
    setup_rossler_network_system,
)
from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.types import StudyResult
from pybasin.utils import time_execution


def main() -> tuple[BasinStabilityEstimator, StudyResult]:
    """Run basin stability estimation for Rössler network.

    Uses the setup's baseline coupling strength ``BASELINE_K``.

    :return: Basin stability estimator with results.
    """
    props = setup_rossler_network_system()

    bse = BasinStabilityEstimator(
        n=props["n"],
        ode_system=props["ode_system"],
        sampler=props["sampler"],
        solver=props.get("solver"),
        feature_extractor=props.get("feature_extractor"),
        predictor=props.get("estimator"),
        template_integrator=props.get("template_integrator"),
        output_dir="results",
        feature_selector=None,
        detect_unbounded=False,
    )

    result = bse.run()

    return bse, result


if __name__ == "__main__":
    bse, result = time_execution("main_rossler_network.py", main)

    print(f"\nBasin Stability for K={BASELINE_K}:")
    print(result["basin_stability"])

    k_indices = np.where(np.isclose(MENCK_K_VALUES, BASELINE_K, atol=1e-6))[0]
    if len(k_indices) > 0:
        published_sb = float(MENCK_SB[k_indices[0]])
        print(f"\nS_B of the synchronous state published by Menck et al.: {published_sb}")
