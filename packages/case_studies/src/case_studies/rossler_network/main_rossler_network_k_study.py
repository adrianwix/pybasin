"""Parameter study for Rössler network basin stability across K values.

An example modelled on the coupling-strength sweep of Menck et al. (2013): basin
stability at the 11 equally spaced values of K for which the paper reports the basin
stability of the synchronous state (``MENCK_K_VALUES`` and ``MENCK_SB``).
"""

import numpy as np

from case_studies.rossler_network.setup_rossler_network_system import (
    MENCK_K_VALUES,
    MENCK_MEAN_SB,
    MENCK_SB,
    setup_rossler_network_system,
)
from pybasin.basin_stability_study import BasinStabilityStudy
from pybasin.study_params import SweepStudyParams
from pybasin.utils import time_execution


def main() -> BasinStabilityStudy:
    """Run parameter study for Rössler network coupling strength.

    Sweeps through the K values of Menck et al. (2013).

    :return: Basin stability study with results.
    """
    props = setup_rossler_network_system()

    study_params = SweepStudyParams(
        **{'ode_system.params["K"]': MENCK_K_VALUES.tolist()},
    )

    solver = props.get("solver")
    feature_extractor = props.get("feature_extractor")
    estimator = props.get("estimator")
    template_integrator = props.get("template_integrator")
    assert solver is not None
    assert feature_extractor is not None
    assert estimator is not None

    bse = BasinStabilityStudy(
        n=props["n"],
        ode_system=props["ode_system"],
        sampler=props["sampler"],
        solver=solver,
        feature_extractor=feature_extractor,
        estimator=estimator,
        study_params=study_params,
        template_integrator=template_integrator,
        output_dir="results_k_study",
    )

    bse.run()

    return bse


if __name__ == "__main__":
    bse = time_execution("main_rossler_network_k_study.py", main)

    print("\n" + "=" * 60)
    print("SYNCHRONIZED FRACTION NEXT TO THE PUBLISHED VALUES")
    print("=" * 60)

    n_samples = bse.n

    print(f"{'K':>8} | {'Menck':>8} | {'Computed':>8} | {'Diff':>7} | {'e_abs':>6}")
    print("-" * 50)

    computed_sync: list[float] = []
    for idx, result in enumerate(bse.results):
        study_label = result["study_label"]
        sync_val = result["basin_stability"].get("synchronized", 0.0)
        computed_sync.append(sync_val)
        expected_val = float(MENCK_SB[idx])
        assert isinstance(study_label, dict)
        e_abs = np.sqrt(sync_val * (1 - sync_val) / n_samples)
        print(
            f"{study_label['K']:>8.3f} | {expected_val:>8.3f} | {sync_val:>8.3f} | "
            f"{sync_val - expected_val:>+7.3f} | {e_abs:>6.3f}"
        )

    if computed_sync:
        mean_sb = float(np.mean(computed_sync))
        print("-" * 50)
        print(
            f"{'Mean S_B':>8} | {MENCK_MEAN_SB:>8.3f} | {mean_sb:>8.3f} | "
            f"{mean_sb - MENCK_MEAN_SB:>+7.3f} |"
        )
        print(f"\ne_abs = sqrt(S_B*(1-S_B)/N) with N={n_samples}, for this run only.")
