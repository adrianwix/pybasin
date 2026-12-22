"""Magnetic pendulum grouped by `HistogramClusterer`, with the settings of the accuracy test."""

import matplotlib

from case_studies.magnetic_pendulum.setup_magnetic_pendulum_system import (
    HISTOGRAM_BIN_EDGES_X,
    HISTOGRAM_BIN_EDGES_Y,
    setup_magnetic_pendulum_system,
)
from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.plotters.matplotlib_plotter import MatplotlibPlotter
from pybasin.predictors import HistogramClusterer
from pybasin.utils import time_execution

matplotlib.use("TkAgg")


def main() -> BasinStabilityEstimator:
    setup = setup_magnetic_pendulum_system()

    grouper = HistogramClusterer(bin_edges=[HISTOGRAM_BIN_EDGES_X, HISTOGRAM_BIN_EDGES_Y])

    bse = BasinStabilityEstimator(
        n=setup["n"],
        ode_system=setup["ode_system"],
        sampler=setup["sampler"],
        solver=setup.get("solver"),
        feature_extractor=setup.get("feature_extractor"),
        predictor=grouper,
        output_dir="results_magnetic_pendulum_histogram",
        feature_selector=None,
    )

    bse.run()

    return bse


if __name__ == "__main__":
    bse = time_execution("main_magnetic_pendulum_histogram_experiment.py", main)

    if bse.result is not None:
        print("Basin stability:", bse.result["basin_stability"])

    plotter = MatplotlibPlotter(bse)
    plotter.plot_bse_results()
    plotter.show()
