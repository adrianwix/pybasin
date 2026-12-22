"""The bSTAB studies this suite reproduces, and how each maps onto a pybasin case study.

Every case runs the published pybasin case-study setup unchanged, apart from the initial
conditions (bSTAB's own, per parameter value) and the swept quantity. bSTAB stores ODE
parameters as a positional vector; ``ode_param_names`` names its entries so the runner
can check that the pybasin setup uses the same base parameters.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from case_studies.duffing_oscillator.setup_duffing_oscillator_system import (
    setup_duffing_oscillator_system,
)
from case_studies.friction.setup_friction_system import setup_friction_system
from case_studies.lorenz.setup_lorenz_system import setup_lorenz_system
from case_studies.pendulum.setup_pendulum_system import setup_pendulum_system

from pybasin.predictors import DBSCANClusterer, EpsilonProminenceSearch, TunedClusterer
from pybasin.types import SetupProperties

SweepKind = Literal["ode_parameter", "solver_rtol", "sample_count"]


@dataclass(frozen=True)
class Sweep:
    """The quantity a bSTAB parameter study varies.

    :ivar kind: ``"ode_parameter"`` sets ``ode_system.params[name]``; ``"solver_rtol"``
        sets the solver's relative tolerance; ``"sample_count"`` changes only the number
        of initial conditions, which the reference already fixes per point.
    :ivar name: Display name of the varied quantity, and the ODE parameter key for
        ``"ode_parameter"``.
    """

    kind: SweepKind
    name: str


@dataclass(frozen=True)
class ValidationCase:
    """One bSTAB study and the pybasin configuration that reproduces it.

    :ivar case_id: Stable identifier used on the command line and in the results file.
    :ivar title: Human-readable name.
    :ivar reference_path: Path of the bSTAB ``results.mat`` in the pinned fork.
    :ivar setup: pybasin case-study setup function.
    :ivar ode_param_names: pybasin parameter keys in bSTAB's ``odeParams`` order.
    :ivar label_map: bSTAB label to pybasin label. ``None`` for unsupervised cases,
        whose cluster ids are matched to bSTAB's labels by maximum agreement.
    :ivar sweep: The varied quantity, or ``None`` for a single-point study.
    :ivar unsupervised_predictor: Clusterer replacing the setup's template classifier.
    :ivar informational: Why the case is reported without counting toward the suite's
        result, or ``None`` when its points must agree.
    """

    case_id: str
    title: str
    reference_path: str
    setup: Callable[[], SetupProperties]
    ode_param_names: tuple[str, ...]
    label_map: dict[str, str] | None
    sweep: Sweep | None = None
    unsupervised_predictor: Callable[[], object] | None = None
    informational: str | None = None


DUFFING_PARAMS = ("delta", "k3", "A")
DUFFING_LABELS = {f"y{i}": f"$\\bar{{y}}_{i}$" for i in range(1, 6)}
FRICTION_PARAMS = ("v_d",)
FRICTION_LABELS = {"FP": "FP", "LC": "LC"}
LORENZ_PARAMS = ("sigma", "r", "b")
LORENZ_LABELS = {
    "butterfly1": "chaotic attractor 1",
    "butterfly2": "chaotic attractor 2",
    "unbounded": "unbounded",
}
PENDULUM_PARAMS = ("alpha", "T", "K")
PENDULUM_LABELS = {"FP": "FP", "LC": "LC"}


def _duffing_unsupervised_predictor() -> object:
    return TunedClusterer(
        estimator=DBSCANClusterer(assign_noise=True),
        search=EpsilonProminenceSearch(),
    )


CASES: tuple[ValidationCase, ...] = (
    ValidationCase(
        case_id="duffing_supervised",
        title="Duffing oscillator, supervised",
        reference_path="bSTAB-M/case_duffing/main_duffing_results/results.mat",
        setup=setup_duffing_oscillator_system,
        ode_param_names=DUFFING_PARAMS,
        label_map=DUFFING_LABELS,
    ),
    ValidationCase(
        case_id="duffing_unsupervised",
        title="Duffing oscillator, unsupervised",
        reference_path=(
            "bSTAB-M/case_duffing_unsupervised/main_duffing_unsupervised_results/results.mat"
        ),
        setup=setup_duffing_oscillator_system,
        ode_param_names=DUFFING_PARAMS,
        label_map=None,
        unsupervised_predictor=_duffing_unsupervised_predictor,
    ),
    ValidationCase(
        case_id="friction",
        title="Friction oscillator",
        reference_path="bSTAB-M/case_friction/main_friction_results/results.mat",
        setup=setup_friction_system,
        ode_param_names=FRICTION_PARAMS,
        label_map=FRICTION_LABELS,
    ),
    ValidationCase(
        case_id="friction_v_d_sweep",
        title="Friction oscillator, driving velocity sweep",
        reference_path="bSTAB-M/case_friction/main_friction_vStudy_results/results.mat",
        setup=setup_friction_system,
        ode_param_names=FRICTION_PARAMS,
        label_map=FRICTION_LABELS,
        sweep=Sweep("ode_parameter", "v_d"),
    ),
    ValidationCase(
        case_id="lorenz",
        title="Lorenz system",
        reference_path="bSTAB-M/case_lorenz/main_lorenz_results/results.mat",
        setup=setup_lorenz_system,
        ode_param_names=LORENZ_PARAMS,
        label_map=LORENZ_LABELS,
    ),
    ValidationCase(
        case_id="lorenz_sigma_sweep",
        title="Lorenz system, sigma sweep",
        reference_path="bSTAB-M/case_lorenz/main_lorenz_sigmaStudy_results/results.mat",
        setup=setup_lorenz_system,
        ode_param_names=LORENZ_PARAMS,
        label_map=LORENZ_LABELS,
        sweep=Sweep("ode_parameter", "sigma"),
    ),
    ValidationCase(
        case_id="lorenz_rtol_sweep",
        title="Lorenz system, relative tolerance sweep",
        reference_path="bSTAB-M/case_lorenz/main_lorenz_hyperpTol_results/results.mat",
        setup=setup_lorenz_system,
        ode_param_names=LORENZ_PARAMS,
        label_map=LORENZ_LABELS,
        sweep=Sweep("solver_rtol", "rtol"),
        informational=(
            "Reproduces the integration-tolerance study of Stender and Hoffmann (2022), "
            "which shows how attractor detection degrades as the tolerance is loosened; "
            "disagreement at loose tolerances is expected."
        ),
    ),
    ValidationCase(
        case_id="lorenz_n_sweep",
        title="Lorenz system, sample count sweep",
        reference_path="bSTAB-M/case_lorenz/main_lorenz_hyperpN_results/results.mat",
        setup=setup_lorenz_system,
        ode_param_names=LORENZ_PARAMS,
        label_map=LORENZ_LABELS,
        sweep=Sweep("sample_count", "N"),
    ),
    ValidationCase(
        case_id="pendulum",
        title="Driven pendulum",
        reference_path="bSTAB-M/case_pendulum/main_pendulum_case1_results/results.mat",
        setup=setup_pendulum_system,
        ode_param_names=PENDULUM_PARAMS,
        label_map=PENDULUM_LABELS,
    ),
    ValidationCase(
        case_id="pendulum_t_sweep",
        title="Driven pendulum, torque sweep",
        reference_path="bSTAB-M/case_pendulum/main_pendulum_case2_results/results.mat",
        setup=setup_pendulum_system,
        ode_param_names=PENDULUM_PARAMS,
        label_map=PENDULUM_LABELS,
        sweep=Sweep("ode_parameter", "T"),
    ),
    ValidationCase(
        case_id="pendulum_n_sweep",
        title="Driven pendulum, sample count sweep",
        reference_path=("bSTAB-M/case_pendulum/main_pendulum_hyperparameters_results/results.mat"),
        setup=setup_pendulum_system,
        ode_param_names=PENDULUM_PARAMS,
        label_map=PENDULUM_LABELS,
        sweep=Sweep("sample_count", "N"),
    ),
)

CASES_BY_ID: dict[str, ValidationCase] = {case.case_id: case for case in CASES}
