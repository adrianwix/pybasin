# Magnetic Pendulum

A damped pendulum bob above 3 point magnets on the unit circle, used to compare
`HistogramClusterer` and `PairwiseComparisonClusterer` with Attractors.jl.
`magnetic_pendulum_ode.py` defines the ODE, `magnetic_pendulum_feature_extractor.py` the
final-position featurizer, and `setup_magnetic_pendulum_system.py` the shared setup
together with the solver tolerances, the bin edges and the pairwise threshold.
`magnetic_pendulum.jl` holds the Julia counterpart of the system.

## Run the experiments (Python)

```bash
uv run python -m case_studies.magnetic_pendulum.main_magnetic_pendulum_histogram_experiment
uv run python -m case_studies.magnetic_pendulum.main_magnetic_pendulum_pairwise_experiment
```

Each samples initial conditions, integrates the ODE, extracts the final position,
groups it with the respective clusterer, and opens a `MatplotlibPlotter` dashboard
(basin stability bars, state space, feature space).

## Generate the reference labels (Julia)

```bash
julia --project=packages/pybasin/tests/accuracy/_julia_project \
    packages/pybasin/tests/accuracy/magnetic_pendulum/generate_ground_truth.jl
```

This runs the Attractors.jl pipeline that
`packages/pybasin/tests/accuracy/magnetic_pendulum/test_magnetic_pendulum.py` compares
against and writes
`packages/pybasin/tests/accuracy/magnetic_pendulum/ground_truths/magnetic_pendulum.csv`,
with the package versions in `magnetic_pendulum_provenance.json` next to it.
`scripts/generate_julia_ground_truths.sh` regenerates every Julia reference under
`packages/pybasin/tests/accuracy`.

## Grouping benchmark

`packages/pybasin/scripts/run_grouper_benchmarks.sh` times `HistogramClusterer` and
`PairwiseComparisonClusterer` against Attractors.jl's `group_features` on a feature
matrix of this system and of the Hénon map. To run this case only, see
`packages/pybasin/benchmarks/grouping/README.md` (the `magnetic_pendulum` case).
