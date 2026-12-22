# Hénon Map

The Hénon map with `p = (1.4, 0.3)`, used to compare `HistogramClusterer` and
`PairwiseComparisonClusterer` with Attractors.jl. `henon_map_system.py` defines the map
as a `DiscreteMapSystem`, `henon_feature_extractor.py` the mean-state featurizer with its
divergence sentinel, and `setup_henon_map_system.py` the shared setup together with the
bin edges and the pairwise threshold. `henon_map.jl` holds the Julia counterparts of the
map and the featurizer.

## Run the experiments (Python)

```bash
uv run python -m case_studies.henon_map.main_henon_histogram_experiment
uv run python -m case_studies.henon_map.main_henon_pairwise_experiment
```

Each samples initial conditions, iterates the map, extracts features, groups them
with the respective clusterer, and opens a `MatplotlibPlotter` dashboard (basin
stability bars, state space, feature space).

## Generate the reference labels (Julia)

```bash
julia --project=packages/pybasin/tests/accuracy/_julia_project \
    packages/pybasin/tests/accuracy/henon_map/generate_ground_truth.jl
```

This runs the Attractors.jl pipeline that
`packages/pybasin/tests/accuracy/henon_map/test_henon_map.py` compares against and
writes `packages/pybasin/tests/accuracy/henon_map/ground_truths/henon_map.csv`, with the
package versions in `henon_map_provenance.json` next to it.

## Grouping benchmark

`packages/pybasin/scripts/run_grouper_benchmarks.sh` times `HistogramClusterer` and
`PairwiseComparisonClusterer` against Attractors.jl's `group_features` on a feature
matrix of this map and of the magnetic pendulum. To run this case only, see
`packages/pybasin/benchmarks/grouping/README.md` (the `henon_map` case).
