# Hénon Map

The Hénon map checks pybasin's histogram and pairwise groupers on a discrete map against
Attractors.jl. Attractors.jl generates the initial conditions, iterates the map, extracts
the mean-state features and assigns the reference labels. Pybasin reads the same initial
conditions through `CsvSampler` and runs its own pipeline on them.

$$
\begin{aligned}
x_{n+1} &= 1 - 1.4x_n^2 + y_n, \\
y_{n+1} &= 0.3x_n.
\end{aligned}
$$

The experiment design comes from the Attractors.jl test suite
(`test/mapping/histogram_grouping.jl`): 1,000 initial conditions sampled from
$[-2, 2] \times [-2, 2]$ with seed 12444, the per-axis mean of the trajectory as the
feature, the sentinel $(200, 200)$ for a divergent trajectory, and the bin edges
$-10, 40, \dots, 240$ on each axis. Both implementations record 200 states per
trajectory: the initial state and 199 map updates. A trajectory counts as divergent when
a component of its mean state is infinite, NaN or greater than 10. The pairwise grouper
uses threshold 1.0 without rescaling.

578 of the initial conditions diverge and 422 end on the bounded attractor. The mean
states of the bounded orbits lie within 0.14 of each other, about 280 units from the
sentinel, so this case checks the pipeline and the handling of divergence. It says little
about threshold or bin-edge behaviour.

## Floating-point precision

Attractors.jl iterates in float64. `CsvSampler` reads the initial conditions as float32,
so pybasin iterates in float32 from initial conditions rounded to float32. The precision
is the user's choice: `DiscreteMapSolver` iterates in the dtype of the initial conditions,
and the samplers accept `dtype=torch.float64`. In float32, an initial condition close to
a basin boundary can end on a different attractor than in float64. For this dataset that
does not happen: iterating every reference initial condition in float32 and in float64
gives the reference labels, and every divergent orbit reaches $|x| > 10$ after at most
9 iterations.

## Comparison method

The CPU and GPU runs use the same CSV rows. The test requires a Matthews correlation
coefficient (MCC) of at least 0.98 against the reference labels, the acceptance level
for the Attractors.jl comparisons; both groupers reach 1.0, with no mismatched label.
Pairwise grouping numbers groups in the order it finds them, so pybasin's pairwise
labels are renumbered onto the reference labels (one-to-one, maximising agreement)
before they are compared. Histogram labels are bin indices and are compared as they are.
Each table starts with the execution target, the device, the source commit and the date
that produced it, and reports MCC, the per-class F1 scores, the confusion-derived
mismatch count, and the basin fractions with their sampling errors
$e_{abs}=\sqrt{S_B(1-S_B)/N}$ and $e_{rel}=1/\sqrt{NS_B}$ for information.

The GPU records come from an NVIDIA GeForce RTX 2080 Ti.

### Histogram grouping

{{ accuracy_cpu_gpu_tabs("henon_map_histogram") }}

### Pairwise grouping

{{ accuracy_cpu_gpu_tabs("henon_map_pairwise") }}

## Reproduction

Generate the reference labels, then run the accuracy suite and refresh its documentation
records:

```bash
julia --project=packages/pybasin/tests/accuracy/_julia_project \
    packages/pybasin/tests/accuracy/henon_map/generate_ground_truth.jl

uv run pytest packages/pybasin/tests/accuracy/henon_map \
    --generate-accuracy-artifacts
```

The generator writes the Julia and package versions it ran with to
`ground_truths/henon_map_provenance.json`. The stored labels come from Attractors.jl
v1.38.4 (with ComplexityMeasures 3.9.0, DynamicalSystems 3.6.7 and StateSpaceSets 2.5.5)
on Julia 1.12.6.

GPU records are produced only when the test runs on a CUDA host. A skipped GPU test
leaves no GPU record.

## References

Hénon, M. (1976). _A two-dimensional mapping with a strange attractor_. Communications in Mathematical Physics, 50(1), 69-77. https://doi.org/10.1007/BF01608556

Datseris, G., Rossi, K. L., & Wagemakers, A. (2023). _Framework for global stability analysis of dynamical systems_. Chaos, 33(7), 073151. https://doi.org/10.1063/5.0159675

Datseris, G., Rossi, K. L., Wagemakers, A., et al. (2026). _Attractors.jl_ (v1.38.4) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20729175
