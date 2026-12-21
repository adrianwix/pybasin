# Rössler Network

This case runs pybasin on the coupled Rössler network that Menck et al. (2013) use to
illustrate basin stability. Its test is a regression test against stored pybasin labels,
like the other root case studies. The tables also show pybasin's result next to the basin
stability the paper reports, as an example of how closely pybasin follows the published
curve. That comparison is not a validation, because the paper's initial conditions and
per-trajectory results are not available. The network and the published values are the
example network in section 2.2.2 of the paper's Supplementary Information, which lists its
400 edges and its basin stability at 11 coupling strengths.

## System Description

Network of 100 coupled Rössler oscillators studying synchronization dynamics:

$$
\begin{aligned}
\dot{x}_i &= -y_i - z_i + K \sum_{j \in \mathcal{N}_i} (x_j - x_i) \\
\dot{y}_i &= x_i + ay_i \\
\dot{z}_i &= b + z_i(x_i - c)
\end{aligned}
$$

where $i = 1, \ldots, 100$ and $\mathcal{N}_i$ denotes the neighbors of node $i$ in the network.

### System Parameters

| Parameter         | Symbol | Value                 |
| ----------------- | ------ | --------------------- |
| Rössler parameter | $a$    | 0.2                   |
| Rössler parameter | $b$    | 0.2                   |
| Rössler parameter | $c$    | 7.0                   |
| Coupling strength | $K$    | 0.218 (baseline)      |
| Network topology  | —      | Watts–Strogatz, 100 nodes, 400 edges |

### Sampling

- **Dimension**: $D = 300$ (3 states $\times$ 100 nodes)
- **Sample size**: $N = 500$
- **Distribution**: $\rho$ = Uniform
- **Region of interest**: $\mathcal{Q}(x_i, y_i, z_i) : [-15, 15] \times [-15, 15] \times [-5, 35]$ per node

### Solver

| Setting            | Value                                 |
| ------------------ | ------------------------------------- |
| Method             | Dopri5 (Diffrax)                      |
| Time span          | $[0, 1000]$                           |
| Saved interval     | $[980, 1000]$                         |
| Saved points       | 200                                   |
| Relative tolerance | 1e-03                                 |
| Absolute tolerance | 1e-06                                 |
| Event function     | Divergence at $\lvert y \rvert > 400$ |

### Feature Extraction

Maximum pairwise deviation at the final saved state ($t = 1000$):

- States: all $x_i, y_i, z_i$
- Formula: $\Delta_x = \max_i(x_i) - \min_i(x_i)$, similarly for $y$, $z$; plus $\Delta_{\text{all}} = \max(\Delta_x, \Delta_y, \Delta_z)$

### Clustering

- **Method**: Threshold classifier (`SynchronizationClassifier`)
- **Threshold**: $\epsilon = 1.5$
- **Rule**: Synchronized if $\Delta_{\text{all}} < \epsilon$, desynchronized otherwise

### Attractors

The system exhibits three types of behavior:

- **Synchronized**: All oscillators converge to a common trajectory
- **Desynchronized**: Oscillators remain coupled but do not synchronize
- **Unbounded**: Some trajectories diverge to infinity (detected by event function)

## Reproduction Code

### Setup

{{ load_snippet("case_studies/rossler_network/setup_rossler_network_system.py::setup_rossler_network_system") }}

### Single K Value

{{ load_snippet("case_studies/rossler_network/main_rossler_network.py::main") }}

### K Parameter Sweep

{{ load_snippet("case_studies/rossler_network/main_rossler_network_k_study.py::main") }}

## Baseline Results (K=0.218)

[`tests/integration/rossler_network/test_rossler_network.py`](https://github.com/adrianwix/pybasin/blob/main/tests/integration/rossler_network/test_rossler_network.py)
runs the baseline and the sweep on the CPU target and on an NVIDIA GeForce RTX 2080 Ti GPU.
Both targets load the same 500 initial conditions from
`ground_truths/initial_conditions.csv`, drawn once on the CPU with seed 42 by
`generate_initial_conditions.py`, and compare their labels with the CPU labels stored in
`ground_truths/reference_labels.csv` by `generate_reference_labels.py`, using the checks
described in the [overview](overview.md#acceptance-checks).

Menck et al. report the basin stability of the synchronous state and count every other
initial condition as diverging, while pybasin also separates bounded trajectories that do
not synchronize. The second table under each tab therefore shows both pybasin's
synchronized fraction and its bounded fraction (synchronized plus desynchronized) next to
the published value, with no pass/fail verdict.

{{ cpu_gpu_tabs("rossler_network_baseline", [
    ("Basin Stability", "rossler_network_baseline_basin_stability.png"),
    ("State Space", "rossler_network_baseline_state_space.png"),
    ("Feature Space", "rossler_network_baseline_feature_space.png"),
]) }}

## K Parameter Sweep

The CPU rerun of the sweep meets the same checks as the other regression tests. The GPU
rerun is recorded and not asserted, and its table marks every point "not asserted". The
case is an example use case, not a validation, and near the edges of the synchronization
window this chaotic network's GPU labels do not reproduce, not even between two GPU runs
on the same RTX 2080 Ti: one run differed from the stored labels at K=0.119 with an MCC of
0.71, the next at the same K by 1.8 percentage points of the desynchronized fraction, a
third run moved 52, 26, 4 and 53 of the 500 labels at K=0.119, 0.139, 0.159 and 0.317,
and the run in the GPU tab below moved 48, 24, 6, 1 and 60 at K=0.119, 0.139, 0.159,
0.179 and 0.317. The baseline above (K=0.218) reproduces the stored labels on the GPU and
is checked like any other point.

{{ cpu_gpu_tabs("rossler_network_k_sweep", [
    ("Basin Stability Variation", "rossler_network_k_sweep_basin_stability_variation.png"),
]) }}

## References

Menck, P. J., Heitzig, J., Marwan, N., & Kurths, J. (2013). _How basin stability complements the linear-stability paradigm_. Nature Physics, 9(2), 89-92. https://doi.org/10.1038/nphys2516. The per-K values are in section 2.2.2 of its Supplementary Information.
