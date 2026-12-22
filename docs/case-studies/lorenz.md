# Lorenz System

## System Description

Lorenz system:

$$
\begin{aligned}
\dot{x} &= \sigma(y - x) \\
\dot{y} &= rx - xz - y \\
\dot{z} &= xy - bz
\end{aligned}
$$

### System Parameters

| Parameter        | Symbol   | Value |
| ---------------- | -------- | ----- |
| Prandtl number   | $\sigma$ | 0.12  |
| Rayleigh number  | $r$      | 0.0   |
| Geometric factor | $b$      | -0.6  |

### Sampling

- **Dimension**: $D = 3$
- **Sample size**: $N = 20000$
- **Distribution**: $\rho$ = Uniform
- **Region of interest**: $\mathcal{Q}(x, y, z) : [-10, 10] \times [-20, 20] \times [0]$

### Solver

| Setting            | Value                               |
| ------------------ | ----------------------------------- |
| Method             | Dopri5 (Diffrax)                    |
| Time span          | $[0, 1000]$                         |
| Steps              | 4000 ($f_s$ = 4 Hz)                 |
| Relative tolerance | 1e-08                               |
| Absolute tolerance | 1e-06                               |
| Event function     | Divergence at $\vert y \vert > 200$ |

### Feature Extraction

Mean of $x$ coordinate after transient:

- States: $x$ (state 0)
- Formula: $\bar{x} = \text{mean}(x_{t > t^*})$
- Transient cutoff: $t^* = 900.0$

### Clustering

- **Method**: k-NN (k=1)
- **Template ICs**:
  - chaotic attractor 1: $[0.8, -3.0, 0.0]$ — Positive wing chaotic attractor
  - chaotic attractor 2: $[-0.8, 3.0, 0.0]$ — Negative wing chaotic attractor
  - unbounded: $[10.0, 50.0, 0.0]$ — Diverging trajectories

!!! note "Key Feature"
Demonstrates unboundedness detection with `event_fn`.

## Reproduction Code

### Setup

{{ load_snippet("case_studies/lorenz/setup_lorenz_system.py::setup_lorenz_system") }}

### Main Estimation

{{ load_snippet("case_studies/lorenz/main_lorenz.py::main") }}

## Case 1: Baseline Results

Results below compare the CPU-forced regression run against the same pipeline run end-to-end
on an NVIDIA GeForce RTX 2080 Ti GPU (sampling, integration via `JaxSolver` with event-based early termination, and
classification via the GPU-backed `KNeighborsClassifier` with real cuML). The CPU and GPU
parameters in [`tests/integration/lorenz/test_lorenz.py`](https://github.com/adrianwix/pybasin/blob/main/tests/integration/lorenz/test_lorenz.py)
load identical initial conditions through `CsvSampler`.

{{ cpu_gpu_tabs("lorenz_case1", [
    ("Basin Stability", "lorenz_case1_basin_stability.png"),
    ("State Space", "lorenz_case1_state_space.png"),
    ("Feature Space", "lorenz_case1_feature_space.png"),
    ("Phase Space", "lorenz_case1_phase_space.png"),
], gpu_images=[
    ("Basin Stability", "lorenz_case1_gpu_basin_stability.png"),
    ("State Space", "lorenz_case1_gpu_state_space.png"),
    ("Feature Space", "lorenz_case1_gpu_feature_space.png"),
    ("Trajectories", "lorenz_case1_gpu_trajectories.png"),
]) }}

## Case 2: Sigma Parameter Sweep

{{ cpu_gpu_tabs("lorenz_case2", [
    ("Basin Stability Variation", "lorenz_case2_basin_stability_variation.png"),
    ("Bifurcation Diagram", "lorenz_case2_bifurcation_diagram.png"),
]) }}

## Case 3: Solver rtol Convergence Study

This hyperparameter study reproduces the tolerance study of the bSTAB paper
(Stender & Hoffmann, 2022): it loosens the solver's relative tolerance on purpose to show
how attractor detection degrades. Coarse tolerances (rtol=1e-3) produce inaccurate
results, while finer tolerances converge to consistent values. The stored CPU fractions
at rtol=1e-3 are 0.0285, 0.023 and 0.9485 for chaotic attractor 1, chaotic attractor 2
and unbounded, against 0.0785–0.085, 0.0815–0.098 and 0.82–0.8335 for rtol ≤ 1e-5.

At rtol=1e-3 the integration error rather than the initial condition decides which
attractor a trajectory reaches, so the result depends on rounding. The GPU rerun on an
NVIDIA GeForce RTX 2080 Ti moved 129 of the 2000 labels between the chaotic attractors
and "unbounded" (MCC 0.31). The test therefore records the GPU rerun at rtol=1e-3 without
asserting it, and the GPU table marks that point "not asserted". Every other point of the
study meets the same checks on the GPU as on the CPU (see the
[overview](overview.md#acceptance-checks)).

{{ cpu_gpu_tabs("lorenz_case3", [
    ("Basin Stability Variation", "lorenz_case3_basin_stability_variation.png"),
    ("Bifurcation Diagram", "lorenz_case3_bifurcation_diagram.png"),
]) }}

## Case 4: Sample Size Convergence Study

This hyperparameter study varies the number of initial conditions $N$ from 200 to 20,000 (using $2 \times \text{logspace}(2, 4, 50)$) to assess how basin stability estimates converge as sample size increases. The relative standard error decreases as $\text{SE}/\mathcal{S}_{\mathcal{B}} \sim 1/\sqrt{N}$.

{{ cpu_gpu_tabs("lorenz_case4", [
    ("Basin Stability Variation", "lorenz_case4_basin_stability_variation.png"),
    ("Bifurcation Diagram", "lorenz_case4_bifurcation_diagram.png"),
]) }}

## References

Stender, M., & Hoffmann, N. (2022). bSTAB: an open-source software for computing the basin stability of multi-stable dynamical systems. _Nonlinear Dynamics_, _107_, 1451–1468. https://doi.org/10.1007/s11071-021-06786-5
