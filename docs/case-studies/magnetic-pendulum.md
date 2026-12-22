# Magnetic Pendulum

A damped pendulum moving above three magnets has three attracting equilibria separated
by intricate basin boundaries. This case checks pybasin's histogram and pairwise
groupers against labels generated independently by Attractors.jl.

The model is a variant of the magnetic pendulum of Motter et al. (2013):

$$
\begin{aligned}
\ddot{x} &= -\omega^2 x - \alpha \dot{x} - \sum_{i=1}^{3} \frac{\gamma (x - x_i)}{D_i^3}, \\
\ddot{y} &= -\omega^2 y - \alpha \dot{y} - \sum_{i=1}^{3} \frac{\gamma (y - y_i)}{D_i^3}, \\
D_i &= \sqrt{(x - x_i)^2 + (y - y_i)^2 + d^2}.
\end{aligned}
$$

The magnets $(x_i, y_i)$ sit on the unit circle at angles $2\pi i/3$, and the parameters
$\omega = 0.8$, $\alpha = 0.2$, $d = 0.2$, $\gamma = 1$ are those of the Attractors.jl
test suite. Motter et al. use $\omega_0 = 0.5$, $\alpha = 0.2$, $d = 0.3$ and unit magnet
strength, with the magnets on a triangle of unit edge (circumradius $1/\sqrt{3}$). They
find fractal-like basin boundaries which nevertheless have codimension one (doubly
transient chaos): the boundaries look fractal over a range of scales but are not fractal
in the limit of fine resolution.

## Pipelines

Attractors.jl samples 1,000 initial positions from $[-2, 2]^2$ with seed 1234, fixes both
initial velocities at zero, integrates to $t = 500$ with `Vern9` at
`reltol = abstol = 1e-9` in float64, and groups the final positions. Pybasin reads the
same initial conditions from the CSV through `CsvSampler`, integrates them with
`TorchOdeSolver` (dopri5, `rtol = 1e-8`, `atol = 1e-6`) and groups the position at
$t = 500$. Its integration and feature extraction share no code with the Julia pipeline.

The histogram grouper uses the bin edges $x$: $-1.5, 0, 1.5$ and $y$: $-1.5, -0.5, 0.5,
1.5$. Every trajectory settles on one of the equilibria $(-0.495, \pm 0.858)$ and
$(0.990, 0.000)$, and each lies at least 0.35 from every edge. A finer grid symmetric
about $y = 0$ with an even number of bins would put an edge at $y = 0$, through the
$(0.990, 0.000)$ equilibrium, and split the points that settle there between two bins.
The pairwise grouper uses threshold 1.0 without rescaling, as in the Attractors.jl test.

## Floating-point precision

`CsvSampler` reads the initial conditions as float32, so pybasin integrates in float32
from initial conditions rounded to float32 (a relative change of at most $6 \times
10^{-8}$). In float32, `rtol = 1e-8` lies below the machine epsilon, so `atol` governs
the step-size control. The precision is the user's choice: the samplers accept
`dtype=torch.float64`, and the solver integrates in the dtype of the initial conditions.
Near a basin boundary, an initial condition can settle on a different magnet in float32
than in float64, or under a different integrator.

On the 1,000 reference initial conditions this happens for one of them. Attractors.jl
gives the same labels with `Vern9` at tolerance $10^{-9}$ and at $10^{-12}$. Pybasin's
dopri5 integration in float32 and in float64 differ on one initial condition, and each
differs from Attractors.jl on that same one: it settles on a different magnet under each
of the three integrations. The other 999 final positions lie within $1.1 \times
10^{-5}$ of their equilibrium.

## Comparison method

The CPU and GPU runs use the same CSV rows. The test requires a Matthews correlation
coefficient (MCC) of at least 0.98 against the reference labels, the acceptance level
for the Attractors.jl comparisons. Both groupers reach 0.9985, with 1 of the 1,000
labels differing (the boundary point described above). MCC measures agreement as a
proportion rather than a count, so the same level applies whatever the number of initial
conditions; a grouping defect, which moves whole groups of points, drops it far below
0.98. Pairwise grouping numbers groups in the order it finds them, so pybasin's pairwise
labels are renumbered onto the reference labels (one-to-one, maximising agreement)
before they are compared. Histogram labels are bin indices and are compared as they are.
Each table starts with the execution target, the device, the source commit and the date
that produced it, and reports MCC, the per-class F1 scores, the confusion matrix, the
mismatch count, and the basin fractions with their sampling errors
$e_{abs}=\sqrt{S_B(1-S_B)/N}$ and $e_{rel}=1/\sqrt{NS_B}$ for information.

The GPU records come from an NVIDIA GeForce RTX 2080 Ti.

### Histogram grouping

{{ accuracy_cpu_gpu_tabs("magnetic_pendulum_histogram") }}

### Pairwise grouping

{{ accuracy_cpu_gpu_tabs("magnetic_pendulum_pairwise") }}

## Reproduction

```bash
julia --project=packages/pybasin/tests/accuracy/_julia_project \
    packages/pybasin/tests/accuracy/magnetic_pendulum/generate_ground_truth.jl

uv run pytest packages/pybasin/tests/accuracy/magnetic_pendulum \
    --generate-accuracy-artifacts
```

The generator writes the Julia and package versions it ran with to
`ground_truths/magnetic_pendulum_provenance.json`. The stored labels come from
Attractors.jl v1.38.4 (with ComplexityMeasures 3.9.0, DynamicalSystems 3.6.7,
StateSpaceSets 2.5.5 and OrdinaryDiffEq 6.108.0) on Julia 1.12.6.

The CPU and GPU tests share one code path and one reference CSV. A skipped GPU test
leaves no GPU record.

## References

Motter, A. E., Gruiz, M., Károlyi, G., & Tél, T. (2013). _Doubly transient chaos: Generic form of chaos in autonomous dissipative systems_. Physical Review Letters, 111(19), 194101. https://doi.org/10.1103/PhysRevLett.111.194101

Datseris, G., Rossi, K. L., & Wagemakers, A. (2023). _Framework for global stability analysis of dynamical systems_. Chaos, 33(7), 073151. https://doi.org/10.1063/5.0159675

Datseris, G., Rossi, K. L., Wagemakers, A., et al. (2026). _Attractors.jl_ (v1.38.4) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20729175
