# bSTAB Validation

pybasin began as a Python port of [bSTAB](https://github.com/TUHH-DYN/bSTAB), the MATLAB
basin stability library described in Stender and Hoffmann, "bSTAB: an open-source
software for computing the basin stability of multi-stable dynamical systems",
[*Nonlinear Dynamics* 107, 1451-1468 (2022)](https://doi.org/10.1007/s11071-021-06786-5). Here we
compare the two tools directly. Every case runs pybasin on exactly the initial
conditions bSTAB sampled and checks, sample by sample, whether both assign the same
attractor.

This comparison is separate from the test suite. The root `tests/integration` cases are
regression tests: they check pybasin against reference results that pybasin itself
generated and stored. The suite on this page, in contrast, uses results that bSTAB
computed in MATLAB, which pybasin never regenerates. Its code and full description live
in [`validation/bstab/`](https://github.com/adrianwix/pybasin/tree/main/validation/bstab).

## Method

The bSTAB results come from the maintainer's fork of bSTAB, pinned to one commit. For
each study, bSTAB's `results.mat` stores the settings it ran with and, for every sample,
the initial condition and the label bSTAB gave it. Parameter studies store one such table
per parameter value. The validation script downloads these files, verifies their SHA-256
checksums, and runs the matching pybasin case-study setup on bSTAB's initial conditions.
Apart from the initial conditions and the swept quantity, the setups are the ones shown
on the case study pages.

Since both tools label the same samples, the comparison is paired. We report the Matthews
correlation coefficient (MCC), the number of samples labelled differently, and each
attractor's basin fraction from both tools. A fraction difference comes with its paired
(McNemar) z-score, the difference divided by a standard error that depends only on the
samples the tools disagree on. In
the unsupervised Duffing case neither tool's cluster ids mean anything by themselves, so
each pybasin cluster is matched one-to-one to the bSTAB label it overlaps most.

The two implementations are configured alike, not identically. bSTAB integrates with
MATLAB's `ode45` in double precision. pybasin runs its default pipeline: Dopri5 through
`JaxSolver`, with initial conditions in single precision. Samples that lie within
integration error of a basin boundary can therefore end on different attractors. The
tables below list both configurations for every case.

## Summary

{{ bstab_validation_summary() }}

A point agrees when the MCC is at least 0.98, the acceptance level we use for every
comparison against an external reference. Of the 146 parameter points, covering about
1.2 million paired samples, 143 agree. Outside the Lorenz tolerance sweep, no point has
more than 0.5 % of its samples labelled differently; the largest share is 1 of 220
samples in the Lorenz sample-count sweep (MCC 0.984). The three points that disagree are
discussed here and marked in the tables below. Only the friction point counts against the
result.

At the friction oscillator's driving velocity $v_d = 0.875$, pybasin produced no labels.
The 5000-sample batch reached `JaxSolver`'s step limit of $16^5$ steps, and the run stopped
with Diffrax's "maximum number of solver steps" error. Three of the 5000 initial
conditions enter the stick phase shortly before the end time $t = 500$ and approach the
switch from stick to slip. The model's right-hand side jumps at that switch, so the
adaptive controller keeps shrinking the step. In single precision, where representable times
near $t = 500$ are about $3 \cdot 10^{-5}$ apart, the solve stalls there and uses up its
step limit; raising the limit to
$4 \cdot 10^6$ steps does not help. In double precision all 5000 initial conditions
finish in at most 7265 steps. Because the stall depends on rounding, whether it occurs
can change with batch layout and device. All other 19 points of the sweep, including the
bistable range, agree with bSTAB.

The Lorenz tolerance sweep is informational and does not count toward this result. It
reproduces the tolerance study of the bSTAB paper, which loosens the integration tolerance
on purpose to show how attractor detection degrades. At the loosest setting,
`rtol = 1e-3`, the MCC is 0.44: pybasin classifies 95.6 % of the samples as unbounded,
while bSTAB's `ode45` reports 82.5 %. At `rtol = 1e-4` the MCC is 0.977, just below the
acceptance level, and from `rtol = 1e-5` onwards it is at least 0.995. The Lorenz case
study itself uses `rtol = 1e-8`.

## Duffing oscillator

### Supervised

{{ bstab_validation_case("duffing_supervised") }}

### Unsupervised

{{ bstab_validation_case("duffing_unsupervised") }}

## Friction oscillator

{{ bstab_validation_case("friction") }}

### Driving velocity sweep

{{ bstab_validation_case("friction_v_d_sweep") }}

## Lorenz system

{{ bstab_validation_case("lorenz") }}

### Sigma sweep

{{ bstab_validation_case("lorenz_sigma_sweep") }}

### Relative tolerance sweep

{{ bstab_validation_case("lorenz_rtol_sweep") }}

### Sample count sweep

{{ bstab_validation_case("lorenz_n_sweep") }}

## Driven pendulum

{{ bstab_validation_case("pendulum") }}

### Torque sweep

{{ bstab_validation_case("pendulum_t_sweep") }}

### Sample count sweep

{{ bstab_validation_case("pendulum_n_sweep") }}
