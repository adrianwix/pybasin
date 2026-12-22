# bSTAB validation suite

This suite checks pybasin against an implementation it shares no code with: the MATLAB
library [bSTAB](https://github.com/TUHH-DYN/bSTAB) (Stender and Hoffmann, "bSTAB: an
open-source software for computing the basin stability of multi-stable dynamical
systems", [*Nonlinear Dynamics* 107, 1451-1468, 2022](https://doi.org/10.1007/s11071-021-06786-5)). It is
not part of the pytest suite. Nothing here is named `test_*.py`, and `pytest.ini` never
collects this directory. Run it by hand whenever pybasin's numerics change, then commit
the updated results file.

## Reference data

The bSTAB results live on the maintainer's fork,
[`adrianwix/bSTAB-matlab-fork`](https://github.com/adrianwix/bSTAB-matlab-fork), branch
`adrian/calculation-results`, pinned at commit
`55f7c07da96ac315551995fad2f02b7e25a92088`. Each `main_*.m` script there saved its
MATLAB workspace as `results.mat`. That file holds bSTAB's settings and, for every
sample, the initial condition together with the label bSTAB assigned to it. Parameter
studies keep one such table per parameter value.

`reference_manifest.json` lists the eleven files used and their SHA-256 checksums. The
runner downloads them from the pinned commit into `.cache/` (git-ignored, about 48 MB)
and refuses any file whose checksum differs.

## What is compared

Each case runs the published pybasin case-study setup from `packages/case_studies` on
exactly bSTAB's initial conditions, so the comparison is paired: every sample has one
label from each tool. Only three things are replaced. The sampler becomes a `CsvSampler`
over bSTAB's initial conditions, the swept quantity is set per point, and trajectory
caching is turned off. Before running, the script also checks that bSTAB's base ODE
parameters equal the pybasin setup's.

| Case id | bSTAB study | Points | Samples per point |
| --- | --- | --- | --- |
| `duffing_supervised` | `case_duffing/main_duffing` | 1 | 10000 |
| `duffing_unsupervised` | `case_duffing_unsupervised/main_duffing_unsupervised` | 1 | 2000 |
| `friction` | `case_friction/main_friction` | 1 | 5000 |
| `friction_v_d_sweep` | `case_friction/main_friction_vStudy` | 20 | 5000 |
| `lorenz` | `case_lorenz/main_lorenz` | 1 | 20000 |
| `lorenz_sigma_sweep` | `case_lorenz/main_lorenz_sigmaStudy` | 25 | 20000 |
| `lorenz_rtol_sweep` | `case_lorenz/main_lorenz_hyperpTol` | 6 | 20000 |
| `lorenz_n_sweep` | `case_lorenz/main_lorenz_hyperpN` | 50 | 200 to 20000 |
| `pendulum` | `case_pendulum/main_pendulum_case1` | 1 | 10000 |
| `pendulum_t_sweep` | `case_pendulum/main_pendulum_case2` | 20 | 10000 |
| `pendulum_n_sweep` | `case_pendulum/main_pendulum_hyperparameters` | 20 | 50 to 5000 |

For each point the runner records the Matthews correlation coefficient (MCC) and macro
F1 of the paired labels, the number of samples the tools label differently, and the
basin fraction of every attractor from both tools. Next to each fraction difference it
stores the paired (McNemar) z-score, the difference divided by a standard error that
depends only on the discordant samples. The supervised cases compare labels through a
fixed name map (bSTAB's `butterfly1` is pybasin's `chaotic attractor 1`, and so on). In
the unsupervised case the cluster ids are arbitrary on both sides, so each pybasin
cluster is matched one-to-one to the bSTAB label it overlaps most, and the adjusted Rand
index is reported as a matching-free check.

A point agrees when the MCC is at least 0.98, the acceptance level used for comparisons
against an external reference throughout the project. The MCC is 1 when both tools label
every sample alike, also where bSTAB finds a single attractor, and undefined when the
labelings differ and one of them has a single class; an undefined MCC counts as
disagreeing. `lorenz_rtol_sweep` is informational: it reproduces the bSTAB paper's
tolerance study, where loose tolerances are meant to degrade detection, so it is reported
in full but never fails the run. The threshold and its rationale are defined once, as
`MCC_THRESHOLD` in `run_bstab_validation.py`.

The two tools are configured alike but not identically, and the results file records
both configurations for every case. bSTAB integrates with MATLAB's `ode45` in double
precision. pybasin uses its default pipeline: Dopri5 through `JaxSolver`, with initial
conditions in single precision. Tolerances agree except for the friction oscillator,
where bSTAB used `RelTol=1e-6, AbsTol=1e-8` and the pybasin case study uses
`rtol=1e-8, atol=1e-6`. Feature extraction also differs in detail. bSTAB samples
trajectories at its own `fs`, while pybasin evaluates the steady-state window at the
case study's `t_steps`.

## Running

From the repository root, on CPU, one case per invocation:

```bash
CUDA_VISIBLE_DEVICES='' timeout 30m uv run python validation/bstab/run_bstab_validation.py --case friction
```

`--case` takes one or more case ids from the table above. Each run replaces only those
entries in `results/bstab_validation.json`, so the suite is meant to be run case by case;
without `--case` every case runs in one process. When any point outside an informational
case disagrees, the script exits with status 1.

The suite integrates about 1.2 million initial conditions, most of them Lorenz
trajectories. On a 24-core laptop CPU (Intel Core Ultra 9 275HX) the slowest cases took
about 21 minutes (`lorenz_sigma_sweep`) and 18 minutes (`friction_v_d_sweep`, most of it
spent on the point that runs into the solver's step limit); all others finish in under
15 minutes.

`results/bstab_validation.json` is the file the documentation page
`docs/case-studies/bstab-validation.md` renders.
