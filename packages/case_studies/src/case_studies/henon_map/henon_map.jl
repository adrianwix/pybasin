"""
Hénon map:

    x' = 1 - p1*x^2 + y
    y' = p2*x

With the classic parameters `p = [1.4, 0.3]` and initial conditions sampled from
[-2, 2]^2, 57.8% of the 1,000 reference initial conditions diverge to infinity and 42.2%
end on the bounded chaotic attractor. That mix makes this map a test of how
`GroupViaHistogram` and `GroupViaPairwiseComparison` handle a divergence sentinel next to
one bounded attractor.

Source: Attractors.jl v1.38.4 `test/mapping/histogram_grouping.jl`. `henon_rule` is
line 6 verbatim. `henon_mean_state_featurizer` is the featurizer of lines 12-21 with
`mean` written out as `sum(A[:, i]) / size(A, 1)`, which is the value `Statistics.mean`
computes for a `Float64` column. The `HENON_DEFAULT_P`/`henon_system` names are local to
this file.
"""

using DynamicalSystems: DeterministicIteratedMap
using StaticArrays: SVector

const HENON_DEFAULT_P = [1.4, 0.3]

henon_rule(x, p, n) = SVector{2}(1.0 - p[1] * x[1]^2 + x[2], p[2] * x[1])

"""
    henon_system(p = HENON_DEFAULT_P)

Construct a `DeterministicIteratedMap` for the Hénon map with parameters `p`,
starting from the origin.
"""
henon_system(p::AbstractVector = HENON_DEFAULT_P) = DeterministicIteratedMap(henon_rule, zeros(2), p)

"""
    henon_mean_state_featurizer(A, t)

Mean-state featurizer: the feature is the per-axis mean of the trajectory,
unless a component of that mean is `Inf`/`NaN`/`> 10`, in which case the sentinel
feature `(200.0, 200.0)` is returned instead. Unsupervised grouping configs
like `GroupViaHistogram` have no notion of "diverged to infinity" -- without
this clamp, `Inf`/`NaN` features would either error out of the histogram
encoding or (if in range) get silently mixed into a real bin.
"""
function henon_mean_state_featurizer(A, t)
    x = SVector(sum(A[:, 1]) / size(A, 1), sum(A[:, 2]) / size(A, 1))
    return if any(c -> (isinf(c) || isnan(c) || c > 10), x)
        SVector(200.0, 200.0)
    else
        x
    end
end
