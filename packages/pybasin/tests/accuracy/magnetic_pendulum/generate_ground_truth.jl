"""
Full-pipeline ground truth for the magnetic pendulum accuracy suite.

Samples initial conditions, integrates the ODE with Vern9 (`reltol = abstol = 1e-9`),
extracts the `(x, y)` position at t = 500, and groups the result with both
`GroupViaHistogram` and `GroupViaPairwiseComparison`, the two groupers
`test_magnetic_pendulum.py` runs on the same initial conditions through pybasin's
pipeline.

ODE, parameters, solver settings, grid, seed and pairwise threshold
(`GroupViaPairwiseComparison(threshold = 1.0, rescale_features = false)`) are those of
Attractors.jl v1.38.4 `test/mapping/attractor_mapping.jl`, "Magnetic pendulum: projected
system". That test featurizes the 100 time units after a transient of 500; this
generator records the state at t = 500, where every trajectory has settled on one of the
three equilibria (-0.495, ±0.858) and (0.990, 0.000).

The histogram column uses the bin edges x: -1.5, 0, 1.5 and y: -1.5, -0.5, 0.5, 1.5
(`HISTOGRAM_BIN_EDGES_X`/`_Y` in
`case_studies/magnetic_pendulum/setup_magnetic_pendulum_system.py`). Each equilibrium
lies at least 0.36 from every edge. A grid that is symmetric about y = 0 with an even
number of bins per axis, such as 21 edges over [-1.5, 1.5], puts an edge exactly at y = 0,
where the (0.990, 0.000) equilibrium sits: the final positions at that equilibrium then
fall on either side of the edge depending on rounding at the 1e-6 level, and split
between two bins.

Writes `ground_truths/magnetic_pendulum.csv` and, next to it,
`magnetic_pendulum_provenance.json` with the Julia and package versions resolved from
`_julia_project/Manifest.toml`.

Run with:
    julia --project=packages/pybasin/tests/accuracy/_julia_project \
        packages/pybasin/tests/accuracy/magnetic_pendulum/generate_ground_truth.jl
"""

using DynamicalSystems: AttractorsViaFeaturizing, GroupViaHistogram, FixedRectangularBinning,
    GroupViaPairwiseComparison, extract_features, group_features, statespace_sampler
using OrdinaryDiffEq: Vern9
using StaticArrays: SVector
using JSON
using Pkg: Pkg

include(joinpath(@__DIR__, "..", "..", "..", "..", "case_studies", "src", "case_studies",
    "magnetic_pendulum", "magnetic_pendulum.jl"))
include(joinpath(@__DIR__, "..", "resolved_julia_versions.jl"))

const OUTPUT_PATH = joinpath(@__DIR__, "ground_truths", "magnetic_pendulum.csv")
const PROVENANCE_PATH = joinpath(@__DIR__, "ground_truths", "magnetic_pendulum_provenance.json")

const BIN_RANGE_X = range(-1.5, 1.5; length = 3)  # edges -1.5, 0.0, 1.5
const BIN_RANGE_Y = range(-1.5, 1.5; length = 4)  # edges -1.5, -0.5, 0.5, 1.5
const N = 1000
const SEED = 1234
const TTR = 500.0
const PAIRWISE_THRESHOLD = 1.0
const TOLERANCE = 1.0e-9

ordinary_diffeq_version() =
    string(only(info.version for info in values(Pkg.dependencies()) if info.name == "OrdinaryDiffEq"))

function main()
    diffeq = (alg = Vern9(), reltol = TOLERANCE, abstol = TOLERANCE)
    ds = magnetic_pendulum_projected(; γ = 1, d = 0.2, α = 0.2, ω = 0.8, N = 3, diffeq)

    histogram_config = GroupViaHistogram(FixedRectangularBinning((BIN_RANGE_X, BIN_RANGE_Y)))
    pairwise_config = GroupViaPairwiseComparison(threshold = PAIRWISE_THRESHOLD, rescale_features = false)

    featurizer(A, t) = SVector(A[end][1], A[end][2])
    mapper = AttractorsViaFeaturizing(ds, featurizer, histogram_config; T = TTR, Ttr = 0.0, Δt = TTR, threaded = false)

    xg = range(-2, 2; length = 201)
    yg = range(-2, 2; length = 201)
    sampler, _ = statespace_sampler((xg, yg), SEED)
    ics = [copy(sampler()) for _ in 1:N]

    println("Integrating $N magnetic pendulum trajectories (Vern9, this takes a while)...")
    features = extract_features(mapper, ics; show_progress = false)

    labels_histogram = group_features(features, histogram_config)
    labels_pairwise = group_features(features, pairwise_config)

    mkpath(dirname(OUTPUT_PATH))
    open(OUTPUT_PATH, "w") do f
        println(f, "x,y,vx,vy,label_histogram,label_pairwise")
        for i in 1:N
            ic = ics[i]
            println(f, "$(ic[1]),$(ic[2]),0.0,0.0,$(labels_histogram[i]),$(labels_pairwise[i])")
        end
    end
    println("Saved ground truth to: $OUTPUT_PATH")

    provenance = Dict(
        "generated_with" => resolved_julia_versions(),
        "n" => N,
        "seed" => SEED,
        "integrator" => Dict(
            "algorithm" => "Vern9",
            "reltol" => TOLERANCE,
            "abstol" => TOLERANCE,
            "OrdinaryDiffEq" => ordinary_diffeq_version(),
        ),
        "final_time" => TTR,
        "bin_edges_x" => collect(BIN_RANGE_X),
        "bin_edges_y" => collect(BIN_RANGE_Y),
        "pairwise_threshold" => PAIRWISE_THRESHOLD,
    )
    open(PROVENANCE_PATH, "w") do f
        JSON.print(f, provenance, 2)
    end
    println("Generated with: ", provenance["generated_with"])

    n_hist = length(unique(labels_histogram))
    n_pair = length(unique(labels_pairwise))
    println("Histogram grouper found $n_hist groups; pairwise grouper found $n_pair groups.")
end

main()
