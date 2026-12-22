"""
Full-pipeline ground truth for the Hénon map accuracy suite.

Samples initial conditions, iterates the map, extracts the mean-state feature
(`(200, 200)` sentinel for divergence), and groups the result with both
`GroupViaHistogram` and `GroupViaPairwiseComparison`, the two groupers
`test_henon_map.py` runs on the same initial conditions through pybasin's pipeline.

The experiment design (map, sampling box, seed, featurizer and
`FixedRectangularBinning(range(-10, 240; step = 50), 2)`) is that of Attractors.jl
v1.38.4 `test/mapping/histogram_grouping.jl`. The bin range equals
`HISTOGRAM_BIN_EDGES` and the pairwise threshold equals `PAIRWISE_THRESHOLD` in
`case_studies/henon_map/setup_henon_map_system.py`.

Writes `ground_truths/henon_map.csv` and, next to it, `henon_map_provenance.json` with
the Julia and package versions resolved from `_julia_project/Manifest.toml`.

Run with:
    julia --project=packages/pybasin/tests/accuracy/_julia_project \
        packages/pybasin/tests/accuracy/henon_map/generate_ground_truth.jl
"""

using DynamicalSystems: AttractorsViaFeaturizing, GroupViaHistogram, FixedRectangularBinning,
    GroupViaPairwiseComparison, extract_features, group_features, statespace_sampler, StateSpaceSet
using JSON

include(joinpath(@__DIR__, "..", "..", "..", "..", "case_studies", "src", "case_studies",
    "henon_map", "henon_map.jl"))
include(joinpath(@__DIR__, "..", "resolved_julia_versions.jl"))

const OUTPUT_PATH = joinpath(@__DIR__, "ground_truths", "henon_map.csv")
const PROVENANCE_PATH = joinpath(@__DIR__, "ground_truths", "henon_map_provenance.json")

const BIN_RANGE = range(-10, 240; step = 50)
const N = 1000
const SEED = 12444
const PAIRWISE_THRESHOLD = 1.0

function main()
    ds = henon_system(HENON_DEFAULT_P)

    histogram_config = GroupViaHistogram(FixedRectangularBinning(BIN_RANGE, 2))
    pairwise_config = GroupViaPairwiseComparison(threshold = PAIRWISE_THRESHOLD, rescale_features = false)

    mapper = AttractorsViaFeaturizing(ds, henon_mean_state_featurizer, histogram_config; T = 199, Ttr = 0, Δt = 1, threaded = false)

    xg = yg = range(-2.0, 2.0; length = 100)
    sampler, _ = statespace_sampler((xg, yg), SEED)
    ics = StateSpaceSet([copy(sampler()) for _ in 1:N])

    println("Extracting features for $N Hénon initial conditions (p=$HENON_DEFAULT_P, seed=$SEED)...")
    features = extract_features(mapper, ics; show_progress = false)

    labels_histogram = group_features(features, histogram_config)
    labels_pairwise = group_features(features, pairwise_config)

    mkpath(dirname(OUTPUT_PATH))
    open(OUTPUT_PATH, "w") do f
        println(f, "x,y,label_histogram,label_pairwise")
        for i in 1:N
            ic = ics[i]
            println(f, "$(ic[1]),$(ic[2]),$(labels_histogram[i]),$(labels_pairwise[i])")
        end
    end
    println("Saved ground truth to: $OUTPUT_PATH")

    provenance = Dict(
        "generated_with" => resolved_julia_versions(),
        "n" => N,
        "seed" => SEED,
        "recorded_states" => 200,
        "bin_range" => collect(BIN_RANGE),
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
