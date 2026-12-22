"""
Shared feature matrices of the grouping benchmark, one per case, and the Attractors.jl
labels of every grouper at every size.

Each case samples `maximum(sizes)` initial conditions uniformly from [-2, 2]^2
(`statespace_sampler(HRectangle(...), seed)`) and featurizes them with the case study's
Attractors.jl pipeline:

- Hénon map: 200 recorded states, mean state with the `(200, 200)` divergence sentinel
  (`henon_map.jl`), as in `packages/pybasin/tests/accuracy/henon_map/generate_ground_truth.jl`.
- Magnetic pendulum: Vern9 at `reltol = abstol = 1e-9`, position at t = 500, as in
  `packages/pybasin/tests/accuracy/magnetic_pendulum/generate_ground_truth.jl`.

Both mappers use `threaded = true`; every feature depends on its own initial condition
only, so the matrix does not depend on the thread count.

For each case the script writes to `features/`:
- `<case>_features.csv`: the matrix, every value in Julia's shortest round-trip form, so
  Python parses the identical `Float64` values;
- `<case>_reference_labels.json`: `group_features` labels (Attractors.jl numbering) for
  each grouper and size, computed on the first `n` rows;
- `<case>_provenance.json`: seed, sizes, integrator, package versions, machine, git
  commit and the SHA-256 of the CSV.

Run with (after `settings.py`):
    julia --threads=8 --project=packages/pybasin/tests/accuracy/_julia_project \
        packages/pybasin/benchmarks/grouping/generate_features.jl
"""

using DynamicalSystems: AttractorsViaFeaturizing, extract_features, group_features,
    statespace_sampler, HRectangle, StateSpaceSet
using OrdinaryDiffEq: Vern9

include(joinpath(@__DIR__, "common.jl"))
include(joinpath(REPO_ROOT, "packages", "case_studies", "src", "case_studies", "henon_map", "henon_map.jl"))
include(joinpath(REPO_ROOT, "packages", "case_studies", "src", "case_studies", "magnetic_pendulum", "magnetic_pendulum.jl"))

const MAGNETIC_TOLERANCE = 1.0e-9
const MAGNETIC_FINAL_TIME = 500.0

magnetic_featurizer(A, t) = SVector(A[end][1], A[end][2])

function make_mapper(case, case_settings)
    config = histogram_config(case_settings, false)
    if case == "henon_map"
        ds = henon_system(HENON_DEFAULT_P)
        return AttractorsViaFeaturizing(ds, henon_mean_state_featurizer, config; T = 199, Ttr = 0, Δt = 1, threaded = true)
    elseif case == "magnetic_pendulum"
        diffeq = (alg = Vern9(), reltol = MAGNETIC_TOLERANCE, abstol = MAGNETIC_TOLERANCE)
        ds = magnetic_pendulum_projected(; γ = 1, d = 0.2, α = 0.2, ω = 0.8, N = 3, diffeq)
        return AttractorsViaFeaturizing(ds, magnetic_featurizer, config; T = MAGNETIC_FINAL_TIME, Ttr = 0.0, Δt = MAGNETIC_FINAL_TIME, threaded = true)
    end
    error("unknown case $case")
end

pipeline_description(case) =
    case == "henon_map" ? Dict("recorded_states" => 200, "parameters" => HENON_DEFAULT_P) :
    Dict(
        "algorithm" => "Vern9", "reltol" => MAGNETIC_TOLERANCE, "abstol" => MAGNETIC_TOLERANCE,
        "final_time" => MAGNETIC_FINAL_TIME,
        "parameters" => Dict("gamma" => 1, "d" => 0.2, "alpha" => 0.2, "omega" => 0.8, "n_magnets" => 3),
    )

function generate(case, case_settings, sizes, groupers)
    n_max = maximum(sizes)
    seed = Int(case_settings["seed"])
    sampler, = statespace_sampler(HRectangle([-2.0, -2.0], [2.0, 2.0]), seed)
    ics = StateSpaceSet([copy(sampler()) for _ in 1:n_max])

    println("$case: featurizing $n_max initial conditions on $(Threads.nthreads()) threads...")
    elapsed = @elapsed features = extract_features(make_mapper(case, case_settings), ics; show_progress = false)
    println("  done in $(round(elapsed; digits = 1)) s")
    all(x -> all(isfinite, x), features) || error("$case: non-finite feature")

    path = features_path(case)
    write_features(path, features)
    read_features(path) == features || error("$case: CSV round trip changed the features")

    labels = Dict(
        grouper => Dict(string(n) => group_features(features[1:n], grouping_config(grouper, case_settings)) for n in sizes)
            for grouper in groupers
    )
    write_json(reference_labels_path(case), labels)
    for grouper in groupers
        counts = Dict(l => count(==(l), labels[grouper][string(n_max)]) for l in unique(labels[grouper][string(n_max)]))
        println("  $grouper labels at n = $n_max: ", sort(collect(counts)))
    end

    write_json(
        provenance_path(case),
        merge(
            provenance(),
            Dict(
                "case" => case,
                "seed" => seed,
                "n_max" => n_max,
                "sampling_box" => [[-2.0, -2.0], [2.0, 2.0]],
                "pipeline" => pipeline_description(case),
                "features_sha256" => file_sha256(path),
            ),
        ),
    )
    println("  wrote $path")
    return
end

function main()
    settings = load_settings()
    sizes = Int.(settings["sizes"])
    groupers = String.(settings["groupers"])
    for case in sort(collect(keys(settings["cases"])))
        generate(case, settings["cases"][case], sizes, groupers)
    end
    return
end

main()
