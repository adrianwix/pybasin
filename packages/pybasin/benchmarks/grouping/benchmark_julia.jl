"""
Times Attractors.jl's `group_features` with `GroupViaHistogram` and
`GroupViaPairwiseComparison` on the shared feature matrices of `generate_features.jl`.

For every case, grouper and size, the first call on the first `n` rows is timed on its
own (it includes compiling `group_features` for the first size) and its labels must equal the stored
reference labels; otherwise the script exits with an error before writing anything.
Then BenchmarkTools times the call with one evaluation per sample, a warm-up evaluation
that is discarded, and a garbage collection before each trial. Neither grouping
configuration runs threaded code inside `group_features`; the thread count is pinned and
recorded so that each Julia run pairs with a pybasin run at the same count.

Writes `results/julia_cpu_t<threads>_<case>.json` per case: summary statistics (min,
quartiles, median, max, mean, sample count), the first-call time, allocations, and the
machine, version and git provenance. The individual sample times go to the same file name
in `raw_samples/`, which is not committed.

Run with:
    julia --threads=1 --project=packages/pybasin/tests/accuracy/_julia_project \
        packages/pybasin/benchmarks/grouping/benchmark_julia.jl [case ...]
"""

using BenchmarkTools: @benchmarkable, run
using DynamicalSystems: group_features
using Statistics: median, quantile, mean

include(joinpath(@__DIR__, "common.jl"))

function summarize(times)
    return Dict(
        "min" => minimum(times),
        "q25" => quantile(times, 0.25),
        "median" => median(times),
        "q75" => quantile(times, 0.75),
        "max" => maximum(times),
        "mean" => mean(times),
        "n_samples" => length(times),
    )
end

function benchmark_point(features, reference, config, timing)
    # `invokelatest` makes the first call dispatch at run time, so compiling
    # `group_features` for this argument type happens inside the timed region instead of
    # when `benchmark_point` itself is compiled.
    first_call = @elapsed labels = Base.invokelatest(group_features, features, config)
    labels == reference || return nothing, first_call, Float64[]
    bench = @benchmarkable group_features($features, $config) evals = 1 samples = Int(timing["max_samples"]) seconds = Float64(timing["seconds"]) gctrial = true
    trial = run(bench)
    times = trial.times ./ 1.0e9
    point = Dict(
        "first_call_s" => first_call,
        "summary_s" => summarize(times),
        "allocs" => trial.allocs,
        "memory_bytes" => trial.memory,
        "gc_time_s" => sum(trial.gctimes) / 1.0e9,
        "labels_match_reference" => true,
    )
    return point, first_call, times
end

function benchmark_case(case, settings)
    case_settings = settings["cases"][case]
    path = features_path(case)
    features = read_features(path)
    reference = JSON.parsefile(reference_labels_path(case))
    feature_provenance = JSON.parsefile(provenance_path(case))
    file_sha256(path) == feature_provenance["features_sha256"] ||
        error("$path does not match its provenance; regenerate the features")

    points = Dict{String, Any}[]
    raw_samples = Dict{String, Any}[]
    for grouper in settings["groupers"], n in Int.(settings["sizes"])
        config = grouping_config(grouper, case_settings)
        rows = features[1:n]
        expected = Int.(reference[grouper][string(n)])
        point, first_call, times = benchmark_point(rows, expected, config, settings["timing"])
        if point === nothing
            println("VALIDATION FAILED: $case $grouper n = $n labels differ from the reference")
            exit(1)
        end
        s = point["summary_s"]
        println(
            "$case $grouper n = $n: first call $(round(first_call * 1e3; digits = 3)) ms, " *
            "median $(round(s["median"] * 1e3; digits = 4)) ms, min $(round(s["min"] * 1e3; digits = 4)) ms, " *
            "$(s["n_samples"]) samples"
        )
        push!(points, merge(Dict{String, Any}("grouper" => grouper, "n" => n), point))
        push!(raw_samples, Dict{String, Any}("grouper" => grouper, "n" => n, "times_s" => times))
    end

    result = merge(
        provenance(),
        Dict(
            "implementation" => "Attractors.jl",
            "device" => "cpu",
            "threads" => Threads.nthreads(),
            "case" => case,
            "case_settings" => case_settings,
            "timing" => settings["timing"],
            "features_sha256" => feature_provenance["features_sha256"],
            "points" => points,
        ),
    )
    name = "julia_cpu_t$(Threads.nthreads())_$(case).json"
    out = joinpath(RESULTS_DIR, name)
    write_json(out, result)
    write_json(joinpath(RAW_SAMPLES_DIR, name), Dict("git" => result["git"], "points" => raw_samples))
    println("Wrote $out")
    return
end

function main(args)
    settings = load_settings()
    cases = isempty(args) ? sort(collect(keys(settings["cases"]))) : args
    for case in cases
        haskey(settings["cases"], case) || error("unknown case $case")
        benchmark_case(case, settings)
    end
    return
end

main(ARGS)
