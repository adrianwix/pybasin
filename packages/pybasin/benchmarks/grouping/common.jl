"""
Helpers shared by `generate_features.jl` and `benchmark_julia.jl`: paths, the settings
written by `settings.py`, the two grouping configurations, feature-matrix I/O and the
provenance block stored in every output file.
"""

using DynamicalSystems: GroupViaHistogram, FixedRectangularBinning, GroupViaPairwiseComparison
using StaticArrays: SVector
using JSON
using Pkg: Pkg
using SHA: sha256
using Dates: now, UTC
using LinearAlgebra: LinearAlgebra

include(joinpath(@__DIR__, "..", "..", "tests", "accuracy", "resolved_julia_versions.jl"))

const GROUPING_DIR = @__DIR__
const REPO_ROOT = normpath(joinpath(GROUPING_DIR, "..", "..", "..", ".."))
const FEATURES_DIR = joinpath(GROUPING_DIR, "features")
const RESULTS_DIR = joinpath(GROUPING_DIR, "results")
const RAW_SAMPLES_DIR = joinpath(GROUPING_DIR, "raw_samples")
const SETTINGS_PATH = joinpath(FEATURES_DIR, "settings.json")

features_path(case) = joinpath(FEATURES_DIR, "$(case)_features.csv")
reference_labels_path(case) = joinpath(FEATURES_DIR, "$(case)_reference_labels.json")
provenance_path(case) = joinpath(FEATURES_DIR, "$(case)_provenance.json")

function load_settings()
    isfile(SETTINGS_PATH) || error(
        "$SETTINGS_PATH not found; run `uv run python -m packages.pybasin.benchmarks.grouping.settings` first."
    )
    return JSON.parsefile(SETTINGS_PATH)
end

"""
    uniform_range(edges)

The `AbstractRange` with exactly the values `edges`. `FixedRectangularBinning` takes
ranges; the settings store the edge values.
"""
function uniform_range(edges)
    values = Float64.(edges)
    r = range(first(values), last(values); length = length(values))
    collect(r) == values || error("bin edges $values are not uniformly spaced")
    return r
end

"""
    histogram_config(case_settings, precise)

`GroupViaHistogram` over the case's bin edges. `precise = true` locates each value with
`searchsortedlast`; `precise = false` (the `FixedRectangularBinning` default) computes the
bin index arithmetically.
"""
histogram_config(case_settings, precise::Bool) = GroupViaHistogram(
    FixedRectangularBinning(
        Tuple(uniform_range(e) for e in case_settings["histogram_bin_edges"]), precise
    )
)

pairwise_config(case_settings) = GroupViaPairwiseComparison(
    threshold = Float64(case_settings["pairwise_threshold"]), rescale_features = false
)

grouping_config(grouper, case_settings) =
    grouper == "histogram_searchsorted" ? histogram_config(case_settings, true) :
    grouper == "histogram_arithmetic" ? histogram_config(case_settings, false) :
    grouper == "pairwise" ? pairwise_config(case_settings) :
    error("unknown grouper $grouper")

function write_features(path, features)
    mkpath(dirname(path))
    open(path, "w") do f
        println(f, "f1,f2")
        for x in features
            println(f, "$(x[1]),$(x[2])")
        end
    end
    return
end

function read_features(path)
    lines = readlines(path)
    first(lines) == "f1,f2" || error("unexpected header in $path")
    return [SVector{2, Float64}(parse.(Float64, split(line, ","))...) for line in lines[2:end]]
end

file_sha256(path) = bytes2hex(sha256(read(path)))

package_version(name) =
    string(only(info.version for info in values(Pkg.dependencies()) if info.name == name))

function git_info()
    git(args...) = strip(read(Cmd(`git $args`; dir = REPO_ROOT), String))
    dirty = !success(
        Cmd(`git diff --quiet HEAD -- . ':!packages/pybasin/benchmarks/grouping/results'`; dir = REPO_ROOT)
    )
    return Dict(
        "sha" => git("rev-parse", "HEAD"),
        "pybasin_src_tree" => git("rev-parse", "HEAD:packages/pybasin/src"),
        "dirty" => dirty,
    )
end

function machine_info()
    cpu = Sys.cpu_info()
    return Dict(
        "hostname" => gethostname(),
        "cpu" => strip(first(cpu).model),
        "logical_cpus" => length(cpu),
        "julia_threads" => Threads.nthreads(),
        "blas_threads" => LinearAlgebra.BLAS.get_num_threads(),
        "os" => string(Sys.KERNEL, " ", Sys.MACHINE),
    )
end

function provenance()
    versions = resolved_julia_versions()
    for name in ("BenchmarkTools", "OrdinaryDiffEq")
        versions["packages"][name] = package_version(name)
    end
    return Dict(
        "generated_with" => versions,
        "machine" => machine_info(),
        "git" => git_info(),
        "date_utc" => string(now(UTC)),
    )
end

function write_json(path, data)
    mkpath(dirname(path))
    open(path, "w") do f
        JSON.print(f, data, 2)
    end
    return
end
