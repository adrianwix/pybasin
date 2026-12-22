# Writes encode_fixture.json: Attractors.jl `GroupViaHistogram` labels (ComplexityMeasures.jl
# `encode`) for probe points on, just below and just above every bin edge of a 3D
# non-square grid, plus points outside the grid, for both `precise` settings.
# test_histogram.py compares HistogramClusterer against these labels exactly, after
# subtracting 1 (Julia's linear indices are 1-based; out-of-grid points are -1 in both).
# The package versions come from `_julia_project/Manifest.toml` and are written into the
# output's `generated_with` entry.
#
# Run from the repository root:
#   julia --project=packages/pybasin/tests/accuracy/_julia_project \
#       packages/pybasin/tests/predictors/histogram/fixtures/generate_encode_fixture.jl

using Attractors: FixedRectangularBinning, GroupViaHistogram, group_features
using StaticArrays: SVector

include(joinpath(@__DIR__, "..", "..", "..", "accuracy", "resolved_julia_versions.jl"))

# Each uniform axis is `range(lower, upper; length = m + 1)`. These endpoints are chosen so
# that Julia's `step(range)` equals the correctly rounded (upper - lower) / m;
# `step_equals_exact_width` records that check for every axis.
const UNIFORM_AXES = [(-2.0, 2.0, 7), (-3.4, 0.6659999999999999, 15), (-2.6, 4.1, 9)]

exact_width(r) = Float64((Rational{BigInt}(last(r)) - Rational{BigInt}(first(r))) / (length(r) - 1))

"""Probe values for one axis: every edge, its two neighbouring floats, every bin midpoint,
one bin width outside each end and 100 bin widths outside each end."""
function axis_probes(edges)
    lo, hi = first(edges), last(edges)
    span = hi - lo
    probes = Float64[]
    for e in edges
        append!(probes, (prevfloat(e), e, nextfloat(e)))
    end
    for k in 1:(length(edges) - 1)
        push!(probes, (edges[k] + edges[k + 1]) / 2)
    end
    append!(probes, (lo - span / 3, hi + span / 3, lo - 100span, hi + 100span))
    return probes
end

midpoint(edges, k) = (edges[k] + edges[k + 1]) / 2

"""Points that probe one axis at a time (other axes at varying bin midpoints), plus points
whose every coordinate sits on, just below or just above an edge."""
function probe_points(axes_edges)
    D = length(axes_edges)
    points = Vector{SVector{D, Float64}}()
    for d in 1:D, (i, value) in enumerate(axis_probes(axes_edges[d]))
        coords = ntuple(D) do a
            if a == d
                value
            else
                edges = axes_edges[a]
                midpoint(edges, mod(i + 3a, length(edges) - 1) + 1)
            end
        end
        push!(points, SVector{D, Float64}(coords))
    end
    n_corner = maximum(length, axes_edges)
    for shift in (prevfloat, identity, nextfloat), k in 1:n_corner
        coords = ntuple(a -> shift(axes_edges[a][mod(k - 1 + a, length(axes_edges[a])) + 1]), D)
        push!(points, SVector{D, Float64}(coords))
    end
    return points
end

labels(binning, points) = group_features(points, GroupViaHistogram(binning))

json_number(x::Integer) = string(x)
json_number(x::AbstractFloat) = repr(Float64(x))
json_array(xs) = "[" * join(map(json_value, xs), ", ") * "]"
json_value(x::Real) = json_number(x)
json_value(x::Bool) = x ? "true" : "false"
json_value(x::AbstractString) = "\"" * x * "\""
json_value(x::Nothing) = "null"
json_value(xs::AbstractVector) = json_array(xs)
json_value(p::SVector) = json_array(collect(p))
json_value(d::AbstractDict) =
    "{" * join(("\"$k\": $(json_value(d[k]))" for k in sort!(collect(keys(d)))), ", ") * "}"

function json_object(pairs, indent)
    pad = " "^indent
    body = join(("$pad  \"$k\": $(json_value(v))" for (k, v) in pairs), ",\n")
    return "{\n" * body * "\n$pad}"
end

function uniform_case()
    ranges = Tuple(range(lo, hi; length = m + 1) for (lo, hi, m) in UNIFORM_AXES)
    edges = [collect(r) for r in ranges]
    points = probe_points(edges)
    return [
        "name" => "uniform_3d",
        "edges" => edges,
        "steps" => [step(r) for r in ranges],
        "step_equals_exact_width" => [step(r) == exact_width(r) for r in ranges],
        "points" => points,
        "labels_precise_false" => labels(FixedRectangularBinning(ranges, false), points),
        "labels_precise_true" => labels(FixedRectangularBinning(ranges, true), points),
    ]
end

function main()
    cases = [json_object(uniform_case(), 4)]
    header = [
        "generator" => "generate_encode_fixture.jl",
        "generated_with" => resolved_julia_versions(),
    ]
    header_json = join(("  \"$k\": $(json_value(v))" for (k, v) in header), ",\n")
    out = "{\n" * header_json * ",\n  \"cases\": [\n    " * join(cases, ",\n    ") * "\n  ]\n}\n"
    path = joinpath(@__DIR__, "encode_fixture.json")
    write(path, out)
    println("wrote ", path)
end

main()
