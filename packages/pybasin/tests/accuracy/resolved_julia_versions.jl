"""
`resolved_julia_versions()`: the Julia version and the resolved versions of the
Attractors.jl-stack packages in the active `_julia_project` environment, read from its
Manifest. Generators store the result next to the data they write, so every fixture and
ground-truth file names the exact package versions that produced it.
"""

using Pkg: Pkg

const RECORDED_PACKAGES = ("Attractors", "ComplexityMeasures", "DynamicalSystems", "StateSpaceSets")

function resolved_julia_versions()
    resolved = Dict(info.name => string(info.version) for info in values(Pkg.dependencies()))
    packages = Dict(name => resolved[name] for name in RECORDED_PACKAGES)
    return Dict("julia" => string(VERSION), "packages" => packages)
end
