# Four-stage coefficients are kept separate from the spatial partition and solver.
struct AIMEXTableau2{RealT}
    a::SMatrix{4, 4, RealT, 16}
    c::SVector{4, RealT}
    b::SVector{4, RealT}
end

"""
    AIMEX4_2(RealT=Float64; beta3=1/6, beta4=1/24)

Construct the four-stage, second-order accelerated IMEX tableau of
Vermeire and Hedayati Nasab (2021), DOI: 10.1016/j.jcp.2020.110022.
`beta3` and `beta4` are the cubic and quartic explicit stability-polynomial
coefficients. The defaults are a verification tableau, not DGSEM-optimized coefficients.
Only stages 2 and 4 require implicit solves.
"""
function AIMEX4_2(::Type{RealT} = Float64;
                  beta3 = one(RealT) / 6,
                  beta4 = one(RealT) / 24) where {RealT <: AbstractFloat}
    beta3, beta4 = RealT(beta3), RealT(beta4)
    if !(isfinite(beta3) && isfinite(beta4)) || iszero(beta3)
        throw(ArgumentError("Finite coefficients and nonzero beta3 are required."))
    end
    gamma = one(RealT) - inv(sqrt(RealT(2)))
    c3 = (one(RealT) + gamma) / 2
    a43 = 2 * beta3 / (gamma + gamma^2)
    a32 = beta4 / (a43 * gamma^2)
    z = zero(RealT)
    a = SMatrix{4, 4, RealT}((z, gamma, c3 - a32, 1 - a43,
                              z, z, a32, z,
                              z, z, z, a43,
                              z, z, z, z))
    all(isfinite, a) || throw(ArgumentError("Nonfinite AIMEX stage coefficients."))
    return AIMEXTableau2(a, SVector(z, gamma, c3, one(RealT)),
                         SVector(z, 1 - gamma, z, gamma))
end

"""
    AIMEXPartition(semi; implicit_elements)
    AIMEXPartition(ndofs, implicit_indices)

A fixed partition into explicit and implicit unknowns. The semidiscretization
constructor selects complete DGSEM elements, using solver element IDs (not mesh
cell IDs). The index constructor is useful for partitioned ODEs.
Rebuild the partition after changing the mesh or nodal layout.
"""
struct AIMEXPartition
    ndofs::Int
    implicit_indices::Vector{Int}
    explicit_indices::Vector{Int}

    function AIMEXPartition(ndofs::Integer, implicit_indices::AbstractVector{<:Integer})
        indices = sort!(Int.(implicit_indices))
        if ndofs < 1 || !all(i -> 1 <= i <= ndofs, indices) ||
           length(unique(indices)) != length(indices)
            throw(ArgumentError("Implicit indices must be unique and in 1:ndofs."))
        end
        return new(ndofs, indices, setdiff(collect(1:ndofs), indices))
    end
end

function AIMEXPartition(semi::SemidiscretizationHyperbolic; implicit_elements)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    if !(mesh isa TreeMesh{1} || mesh isa StructuredMesh{2}) ||
       !(solver isa DGSEM) || have_nonconservative_terms(equations) != False() ||
       !(solver.volume_integral isa VolumeIntegralWeakForm) ||
       !(solver.basis isa LobattoLegendreBasis) || mpi_isparallel()
        throw(ArgumentError("The AIMEX prototype supports conservative DGSEM on " *
                            "TreeMesh{1} or StructuredMesh{2}."))
    end
    # Low-order interpolation of a strongly stretched mapping may fold cells.
    # Physical integration uses |J| while the PDE uses the signed mapping, so
    # accepting such geometry would invalidate both accuracy and conservation.
    if !all(x -> isfinite(x) && x > 0, cache.elements.inverse_jacobian)
        throw(ArgumentError("AIMEX requires a finite positive geometric Jacobian."))
    end
    n = nelements(solver, cache)
    elements = collect(implicit_elements)
    if !all(i -> i isa Integer && 1 <= i <= n, elements) ||
       length(unique(elements)) != length(elements)
        throw(ArgumentError("Implicit element IDs must be unique and in 1:nelements."))
    end
    stride = nvariables(equations) * nnodes(solver)^ndims(mesh)
    indices = Int[]
    for element in elements
        append!(indices, ((element - 1) * stride + 1):(element * stride))
    end
    return AIMEXPartition(n * stride, indices)
end

"""
    AIMEXNewtonStageSolver(; abstol=1e-12, reltol=1e-10, maxiters=20)

Dense finite-difference Newton reference backend for small AIMEX prototypes.
Load NLsolve.jl to enable it. The integrator independently verifies each accepted
stage residual with componentwise absolute and relative tolerances.
"""
struct AIMEXNewtonStageSolver{RealT}
    abstol::RealT
    reltol::RealT
    maxiters::Int
end

function AIMEXNewtonStageSolver(; abstol = 1e-12, reltol = 1e-10, maxiters = 20)
    a, r = promote(abstol, reltol)
    if !(isfinite(a) && a > 0 && isfinite(r) && r >= 0 && maxiters >= 0)
        throw(ArgumentError("Invalid AIMEX stage solver tolerances or iteration limit."))
    end
    return AIMEXNewtonStageSolver(a, r, maxiters)
end

function solve_aimex_stage_backend!(y, residual!, solver)
    throw(ArgumentError("Load NLsolve.jl to use AIMEXNewtonStageSolver."))
end
