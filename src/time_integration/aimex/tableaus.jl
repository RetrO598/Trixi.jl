# Four-stage coefficients are kept separate from the spatial partition and solver.
struct AIMEXTableau2{RealT}
    a::SMatrix{4,4,RealT,16}
    c::SVector{4,RealT}
    b::SVector{4,RealT}
end

"""
    AIMEX4_2(RealT=Float64; beta3=0.140731765178, beta4=0.015475456717)

Construct the four-stage, second-order accelerated IMEX tableau of
Vermeire and Hedayati Nasab (2021), DOI: 10.1016/j.jcp.2020.110022.
`beta3` and `beta4` are the cubic and quartic explicit stability-polynomial
coefficients. Only stages 2 and 4 require implicit solves.
"""
function AIMEX4_2(::Type{RealT}=Float64;
    beta3=RealT(0.140731765178),
    beta4=RealT(0.015475456717)) where {RealT<:AbstractFloat}
    beta3, beta4 = RealT(beta3), RealT(beta4)
    if !(isfinite(beta3) && isfinite(beta4)) || iszero(beta3)
        throw(ArgumentError("Finite coefficients and nonzero beta3 are required."))
    end
    gamma = one(RealT) - inv(sqrt(RealT(2)))
    c3 = (one(RealT) + gamma) / 2
    a43 = 2 * beta3 / (gamma + gamma^2)
    a32 = beta4 / (a43 * gamma^2)
    z = zero(RealT)
    a = SMatrix{4,4,RealT}((z, gamma, c3 - a32, 1 - a43,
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
    if !(mesh isa P4estMesh{2}) || !(solver isa DGSEM) ||
        have_nonconservative_terms(equations) != False() ||
        !(solver.volume_integral isa VolumeIntegralWeakForm) ||
        !(solver.basis isa LobattoLegendreBasis) || mpi_isparallel()
        throw(ArgumentError("AIMEX supports conservative LGL weak-form DGSEM on " *
            "fixed conforming CPU P4estMesh{2} meshes."))
    end
    nmortars(solver, cache) == 0 ||
        throw(ArgumentError("AIMEX requires conforming P4estMesh elements."))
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
        append!(indices, ((element-1)*stride+1):(element*stride))
    end
    return AIMEXPartition(n * stride, indices)
end

include("mesh_graph.jl")

function solve_aimex_stage_backend!(y, residual!, solver)
    throw(ArgumentError("Load Krylov.jl to use the AIMEX Newton--GMRES backend."))
end

"""
    AIMEXNewtonKrylovStageSolver(; kwargs...)
    AIMEXNewtonKrylovStageSolver(semi, partition; abstol=1e-12, reltol=1e-10,
                                maxiters=12, reuse=100,
                                nonlinear_abstol=abstol/4, linear_reltol=nothing,
                                preconditioner=:schwarz_ilu0, subdomains=4, overlap=1,
                                frozen_jacobian=false)

Experimental Newton--GMRES backend for Float64 states. Load Krylov.jl to
use the keyword-only identity-preconditioned solver for partitioned ODEs or
P4est reference calculations. The `(semi, partition)` constructor uses graph
additive Schwarz with ILU(0) (`:schwarz_ilu0`, also load ILUZero.jl) on fixed,
conforming CPU `P4estMesh{2}` Euler meshes with weak-form LGL DGSEM.
Arbitrary complete implicit element sets and polynomial degrees are supported.
Deterministic graph traversal partitions subdomain cores; `overlap` counts
layers of implicit face neighbors. Standard unweighted additive scatter is used.
`frozen_jacobian=true` uses the full assembled Jacobian between rebuilds
(quasi-Newton); otherwise GMRES uses current matrix-free Jacobian-vector products.
Only Schwarz supports frozen Jacobians. Rebuild every `reuse` stage solves
and whenever the implicit stage coefficient changes. Each integrator owns its
workspace. `nonlinear_abstol` controls the absolute infinity-norm Newton residual.
`linear_reltol` fixes the GMRES relative tolerance; `nothing` selects the adaptive
range 1e-6 to 1e-3. The independent componentwise stage check still uses `abstol`
and `reltol`. To use nominal paper tolerances, set `abstol=1e-6`, `reltol=0`,
`nonlinear_abstol=1e-6`, and `linear_reltol=1e-6`. The paper does not specify its
residual normalization, so these settings do not establish identical stopping tests.
"""
struct AIMEXNewtonKrylovStageSolver
    abstol::Float64
    reltol::Float64
    maxiters::Int
    reuse::Int
    indices::Vector{Int}
    nonlinear_abstol::Float64
    linear_reltol::Union{Nothing,Float64}
    preconditioner::Symbol
    subdomains::Int
    overlap::Int
    frozen_jacobian::Bool
    layout::Union{Nothing,AIMEXElementLayout}
    graph::Vector{Vector{Int}}
end

function AIMEXNewtonKrylovStageSolver(; abstol=1e-12, reltol=1e-10,
    maxiters=12, reuse=100,
    nonlinear_abstol=abstol / 4,
    linear_reltol=nothing)
    if !(isfinite(abstol) && abstol > 0 && isfinite(reltol) && reltol >= 0 &&
        maxiters >= 0 && reuse > 0 && isfinite(nonlinear_abstol) && nonlinear_abstol > 0)
        throw(ArgumentError("Invalid AIMEX tolerances, iteration limit, or reuse."))
    end
    if linear_reltol !== nothing && !(isfinite(linear_reltol) && 0 < linear_reltol < 1)
        throw(ArgumentError("GMRES relative tolerance must lie in (0, 1)."))
    end
    return AIMEXNewtonKrylovStageSolver(abstol, reltol, maxiters, reuse,
        Int[], nonlinear_abstol, linear_reltol,
        :identity, 0, 0, false, nothing, Vector{Int}[])
end

function AIMEXNewtonKrylovStageSolver(semi::SemidiscretizationHyperbolic,
    partition::AIMEXPartition;
    abstol=1e-12, reltol=1e-10,
    maxiters=12, reuse=100,
    nonlinear_abstol=abstol / 4,
    linear_reltol=nothing,
    preconditioner=:schwarz_ilu0,
    subdomains=4, overlap=1,
    frozen_jacobian=false)
    layout = _aimex_element_layout(semi, partition)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    equations isa CompressibleEulerEquations2D &&
        eltype(cache.elements.node_coordinates) == Float64 ||
        throw(ArgumentError("Graph Schwarz requires Float64 Euler2D."))
    preconditioner == :schwarz_ilu0 ||
        throw(ArgumentError("Select :schwarz_ilu0 for P4est AIMEX."))
    nb = length(layout.elements)
    subdomains isa Integer && overlap isa Integer &&
        subdomains >= 1 && (nb == 0 || subdomains <= nb) && overlap >= 0 ||
        throw(ArgumentError("Invalid graph Schwarz subdomains or overlap."))
    graph = _aimex_implicit_graph(layout, _aimex_element_graph(semi))
    config = AIMEXNewtonKrylovStageSolver(; abstol, reltol, maxiters, reuse,
        nonlinear_abstol, linear_reltol)
    return AIMEXNewtonKrylovStageSolver(config.abstol, config.reltol,
        config.maxiters, config.reuse,
        copy(partition.implicit_indices),
        config.nonlinear_abstol, config.linear_reltol,
        preconditioner, subdomains, overlap,
        frozen_jacobian, layout, graph)
end

# Extension hook: mutable Krylov workspaces must never be shared by integrators.
initialize_aimex_stage_solver(solver, u, partition) = solver
function initialize_aimex_stage_solver(::AIMEXNewtonKrylovStageSolver, u, partition)
    throw(ArgumentError("Load Krylov.jl to use AIMEXNewtonKrylovStageSolver."))
end
prepare_aimex_stage_solver!(solver, alpha) = nothing

function create_aimex_schwarz_preconditioner(config, n)
    throw(ArgumentError("Load ILUZero.jl with Krylov.jl to use Schwarz--ILU(0)."))
end
function build_aimex_schwarz! end
function apply_aimex_schwarz! end

function aimex_schwarz_operator end
