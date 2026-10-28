"""
    AIMEXTableau2(Val(stages), RealT=Float64; beta)

Construct a `stages`-stage, second-order accelerated IMEX tableau, with
`4 <= stages <= 10`. The tuple or vector `beta` contains the coefficients of
`z^3, ..., z^stages` in the explicit stability polynomial
`1 + z + z^2 / 2 + beta[1] * z^3 + ... + beta[end] * z^stages`.
Only stages 2 and `stages` require implicit solves. Intermediate stage times
are equidistant between `gamma = 1 - 1 / sqrt(2)` and 1.

The four-stage defaults preserve [`AIMEX4_2`](@ref). For 5–10 stages, defaults
are recovered from the original electronic supplement of Vermeire and Hedayati
Nasab (2021), DOI: 10.1016/j.jcp.2020.110022, using the explicit tableaus optimized
for spatial polynomial degree k = 3. Other spatial discretizations may require
custom `beta` and timestep selection. The stage count is a type parameter so
that the tableau and stage loop can specialize without dynamic dispatch.
"""
struct AIMEXTableau2{Stages, RealT, Length}
    a::SMatrix{Stages, Stages, RealT, Length}
    c::SVector{Stages, RealT}
    b::SVector{Stages, RealT}
end

# Stability coefficients beta_m = b' * A^(m - 1) * ones(s), m = 3:s,
# recovered from aimex/explicit/3_s_{A,b}.txt in the publisher supplement:
# https://ars.els-cdn.com/content/image/1-s2.0-S0021999120307968-mmc1.zip
# Keep the pre-existing four-stage defaults unchanged.
_aimex_default_beta(::Val{4}) = (0.140731765178, 0.015475456717)
function _aimex_default_beta(::Val{5})
    (0.1495199856293345, 0.024470375248291622, 0.0017277598691773147)
end
function _aimex_default_beta(::Val{6})
    (0.1540202912670494, 0.028960445111083942, 0.003106514315024611, 0.0001470956372773098)
end
function _aimex_default_beta(::Val{7})
    (0.1569934998180897, 0.03192620254308527, 0.004148356617199231, 0.0003158495015578053,
     1.0799305305272543e-05)
end
function _aimex_default_beta(::Val{8})
    (0.15905521988924728, 0.033981724397774325, 0.0049308047781732684,
     0.00047051343412606055, 2.6831930405803607e-05, 6.969654805214067e-07)
end
function _aimex_default_beta(::Val{9})
    (0.16056565058104535, 0.03549108747611578, 0.005534736856054598, 0.0006040114287443724,
     4.4220250870125116e-05, 1.962190452274305e-06, 4.007397991515828e-08)
end
function _aimex_default_beta(::Val{10})
    (0.16168398631292577, 0.03660944372422741, 0.006000105411198485, 0.0007154903120921742,
     6.096186794016131e-05, 3.5370099662224572e-06, 1.257784091388987e-07,
     2.0761407733229046e-09)
end

function _aimex_default_beta(::Val)
    throw(ArgumentError("AIMEX supports stage counts from 4 to 10."))
end

function AIMEXTableau2(stages::Val{Stages}, ::Type{RealT} = Float64;
                       beta = _aimex_default_beta(stages)) where {Stages,
                                                                  RealT <: AbstractFloat}
    Stages isa Integer && 4 <= Stages <= 10 ||
        throw(ArgumentError("AIMEX supports stage counts from 4 to 10."))
    length(beta) == Stages - 2 ||
        throw(ArgumentError("AIMEX requires beta3 through beta_s (s - 2 coefficients)."))
    coefficients = SVector{Stages - 2, RealT}(beta)
    all(isfinite, coefficients) ||
        throw(ArgumentError("AIMEX requires finite stability-polynomial coefficients."))
    if Stages == 4
        return AIMEX4_2(RealT; beta3 = coefficients[1], beta4 = coefficients[2])
    end

    gamma = one(RealT) - inv(sqrt(RealT(2)))
    c = SVector{Stages, RealT}(ntuple(Val(Stages)) do i
                                   i == 1 ? zero(RealT) :
                                   gamma + (1 - gamma) * (i - 2) / (Stages - 2)
                               end)
    a = zeros(MArray{Tuple{Stages, Stages}, RealT, 2})
    b = zeros(MVector{Stages, RealT})
    a[2, 1] = gamma
    b[2], b[Stages] = 1 - gamma, gamma
    # Equations (26), (29) and Appendix 1: beta_m fixes a_{s-m+3,s-m+2}
    # once the subdiagonal entries of the subsequent rows have been recovered.
    # For m = s this yields beta_s = gamma^2 * prod(a_{i,i-1}, i = 3:s).
    product = one(RealT)
    for power in 3:Stages
        stage = Stages - power + 3
        denominator = gamma * c[stage - 1] * product
        isfinite(denominator) && !iszero(denominator) ||
            throw(ArgumentError("AIMEX beta gives a singular tableau reconstruction."))
        subdiagonal = coefficients[power - 2] / denominator
        a[stage, stage - 1] = subdiagonal
        a[stage, 1] = c[stage] - subdiagonal
        product *= subdiagonal
    end
    all(isfinite, a) || throw(ArgumentError("Nonfinite AIMEX stage coefficients."))
    return AIMEXTableau2(SMatrix(a), c, SVector(b))
end

"""
    AIMEX4_2(RealT=Float64; beta3=0.140731765178, beta4=0.015475456717)

Construct the four-stage, second-order accelerated IMEX tableau of
Vermeire and Hedayati Nasab (2021), DOI: 10.1016/j.jcp.2020.110022.
`beta3` and `beta4` are the cubic and quartic explicit stability-polynomial
coefficients. Only stages 2 and 4 require implicit solves.
"""
function AIMEX4_2(::Type{RealT} = Float64;
                  beta3 = RealT(0.140731765178),
                  beta4 = RealT(0.015475456717)) where {RealT <: AbstractFloat}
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

function AIMEXPartition(semi::Union{SemidiscretizationHyperbolic,
                                    SemidiscretizationHyperbolicParabolic};
                        implicit_elements)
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
    if semi isa SemidiscretizationHyperbolicParabolic
        (semi.equations_parabolic isa CompressibleNavierStokesDiffusion2D &&
         semi.equations_parabolic.gradient_variables isa GradientVariablesPrimitive &&
         semi.equations_parabolic.mu isa Real &&
         semi.solver_parabolic isa ParabolicFormulationBassiRebay1) ||
            throw(ArgumentError("AIMEX NS requires primitive gradients, constant viscosity and BR1."))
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

include("mesh_graph.jl")

function solve_aimex_stage_backend!(y, residual!, config, cache)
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
conforming CPU `P4estMesh{2}` Euler or constant-viscosity BR1 Navier--Stokes
meshes with weak-form LGL DGSEM.
Arbitrary complete implicit element sets and polynomial degrees are supported.
Deterministic graph traversal partitions subdomain cores. For Euler, `overlap`
counts implicit face-neighbor layers; for Navier--Stokes it counts layers in the
composed Jacobian dependency graph. Standard unweighted additive scatter is used.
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
    linear_reltol::Union{Nothing, Float64}
    preconditioner::Symbol
    subdomains::Int
    overlap::Int
    frozen_jacobian::Bool
    layout::Union{Nothing, AIMEXElementLayout}
    graph::Vector{Vector{Int}}
end

function AIMEXNewtonKrylovStageSolver(; abstol = 1e-12, reltol = 1e-10,
                                      maxiters = 12, reuse = 100,
                                      nonlinear_abstol = abstol / 4,
                                      linear_reltol = nothing)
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

function AIMEXNewtonKrylovStageSolver(semi::Union{SemidiscretizationHyperbolic,
                                                  SemidiscretizationHyperbolicParabolic},
                                      partition::AIMEXPartition;
                                      abstol = 1e-12, reltol = 1e-10,
                                      maxiters = 12, reuse = 100,
                                      nonlinear_abstol = abstol / 4,
                                      linear_reltol = nothing,
                                      preconditioner = :schwarz_ilu0,
                                      subdomains = 4, overlap = 1,
                                      frozen_jacobian = false)
    layout = _aimex_element_layout(semi, partition)
    mesh, equations, solver, cache = mesh_equations_solver_cache(semi)
    equations isa CompressibleEulerEquations2D &&
        eltype(cache.elements.node_coordinates) == Float64 ||
        throw(ArgumentError("Graph Schwarz requires Float64 Euler2D or Navier--Stokes states."))
    preconditioner == :schwarz_ilu0 ||
        throw(ArgumentError("Select :schwarz_ilu0 for P4est AIMEX."))
    nb = length(layout.elements)
    subdomains isa Integer && overlap isa Integer &&
        subdomains >= 1 && (nb == 0 || subdomains <= nb) && overlap >= 0 ||
        throw(ArgumentError("Invalid graph Schwarz subdomains or overlap."))
    graph = _aimex_implicit_graph(layout)
    config = AIMEXNewtonKrylovStageSolver(; abstol, reltol, maxiters, reuse,
                                          nonlinear_abstol, linear_reltol)
    return AIMEXNewtonKrylovStageSolver(config.abstol, config.reltol,
                                        config.maxiters, config.reuse,
                                        copy(partition.implicit_indices),
                                        config.nonlinear_abstol, config.linear_reltol,
                                        preconditioner, subdomains, overlap,
                                        frozen_jacobian, layout, graph)
end

# Extension hook: allocate runtime workspaces from a stage-solver configuration.
function initialize_aimex_stage_solver(config, u, partition)
    throw(ArgumentError("No AIMEX initialization method for configuration " *
                        "$(typeof(config))."))
end
initialize_aimex_stage_solver(::Nothing, u, partition) = nothing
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
